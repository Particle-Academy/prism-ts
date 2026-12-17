import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

/**
 * Every tool call of a request goes out under a wire id no earlier one used,
 * and each result under its own call's wire ids, on every map that carries
 * tool-call ids. Checked on the WIRE BODY of the public send.
 *
 * The vectors are the parity corpus's tools/harness-wire-ids/wire-id-vectors.json,
 * copied byte for byte and pinned by hash: the harness request view and the
 * three cores read the same file.
 */
const RAW = readFileSync(new URL('./fixtures/wire-id-vectors.json', import.meta.url));
const PINNED = '81c1817aee3805caaef05694f0beb3e772a5fc45ff10e94b4bfcca480ab8ef29';

interface VectorCall { id: string; name: string; arguments: JsonObject; call_id?: string }
interface VectorResult { id: string; content: string; call_id?: string; name?: string; arguments?: JsonObject }
interface VectorMessage { role: 'assistant' | 'tool_results'; tool_calls?: VectorCall[]; results?: VectorResult[]; content_blocks?: JsonObject[] }
interface Vector { id: string; title: string; messages: VectorMessage[]; expected: { sent?: VectorMessage[]; refused?: string } }
interface BuiltVector { id: string; title: string; messages: { role: 'user' | 'assistant'; content: string }[]; expected: { items: JsonObject[] } }
interface ResponsesVector { id: string; title: string; items: JsonObject[]; expected: { items?: JsonObject[]; refused?: string } }
interface CoreCall { id: string; name: string; arguments: JsonObject; call_id?: string; reasoning_id?: string }
interface CoreResult { id: string; call_id?: string; name?: string; arguments?: JsonObject; content: string }
interface CoreMessage { role: 'user' | 'assistant' | 'tool_results'; content?: string; tool_calls?: CoreCall[]; output_items?: JsonObject[]; content_blocks?: JsonObject[]; results?: CoreResult[] }
interface CoreVector { id: string; title: string; provider: 'openai-responses' | 'openai-chat' | 'mistral' | 'anthropic'; messages: CoreMessage[]; expected: { items?: JsonObject[]; messages?: JsonObject[]; refused?: string } }
interface Corpus {
  vectors: Vector[];
  core: { vectors: CoreVector[] };
  responses: { vectors: ResponsesVector[]; built: { vectors: BuiltVector[] } };
  mistral: { alphabet: string; candidates: { id: string; n: number; candidate: string }[]; bump: { messages: VectorMessage[]; expected: { sent: VectorMessage[] } } };
}

const CORPUS = JSON.parse(RAW.toString('utf8')) as Corpus;

type Route = 'anthropic' | 'openai' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'openai', 'chat', 'mistral'];

const REPLIES: Record<Route, JsonObject> = {
  openai: {
    id: 'r1', model: 'm', status: 'completed',
    output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
    usage: { input_tokens: 1, output_tokens: 1 },
  },
  anthropic: {
    id: 'msg_1', type: 'message', role: 'assistant', model: 'm',
    content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
  },
  chat: {
    id: 'chatcmpl-1', object: 'chat.completion', model: 'm',
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 1, completion_tokens: 1 },
  },
  mistral: {
    id: 'c1', model: 'm',
    choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }],
    usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
  },
};

/** Sends `messages` on `route` through the public send, recording every request. */
async function send(route: Route, messages: Message[]): Promise<{ calls: HttpRequest[]; error: unknown }> {
  const calls: HttpRequest[] = [];
  const reply = REPLIES[route];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const provider = route === 'chat' ? 'openai' : route;
  const config = route === 'chat' ? { transport, apiKey: 'k', apiFormat: 'chat_completions' } : { transport, apiKey: 'k' };
  const error = await Prism.text().using(provider, 'm', config).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);

  return { calls, error };
}

/** A tool call or result as the wire carries it. */
interface WireCall { id: string | undefined; callId: string | undefined; args: JsonObject }
interface WireResult { id: string; content: string }
interface Wire { calls: WireCall[]; results: WireResult[]; list: unknown[] }

/** The tool calls and results of a sent body, in order. A Responses result is keyed by its call_id. */
function wireOf(route: Route, request: HttpRequest | undefined): Wire {
  const body = JSON.parse(String(request?.body ?? '{}')) as Record<string, unknown>;
  const calls: WireCall[] = [];
  const results: WireResult[] = [];
  if (route === 'openai') {
    const input = body.input as JsonObject[];
    for (const item of input) {
      if (item.type === 'function_call') calls.push({ id: item.id as string | undefined, callId: item.call_id as string, args: JSON.parse(String(item.arguments)) as JsonObject });
      if (item.type === 'function_call_output') results.push({ id: String(item.call_id), content: String(item.output) });
    }
    return { calls, results, list: input };
  }
  const messages = body.messages as JsonObject[];
  for (const message of messages) {
    if (route === 'anthropic') {
      for (const block of (Array.isArray(message.content) ? message.content : []) as JsonObject[]) {
        if (block.type === 'tool_use') calls.push({ id: String(block.id), callId: undefined, args: block.input as JsonObject });
        if (block.type === 'tool_result') results.push({ id: String(block.tool_use_id), content: String(block.content) });
      }
      continue;
    }
    for (const call of (message.tool_calls ?? []) as { id: string; function: { arguments: string } }[]) {
      calls.push({ id: call.id, callId: undefined, args: JSON.parse(call.function.arguments) as JsonObject });
    }
    if (message.role === 'tool') results.push({ id: String(message.tool_call_id), content: String(message.content) });
  }

  return { calls, results, list: messages };
}

/** The id a call is paired under on this wire: call_id on Responses, the call id elsewhere. */
function pairingId(route: Route, call: WireCall): string | undefined {
  return route === 'openai' ? call.callId : call.id;
}

/**
 * The ground truth, read off the wire alone: no two calls share a pairing id
 * or an item id, and each result goes out under the id of the very call it
 * answers (its content names the city of that call's arguments).
 */
function expectEachResultWithItsOwnCall(route: Route, wire: Wire): void {
  const ids = wire.calls.map((call) => pairingId(route, call));
  expect(new Set(ids).size).toBe(ids.length);
  const itemIds = wire.calls.map((call) => call.id).filter((id) => id !== undefined);
  if (route === 'openai') expect(new Set(itemIds).size).toBe(itemIds.length);
  for (const result of wire.results) {
    const call = wire.calls.find((candidate) => pairingId(route, candidate) === result.id);
    // A vector whose arguments name no city is checked by its expected rows.
    if (call === undefined || typeof call.args.city !== 'string') continue;
    expect(result.content).toContain(String(call.args.city).replace(/ again$/, ''));
  }
}

/** A vector's messages as the core's messages. A result names the call it answers by its id; a Responses result also carries the call's call_id. */
function messagesOf(vector: { messages: VectorMessage[] }, route: Route): Message[] {
  const out: Message[] = [new UserMessage('Weather?')];
  let latest: VectorCall[] = [];
  let answered = new Set<VectorCall>();
  for (const message of vector.messages) {
    if (message.role === 'assistant') {
      const calls = (message.tool_calls ?? []).map((call) => new ToolCall(call.id, call.name, call.arguments, call.call_id ?? null));
      const stored = route === 'anthropic' && message.content_blocks !== undefined ? { content_blocks: message.content_blocks } : {};
      out.push(new AssistantMessage('', calls, stored));
      if (calls.length > 0) {
        latest = message.tool_calls ?? [];
        answered = new Set();
      }
      continue;
    }
    out.push(new ToolResultMessage((message.results ?? []).map((result) => {
      // The next call, in message order, that the result names (by its tool
      // name too, when the row carries one). A result row carrying its own
      // arguments is sent with them.
      const names = (candidate: VectorCall): boolean => !answered.has(candidate) && ((candidate.call_id ?? candidate.id) === result.id || candidate.id === result.id);
      const call = latest.find((candidate) => names(candidate) && (result.name === undefined || candidate.name === result.name)) ?? latest.find(names);
      if (call !== undefined) answered.add(call);
      // A result naming no call of its message carries its id as its result
      // id, so a Responses request sends it as given.
      return call === undefined
        ? new ToolResult(result.id, 'weather', {}, result.content, result.id)
        : new ToolResult(call.id, result.name ?? call.name, result.arguments ?? call.arguments, result.content, call.call_id ?? null);
    })));
  }

  return out;
}

/** The calls and results a vector expects, flattened in order. */
function expectedOf(sent: VectorMessage[]): { calls: VectorCall[]; results: VectorResult[] } {
  return {
    calls: sent.flatMap((message) => message.tool_calls ?? []),
    results: sent.flatMap((message) => message.results ?? []),
  };
}

/** A refusal names no id and no content. */
function expectQuietRefusal(error: unknown): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe('duplicate_tool_call_id');
  expect((error as PrismError).message).not.toMatch(/c1|c2|Sunny|Rainy|Paris|Rome/);
}

/** Nine characters of [a-zA-Z0-9], by a scan. */
function isMistralId(id: string | undefined): boolean {
  return id !== undefined && id.length === 9 && [...id].every((char) => CORPUS.mistral.alphabet.includes(char));
}

describe('the wire-id vectors', () => {
  it('are the pinned copy of the parity corpus', () => {
    expect(createHash('sha256').update(RAW).digest('hex')).toBe(PINNED);
  });

  for (const vector of CORPUS.vectors) {
    for (const route of ROUTES) {
      it(`${route}: ${vector.id} (${vector.title})`, async () => {
        const { calls, error } = await send(route, messagesOf(vector, route));

        if (vector.expected.refused !== undefined) {
          expect(vector.expected.refused).toBe('duplicate_tool_call_id');
          expectQuietRefusal(error);
          expect(calls).toHaveLength(0);
          return;
        }

        expect(error).toBeNull();
        expect(calls).toHaveLength(1);
        const wire = wireOf(route, calls[0]);
        const expected = expectedOf(vector.expected.sent ?? []);
        expectEachResultWithItsOwnCall(route, wire);

        if (route === 'mistral') {
          // Mistral spells a renamed id in nine characters: a first occurrence
          // is sent as it is, a renamed one in that form, and each result
          // under the id its call was sent with.
          const given = vector.messages.flatMap((message) => message.tool_calls ?? []).map((call) => call.id);
          const renamed = new Map<string, string>();
          expect(wire.calls).toHaveLength(expected.calls.length);
          expected.calls.forEach((call, at) => {
            const sent = wire.calls[at]!.id!;
            if (call.id === given[at]) expect(sent).toBe(call.id);
            else expect(isMistralId(sent)).toBe(true);
            renamed.set(call.id, sent);
          });
          expect(wire.results).toEqual(expected.results.map((result) => ({ id: renamed.get(result.id) ?? result.id, content: result.content })));
          return;
        }

        if (route === 'openai') {
          // A call with no call_id is sent under its id as its call_id, with
          // no item id; one with a call_id keeps its item id beside it.
          expect(wire.calls.map((call) => ({ id: call.id, callId: call.callId }))).toEqual(expected.calls.map((call) => (
            call.call_id === undefined ? { id: undefined, callId: call.id } : { id: call.id, callId: call.call_id })));
          expect(wire.results).toEqual(expected.results.map((result) => ({ id: result.call_id ?? result.id, content: result.content })));
          return;
        }

        expect(wire.calls.map((call) => call.id)).toEqual(expected.calls.map((call) => call.id));
        expect(wire.results).toEqual(expected.results.map((result) => ({ id: result.id, content: result.content })));
        if (route === 'anthropic') {
          // A replayed block holding a call is that call on the wire, once.
          const blocks = (vector.expected.sent ?? []).flatMap((message) => message.content_blocks ?? []);
          for (const block of blocks) expect(wire.calls.filter((call) => call.id === block.id)).toHaveLength(1);
        }
      });
    }
  }
});

/**
 * Raw Responses input items as the core's messages: a run of function_calls
 * is one assistant message, an assistant item one with text, and a run of
 * outputs one tool-result message. An output names the call of the latest
 * run whose call_id it carries; one naming none carries its call_id alone.
 */
function messagesOfItems(items: JsonObject[]): Message[] {
  const out: Message[] = [new UserMessage('Weather?')];
  let calls: ToolCall[] = [];
  let results: ToolResult[] = [];
  let run: ToolCall[] = [];
  const flush = (): void => {
    if (calls.length > 0) out.push(new AssistantMessage('', calls));
    if (results.length > 0) out.push(new ToolResultMessage(results));
    calls = [];
    results = [];
  };
  for (const item of items) {
    if (item.type === 'function_call') {
      if (results.length > 0) { flush(); run = []; }
      const call = new ToolCall(String(item.id), String(item.name), JSON.parse(String(item.arguments)) as JsonObject, String(item.call_id));
      calls.push(call);
      run.push(call);
    } else if (item.type === 'function_call_output') {
      if (calls.length > 0) { out.push(new AssistantMessage('', calls)); calls = []; }
      const call = run.find((candidate) => candidate.resultId === item.call_id && !results.some((result) => result.toolCallResultId === candidate.resultId && result.args === candidate.arguments));
      results.push(call === undefined
        ? new ToolResult(String(item.call_id), 'weather', {}, String(item.output), String(item.call_id))
        : new ToolResult(call.id, call.name, call.arguments as JsonObject, String(item.output), call.resultId));
    } else {
      flush();
      const text = ((item.content as JsonObject[])[0]!).text;
      out.push(new AssistantMessage(String(text), []));
    }
  }
  flush();

  return out;
}

describe('the Responses wire-id vectors', () => {
  for (const vector of CORPUS.responses.vectors) {
    it(`openai: ${vector.id} (${vector.title})`, async () => {
      const { calls, error } = await send('openai', messagesOfItems(vector.items));

      if (vector.expected.refused !== undefined) {
        expect(vector.expected.refused).toBe('duplicate_tool_call_id');
        expectQuietRefusal(error);
        expect(calls).toHaveLength(0);
        return;
      }

      expect(error).toBeNull();
      expect(calls).toHaveLength(1);
      // The item list sent, after the user turn; an assistant item is the
      // corpus's message item.
      const sent = (wireOf('openai', calls[0]).list as JsonObject[]).slice(1)
        .map((item) => (item.role === 'assistant' ? { type: 'message', ...item } : item));
      expect(sent).toEqual(vector.expected.items);
    });
  }

  for (const vector of CORPUS.responses.built.vectors) {
    it(`openai: ${vector.id} (${vector.title})`, async () => {
      const messages = vector.messages.map((message): Message => (message.role === 'user' ? new UserMessage(message.content) : new AssistantMessage(message.content, [])));
      const { calls, error } = await send('openai', messages);

      expect(error).toBeNull();
      // Byte for byte, key order included: an assistant text turn carries no type.
      expect(JSON.stringify(wireOf('openai', calls[0]).list)).toBe(JSON.stringify(vector.expected.items));
    });
  }
});

/**
 * A core vector's messages as the core's messages. A result carries the name
 * of the call of the latest assistant message with its id (or call_id), and
 * the arguments it was run with.
 */
function messagesOfCore(vector: CoreVector): Message[] {
  let latest: CoreCall[] = [];
  return vector.messages.map((message): Message => {
    if (message.role === 'user') return new UserMessage(message.content ?? '');
    if (message.role === 'assistant') {
      const calls = (message.tool_calls ?? []).map((call) => new ToolCall(call.id, call.name, call.arguments, call.call_id ?? null, call.reasoning_id ?? null, call.reasoning_id !== undefined ? [] : null));
      if (calls.length > 0) latest = message.tool_calls ?? [];
      const stored: JsonObject = {};
      if (message.output_items !== undefined) stored.output_items = message.output_items;
      if (message.content_blocks !== undefined) stored.content_blocks = message.content_blocks;
      return new AssistantMessage(message.content ?? '', calls, stored);
    }
    return new ToolResultMessage((message.results ?? []).map((result) => {
      const name = result.name ?? latest.find((call) => call.id === result.id || (call.call_id !== undefined && call.call_id === result.call_id))?.name ?? 'probe';
      // A result carrying no arguments records none: the core's empty object.
      return new ToolResult(result.id, name, result.arguments ?? {}, result.content, result.call_id ?? null);
    }));
  });
}

describe('the core wire-id vectors', () => {
  for (const vector of CORPUS.core.vectors) {
    const route: Route = ({ 'openai-responses': 'openai', 'openai-chat': 'chat', mistral: 'mistral', anthropic: 'anthropic' } as const)[vector.provider];
    it(`${route}: ${vector.id} (${vector.title})`, async () => {
      const { calls, error } = await send(route, messagesOfCore(vector));

      if (vector.expected.refused !== undefined) {
        expect(error).toBeInstanceOf(PrismError);
        expect((error as PrismError).code).toBe(vector.expected.refused);
        expect(calls).toHaveLength(0);
        return;
      }
      expect(error).toBeNull();
      // Byte for byte, key order included.
      expect(JSON.stringify(wireOf(route, calls[0]).list)).toBe(JSON.stringify(vector.expected.items ?? vector.expected.messages));
    });
  }

  it('anthropic: two results of one server tool use in one stored turn are refused, sending nothing', async () => {
    const { calls, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [
        { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'a' } },
        { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
        { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
      ] }),
      new UserMessage('thanks'),
    ]);

    expectQuietRefusal(error);
    expect(calls).toHaveLength(0);
  });

  it('anthropic: two server tool uses under one id in one stored turn are sent under ids of their own', async () => {
    const { calls, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [
        { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'a' } },
        { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'b' } },
      ] }),
      new UserMessage('thanks'),
    ]);

    expect(error).toBeNull();
    const body = JSON.parse(String(calls[0]?.body)) as { messages: { content: JsonObject[] | string }[] };
    const ids = body.messages.flatMap((message) => (Array.isArray(message.content) ? message.content : []))
      .filter((block) => block.type === 'server_tool_use').map((block) => block.id);
    expect(ids).toEqual(['srvtoolu_1', 'srvtoolu_1_1']);
  });

  it('openai: a result naming no call, with neither an id nor a result id, is refused as having no usable id, sending nothing', async () => {
    const { calls, error } = await send('openai', [new UserMessage('go'), new ToolResultMessage([new ToolResult('', 'probe', {}, 'ok')])]);

    expect(error).toBeInstanceOf(PrismError);
    expect((error as PrismError).code).toBe('invalid_tool_call_id');
    expect(calls).toHaveLength(0);
  });
});

describe('an empty id', () => {
  for (const route of ROUTES) {
    it(`${route}: a call under the empty id is refused as having no id, sending nothing`, async () => {
      const { calls, error } = await send(route, [new UserMessage('go'), new AssistantMessage('', [new ToolCall('', 'probe', { q: 'a' })])]);

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('invalid_tool_call_id');
      expect(calls).toHaveLength(0);
    });

    it(`${route}: a result under the empty id is refused as having no id, sending nothing`, async () => {
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('c1', 'probe', { q: 'a' }, route === 'openai' ? 'call_1' : null)]),
        new ToolResultMessage([new ToolResult('', 'probe', { q: 'a' }, 'ok', route === 'openai' ? 'call_1' : null)]),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('invalid_tool_call_id');
      expect(calls).toHaveLength(0);
    });
  }

  it('openai: a result under the empty result id is refused as having no id, sending nothing', async () => {
    const { calls, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('c1', 'probe', { q: 'a' }, 'call_1')]),
      new ToolResultMessage([new ToolResult('c1', 'probe', { q: 'a' }, 'ok', '')]),
    ]);

    expect(error).toBeInstanceOf(PrismError);
    expect((error as PrismError).code).toBe('invalid_tool_call_id');
    expect(calls).toHaveLength(0);
  });
});

describe('results that share an id and carry no arguments', () => {
  for (const route of ROUTES) {
    it(`${route}: pair with their calls in order and are sent`, async () => {
      const resultId = (n: number): string | null => (route === 'openai' ? `call_${n}` : null);
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('c1', 'weather', { city: 'Paris' }, resultId(1)), new ToolCall('c1', 'weather', { city: 'Rome' }, resultId(2))]),
        new ToolResultMessage([new ToolResult('c1', 'weather', {}, 'Sunny in Paris', resultId(1)), new ToolResult('c1', 'weather', {}, 'Sunny in Rome', resultId(2))]),
      ]);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.results.map((result) => result.content)).toEqual(['Sunny in Paris', 'Sunny in Rome']);
      expectEachResultWithItsOwnCall(route, wire);
    });
  }
});

describe("a step's results, put in the order of its calls", () => {
  const step = (names: [string, string]): AssistantMessage => new AssistantMessage('', [
    new ToolCall('c1', names[0], { n: 1 }),
    new ToolCall('c1', names[1], { n: 2 }),
  ]);

  for (const route of ROUTES) {
    it(`${route}: results naming one id are sent in call order when each names a different call's tool`, async () => {
      const results = new ToolResultMessage([new ToolResult('c1', 'plain', { n: 2 }, 'plain out'), new ToolResult('c1', 'gated', { n: 1 }, 'gated out')]);
      const { calls, error } = await send(route, [new UserMessage('go'), step(['gated', 'plain']), results]);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.calls.map((call) => call.args)).toEqual([{ n: 1 }, { n: 2 }]);
      expect(pairingId(route, wire.calls[0]!)).toBe('c1');
      if (route !== 'mistral') expect(pairingId(route, wire.calls[1]!)).toBe('c1_1');
      expect(wire.results).toEqual([
        { id: pairingId(route, wire.calls[0]!), content: 'gated out' },
        { id: pairingId(route, wire.calls[1]!), content: 'plain out' },
      ]);
      // Only the request: the stored message keeps its order.
      expect(results.toolResults.map((result) => result.result)).toEqual(['plain out', 'gated out']);
    });

    it(`${route}: results carrying no tool name keep their order and pair in it`, async () => {
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        step(['gated', 'plain']),
        new ToolResultMessage([new ToolResult('c1', '', {}, 'first out'), new ToolResult('c1', '', {}, 'second out')]),
      ]);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.results).toEqual([
        { id: pairingId(route, wire.calls[0]!), content: 'first out' },
        { id: pairingId(route, wire.calls[1]!), content: 'second out' },
      ]);
    });

    it(`${route}: results for calls sharing a tool name keep their order, and one contradicting its call in it is refused, sending nothing`, async () => {
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        step(['probe', 'probe']),
        new ToolResultMessage([new ToolResult('c1', 'probe', { n: 2 }, 'second out'), new ToolResult('c1', 'probe', { n: 1 }, 'first out')]),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('duplicate_tool_call_id');
      expect(calls).toHaveLength(0);
    });

    it(`${route}: a result never moves into another step`, async () => {
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        step(['gated', 'plain']),
        new ToolResultMessage([new ToolResult('c1', 'gated', { n: 1 }, 'gated out'), new ToolResult('c1', 'plain', { n: 2 }, 'plain out')]),
        new AssistantMessage('', [new ToolCall('c1', 'plain', { n: 3 }), new ToolCall('c1', 'gated', { n: 4 })]),
        new ToolResultMessage([new ToolResult('c1', 'gated', { n: 4 }, 'late gated out'), new ToolResult('c1', 'plain', { n: 3 }, 'late plain out')]),
      ]);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.results).toEqual([
        { id: pairingId(route, wire.calls[0]!), content: 'gated out' },
        { id: pairingId(route, wire.calls[1]!), content: 'plain out' },
        { id: pairingId(route, wire.calls[2]!), content: 'late plain out' },
        { id: pairingId(route, wire.calls[3]!), content: 'late gated out' },
      ]);
    });
  }
});

describe("Mistral's nine-character form", () => {
  const byId = new Map<string, { n: number; candidate: string }[]>();
  for (const entry of CORPUS.mistral.candidates) byId.set(entry.id, [...(byId.get(entry.id) ?? []), entry]);

  for (const [id, entries] of byId) {
    it(`renames a repeated ${JSON.stringify(id)} to the pinned candidates, each result with its call`, async () => {
      const sorted = [...entries].sort((a, b) => a.n - b.n);
      const cities = ['Paris', 'Rome', 'Oslo', 'Lima'].slice(0, sorted.length + 1);
      const history: Message[] = [new UserMessage('Weather?')];
      for (const city of cities) {
        history.push(new AssistantMessage('', [new ToolCall(id, 'weather', { city })]));
        history.push(new ToolResultMessage([new ToolResult(id, 'weather', { city }, `Sunny in ${city}`)]));
      }
      const { calls, error } = await send('mistral', history);

      expect(error).toBeNull();
      const wire = wireOf('mistral', calls[0]);
      expect(wire.calls.map((call) => call.id)).toEqual([id, ...sorted.map((entry) => entry.candidate)]);
      expectEachResultWithItsOwnCall('mistral', wire);
    });
  }

  it('moves past a candidate an earlier call already sent', async () => {
    const { calls, error } = await send('mistral', messagesOf(CORPUS.mistral.bump, 'mistral'));

    expect(error).toBeNull();
    expect(wireOf('mistral', calls[0]).calls.map((call) => call.id)).toEqual(expectedOf(CORPUS.mistral.bump.expected.sent).calls.map((call) => call.id));
  });
});

/** Turns that each call one id, and the results that answer them. */
function turns(ids: readonly (readonly string[])[], resultIds = false): Message[] {
  const cities = ['Paris', 'Rome', 'Oslo', 'Lima', 'Kyiv', 'Doha', 'Nuuk', 'Bern'];
  let next = 0;
  const history: Message[] = [new UserMessage('Weather?')];
  for (const turn of ids) {
    const calls = turn.map((id) => new ToolCall(id, 'weather', { city: cities[next++ % cities.length]! }, resultIds ? id : null));
    history.push(new AssistantMessage('', calls));
    history.push(new ToolResultMessage(calls.map((call) => new ToolResult(call.id, 'weather', call.arguments as JsonObject, `Sunny in ${String((call.arguments as JsonObject).city)}`, call.resultId))));
  }

  return history;
}

describe('ids a provider repeats', () => {
  const EXPECTED: Record<Route, { zero: string[]; perTurn: string[] }> = {
    anthropic: { zero: ['0', '0_1', '0_2'], perTurn: ['call_0', 'call_1', 'call_0_1', 'call_1_1'] },
    openai: { zero: ['0', '0_1', '0_2'], perTurn: ['call_0', 'call_1', 'call_0_1', 'call_1_1'] },
    chat: { zero: ['0', '0_1', '0_2'], perTurn: ['call_0', 'call_1', 'call_0_1', 'call_1_1'] },
    mistral: { zero: ['0', 'utbLqBbFY', 'W2VmybhF4'], perTurn: ['call_0', 'call_1'] },
  };

  for (const route of ROUTES) {
    it(`${route}: a server that calls every response's call "0" has each call sent under its own id, with its own result`, async () => {
      const { calls, error } = await send(route, turns([['0'], ['0'], ['0']]));

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.calls.map((call) => pairingId(route, call))).toEqual(EXPECTED[route].zero);
      expect(wire.results.map((result) => result.id)).toEqual(EXPECTED[route].zero);
      expectEachResultWithItsOwnCall(route, wire);
    });

    it(`${route}: a server that numbers each turn's calls from call_0 has each call sent under its own id`, async () => {
      const { calls, error } = await send(route, turns([['call_0', 'call_1'], ['call_0', 'call_1']]));

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      const ids = wire.calls.map((call) => pairingId(route, call));
      expect(ids.slice(0, EXPECTED[route].perTurn.length)).toEqual(EXPECTED[route].perTurn);
      if (route === 'mistral') expect(ids.slice(2).every(isMistralId)).toBe(true);
      expectEachResultWithItsOwnCall(route, wire);
    });

    it(`${route}: two calls with one id in one message are answered in order, never with each other's output`, async () => {
      const history: Message[] = [
        new UserMessage('Weather?'),
        new AssistantMessage('', [new ToolCall('c1', 'weather', { city: 'Rome' }), new ToolCall('c1', 'weather', { city: 'Paris' })]),
        new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome'), new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris')]),
      ];
      const { calls, error } = await send(route, history);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.results.map((result) => result.content)).toEqual(['Rainy in Rome', 'Sunny in Paris']);
      expectEachResultWithItsOwnCall(route, wire);
    });

    it(`${route}: a result naming an id an earlier message sent, and no call of its own message, is refused, sending nothing`, async () => {
      const history = turns([['c1'], ['c2']]);
      history.push(new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris', 'c1')]));
      const { calls, error } = await send(route, history);

      expectQuietRefusal(error);
      expect(calls).toHaveLength(0);
    });

    it(`${route}: request k is sent again unchanged inside request k+1`, async () => {
      const ids = [['0'], ['0', '0'], ['0'], ['c1']];
      for (let k = 1; k < ids.length; k += 1) {
        const before = wireOf(route, (await send(route, turns(ids.slice(0, k)))).calls[0]);
        const after = wireOf(route, (await send(route, turns(ids.slice(0, k + 1)))).calls[0]);

        expect(after.list.slice(0, before.list.length)).toEqual(before.list);
      }
    });

    it(`${route}: a request already sent under its wire ids is sent again byte for byte`, async () => {
      const history = turns([['0'], ['0', '0'], ['c1', 'c1']]);
      const first = (await send(route, history)).calls[0];
      const wire = wireOf(route, first);
      // The same history, stored under the ids it went out with.
      let call = 0;
      let result = 0;
      const again = history.map((message): Message => {
        if (message.type === 'assistant') {
          return new AssistantMessage('', message.toolCalls.map((each) => new ToolCall(pairingId(route, wire.calls[call++]!)!, each.name, each.arguments)));
        }
        if (message.type === 'tool_result') {
          return new ToolResultMessage(message.toolResults.map((each) => new ToolResult(wire.results[result++]!.id, each.toolName, each.args, each.result)));
        }
        return message;
      });
      const second = (await send(route, again)).calls[0];

      expect(second?.body).toBe(first?.body);
    });

    it(`${route}: a conversation with no repeated id is sent under its ids as stored`, async () => {
      const { calls, error } = await send(route, turns([['c1', 'c2'], ['c3']]));

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.calls.map((call) => pairingId(route, call))).toEqual(['c1', 'c2', 'c3']);
      expect(wire.results.map((each) => each.id)).toEqual(['c1', 'c2', 'c3']);
    });
  }
});

describe('replayed provider content', () => {
  it('openai: a stored function_call holding a repeated call is sent under its wire ids, once, with its output', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [new ToolCall('fc_1', 'weather', { city: 'Paris' }, 'call_1')]),
      new ToolResultMessage([new ToolResult('fc_1', 'weather', { city: 'Paris' }, 'Sunny in Paris', 'call_1')]),
      new AssistantMessage('', [new ToolCall('fc_1', 'weather', { city: 'Rome' }, 'call_1')], {
        output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'weather', arguments: '{"city":"Rome"}' }],
      }),
      new ToolResultMessage([new ToolResult('fc_1', 'weather', { city: 'Rome' }, 'Rainy in Rome', 'call_1')]),
    ];
    const { calls, error } = await send('openai', history);

    expect(error).toBeNull();
    const wire = wireOf('openai', calls[0]);
    expect(wire.calls.map((call) => [call.id, call.callId])).toEqual([['fc_1', 'call_1'], ['fc_1_1', 'call_1_1']]);
    expect(wire.results).toEqual([{ id: 'call_1', content: 'Sunny in Paris' }, { id: 'call_1_1', content: 'Rainy in Rome' }]);
  });

  it('openai: a call whose result id is its id keeps the two equal when renamed', async () => {
    const { calls, error } = await send('openai', turns([['k'], ['k']], true));

    expect(error).toBeNull();
    expect(wireOf('openai', calls[0]).calls.map((call) => [call.id, call.callId])).toEqual([['k', 'k'], ['k_1', 'k_1']]);
  });

  it('anthropic: a stored tool_use that holds no call keeps its id, and a call with that id is sent under another', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'weather', { city: 'Paris' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'other', input: { city: 'Oslo' } }],
      }),
    ];
    const { calls, error } = await send('anthropic', history);

    expect(error).toBeNull();
    expect(wireOf('anthropic', calls[0]).calls.map((call) => call.id)).toEqual(['toolu_1', 'toolu_1_1']);
  });

  const replays: [Route, JsonObject][] = [
    ['anthropic', { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'other', input: { city: 'Oslo' } }] }],
    ['openai', { output_items: [{ type: 'function_call', id: 'fc_9', call_id: 'c1', name: 'other', arguments: '{"city":"Oslo"}' }] }],
  ];
  for (const [route, stored] of replays) {
    it(`${route}: replayed content holding no call that sends an id an earlier message sent goes out under a wire id of its own`, async () => {
      const history = turns([['c1']]);
      history.push(new AssistantMessage('', [new ToolCall('c2', 'weather', { city: 'Rome' })], stored));
      const { calls, error } = await send(route, history);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.calls.map((call) => pairingId(route, call))).toEqual(['c1', 'c1_1', 'c2']);
    });
  }
});

describe('what a result answers', () => {
  const callThenTextThenCall = (outputs: number): Message[] => {
    const rome = new ToolCall('c1', 'weather', { city: 'Rome' });
    const paris = new ToolCall('c1', 'weather', { city: 'Paris' });
    const results = [new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome'), new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris')];
    return [
      new UserMessage('Weather?'),
      new AssistantMessage('', [rome]),
      new AssistantMessage('One more city.', []),
      new AssistantMessage('', [paris]),
      new ToolResultMessage(results.slice(0, outputs)),
    ];
  };

  it('openai: calls with no output between them are one turn, even with an assistant message between them, and are answered in order', async () => {
    const { calls, error } = await send('openai', callThenTextThenCall(2));

    expect(error).toBeNull();
    const wire = wireOf('openai', calls[0]);
    expect(wire.list.map((item) => (item as JsonObject).type ?? (item as JsonObject).role)).toEqual(
      ['user', 'function_call', 'assistant', 'function_call', 'function_call_output', 'function_call_output']);
    expect(wire.calls.map((call) => call.callId)).toEqual(['c1', 'c1_1']);
    expect(wire.results).toEqual([{ id: 'c1', content: 'Rainy in Rome' }, { id: 'c1_1', content: 'Sunny in Paris' }]);
    expectEachResultWithItsOwnCall('openai', wire);
  });

  it('openai: one output for two calls of one turn sharing an id is refused, sending nothing', async () => {
    const { calls, error } = await send('openai', callThenTextThenCall(1));

    expectQuietRefusal(error);
    expect(calls).toHaveLength(0);
  });

  it('openai: an output ends the turn, so a call after it starts the next one', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [new ToolCall('c1', 'weather', { city: 'Rome' })]),
      new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome')]),
      new AssistantMessage('', [new ToolCall('c1', 'weather', { city: 'Paris' })]),
      new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris'), new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris')]),
    ];
    const { calls, error } = await send('openai', history);

    expectQuietRefusal(error);
    expect(calls).toHaveLength(0);
  });

  for (const route of ['anthropic', 'chat', 'mistral'] as const) {
    it(`${route}: each assistant message with calls is its own turn, so two results for the last one's single call are refused`, async () => {
      const { calls, error } = await send(route, callThenTextThenCall(2));

      expectQuietRefusal(error);
      expect(calls).toHaveLength(0);
    });
  }

  it('anthropic: a result answering a replayed tool_use that holds no call is sent under its id', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'toolu_x', name: 'weather', input: { city: 'Oslo' } }] }),
      new ToolResultMessage([new ToolResult('toolu_x', 'weather', { city: 'Oslo' }, 'Snow in Oslo')]),
    ];
    const { calls, error } = await send('anthropic', history);

    expect(error).toBeNull();
    const wire = wireOf('anthropic', calls[0]);
    expect(wire.calls.map((call) => call.id)).toEqual(['toolu_x']);
    expect(wire.results).toEqual([{ id: 'toolu_x', content: 'Snow in Oslo' }]);
  });

  it('openai: a result answering a replayed function_call that holds no call is sent under its call_id', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'call_x', name: 'weather', arguments: '{"city":"Oslo"}' }] }),
      new ToolResultMessage([new ToolResult('fc_x', 'weather', { city: 'Oslo' }, 'Snow in Oslo', 'call_x')]),
    ];
    const { calls, error } = await send('openai', history);

    expect(error).toBeNull();
    const wire = wireOf('openai', calls[0]);
    expect(wire.calls.map((call) => [call.id, call.callId])).toEqual([['fc_x', 'call_x']]);
    expect(wire.results).toEqual([{ id: 'call_x', content: 'Snow in Oslo' }]);
  });

  it('openai: no function_call or output of any vector is sent without a call_id', async () => {
    for (const vector of CORPUS.vectors) {
      const { calls } = await send('openai', messagesOf(vector, 'openai'));
      if (vector.expected.refused !== undefined) continue;
      for (const item of wireOf('openai', calls[0]).list as JsonObject[]) {
        if (item.type !== 'function_call' && item.type !== 'function_call_output') continue;
        expect(typeof item.call_id).toBe('string');
        expect(item.call_id).not.toBe('');
      }
    }
  });
});

describe('a long conversation', () => {
  it('mistral: an id every turn repeats is sent under a fresh id each time, in time linear in the turns', async () => {
    const ids = Array.from({ length: 4000 }, () => ['0']);
    const started = Date.now();
    const { calls, error } = await send('mistral', turns(ids));

    expect(error).toBeNull();
    const wire = wireOf('mistral', calls[0]);
    expect(new Set(wire.calls.map((call) => call.id)).size).toBe(4000);
    expect(wire.results.map((result) => result.id)).toEqual(wire.calls.map((call) => call.id));
    // Quadratic in the turns, this took well over the bound.
    expect(Date.now() - started).toBeLessThan(4000);
  });
});

describe('results that share an id', () => {
  const calls = (): ToolCall[] => [new ToolCall('c1', 'weather', { city: 'Rome' }), new ToolCall('c1', 'weather', { city: 'Paris' })];

  for (const route of ROUTES) {
    it(`${route}: results listed out of their calls' order are refused, sending nothing`, async () => {
      const { calls: sent, error } = await send(route, [
        new UserMessage('Weather?'),
        new AssistantMessage('', calls()),
        new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris'), new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome')]),
      ]);

      expectQuietRefusal(error);
      expect(sent).toHaveLength(0);
    });

    it(`${route}: a result whose tool name is not that of the call it takes in order is refused, sending nothing`, async () => {
      // No call with the id has the first result's name, so nothing is put
      // in call order, and in order it takes the call named weather.
      const { calls: sent, error } = await send(route, [
        new UserMessage('Weather?'),
        new AssistantMessage('', [new ToolCall('c1', 'weather', { city: 'Rome' }), new ToolCall('c1', 'forecast', { city: 'Rome' })]),
        new ToolResultMessage([new ToolResult('c1', 'outlook', { city: 'Rome' }, 'Rain later'), new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome')]),
      ]);

      expectQuietRefusal(error);
      expect(sent).toHaveLength(0);
    });

    it(`${route}: results in their calls' order take them in that order`, async () => {
      const { calls: sent, error } = await send(route, [
        new UserMessage('Weather?'),
        new AssistantMessage('', calls()),
        new ToolResultMessage([new ToolResult('c1', 'weather', { city: 'Rome' }, 'Rainy in Rome'), new ToolResult('c1', 'weather', { city: 'Paris' }, 'Sunny in Paris')]),
      ]);

      expect(error).toBeNull();
      expectEachResultWithItsOwnCall(route, wireOf(route, sent[0]));
    });
  }
});
