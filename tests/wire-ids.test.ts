import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  ErrorEvent,
  Prism,
  PrismError,
  ToolCall,
  ToolCallEvent,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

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
const PINNED = 'b52c6d9e4b8c6b7bba116597b92aa535dc2690831629927f75aa80b6e6d2a40c';

interface VectorCall { id: string; name: string; arguments: JsonObject; call_id?: string }
interface VectorResult { id: string; content: string; call_id?: string; name?: string; arguments?: JsonObject }
interface VectorMessage { role: 'assistant' | 'tool_results'; tool_calls?: VectorCall[]; results?: VectorResult[]; content_blocks?: JsonObject[] }
interface Vector { id: string; title: string; messages: VectorMessage[]; expected: { sent?: VectorMessage[]; refused?: string } }
interface BuiltVector { id: string; title: string; messages: { role: 'user' | 'assistant'; content: string }[]; expected: { items: JsonObject[] } }
interface ResponsesVector { id: string; title: string; items: JsonObject[]; expected: { items?: JsonObject[]; refused?: string } }
interface CoreCall { id: string; name: string; arguments: JsonObject; call_id?: string; reasoning_id?: string; provider_item_id?: string | null }
interface CoreResult { id: string; call_id?: string; name?: string; arguments?: JsonObject; content: string }
interface CoreMessage { role: 'user' | 'assistant' | 'tool_results'; content?: string; tool_calls?: CoreCall[]; output_items?: JsonObject[]; content_blocks?: JsonObject[]; results?: CoreResult[] }
interface CoreVector { id: string; title: string; provider: 'openai-responses' | 'openai-chat' | 'mistral' | 'anthropic'; provider_options?: JsonObject; messages: CoreMessage[]; expected: { items?: JsonObject[]; messages?: JsonObject[]; refused?: string } }
interface MintedVector {
  id: string;
  title: string;
  provider: 'openai-chat' | 'mistral' | 'openai-responses' | 'anthropic';
  delivery: ('complete' | 'streamed')[];
  response: { tool_calls: JsonObject[] };
  expected: { shape: { id_pattern?: string; call_id_pattern?: string; item_ids?: string[]; unique_in_step: boolean; replay: 'sent' } };
}
interface ReceiptVector {
  id: string;
  title: string;
  provider: 'openai-chat' | 'mistral' | 'openai-responses' | 'anthropic';
  delivery: 'complete' | 'streamed';
  response?: JsonObject;
  sse?: { event: string; data: JsonObject }[];
  expected: { calls?: { id: string; name: string; arguments: JsonObject; call_id?: string }[]; refused?: string };
}
interface Corpus {
  vectors: Vector[];
  core: { vectors: CoreVector[]; minted: { vectors: MintedVector[] }; receipt: { vectors: ReceiptVector[] } };
  responses: { vectors: ResponsesVector[]; built: { vectors: BuiltVector[] } };
  mistral: { alphabet: string; candidates: { id: string; n: number; candidate: string }[]; bump: { messages: VectorMessage[]; expected: { sent: VectorMessage[] } } };
}

// Each number whose literal its double would spell differently (1.0, 1e2,
// 9007199254740993), or an integer literal past 2^53 (which a double may
// spell alike, but is an integer only as text), by the object or array
// holding it: a call's arguments holding one are handed on as that exact
// text, as a provider would send them.
const LITERALS = new WeakMap<object, Map<string, string>>();
const pastTwoToThe53 = (source: string, value: number): boolean => /^-?[0-9]+$/.test(source) && Math.abs(value) > 2 ** 53;
const CORPUS = JSON.parse(RAW.toString('utf8'), function (this: object, key: string, value: unknown, context?: { source?: string }) {
  if (typeof value === 'number' && typeof context?.source === 'string' && (context.source !== JSON.stringify(value) || pastTwoToThe53(context.source, value))) {
    const held = LITERALS.get(this) ?? new Map<string, string>();
    held.set(key, context.source);
    LITERALS.set(this, held);
  }
  return value;
}) as Corpus;

/** `value` as JSON text, each number as its literal in the vectors file. */
function exactText(value: unknown): string {
  if (Array.isArray(value)) return `[${value.map((item, at) => literalOf(value, String(at)) ?? exactText(item)).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    return `{${Object.entries(value).map(([key, item]) => `${JSON.stringify(key)}:${literalOf(value, key) ?? exactText(item)}`).join(',')}}`;
  }
  return JSON.stringify(value);
}

function literalOf(holder: object, key: string): string | undefined {
  return LITERALS.get(holder)?.get(key);
}

/** Whether a value holds a number its double would spell differently. */
function holdsLiteral(value: unknown): boolean {
  if (value === null || typeof value !== 'object') return false;
  return LITERALS.has(value) || Object.values(value).some(holdsLiteral);
}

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
async function send(route: Route, messages: Message[], providerOptions: JsonObject = {}): Promise<{ calls: HttpRequest[]; error: unknown }> {
  const calls: HttpRequest[] = [];
  const reply = REPLIES[route];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const provider = route === 'chat' ? 'openai' : route;
  const config = route === 'chat' ? { transport, apiKey: 'k', apiFormat: 'chat_completions' } : { transport, apiKey: 'k' };
  const error = await Prism.text().using(provider, 'm', config).withProviderOptions(providerOptions).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);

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
function expectQuietRefusal(error: unknown, code = 'duplicate_tool_call_id'): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe(code);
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
          expectQuietRefusal(error, vector.expected.refused);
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
      const call = new ToolCall(String(item.id), String(item.name), JSON.parse(String(item.arguments)) as JsonObject, String(item.call_id), null, null, typeof item.id === 'string' && item.id !== '' ? item.id : null);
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
      const calls = (message.tool_calls ?? []).map((call) => new ToolCall(call.id, call.name, holdsLiteral(call.arguments) ? exactText(call.arguments) : call.arguments, call.call_id ?? null, call.reasoning_id ?? null, call.reasoning_id !== undefined ? [] : null, call.provider_item_id));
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

/**
 * The one structural difference from the reference this comparison allows:
 * this port's Anthropic map sends consecutive tool-result messages as ONE user
 * turn, where the reference sends one user turn each. So, on the EXPECTED body
 * only, adjacent Anthropic user turns whose content is all tool_result blocks
 * are merged, in order. Nothing else is changed; placement, counts and order
 * are still compared byte for byte.
 */
function mergeAdjacentToolResultTurns(messages: readonly JsonValue[]): JsonValue[] {
  const allResults = (message: JsonValue | undefined): message is JsonObject & { content: JsonObject[] } => typeof message === 'object' && message !== null && !Array.isArray(message)
    && message.role === 'user' && Array.isArray(message.content) && message.content.length > 0
    && message.content.every((block) => typeof block === 'object' && block !== null && !Array.isArray(block) && block.type === 'tool_result');
  const out: JsonValue[] = [];
  for (const message of messages) {
    const previous = out[out.length - 1];
    if (allResults(message) && allResults(previous)) {
      out[out.length - 1] = { ...previous, content: [...previous.content, ...message.content] };
      continue;
    }
    out.push(message);
  }

  return out;
}

describe('the merge of adjacent tool-result turns the core comparison allows', () => {
  const result = (id: string): JsonObject => ({ type: 'tool_result', tool_use_id: id, content: id });
  it('merges adjacent user turns holding only tool_result blocks, keeping their order', () => {
    expect(mergeAdjacentToolResultTurns([{ role: 'user', content: [result('b'), result('a')] }, { role: 'user', content: [result('c')] }]))
      .toEqual([{ role: 'user', content: [result('b'), result('a'), result('c')] }]);
  });
  it('keeps a user turn holding text next to a tool_result turn separate', () => {
    const turns: JsonValue[] = [{ role: 'user', content: [result('a')] }, { role: 'user', content: [{ type: 'text', text: 'hi' }] }, { role: 'user', content: [result('b'), { type: 'text', text: 'x' }] }];
    expect(mergeAdjacentToolResultTurns(turns)).toEqual(turns);
  });
  it('leaves a single turn unchanged', () => {
    const turns: JsonValue[] = [{ role: 'user', content: [result('a')] }];
    expect(mergeAdjacentToolResultTurns(turns)).toEqual(turns);
  });
  it('never touches an assistant turn', () => {
    const turns: JsonValue[] = [{ role: 'user', content: [result('a')] }, { role: 'assistant', content: [result('b')] }, { role: 'assistant', content: [result('c')] }, { role: 'user', content: [result('d')] }];
    expect(mergeAdjacentToolResultTurns(turns)).toEqual(turns);
  });
});

const CORE_ROUTES = { 'openai-responses': 'openai', 'openai-chat': 'chat', mistral: 'mistral', anthropic: 'anthropic' } as const;

/** Reads one core vector row; a row this runner cannot read fails the run rather than passing unread. */
function readCoreRow(row: unknown): CoreVector {
  const object = (value: unknown): value is Record<string, unknown> => typeof value === 'object' && value !== null && !Array.isArray(value);
  const id = object(row) && typeof row.id === 'string' ? row.id : '?';
  const unreadable = (why: string): never => {
    throw new Error(`Unreadable core vector row ${id}: ${why}`);
  };
  const onlyKeys = (value: Record<string, unknown>, allowed: readonly string[], where: string): void => {
    const extra = Object.keys(value).filter((key) => !allowed.includes(key));
    if (extra.length > 0) unreadable(`${where} carries ${extra.join(', ')}, which this runner does not read`);
  };
  const list = (value: unknown, where: string): unknown[] => (Array.isArray(value) ? value : unreadable(`${where} is not a list`));
  if (!object(row)) return unreadable('it is not an object');
  onlyKeys(row, ['id', 'title', 'provider', 'provider_options', 'messages', 'expected'], 'the row');
  if (typeof row.id !== 'string' || row.id === '' || typeof row.title !== 'string') unreadable('it has no id or title');
  if (typeof row.provider !== 'string' || !Object.hasOwn(CORE_ROUTES, row.provider)) unreadable(`provider ${String(row.provider)} is not one this runner sends to`);
  if (row.provider_options !== undefined && !object(row.provider_options)) unreadable('provider_options is not an object');
  const messageKeys: Record<string, readonly string[]> = {
    user: ['role', 'content'],
    assistant: ['role', 'content', 'tool_calls', 'output_items', 'content_blocks'],
    tool_results: ['role', 'results'],
  };
  for (const [index, message] of list(row.messages, 'messages').entries()) {
    if (!object(message) || typeof message.role !== 'string' || !Object.hasOwn(messageKeys, message.role)) unreadable(`message ${index} has no role this runner reads`);
    const read = message as Record<string, unknown> & { role: string };
    onlyKeys(read, messageKeys[read.role]!, `message ${index}`);
    for (const key of ['tool_calls', 'output_items', 'content_blocks', 'results']) if (read[key] !== undefined) list(read[key], `message ${index} ${key}`);
    const entries: [string, readonly string[]][] = [['tool_calls', ['id', 'name', 'arguments', 'call_id', 'reasoning_id', 'provider_item_id']], ['results', ['id', 'call_id', 'name', 'arguments', 'content']]];
    for (const [key, allowed] of entries) {
      for (const [at, entry] of ((read[key] ?? []) as unknown[]).entries()) {
        if (!object(entry)) unreadable(`message ${index} ${key} ${at} is not an object`);
        onlyKeys(entry as Record<string, unknown>, allowed, `message ${index} ${key} ${at}`);
      }
    }
  }
  const expected = object(row.expected) ? row.expected : unreadable('expected is not an object');
  const body = row.provider === 'openai-responses' ? 'items' : 'messages';
  onlyKeys(expected, [body, 'refused'], 'expected');
  const columns = [body, 'refused'].filter((key) => expected[key] !== undefined);
  if (columns.length !== 1) unreadable(`expected names ${columns.length === 0 ? 'neither' : 'both'} ${body} and refused`);
  if (expected.refused !== undefined && (typeof expected.refused !== 'string' || expected.refused === '')) unreadable('expected.refused is not a code');
  if (expected[body] !== undefined) list(expected[body], `expected.${body}`);

  return row as unknown as CoreVector;
}

/** Runs one core vector row through the public send and compares the wire body byte for byte. */
async function runCoreRow(row: unknown): Promise<void> {
  const vector = readCoreRow(row);
  const route: Route = CORE_ROUTES[vector.provider];
  const { calls, error } = await send(route, messagesOfCore(vector), vector.provider_options ?? {});

  if (vector.expected.refused !== undefined) {
    expect(error).toBeInstanceOf(PrismError);
    expect((error as PrismError).code).toBe(vector.expected.refused);
    expect(calls).toHaveLength(0);
    return;
  }
  expect(error).toBeNull();
  // Byte for byte, key order included.
  const expected = vector.expected.items ?? vector.expected.messages ?? [];
  expect(JSON.stringify(wireOf(route, calls[0]).list)).toBe(JSON.stringify(route === 'anthropic' ? mergeAdjacentToolResultTurns(expected) : expected));
}

describe('a core vector row the runner cannot read', () => {
  const sample = (provider: string, column: 'messages' | 'refused'): JsonObject => {
    const found = (CORPUS.core.vectors as unknown as JsonObject[]).find((row) => row.provider === provider && (row.expected as JsonObject)[column] !== undefined);
    if (found === undefined) throw new Error(`no ${provider} row with ${column}`);
    return JSON.parse(JSON.stringify(found)) as JsonObject;
  };
  const edit = (provider: string, column: 'messages' | 'refused', change: (row: JsonObject) => void): JsonObject => {
    const row = sample(provider, column);
    change(row);
    return row;
  };
  const expected = (row: JsonObject): JsonObject => row.expected as JsonObject;
  const firstMessage = (row: JsonObject): JsonObject => (row.messages as JsonObject[])[0]!;
  const rows: [string, JsonObject][] = [
    ['an unknown provider', edit('openai-chat', 'messages', (row) => { row.provider = 'openai-chats'; })],
    ['no expected column', edit('openai-chat', 'messages', (row) => { row.expected = {}; })],
    ['a chat row expecting Responses items', edit('openai-chat', 'messages', (row) => { row.expected = { items: expected(row).messages! }; })],
    ['a mistral row with a misspelt expected column', edit('mistral', 'messages', (row) => { row.expected = { message: expected(row).messages! }; })],
    ['a mistral row expecting both a body and a refusal', edit('mistral', 'messages', (row) => { expected(row).refused = 'duplicate_tool_call_id'; })],
    ['a chat row whose expected body is not a list', edit('openai-chat', 'messages', (row) => { expected(row).messages = {}; })],
    ['a mistral row refused with an empty code', edit('mistral', 'refused', (row) => { expected(row).refused = ''; })],
    ['a chat row refused with a code that is not text', edit('openai-chat', 'refused', (row) => { expected(row).refused = 1; })],
    ['an unknown message role', edit('openai-chat', 'messages', (row) => { firstMessage(row).role = 'tool_result'; })],
    ['a message key the runner does not read', edit('mistral', 'messages', (row) => { firstMessage(row).tool_call = []; })],
    ['a row key the runner does not read', edit('openai-chat', 'refused', (row) => { row.expect = expected(row); })],
    ['a row whose messages are not a list', edit('mistral', 'refused', (row) => { row.messages = {}; })],
    ['a call key the runner does not read', edit('openai-chat', 'messages', (row) => { ((row.messages as JsonObject[]).find((message) => message.tool_calls !== undefined)!.tool_calls as JsonObject[])[0]!.callid = 'c'; })],
    ['a result key the runner does not read', edit('mistral', 'messages', (row) => { ((row.messages as JsonObject[]).find((message) => message.results !== undefined)!.results as JsonObject[])[0]!.tool_call_id = 'c'; })],
    ['a call that is not an object', edit('openai-chat', 'messages', (row) => { (row.messages as JsonObject[]).find((message) => message.tool_calls !== undefined)!.tool_calls = ['c']; })],
  ];
  for (const [label, row] of rows) {
    it(`fails the run: ${label}`, async () => {
      await expect(runCoreRow(row)).rejects.toThrow(/^Unreadable core vector row/);
    });
  }
});

describe('the core wire-id vectors', () => {
  for (const vector of CORPUS.core.vectors) {
    it(`${CORE_ROUTES[vector.provider] ?? vector.provider}: ${vector.id} (${vector.title})`, async () => {
      await runCoreRow(vector);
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
        // With no result id: on Responses one would be its usable id.
        new ToolResultMessage([new ToolResult('', 'probe', { q: 'a' }, 'ok')]),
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

    it(`${route}: results sharing an id and a tool name fill that name's calls in their order, among calls of another name`, async () => {
      const { calls, error } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('b', 'free', { n: 1 }), new ToolCall('b', 'echo', { n: 2 }), new ToolCall('b', 'free', { n: 3 })]),
        new ToolResultMessage([
          new ToolResult('b', 'free', { n: 1 }, 'free one'),
          new ToolResult('b', 'free', { n: 3 }, 'free three'),
          new ToolResult('b', 'echo', { n: 2 }, 'echo two'),
        ]),
      ]);

      expect(error).toBeNull();
      const wire = wireOf(route, calls[0]);
      expect(wire.calls.map((call) => call.args)).toEqual([{ n: 1 }, { n: 2 }, { n: 3 }]);
      expect(wire.results).toEqual([
        { id: pairingId(route, wire.calls[0]!), content: 'free one' },
        { id: pairingId(route, wire.calls[1]!), content: 'echo two' },
        { id: pairingId(route, wire.calls[2]!), content: 'free three' },
      ]);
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

describe('the minted-id vectors', () => {
  /** One tool call as it was read: the call, the id it is paired under (call_id on Responses), and its item id (Responses only). */
  interface Read { call: ToolCall; pairing: string; item: string | null }

  const ROUTE_OF: Record<MintedVector['provider'], Route> = { 'openai-chat': 'chat', mistral: 'mistral', 'openai-responses': 'openai', anthropic: 'anthropic' };

  /** A complete reply of `route` holding the vector's tool calls as the provider sends them. */
  function completeReply(route: Route, toolCalls: JsonObject[]): JsonObject {
    // Each reply finishes as a stop, after the calls: this port runs no tool
    // loop, and reads the calls as they are.
    if (route === 'openai') return { id: 'r1', model: 'm', status: 'completed', output: [...toolCalls, { id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
    if (route === 'anthropic') return { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: toolCalls, stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
    return { id: 'c1', model: 'm', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 }, choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: '', tool_calls: toolCalls } }] };
  }

  /** The stream events of `route` that bring the vector's tool calls, in fragments where the provider sends them so. */
  function streamEvents(route: Route, toolCalls: JsonObject[]): unknown[] {
    if (route === 'openai') return toolCalls.map((item, index) => ({ type: 'response.output_item.done', output_index: index, item }));
    if (route === 'anthropic') {
      return [
        { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
        ...toolCalls.flatMap((block, index) => [
          { type: 'content_block_start', index, content_block: { ...block, input: {} } },
          { type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: JSON.stringify(block.input ?? {}) } },
          { type: 'content_block_stop', index },
        ]),
        { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
        { type: 'message_stop' },
      ];
    }
    return [
      ...toolCalls.map((call, index) => ({ id: 'c1', model: 'm', choices: [{ index: 0, delta: { tool_calls: [{ index, ...call }] }, finish_reason: null }] })),
      { id: 'c1', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
    ];
  }

  /** The vector's tool calls as `delivery` brings them: one complete response, or a stream. */
  async function readCalls(route: Route, vector: MintedVector, delivery: 'complete' | 'streamed'): Promise<Read[]> {
    const provider = route === 'chat' ? 'openai' : route;
    const format = route === 'chat' ? { apiFormat: 'chat_completions' } : {};
    if (delivery === 'complete') {
      const reply = completeReply(route, vector.response.tool_calls);
      const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
      const read = (await Prism.text().using(provider, 'm', { apiKey: 'k', transport, ...format }).withPrompt('go').asText()).toolCalls;
      // A Responses call is answered under its call_id (resultId), and carries the item id the provider gave, if any.
      return read.map((call) => (route === 'openai' ? { call, pairing: call.resultId ?? '', item: call.providerItemId } : { call, pairing: call.id, item: null }));
    }
    const events = streamEvents(route, vector.response.tool_calls);
    const streamTransport: HttpStreamTransport = () => Promise.resolve({
      status: 200,
      headers: {},
      chunks: (async function* () {
        yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + 'data: [DONE]\n\n';
      })(),
    });
    const seen: Read[] = [];
    for await (const event of Prism.text().using(provider, 'm', { apiKey: 'k', streamTransport, ...format }).withPrompt('go').asStream()) {
      // A streamed Responses call has the same ids as a complete one.
      if (event instanceof ToolCallEvent) seen.push(route === 'openai' ? { call: event.toolCall, pairing: event.toolCall.resultId ?? '', item: event.toolCall.providerItemId } : { call: event.toolCall, pairing: event.toolCall.id, item: null });
    }
    return seen;
  }

  it('cover every provider the vectors name', () => {
    expect(new Set(CORPUS.core.minted.vectors.map((vector) => vector.provider))).toEqual(new Set(['openai-chat', 'mistral', 'openai-responses', 'anthropic']));
  });

  // A Responses function call received without an item id has none made up
  // for it: its id is its call_id (a fresh one when that is missing too), so
  // two parallel such calls are never read as one. Each is answered on its
  // own and replayed with its result, with no item id.
  const MINTED = /^openai_[0-9A-HJKMNP-TV-Z]{26}$/;
  for (const [label, calls] of [
    ['no item id', [{ type: 'function_call', call_id: 'call_x', name: 'probe', arguments: '{"q":"a"}', status: 'completed' }, { type: 'function_call', call_id: 'call_y', name: 'probe', arguments: '{"q":"b"}', status: 'completed' }]],
    ['an item id of ""', [{ type: 'function_call', id: '', call_id: 'call_x', name: 'probe', arguments: '{"q":"a"}', status: 'completed' }, { type: 'function_call', id: '', call_id: 'call_y', name: 'probe', arguments: '{"q":"b"}', status: 'completed' }]],
    ['neither an item id nor a call_id', [{ type: 'function_call', name: 'probe', arguments: '{"q":"a"}', status: 'completed' }, { type: 'function_call', name: 'probe', arguments: '{"q":"b"}', status: 'completed' }]],
  ] as const) {
    for (const delivery of ['complete', 'streamed'] as const) {
      it(`openai (${delivery}): two parallel function calls with ${label} keep no item id, have distinct ids, and each is answered on its own`, async () => {
        const vector = { id: 'no-item-id', title: label, provider: 'openai-responses', delivery: [delivery], response: { tool_calls: calls as unknown as JsonObject[] }, expected: { shape: { unique_in_step: true, replay: 'sent' } } } as unknown as MintedVector;
        const read = await readCalls('openai', vector, delivery);

        expect(read).toHaveLength(2);
        for (const { item } of read) expect(item).toBeNull();
        // The id a host binds a result (or an approval) to: distinct, never empty.
        const ids = read.map(({ call }) => call.id);
        for (const id of ids) expect(id).not.toBe('');
        expect(new Set(ids).size).toBe(2);
        if ('call_id' in calls[0]) expect(read.map(({ pairing }) => pairing)).toEqual(['call_x', 'call_y']);
        else for (const { pairing } of read) expect(pairing).toMatch(MINTED);

        // Each answered by its own id, in the other order: each result goes out on its own call.
        const answered = read.map(({ call }) => new ToolResult(call.id, call.name, {}, `ok ${String((call.parsedArguments() as JsonObject).q)}`, call.resultId));
        const { calls: sent, error } = await send('openai', [
          new UserMessage('go'),
          new AssistantMessage('', read.map(({ call }) => call)),
          new ToolResultMessage([answered[1]!, answered[0]!]),
        ]);
        expect(error).toBeNull();
        const input = (JSON.parse(String(sent[0]!.body)) as { input: JsonObject[] }).input;
        const items = input.filter((entry) => entry.type === 'function_call');
        const outputs = input.filter((entry) => entry.type === 'function_call_output');
        expect(items.map((entry) => entry.call_id)).toEqual(read.map(({ pairing }) => pairing));
        for (const output of outputs) {
          const call = items.find((entry) => entry.call_id === output.call_id)!;
          expect(output.output).toBe(`ok ${String((JSON.parse(String(call.arguments)) as JsonObject).q)}`);
        }
        expect(outputs).toHaveLength(2);
        // Replayed with no item id.
        for (const entry of items) expect(entry).not.toHaveProperty('id');
      });
    }
  }

  for (const vector of CORPUS.core.minted.vectors) {
    const route = ROUTE_OF[vector.provider];
    for (const delivery of vector.delivery) {
      it(`${route} (${delivery}): ${vector.id} (${vector.title})`, async () => {
        const read = await readCalls(route, vector, delivery);
        const shape = vector.expected.shape;
        const pairing = read.map(({ pairing: id }) => id);

        expect(read).toHaveLength(vector.response.tool_calls.length);
        const source = route === 'openai' ? shape.call_id_pattern : shape.id_pattern;
        expect(source).toBeTypeOf('string');
        const pattern = new RegExp(source!);
        for (const id of pairing) expect(id).toMatch(pattern);
        if (shape.unique_in_step) expect(new Set(pairing).size).toBe(read.length);
        if (shape.item_ids !== undefined) expect(read.map(({ item }) => item)).toEqual(shape.item_ids);

        // Replayed as history, each call answered: sent, not refused, under the ids read.
        expect(shape.replay).toBe('sent');
        const { calls, error } = await send(route, [
          new UserMessage('go'),
          new AssistantMessage('', read.map(({ call }) => call)),
          new ToolResultMessage(read.map(({ call, pairing: id }) => new ToolResult(call.id, call.name, {}, `ok ${id}`, call.resultId))),
        ]);
        expect(error).toBeNull();
        const wire = wireOf(route, calls[0]);
        expect(wire.calls.map((call) => pairingId(route, call))).toEqual(pairing);
        expect(wire.results).toEqual(pairing.map((id) => ({ id, content: `ok ${id}` })));
        if (route === 'openai') expect(wire.calls.map((call) => call.id)).toEqual(shape.item_ids);
      });
    }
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
    // Each call answered, in order: a call no result answers is not sent.
    const history = messagesOf(CORPUS.mistral.bump, 'mistral');
    const asked = CORPUS.mistral.bump.messages.flatMap((message) => message.tool_calls ?? []);
    history.push(new ToolResultMessage(asked.map((call) => new ToolResult(call.id, call.name, call.arguments, `Sunny in ${String(call.arguments.city)}`))));
    const { calls, error } = await send('mistral', history);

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

  it('openai: a call whose item id is its call_id keeps the two equal when renamed', async () => {
    const history = turns([['k'], ['k']], true).map((message) => (message instanceof AssistantMessage
      ? new AssistantMessage(message.content, message.toolCalls.map((call) => new ToolCall(call.id, call.name, call.arguments, call.resultId, null, null, call.id)))
      : message));
    const { calls, error } = await send('openai', history);

    expect(error).toBeNull();
    expect(wireOf('openai', calls[0]).calls.map((call) => [call.id, call.callId])).toEqual([['k', 'k'], ['k_1', 'k_1']]);
  });

  it('openai: a call recorded with no item id, whose id is its call_id, is sent with its call_id only, renamed or not', async () => {
    const { calls, error } = await send('openai', turns([['k'], ['k']], true));

    expect(error).toBeNull();
    expect(wireOf('openai', calls[0]).calls.map((call) => [call.id, call.callId])).toEqual([[undefined, 'k'], [undefined, 'k_1']]);
  });

  it('anthropic: a stored tool_use that holds no call and shares a call\'s id takes no result, so it is refused', async () => {
    const history: Message[] = [
      new UserMessage('Weather?'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'weather', { city: 'Paris' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'other', input: { city: 'Oslo' } }],
      }),
    ];
    const { calls, error } = await send('anthropic', history);

    expect(error).toBeInstanceOf(PrismError);
    expect((error as PrismError).code).toBe('unreplayable_stored_content');
    expect(calls).toHaveLength(0);
  });

  const replays: [Route, JsonObject][] = [
    ['anthropic', { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'other', input: { city: 'Oslo' } }] }],
    ['openai', { output_items: [{ type: 'function_call', id: 'fc_9', call_id: 'c1', name: 'other', arguments: '{"city":"Oslo"}' }] }],
  ];
  for (const [route, stored] of replays) {
    it(`${route}: replayed content holding no call that sends an id an earlier message sent goes out under a wire id of its own`, async () => {
      const history = turns([['c1']]);
      history.push(new AssistantMessage('', [new ToolCall('c2', 'weather', { city: 'Rome' })], stored));
      // The stored call and the call are answered: a call nothing answers is not sent.
      history.push(new ToolResultMessage([new ToolResult('c1', 'other', {}, 'stored answer'), new ToolResult('c2', 'weather', { city: 'Rome' }, 'Sunny in Rome')]));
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
      // Whether each vector is sent or refused is checked row by row above.
      if (vector.expected.refused !== undefined || calls.length === 0) continue;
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

describe('the receipt vectors', () => {
  const ROUTE: Record<ReceiptVector['provider'], Route> = { 'openai-chat': 'chat', mistral: 'mistral', 'openai-responses': 'openai', anthropic: 'anthropic' };

  for (const vector of CORPUS.core.receipt.vectors) {
    const route = ROUTE[vector.provider];
    it(`${route} (${vector.delivery}): ${vector.id} (${vector.title})`, async () => {
      const provider = route === 'chat' ? 'openai' : route;
      const format = route === 'chat' ? { apiFormat: 'chat_completions' } : {};
      let calls: ToolCall[] = [];
      let code: string | null = null;
      if (vector.delivery === 'complete') {
        const reply = vector.response!;
        const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
        try {
          calls = [...(await Prism.text().using(provider, 'm', { apiKey: 'k', transport, ...format }).withPrompt('go').asText()).toolCalls];
        } catch (error) {
          code = error instanceof PrismError ? error.code : String(error);
        }
      } else {
        const streamTransport: HttpStreamTransport = () => Promise.resolve({
          status: 200,
          headers: {},
          chunks: (async function* () {
            yield vector.sse!.map((frame) => `event: ${frame.event}\ndata: ${JSON.stringify(frame.data)}\n\n`).join('');
          })(),
        });
        for await (const event of Prism.text().using(provider, 'm', { apiKey: 'k', streamTransport, ...format }).withPrompt('go').asStream()) {
          if (event instanceof ToolCallEvent) calls.push(event.toolCall);
          if (event instanceof ErrorEvent) code = event.code;
        }
      }

      if (vector.expected.refused !== undefined) {
        expect(code).toBe(vector.expected.refused);
        return;
      }
      // This port runs no tool loop: a complete response that finishes on
      // its calls is refused as such once they are read (a repeated id is
      // refused before that, above), so its calls are checked on a stream
      // only. A complete one must reach that refusal and no other.
      if (code === 'tool_loop_not_supported' && vector.delivery === 'complete') return;
      expect(code).toBeNull();
      expect(calls.map((call) => ({ id: call.id, name: call.name, arguments: call.parsedArguments(), ...(route === 'openai' ? { call_id: call.resultId } : {}) }))).toEqual(vector.expected.calls);
    });
  }
});
