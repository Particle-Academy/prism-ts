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
 * What a result answers is decided within its own step, a result block pairs
 * only with a call block of its own kind, stored ids keep their stored order,
 * and every id a request sends (reasoning item ids included) is one of a
 * kind. Checked on the WIRE BODY of the public send.
 */

type Route = 'anthropic' | 'openai' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'openai', 'chat', 'mistral'];

const REPLIES: Record<Route, JsonObject> = {
  openai: { id: 'r1', model: 'm', status: 'completed', output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  chat: { id: 'x', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } },
  mistral: { id: 'c1', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

async function send(route: Route, messages: Message[]): Promise<{ body: JsonObject | null; error: unknown; requests: number }> {
  const calls: HttpRequest[] = [];
  const reply = REPLIES[route];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const provider = route === 'chat' ? 'openai' : route;
  const config = route === 'chat' ? { transport, apiKey: 'k', apiFormat: 'chat_completions' } : { transport, apiKey: 'k' };
  const error = await Prism.text().using(provider, 'm', config).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);

  return { body: calls.length > 0 ? (JSON.parse(String(calls[0]!.body)) as JsonObject) : null, error, requests: calls.length };
}

function refusedWith(error: unknown, code: string, requests: number): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe(code);
  expect(requests).toBe(0);
}

/** The blocks of every Anthropic message sent, in order. */
function blocksOf(body: JsonObject | null): JsonObject[] {
  return ((body?.messages ?? []) as { content: JsonObject[] | string }[]).flatMap((message) => (Array.isArray(message.content) ? message.content : []));
}

const inputOf = (body: JsonObject | null): JsonObject[] => (body?.input ?? []) as JsonObject[];

/**
 * Each call sent and each result sent, as [kind, pairing id, name or content],
 * in wire order, whatever the route.
 */
function pairsOf(route: Route, body: JsonObject | null): string[][] {
  if (route === 'openai') {
    return inputOf(body).flatMap((item) => {
      if (item.type === 'function_call') return [['call', String(item.call_id), String(item.name)]];
      if (item.type === 'function_call_output') return [['result', String(item.call_id), String(item.output)]];
      return [];
    });
  }
  if (route === 'anthropic') {
    return blocksOf(body).flatMap((block) => {
      if (block.type === 'tool_use') return [['call', String(block.id), String(block.name)]];
      if (block.type === 'tool_result') return [['result', String(block.tool_use_id), String(block.content)]];
      return [];
    });
  }
  return ((body?.messages ?? []) as JsonObject[]).flatMap((message) => {
    if (message.role === 'tool') return [['result', String(message.tool_call_id), String(message.content)]];
    return ((message.tool_calls ?? []) as { id: string; function: { name: string } }[]).map((call) => ['call', call.id, call.function.name]);
  });
}

const call = (route: Route, id: string, name: string, args: JsonObject = {}): ToolCall => (route === 'openai' ? new ToolCall(`fc_${id}`, name, args, id) : new ToolCall(id, name, args));
const result = (route: Route, id: string, content: string, name = '', args: JsonObject = {}): ToolResult => (route === 'openai' ? new ToolResult(`fc_${id}`, name, args, content, id) : new ToolResult(id, name, args, content));

describe('a result is resolved within its own step', () => {
  for (const route of ROUTES) {
    it(`${route}: a result naming no call of its step, only a later step's, pairs with neither: refused, never sent`, async () => {
      const { body, error } = await send(route, [
        new AssistantMessage('', [call(route, 'a', 'f', { k: 1 }), call(route, 'a', 'g', { k: 2 })]),
        // In call order: a ghost in the step leaves its results where they are.
        new ToolResultMessage([result(route, 'a', 'F', 'f'), result(route, 'a', 'G', 'g')]),
        new ToolResultMessage([result(route, 'z', 'GHOST')]),
        new AssistantMessage('', [call(route, 'z', 'f'), call(route, 'a_1', 'h')]),
        new ToolResultMessage([result(route, 'a_1', 'H', 'h'), result(route, 'z', 'Z2', 'f')]),
      ]);

      expect(body).toBeNull();
      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('unreplayable_stored_content');
    });
  }
});

describe('a step is placed across all of its result messages', () => {
  for (const route of ROUTES) {
    it(`${route}: results split over two messages, out of call order, are sent in call order, each message keeping its count`, async () => {
      const { body, error } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [call(route, 'c1', 'gated', { q: 'a' }), call(route, 'c1', 'plain', { q: 'b' })]),
        new ToolResultMessage([result(route, 'c1', 'ok plain', 'plain', { q: 'b' })]),
        new ToolResultMessage([result(route, 'c1', 'ok gated', 'gated', { q: 'a' })]),
      ]);

      expect(error).toBeNull();
      const pairs = pairsOf(route, body);
      const calls = pairs.filter(([kind]) => kind === 'call');
      const results = pairs.filter(([kind]) => kind === 'result');
      expect(results.map(([, , content]) => content)).toEqual(['ok gated', 'ok plain']);
      expect(results.map(([, id]) => id)).toEqual(calls.map(([, id]) => id));
      expect(new Set(calls.map(([, id]) => id)).size).toBe(2);
    });
  }

  it('a step whose results cannot all be placed keeps its order across both messages, and is refused as a contradiction', async () => {
    const { error, requests } = await send('chat', [
      new AssistantMessage('', [call('chat', 'c1', 'gated'), call('chat', 'c1', 'plain')]),
      new ToolResultMessage([result('chat', 'c1', 'ok plain', 'plain')]),
      new ToolResultMessage([result('chat', 'c1', 'ok other', 'other')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});

describe('a stored id keeps its stored order (Anthropic)', () => {
  const client = { type: 'tool_use', id: 'x', name: 'lookup', input: { q: 'c' } };
  const server = { type: 'server_tool_use', id: 'x', name: 'web_search', input: { query: 's' } };
  const serverResult = { type: 'web_search_tool_result', tool_use_id: 'x', content: [] };

  it('a server use stored first keeps the id it shares with a held call; the call and its result are renamed', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('x', 'lookup', { q: 'c' })], { content_blocks: [server, serverResult, client] }),
      new ToolResultMessage([new ToolResult('x', 'lookup', { q: 'c' }, 'CLIENT_OUT')]),
    ]);

    expect(error).toBeNull();
    expect(blocksOf(body).map((block) => [block.type, block.id ?? block.tool_use_id])).toEqual([
      ['text', undefined],
      ['server_tool_use', 'x'],
      ['web_search_tool_result', 'x'],
      ['tool_use', 'x_1'],
      ['tool_result', 'x_1'],
    ]);
  });

  it('a held call stored first keeps the id; the server use and its result are renamed', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('x', 'lookup', { q: 'c' })], { content_blocks: [client, server, serverResult] }),
      new ToolResultMessage([new ToolResult('x', 'lookup', { q: 'c' }, 'CLIENT_OUT')]),
    ]);

    expect(error).toBeNull();
    expect(blocksOf(body).map((block) => [block.type, block.id ?? block.tool_use_id])).toEqual([
      ['text', undefined],
      ['tool_use', 'x'],
      ['server_tool_use', 'x_1'],
      ['web_search_tool_result', 'x_1'],
      ['tool_result', 'x'],
    ]);
  });
});

describe('a result block pairs only with a call block of its own kind (Anthropic)', () => {
  it('a stored server result naming only a client tool_use is refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'x', name: 'lookup', input: {} }, { type: 'web_search_tool_result', tool_use_id: 'x', content: [] }] }),
      new ToolResultMessage([new ToolResult('x', 'lookup', {}, 'out')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('a stored tool_result naming only a server tool use is refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'server_tool_use', id: 'x', name: 'web_search', input: {} }, { type: 'tool_result', tool_use_id: 'x', content: 'out' }] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('a tool result naming only a stored server tool use is refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'server_tool_use', id: 'x', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: 'x', content: [] }] }),
      new ToolResultMessage([new ToolResult('x', 'web_search', {}, 'out')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});

describe('a stored call needs a usable id', () => {
  for (const [label, id] of [['a number', 5], ['an empty string', ''], ['null', null]] as const) {
    it(`anthropic: a stored server tool use whose id is ${label} is refused`, async () => {
      const { error, requests } = await send('anthropic', [
        new UserMessage('q'),
        new AssistantMessage('', [], { content_blocks: [{ type: 'server_tool_use', id, name: 'web_search', input: {} }] }),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'invalid_tool_call_id', requests);
    });
  }

  it('openai: a single stored function_call with an empty call_id is refused', async () => {
    const { error, requests } = await send('openai', [
      new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: '', name: 'f', arguments: '{}' }] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'invalid_tool_call_id', requests);
  });
});

describe('a reasoning item id is sent once (OpenAI Responses)', () => {
  it('reasoning ids the calls of two messages share go out as distinct ids', async () => {
    const { body, error } = await send('openai', [
      new AssistantMessage('', [new ToolCall('fc_9', 'f', {}, 'call_9', 'rs_1', []), new ToolCall('fc_8', 'f', {}, 'call_8', 'rs_1', [])]),
      new ToolResultMessage([new ToolResult('fc_9', 'f', {}, 'y', 'call_9'), new ToolResult('fc_8', 'f', {}, 'y', 'call_8')]),
      new AssistantMessage('', [new ToolCall('fc_7', 'f', {}, 'call_7', 'rs_1', [])]),
      new ToolResultMessage([new ToolResult('fc_7', 'f', {}, 'z', 'call_7')]),
    ]);

    expect(error).toBeNull();
    const reasoning = inputOf(body).filter((item) => item.type === 'reasoning').map((item) => item.id);
    expect(reasoning).toEqual(['rs_1', 'rs_1_1']);
    // One reasoning item per message, its calls after it.
    expect(inputOf(body).map((item) => item.type)).toEqual(['reasoning', 'function_call', 'function_call', 'function_call_output', 'function_call_output', 'reasoning', 'function_call', 'function_call_output']);
  });

  it('stored reasoning items of two messages that share an id go out as distinct ids', async () => {
    const stored = (n: string): JsonObject => ({ output_items: [{ type: 'reasoning', id: 'rs_1', summary: [] }, { type: 'function_call', id: `fc_${n}`, call_id: `call_${n}`, name: 'f', arguments: '{}' }] });
    const { body, error } = await send('openai', [
      new AssistantMessage('', [new ToolCall(`fc_1`, 'f', {}, 'call_1')], stored('1')),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'x', 'call_1')]),
      new AssistantMessage('', [new ToolCall(`fc_2`, 'f', {}, 'call_2')], stored('2')),
      new ToolResultMessage([new ToolResult('fc_2', 'f', {}, 'y', 'call_2')]),
    ]);

    expect(error).toBeNull();
    expect(inputOf(body).filter((item) => item.type === 'reasoning').map((item) => item.id)).toEqual(['rs_1', 'rs_1_1']);
  });

  it('a reasoning id equal to a call id is renamed apart from it', async () => {
    const { body, error } = await send('openai', [
      new AssistantMessage('', [new ToolCall('fc_1', 'f', {}, 'call_1')]),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'x', 'call_1')]),
      new AssistantMessage('', [new ToolCall('fc_2', 'f', {}, 'call_2', 'fc_1', [])]),
      new ToolResultMessage([new ToolResult('fc_2', 'f', {}, 'y', 'call_2')]),
    ]);

    expect(error).toBeNull();
    const ids = inputOf(body).flatMap((item) => (typeof item.id === 'string' ? [item.id] : []));
    expect(new Set(ids).size).toBe(ids.length);
  });
});

describe('a result is answered only within the turn of its call', () => {
  for (const route of ROUTES) {
    it(`${route}: a result for an answered call, after a user message: refused as a repeated answer, nothing sent`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('q'),
        new AssistantMessage('', [call(route, 'a', 'f', { k: 1 })]),
        new ToolResultMessage([result(route, 'a', 'F', 'f')]),
        new UserMessage('next'),
        new ToolResultMessage([result(route, 'a', 'LATE', 'f')]),
      ]);

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });

    it(`${route}: the result of an unanswered call, after a user message: refused as a late answer, nothing sent`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('q'),
        new AssistantMessage('', [call(route, 'a', 'f', { k: 1 })]),
        new UserMessage('next'),
        new ToolResultMessage([result(route, 'a', 'LATE', 'f')]),
      ]);

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });
  }
});
