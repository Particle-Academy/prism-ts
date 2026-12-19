import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  ErrorEvent,
  ObjectSchema,
  Prism,
  PrismError,
  StringSchema,
  ToolCall,
  ToolCallEvent,
  ToolResult,
  ToolResultMessage,
  UserMessage,
  canonicalKey,
  canonicalKeyOfText,
} from '../src/index.js';
import type { HttpRequest, HttpStreamResponse, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

/**
 * What a received response hands on, and how arguments compare and travel:
 *   - one comparison key for arguments (sorted keys, exact integers);
 *   - a tool call's arguments are never handed on with a changed number;
 *   - one response's calls under one id are refused before any is handed on;
 *   - stored call items with no usable name are refused as stored content.
 */

type Route = 'anthropic' | 'openai' | 'mistral' | 'chat_completions';

const DONE: Record<Route, JsonObject> = {
  openai: { id: 'r1', model: 'm', status: 'completed', output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
  chat_completions: { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

function pending(route: Route, transport: HttpTransport) {
  return route === 'chat_completions'
    ? Prism.text().using('openai', 'm', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : Prism.text().using(route, 'm', { transport, apiKey: 'k' });
}

async function send(route: Route, messages: Message[]): Promise<{ body: JsonObject | null; raw: string; error: unknown; requests: number }> {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: DONE[route], rawBody: JSON.stringify(DONE[route]) });
  };
  const error = await pending(route, transport).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);
  const raw = calls.length > 0 ? String(calls[0]!.body) : '';

  return { body: raw === '' ? null : (JSON.parse(raw) as JsonObject), raw, error, requests: calls.length };
}

function refusedWith(error: unknown, code: string): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe(code);
}

describe('the canonical comparison key', () => {
  it('ignores key order, at every depth', () => {
    expect(canonicalKey({ a: 1, b: { c: 2, d: 3 } })).toBe(canonicalKey({ b: { d: 3, c: 2 }, a: 1 }));
    expect(canonicalKeyOfText('{"a":1,"b":2}')).toBe(canonicalKeyOfText('{"b":2,"a":1}'));
  });

  it('sorts keys by code point, not by UTF-16 code unit', () => {
    // U+FF61 sorts before U+1F600 by code point, after it by UTF-16 code unit.
    expect(canonicalKey({ '\u{1F600}': 1, '｡': 2 })).toBe('{"｡":i2,"\u{1F600}":i1}');
  });

  it('keeps integer literals exact past 2^53', () => {
    expect(canonicalKeyOfText('{"n":9007199254740993}')).not.toBe(canonicalKeyOfText('{"n":9007199254740992}'));
    expect(canonicalKeyOfText('{"n":99999999999999999999}')).not.toBe(canonicalKeyOfText('{"n":99999999999999999998}'));
  });

  it('takes a whole double within ±2^53 inclusive for the integer', () => {
    expect(canonicalKeyOfText('{"n":1.0}')).toBe(canonicalKeyOfText('{"n":1}'));
    expect(canonicalKeyOfText('{"n":1e2}')).toBe(canonicalKeyOfText('{"n":100}'));
    expect(canonicalKeyOfText('{"n":-0.0}')).toBe(canonicalKeyOfText('{"n":0}'));
    expect(canonicalKeyOfText('{"n":9007199254740992.0}')).toBe(canonicalKeyOfText('{"n":9007199254740992}'));
    expect(canonicalKeyOfText('{"n":-9007199254740992.0}')).toBe(canonicalKeyOfText('{"n":-9007199254740992}'));
    expect(canonicalKey({ n: 2 ** 53 })).toBe(canonicalKeyOfText('{"n":9007199254740992}'));
  });

  it('never takes a double past 2^53 for an integer', () => {
    expect(canonicalKeyOfText('{"n":9007199254740994.0}')).not.toBe(canonicalKeyOfText('{"n":9007199254740994}'));
    expect(canonicalKey({ n: 9007199254740994 })).not.toBe(canonicalKeyOfText('{"n":9007199254740994}'));
    expect(canonicalKeyOfText('{"n":1.5}')).not.toBe(canonicalKeyOfText('{"n":1}'));
  });

  it('has no key for a number with no finite value: it equals nothing', () => {
    expect(() => canonicalKeyOfText('{"n":1e400}')).toThrow(PrismError);
    expect(() => canonicalKey({ n: Number.NaN })).toThrow(PrismError);
    expect(() => canonicalKey({ n: Number.POSITIVE_INFINITY })).toThrow(PrismError);
  });

  it('keeps strings and numbers apart', () => {
    expect(canonicalKeyOfText('{"n":"1"}')).not.toBe(canonicalKeyOfText('{"n":1}'));
  });
});

describe('a stored entry whose input has the call\'s keys in another order', () => {
  it('anthropic: holds the call, and is sent as stored', async () => {
    const block = { type: 'tool_use', id: 'c1', name: 'probe', input: { b: 2, a: 1 } };
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('c1', 'probe', { a: 1, b: 2 })], { content_blocks: [block] }),
      new ToolResultMessage([new ToolResult('c1', 'probe', {}, 'ok')]),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
    const assistant = (body!.messages as JsonObject[]).find((message) => message.role === 'assistant')!;
    expect(assistant.content).toEqual([block]);
  });

  it('openai: holds the call, and is sent as stored', async () => {
    const item = { type: 'function_call', id: 'fc_1', call_id: 'c1', name: 'probe', arguments: '{"b":2,"a":1}', status: 'completed' };
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', '{"a":1,"b":2}', 'c1')], { output_items: [item] }),
      new ToolResultMessage([new ToolResult('fc_1', 'probe', {}, 'ok', 'c1')]),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
    expect((body!.input as JsonObject[]).filter((entry) => entry.type === 'function_call')).toEqual([item]);
  });
});

describe('arguments handed on to run', () => {
  const refused = ['{"n":9007199254740993}', '{"n":-9007199254740993}', '{"n":99999999999999999999}', '{"n":9007199254740993.0}', '{"n":9.007199254740993e15}', '{"n":90071992547409930e-1}', '{"n":1.5e300}', '{"n":1e300}', '{"deep":{"list":[1,9007199254740995]}}'];
  for (const text of refused) {
    it(`refuse ${text} as unsafe_integer: never handed on with a changed number`, () => {
      expect(() => new ToolCall('c1', 'probe', text).parsedArguments()).toThrow(expect.objectContaining({ code: 'unsafe_integer' }) as Error);
    });
  }

  const accepted: [string, JsonObject][] = [
    ['{"n":9007199254740992}', { n: 9007199254740992 }],
    ['{"n":-9007199254740992}', { n: -9007199254740992 }],
    ['{"n":1e20}', { n: 1e20 }],
    ['{"n":9.007199254740992e15}', { n: 9007199254740992 }],
    ['{"n":0.1}', { n: 0.1 }],
    ['{"n":1.5}', { n: 1.5 }],
    ['{"n":1.0}', { n: 1 }],
  ];
  for (const [text, value] of accepted) {
    it(`hand on ${text}`, () => {
      expect(new ToolCall('c1', 'probe', text).parsedArguments()).toEqual(value);
    });
  }

  it('refuse a decoded number outside the safe integer range', () => {
    expect(() => new ToolCall('c1', 'probe', { n: 2 ** 53 }).parsedArguments()).toThrow(expect.objectContaining({ code: 'unsafe_integer' }) as Error);
    expect(new ToolCall('c1', 'probe', { n: 2 ** 53 - 1 }).parsedArguments()).toEqual({ n: 2 ** 53 - 1 });
  });

  it('keep unusable arguments malformed, not unsafe', () => {
    expect(new ToolCall('c1', 'probe', '{"n":1e400}').hasMalformedArguments()).toBe(true);
  });
});

describe('a call whose arguments hold an integer past 2^53, answered, replayed', () => {
  const history = (route: Route): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [new ToolCall('c1', 'probe', '{"n":9007199254740993}', route === 'openai' ? 'c1' : null)]),
    new ToolResultMessage([new ToolResult('c1', 'probe', {}, 'ok', route === 'openai' ? 'c1' : null)]),
    new UserMessage('next'),
  ];

  for (const route of ['openai', 'chat_completions', 'mistral'] as const) {
    it(`${route}: the number goes out exactly as given`, async () => {
      const { raw, error } = await send(route, history(route));

      expect(error).toBeNull();
      expect(raw).toContain('9007199254740993');
      expect(raw).not.toContain('9007199254740992');
    });
  }

  it('anthropic: takes the arguments as an object, which cannot carry it: refused as unsafe_integer, nothing sent', async () => {
    const { error, requests } = await send('anthropic', history('anthropic'));

    refusedWith(error, 'unsafe_integer');
    expect(requests).toBe(0);
  });
});

// ---------------------------------------------------------------------------
// One received response holding calls under one id.

interface Call { id: string; itemId: string; name: string; args: JsonObject }

function responseWith(route: Route, calls: Call[]): JsonObject {
  if (route === 'anthropic') {
    return { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: calls.map((call) => ({ type: 'tool_use', id: call.id, name: call.name, input: call.args })), stop_reason: 'tool_use', usage: { input_tokens: 1, output_tokens: 1 } };
  }
  if (route === 'openai') {
    return { id: 'r1', model: 'm', status: 'completed', output: calls.map((call) => ({ type: 'function_call', id: call.itemId, call_id: call.id, name: call.name, arguments: JSON.stringify(call.args), status: 'completed' })), usage: { input_tokens: 1, output_tokens: 1 } };
  }
  return { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: null, tool_calls: calls.map((call) => ({ id: call.id, type: 'function', function: { name: call.name, arguments: JSON.stringify(call.args) } })) }, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
}

function sse(route: 'anthropic' | 'openai', calls: { id: string; itemId: string; name: string; argsText: string }[]): string[] {
  const data = (payload: unknown): string => `data: ${JSON.stringify(payload)}\n\n`;
  if (route === 'anthropic') {
    return [
      data({ type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } }),
      ...calls.flatMap((call, at) => [
        data({ type: 'content_block_start', index: at, content_block: { type: 'tool_use', id: call.id, name: call.name, input: {} } }),
        data({ type: 'content_block_delta', index: at, delta: { type: 'input_json_delta', partial_json: call.argsText } }),
        data({ type: 'content_block_stop', index: at }),
      ]),
      data({ type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }),
      data({ type: 'message_stop' }),
    ];
  }
  const items = calls.map((call) => ({ type: 'function_call', id: call.itemId, call_id: call.id, name: call.name, arguments: call.argsText, status: 'completed' }));
  return [
    data({ type: 'response.created', response: { id: 'r1', model: 'm' } }),
    ...items.flatMap((item) => [
      data({ type: 'response.output_item.added', item_id: item.id, item: { ...item, arguments: '' } }),
      data({ type: 'response.output_item.done', item_id: item.id, item }),
    ]),
    data({ type: 'response.completed', response: { id: 'r1', model: 'm', status: 'completed', output: items, usage: { input_tokens: 1, output_tokens: 1 } } }),
  ];
}

async function* chunksOf(chunks: readonly string[]): AsyncGenerator<string> {
  for (const chunk of chunks) yield chunk;
}

async function streamed(route: 'anthropic' | 'openai', chunks: string[]): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  const streamTransport = (): Promise<HttpStreamResponse> => Promise.resolve({ status: 200, headers: {}, chunks: chunksOf(chunks) });
  for await (const event of Prism.text().using(route, 'm', { apiKey: 'k', streamTransport }).withPrompt('go').asStream()) events.push(event);

  return events;
}

const twoUnderOneId = (sameName: boolean): Call[] => [
  { id: 'toolu_dup', itemId: 'fc_a', name: 'probe', args: { q: 'a' } },
  { id: 'toolu_dup', itemId: 'fc_b', name: sameName ? 'probe' : 'other', args: { q: 'b' } },
];

describe('one received response holding two calls under one id', () => {
  for (const route of ['anthropic', 'openai', 'mistral', 'chat_completions'] as const) {
    for (const sameName of [false, true]) {
      it(`${route}, text, ${sameName ? 'one tool name' : 'two tool names'}: refused as a repeated id, before the tool-loop refusal`, async () => {
        const reply = responseWith(route, twoUnderOneId(sameName));
        const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
        const error = await pending(route, transport).withPrompt('go').asText().then(() => null, (thrown: unknown) => thrown);

        refusedWith(error, 'duplicate_tool_call_id');
      });
    }
  }

  it('openai, structured: refused as a repeated id', async () => {
    const reply = responseWith('openai', twoUnderOneId(false));
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
    const error = await Prism.structured().using('openai', 'm', { apiKey: 'k', transport })
      .withSchema(new ObjectSchema('out', 'out', [new StringSchema('a', 'a')], { requiredFields: ['a'] }))
      .withPrompt('go').asStructured().then(() => null, (thrown: unknown) => thrown);

    refusedWith(error, 'duplicate_tool_call_id');
  });

  it('openai, text: calls under one item id but their own call_ids are not repeated: the tool-loop refusal stands', async () => {
    const reply = responseWith('openai', [{ id: 'call_a', itemId: 'fc_1', name: 'probe', args: {} }, { id: 'call_b', itemId: 'fc_2', name: 'probe', args: {} }]);
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
    const error = await pending('openai', transport).withPrompt('go').asText().then(() => null, (thrown: unknown) => thrown);

    refusedWith(error, 'tool_loop_not_supported');
  });

  for (const route of ['anthropic', 'openai'] as const) {
    for (const sameName of [false, true]) {
      it(`${route}, stream, ${sameName ? 'one tool name' : 'two tool names'}: the first call is emitted, the second never is, then the refusal ends the stream`, async () => {
        const calls = twoUnderOneId(sameName).map((call) => ({ ...call, argsText: JSON.stringify(call.args) }));
        const events = await streamed(route, sse(route, calls));

        const toolCalls = events.filter((event) => event instanceof ToolCallEvent);
        expect(toolCalls).toHaveLength(1);
        expect((toolCalls[0] as ToolCallEvent).toolCall.arguments).toBe('{"q":"a"}');
        const last = events.at(-1);
        expect(last).toBeInstanceOf(ErrorEvent);
        expect((last as ErrorEvent).code).toBe('duplicate_tool_call_id');
        expect((last as ErrorEvent).recoverable).toBe(false);
        expect(events.indexOf(toolCalls[0]!)).toBeLessThan(events.length - 1);
      });
    }
  }
});

describe('a streamed call whose arguments hold an integer past 2^53', () => {
  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: never emitted; the refusal ends the stream`, async () => {
      const events = await streamed(route, sse(route, [{ id: 'c1', itemId: 'fc_1', name: 'probe', argsText: '{"n":9007199254740993}' }]));

      expect(events.filter((event) => event instanceof ToolCallEvent)).toHaveLength(0);
      const last = events.at(-1);
      expect(last).toBeInstanceOf(ErrorEvent);
      expect((last as ErrorEvent).code).toBe('unsafe_integer');
    });

    it(`${route}: 2^53 itself is exact, and emitted`, async () => {
      const events = await streamed(route, sse(route, [{ id: 'c1', itemId: 'fc_1', name: 'probe', argsText: '{"n":9007199254740992}' }]));

      const toolCalls = events.filter((event) => event instanceof ToolCallEvent);
      expect(toolCalls).toHaveLength(1);
      expect((toolCalls[0] as ToolCallEvent).toolCall.parsedArguments()).toEqual({ n: 9007199254740992 });
    });
  }
});

// ---------------------------------------------------------------------------
// Stored call items with no usable name.

const BAD_NAMES: [string, Record<string, unknown>][] = [['absent', {}], ['empty', { name: '' }], ['a number', { name: 5 }], ['null', { name: null }], ['an object', { name: {} }]];

describe('a stored call item whose name is absent, empty or not a string', () => {
  for (const [label, name] of BAD_NAMES) {
    for (const type of ['tool_use', 'server_tool_use', 'mcp_tool_use']) {
      it(`anthropic: a ${type} whose name is ${label}: refused as stored content`, async () => {
        const block = { type, id: type === 'tool_use' ? 'toolu_1' : 'srvtoolu_1', ...name, input: {} };
        const answer = type === 'tool_use' ? [new ToolResultMessage([new ToolResult('toolu_1', '', {}, 'ok')])] : [];
        const { error, requests } = await send('anthropic', [
          new UserMessage('go'),
          new AssistantMessage('', [], { content_blocks: [block as JsonObject] }),
          ...answer,
          new UserMessage('next'),
        ]);

        refusedWith(error, 'unreplayable_stored_content');
        expect(requests).toBe(0);
      });
    }

    it(`openai: a function_call whose name is ${label}: refused as stored content`, async () => {
      const item = { type: 'function_call', id: 'fc_1', call_id: 'call_1', ...name, arguments: '{}', status: 'completed' };
      const { error, requests } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('', [], { output_items: [item as JsonObject] }),
        new ToolResultMessage([new ToolResult('fc_1', '', {}, 'ok', 'call_1')]),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'unreplayable_stored_content');
      expect(requests).toBe(0);
    });
  }

  it('anthropic: a stored server_tool_use whose name differs from any tool is sent as stored (control)', async () => {
    const blocks = [
      { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'a' } },
      { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
    ];
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: blocks }),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
    const assistant = (body!.messages as JsonObject[]).find((message) => message.role === 'assistant')!;
    expect(assistant.content).toEqual(blocks);
  });
});

// ---------------------------------------------------------------------------
// What arguments a provider sends are usable: an object, or the empty string.

const ABSENT = Symbol('absent');
const ARGUMENT_FORMS: [string, unknown, boolean][] = [
  ['the text "0"', '0', false], ['an empty list', [], false], ['the text "[]"', '[]', false], ['null', null, false], ['the text "null"', 'null', false],
  ['no arguments field', ABSENT, false], ['the text "\\"s\\""', '"s"', false], ['text that is not JSON', 'RAW {', false],
  ['the empty string', '', true], ['an empty object', {}, true], ['the text "{\\"q\\":1}"', '{"q":1}', true],
];

function withArguments(target: JsonObject, key: string, value: unknown): JsonObject {
  return value === ABSENT ? target : { ...target, [key]: value as JsonObject };
}

function replyHolding(route: Route, value: unknown): JsonObject {
  if (route === 'anthropic') return { id: 'm', type: 'message', role: 'assistant', model: 'm', content: [withArguments({ type: 'tool_use', id: 'toolu_1', name: 'f' }, 'input', value)], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'openai') return { id: 'r', model: 'm', status: 'completed', output: [withArguments({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f' }, 'arguments', value)], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '', tool_calls: [{ id: 'call_1', type: 'function', function: withArguments({ name: 'f' }, 'arguments', value) }] }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
}

describe('the arguments a provider sends with a call', () => {
  for (const route of ['anthropic', 'openai', 'chat_completions', 'mistral'] as const) {
    for (const [label, value, usable] of ARGUMENT_FORMS) {
      if (route === 'anthropic' && typeof value === 'string' && value !== '' && !value.startsWith('{')) continue;
      it(`${route}: ${label}: ${usable ? 'usable' : 'malformed, never run as {}, stored flagged'}`, async () => {
        const reply = replyHolding(route, value);
        const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
        const response = await pending(route, transport).withPrompt('go').asText();
        const call = response.toolCalls[0]!;

        expect(call.hasMalformedArguments()).toBe(!usable);
        if (usable) {
          expect(call.parsedArguments()).toEqual(value === '' ? {} : typeof value === 'string' ? JSON.parse(value) : value);
        } else {
          expect(() => call.parsedArguments()).toThrow(expect.objectContaining({ code: 'malformed_tool_call_arguments' }) as Error);
          expect(call.toObject()).toMatchObject({ arguments: ']', arguments_malformed: true });
        }
      });
    }
  }

  for (const [label, value, usable] of ARGUMENT_FORMS.filter(([, value]) => value !== ABSENT && typeof value === 'string')) {
    it(`openai, stream: ${label}: ${usable ? 'usable' : 'malformed'}`, async () => {
      const item = { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: value, status: 'completed' };
      const data = (payload: unknown): string => `data: ${JSON.stringify(payload)}\n\n`;
      const events = await streamed('openai', [
        data({ type: 'response.created', response: { id: 'r', model: 'm' } }),
        data({ type: 'response.output_item.done', item_id: 'fc_1', item }),
        data({ type: 'response.completed', response: { id: 'r', model: 'm', status: 'completed', output: [item], usage: { input_tokens: 1, output_tokens: 1 } } }),
      ]);
      const call = (events.find((event) => event instanceof ToolCallEvent) as ToolCallEvent).toolCall;

      expect(call.hasMalformedArguments()).toBe(!usable);
    });
  }
});

describe('an answered call whose arguments cannot be used, replayed', () => {
  for (const route of ['anthropic', 'chat_completions', 'mistral'] as const) {
    for (const raw of [']', 'RAW not json {']) {
      it(`${route}, ${JSON.stringify(raw)}: the caller reads back its own call, still flagged, from the messages and the steps`, async () => {
        const call = new ToolCall('call_1', 'f', raw);
        const history = [new UserMessage('go'), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult('call_1', 'f', {}, 'not run')]), new UserMessage('next')];
        const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: DONE[route], rawBody: JSON.stringify(DONE[route]) });
        const response = await pending(route, transport).withMessages(history).asText();

        const seen = [...response.messages, ...response.steps.flatMap((step) => step.messages)]
          .flatMap((message) => (message.type === 'assistant' ? message.toolCalls : []));
        expect(seen.length).toBeGreaterThan(0);
        for (const read of seen) {
          expect(read.arguments).toBe(raw);
          expect(read.hasMalformedArguments()).toBe(true);
          expect(read.toObject()).toMatchObject({ arguments: ']', arguments_malformed: true });
        }
        expect(call.arguments).toBe(raw);
      });
    }
  }
});

// ---------------------------------------------------------------------------
// A Responses call's ids: the item id is the call's id, the call_id its
// result id, on every path; the item id sent is the one stored.

describe('a Responses call, received, stored and sent', () => {
  const cases: [string, JsonObject, string | null][] = [
    ['with an item id', { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'probe', arguments: '{"q":"a"}', status: 'completed' }, 'fc_1'],
    ['with no item id', { type: 'function_call', call_id: 'call_1', name: 'probe', arguments: '{"q":"a"}', status: 'completed' }, null],
  ];

  for (const [label, item, itemId] of cases) {
    for (const delivery of ['text', 'structured', 'stream'] as const) {
      it(`${label}, ${delivery}: id is the item id (else the call_id), the result id is the call_id`, async () => {
        let call: ToolCall;
        if (delivery === 'stream') {
          const data = (payload: unknown): string => `data: ${JSON.stringify(payload)}\n\n`;
          const events = await streamed('openai', [
            data({ type: 'response.created', response: { id: 'r', model: 'm' } }),
            data({ type: 'response.output_item.done', ...(itemId === null ? {} : { item_id: itemId }), item }),
            data({ type: 'response.completed', response: { id: 'r', model: 'm', status: 'completed', output: [item], usage: { input_tokens: 1, output_tokens: 1 } } }),
          ]);
          call = (events.find((event) => event instanceof ToolCallEvent) as ToolCallEvent).toolCall;
        } else {
          const reply = { id: 'r', model: 'm', status: 'completed', output: [item, { id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: '{"a":"x"}' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
          const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
          const response = delivery === 'text'
            ? await pending('openai', transport).withPrompt('go').asText()
            : await Prism.structured().using('openai', 'm', { apiKey: 'k', transport }).withSchema(new ObjectSchema('out', 'out', [new StringSchema('a', 'a')], { requiredFields: ['a'] })).withPrompt('go').asStructured();
          call = response.toolCalls[0]!;
        }

        expect([call.id, call.resultId, call.providerItemId]).toEqual([itemId ?? 'call_1', 'call_1', itemId]);

        const stored = JSON.parse(JSON.stringify(call.toObject())) as JsonObject;
        expect(stored.provider_item_id).toBe(itemId);
        const read = ToolCall.fromObject(stored);
        const { body } = await send('openai', [new UserMessage('go'), new AssistantMessage('', [read]), new ToolResultMessage([new ToolResult(read.id, read.name, {}, 'ok', read.resultId)]), new UserMessage('next')]);
        const sent = (body!.input as JsonObject[]).find((entry) => entry.type === 'function_call')!;
        expect(sent.call_id).toBe('call_1');
        if (itemId === null) expect(sent).not.toHaveProperty('id');
        else expect(sent.id).toBe(stored.provider_item_id);
      });
    }
  }
});
