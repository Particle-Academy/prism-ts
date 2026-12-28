import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, TextDeltaEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, JsonValue, StreamEvent } from '../src/index.js';

// A stream reports a tool call only once the response that made it is
// complete. A response that fails, is cut short, reports an error or stops
// without completing reports no tool call. Assertions read only the events a
// stream emits, in order.

const frames = (events: JsonObject[], done = true, after?: Error): HttpStreamTransport => () => Promise.resolve({
  status: 200,
  headers: {},
  chunks: (async function* () {
    yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + (done ? 'data: [DONE]\n\n' : '');
    if (after !== undefined) throw after;
  })(),
});

async function seen(provider: 'openai' | 'mistral', transport: HttpStreamTransport, chat = false): Promise<string[]> {
  const out: string[] = [];
  const options = chat
    ? { apiKey: 'k', streamTransport: transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' as const }
    : { apiKey: 'k', streamTransport: transport };
  try {
    for await (const event of Prism.text().using(provider, 'm', options).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
      out.push(event instanceof ToolCallEvent ? `call:${event.toolCall.id}` : event instanceof ErrorEvent ? 'error' : event instanceof StreamEndEvent ? 'end' : event.constructor.name);
    }
  } catch {
    out.push('threw');
  }
  return out;
}

const calls = (events: string[]): string[] => events.filter((name) => name.startsWith('call:'));

describe('openai responses: a function call is reported only once the response is completed', () => {
  const item = (value: JsonObject): JsonObject => ({ type: 'response.output_item.done', output_index: 0, item_id: value.id as string, item: value });
  const call = item({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' });
  const created: JsonObject = { type: 'response.created', response: { model: 'm' } };
  const completed: JsonObject = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } };

  it('control: completed reports the call, before the end', async () => {
    expect(await seen('openai', frames([created, call, completed]))).toEqual(['StreamStartEvent', 'call:call_1', 'end']);
  });

  it.each([
    ['failed', [{ type: 'response.failed', response: { status: 'failed' }, error: { code: 'server_error', message: 'x' } }]],
    ['incomplete', [{ type: 'response.incomplete', response: { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' } } }]],
    ['an error event', [{ type: 'error', error: { code: 'server_error', message: 'x' } }]],
    ['an error event, then completed', [{ type: 'error', error: { code: 'server_error', message: 'x' } }, completed]],
    ['a stream that ends without completed', []],
  ] as const)('%s reports no call', async (_label, tail) => {
    expect(calls(await seen('openai', frames([created, call, ...tail as unknown as JsonObject[]])))).toEqual([]);
  });

  it('a transport failure before completed reports no call', async () => {
    expect(calls(await seen('openai', frames([created, call], false, new Error('reset'))))).toEqual([]);
  });

  it('invalid JSON before completed reports no call', async () => {
    const transport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield `data: ${JSON.stringify(created)}\n\ndata: ${JSON.stringify(call)}\n\ndata: {not json\n\ndata: ${JSON.stringify(completed)}\n\n`; })() });
    expect(calls(await seen('openai', transport))).toEqual([]);
  });

  // completed is terminal: the calls and the end are released there, and nothing after it is read.
  it('an error event after completed is not read: the call and the end, no error', async () => {
    expect(await seen('openai', frames([created, call, completed, { type: 'error', error: { code: 'server_error', message: 'x' } }], false))).toEqual(['StreamStartEvent', 'call:call_1', 'end']);
  });

  it('a transport failure after completed is not read: the call and the end, no error', async () => {
    expect(await seen('openai', frames([created, call, completed], false, new Error('reset')))).toEqual(['StreamStartEvent', 'call:call_1', 'end']);
  });

  it('invalid JSON after completed is not read: the call and the end, no error', async () => {
    const transport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield `data: ${JSON.stringify(created)}\n\ndata: ${JSON.stringify(call)}\n\ndata: ${JSON.stringify(completed)}\n\ndata: {not json\n\n`; })() });
    expect(await seen('openai', transport)).toEqual(['StreamStartEvent', 'call:call_1', 'end']);
  });

  it('a function call item after completed is ignored; the completed call is reported once, at completed', async () => {
    const late = item({ type: 'function_call', id: 'fc_2', call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' });
    expect(await seen('openai', frames([created, call, completed, late], false))).toEqual(['StreamStartEvent', 'call:call_1', 'end']);
  });

  it('items that are not function calls are never reported, even when completed', async () => {
    const hosted = [
      item({ type: 'custom_tool_call', id: 'ct_1', call_id: 'call_ct', name: 'grammar', input: 'x' }),
      item({ type: 'computer_call', id: 'cc_1', call_id: 'call_cc', action: { type: 'click' } }),
      item({ type: 'mcp_call', id: 'mcp_1', name: 'search', arguments: '{}', server_label: 's' }),
      item({ type: 'web_search_call', id: 'ws_1', status: 'completed' }),
    ];
    expect(calls(await seen('openai', frames([created, ...hosted, completed])))).toEqual([]);
  });
});

describe('chat completions and mistral: tool calls are reported at the finish reason, and only from a stream that reached it', () => {
  const chunk = (delta: JsonObject, finish: string | null = null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  const fragments = [
    chunk({ role: 'assistant', tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'lookup', arguments: '{"q":' } }] }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: '"a"}' } }] }),
  ];
  const finished = [...fragments, chunk({}, 'tool_calls')];
  const lanes = [['chat completions', 'openai', true], ['mistral', 'mistral', false]] as const;

  describe.each(lanes)('%s', (_lane, provider, chat) => {
    it('control: a finished stream reports the call', async () => {
      expect(calls(await seen(provider, frames(finished), chat))).toEqual(['call:call_1']);
    });

    it('an error chunk after the finish reason still reports the call, and no error', async () => {
      const events = await seen(provider, frames([...finished, { error: { type: 'server_error', message: 'x' } }]), chat);
      expect(calls(events)).toEqual(['call:call_1']);
      expect(events).not.toContain('error');
    });

    it('a transport failure after the finish reason still reports the call, and no error', async () => {
      const events = await seen(provider, frames(finished, false, new Error('reset')), chat);
      expect(calls(events)).toEqual(['call:call_1']);
      expect(events).not.toContain('error');
      expect(events).not.toContain('threw');
    });

    it('invalid JSON after the finish reason still reports the call, and no error', async () => {
      const transport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield `${finished.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('')}data: {not json\n\n`; })() });
      const events = await seen(provider, transport, chat);
      expect(calls(events)).toEqual(['call:call_1']);
      expect(events).not.toContain('error');
    });

    it('an error chunk before the finish reason reports no call', async () => {
      expect(calls(await seen(provider, frames([fragments[0]!, { error: { type: 'server_error', message: 'x' } }, fragments[1]!, chunk({}, 'tool_calls')]), chat))).toEqual([]);
    });

    it('a Mistral-shaped error chunk before the finish reason reports no call', async () => {
      expect(calls(await seen(provider, frames([fragments[0]!, { object: 'error', type: 'server_error', message: 'x' }, fragments[1]!, chunk({}, 'tool_calls')]), chat))).toEqual([]);
    });

    it('a stream cut before the finish reason reports no call', async () => {
      expect(calls(await seen(provider, frames(fragments), chat))).toEqual([]);
    });
  });
});

describe('anthropic: a fallback counts from where it starts, and a message with a block still open reports no call', () => {
  const sse = (events: JsonObject[]): HttpStreamTransport => () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () { yield events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })(),
  });
  async function anthropicSeen(events: JsonObject[]): Promise<string[]> {
    const out: string[] = [];
    try {
      for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport: sse(events) }).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
        out.push(event instanceof ToolCallEvent ? `call:${event.toolCall.id}` : event instanceof ErrorEvent ? 'error' : event instanceof StreamEndEvent ? 'end' : event.constructor.name);
      }
    } catch {
      out.push('threw');
    }
    return out;
  }
  const start: JsonObject = { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
  const delta: JsonObject = { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } };
  const stop: JsonObject = { type: 'message_stop' };
  const toolUse = (index: number, id: string): JsonObject[] => [
    { type: 'content_block_start', index, content_block: { type: 'tool_use', id, name: 'lookup', input: {} } },
    { type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } },
    { type: 'content_block_stop', index },
  ];
  const opens = (index: number, type: string): JsonObject => ({ type: 'content_block_start', index, content_block: type === 'text' ? { type, text: '' } : { type } });
  const closes = (index: number): JsonObject => ({ type: 'content_block_stop', index });

  it('control: calls after a closed fallback are reported, the one before it is not', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), opens(1, 'fallback'), closes(1), ...toolUse(2, 'toolu_b'), delta, stop]))).toEqual(['call:toolu_b']);
  });

  it('a fallback that starts and never stops reports no call', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), opens(1, 'fallback'), ...toolUse(2, 'toolu_b'), delta, stop]))).toEqual([]);
  });

  it('a fallback that stops after message_stop reports no call', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), opens(1, 'fallback'), ...toolUse(2, 'toolu_b'), delta, stop, closes(1)]))).toEqual([]);
  });

  it.each(['text', 'tool_use', 'thinking', 'server_tool_use'])('a %s block still open at message_stop reports no call', async (type) => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_a'), opens(1, type), delta, stop]))).toEqual([]);
  });
});

describe('anthropic: message_stop is terminal; nothing after it adds, changes or takes away a call, text or content', () => {
  const sse = (events: JsonObject[]): HttpStreamTransport => () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () { yield events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })(),
  });
  async function events(list: JsonObject[]): Promise<string[]> {
    const out: string[] = [];
    try {
      for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport: sse(list) }).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
        out.push(event instanceof ToolCallEvent ? `call:${event.toolCall.id}` : event instanceof ErrorEvent ? 'error' : event instanceof StreamEndEvent ? `end:${event.finishReason}` : event instanceof TextDeltaEvent ? `delta:${event.delta}` : event.constructor.name);
      }
    } catch {
      out.push('threw');
    }
    return out;
  }
  const start: JsonObject = { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
  const delta: JsonObject = { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } };
  const stop: JsonObject = { type: 'message_stop' };
  const block = (index: number, content: JsonObject, json?: string): JsonObject[] => [
    { type: 'content_block_start', index, content_block: content },
    ...(json === undefined ? [] : [{ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: json } }]),
    { type: 'content_block_stop', index },
  ];
  const toolUse = (index: number, id: string): JsonObject[] => block(index, { type: 'tool_use', id, name: 'lookup', input: {} }, '{"q":"a"}');
  const before = [start, ...toolUse(0, 'toolu_a'), delta, stop];
  const control = ['StreamStartEvent', 'call:toolu_a', 'end:tool-calls'];

  it('control: the call before message_stop is reported', async () => {
    expect(await events(before)).toEqual(control);
  });

  it('a tool_use started and stopped after message_stop is ignored', async () => {
    expect(await events([...before, ...toolUse(1, 'toolu_late')])).toEqual(control);
  });

  it('a server_tool_use after message_stop is ignored', async () => {
    expect(await events([...before, ...block(1, { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, '{"query":"q"}')])).toEqual(control);
  });

  it('a fallback that starts after message_stop is ignored', async () => {
    expect(await events([...before, ...block(1, { type: 'fallback' })])).toEqual(control);
  });

  it('an error after message_stop is not read: the call and the end, no error', async () => {
    expect(await events([...before, { type: 'error', error: { type: 'overloaded_error', message: 'x' } }])).toEqual(control);
  });

  it('text and a message_delta after message_stop are ignored', async () => {
    expect(await events([...before, { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } }, { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: 'late' } }, { type: 'content_block_stop', index: 1 }, { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 9 } }])).toEqual(control);
  });
});

describe('anthropic: blocks are ordered by arrival, and an index names one block per message', () => {
  const sse = (events: JsonObject[]): HttpStreamTransport => () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () { yield events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })(),
  });
  async function anthropicSeen(events: JsonObject[]): Promise<string[]> {
    const out: string[] = [];
    try {
      for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport: sse(events) }).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
        out.push(event instanceof ToolCallEvent ? `call:${event.toolCall.id}` : event instanceof ErrorEvent ? 'error' : event instanceof StreamEndEvent ? 'end' : event.constructor.name);
      }
    } catch {
      out.push('threw');
    }
    return out;
  }
  const start: JsonObject = { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
  const delta: JsonObject = { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } };
  const stop: JsonObject = { type: 'message_stop' };
  const toolUse = (index: JsonValue | undefined, id: string): JsonObject[] => [
    { type: 'content_block_start', ...(index === undefined ? {} : { index }), content_block: { type: 'tool_use', id, name: 'lookup', input: {} } },
    { type: 'content_block_delta', ...(index === undefined ? {} : { index }), delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } },
    { type: 'content_block_stop', ...(index === undefined ? {} : { index }) },
  ];
  const fallback = (index: JsonValue | undefined): JsonObject[] => [
    { type: 'content_block_start', ...(index === undefined ? {} : { index }), content_block: { type: 'fallback' } },
    { type: 'content_block_stop', ...(index === undefined ? {} : { index }) },
  ];
  const failed = (events: string[]): boolean => calls(events).length === 0 && events.includes('error');

  it('control: in-order indices report the call after the fallback', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), ...fallback(1), ...toolUse(2, 'toolu_b'), delta, stop]))).toEqual(['call:toolu_b']);
  });

  it('a call that arrives before a fallback with a lower index is declined', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(5, 'toolu_hi'), ...fallback(3), ...toolUse(6, 'toolu_b'), delta, stop]))).toEqual(['call:toolu_b']);
  });

  it.each([
    ['a string', '1'],
    ['negative', -1],
    ['fractional', 1.5],
    ['null', null],
  ] as const)('a block whose index is %s fails the stream with no call', async (_label, index) => {
    expect(failed(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), ...fallback(index as JsonValue | undefined), ...toolUse(2, 'toolu_b'), delta, stop]))).toBe(true);
  });

  it('a block with no index is accepted while no other is open: a call after a fallback with none is reported', async () => {
    expect(calls(await anthropicSeen([start, ...toolUse(0, 'toolu_declined'), ...fallback(undefined), ...toolUse(2, 'toolu_b'), delta, stop]))).toEqual(['call:toolu_b']);
  });

  it('a block that reuses the index of an open block fails the stream with no call', async () => {
    const events = [start, { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_a', name: 'lookup', input: {} } }, ...toolUse(0, 'toolu_b'), delta, stop];
    expect(failed(await anthropicSeen(events))).toBe(true);
  });

  it('a block that reuses the index of a closed block fails the stream with no call', async () => {
    expect(failed(await anthropicSeen([start, ...toolUse(0, 'toolu_a'), ...toolUse(0, 'toolu_b'), delta, stop]))).toBe(true);
  });
});

describe.each([['chat completions', 'openai', true], ['mistral', 'mistral', false]] as const)('%s: streamed tool-call fragments are joined under one name per index', (_lane, provider, chat) => {
  const chunk = (delta: JsonObject, finish: string | null = null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  const fragment = (fn: JsonObject, id?: string): JsonObject => chunk({ tool_calls: [{ index: 0, ...(id === undefined ? {} : { id, type: 'function' }), function: fn }] });
  async function calls(events: JsonObject[]): Promise<{ calls: { id: string; name: string; args: JsonValue }[]; errors: number }> {
    const transport = frames([...events, chunk({}, 'tool_calls')]);
    const options = chat
      ? { apiKey: 'k', streamTransport: transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' as const }
      : { apiKey: 'k', streamTransport: transport };
    const out: { calls: { id: string; name: string; args: JsonValue }[]; errors: number } = { calls: [], errors: 0 };
    for await (const event of Prism.text().using(provider, 'm', options).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) out.calls.push({ id: event.toolCall.id, name: event.toolCall.name, args: event.toolCall.parsedArguments() as JsonValue });
      if (event instanceof ErrorEvent) out.errors += 1;
    }
    return out;
  }

  it('a later fragment repeating the same name keeps the joined arguments', async () => {
    expect(await calls([fragment({ name: 'lookup', arguments: '{"q":' }, 'call_1'), fragment({ name: 'lookup', arguments: '"a"}' })])).toEqual({ calls: [{ id: 'call_1', name: 'lookup', args: { q: 'a' } }], errors: 0 });
  });

  it('a nameless fragment inherits the earlier name for its index', async () => {
    expect(await calls([fragment({ name: 'lookup', arguments: '{"q":' }, 'call_1'), fragment({ arguments: '"a"}' })])).toEqual({ calls: [{ id: 'call_1', name: 'lookup', args: { q: 'a' } }], errors: 0 });
  });

  it('a fragment naming a different tool for the same index fails the stream with no call', async () => {
    expect(await calls([fragment({ name: 'lookup', arguments: '{"q":' }, 'call_1'), fragment({ name: 'delete_all', arguments: '"a"}' })])).toEqual({ calls: [], errors: 1 });
  });
});
