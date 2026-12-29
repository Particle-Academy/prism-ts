import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StreamEndEvent, StringSchema, Tool, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// A call that arrives without an id. On Anthropic it is given one, and the same
// id is what the app gets, stores and sends back. On OpenAI Responses a call
// with an empty call_id, or with neither a call_id nor an item id, is refused
// when it arrives, and the app gets no call. (Should a real server leave the
// call_id empty and give an item id, using the item id is the first thing to
// look at.) A stored call without an id goes back as it is, with its result.
// On OpenAI Responses an answered one with an empty id is refused, and the
// conversation goes on once that call and its result are removed. Assertions
// read the calls and errors the app gets, and the bytes of the next request.

const WAYS = ['whole', 'streamed', 'structured'] as const;
type Way = typeof WAYS[number];
const SCHEMA = new ObjectSchema('s', 's', [new StringSchema('a', 'a')], { requiredFields: ['a'] });
const TOOL = new Tool().as('lookup').for('Looks up').using(() => 'ran');
const sse = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');

function anthropic(calls: JsonObject[], way: Way): JsonObject | string {
  if (way !== 'streamed') return { id: 'msg', model: 'm', content: [...calls.map((call) => ({ type: 'tool_use', name: 'lookup', input: { q: 'a' }, ...call })), { type: 'text', text: '{"a":"b"}' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  return sse([{ type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    ...calls.flatMap((call, index): JsonObject[] => [{ type: 'content_block_start', index, content_block: { type: 'tool_use', name: 'lookup', input: {}, ...call } }, { type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } }, { type: 'content_block_stop', index }]),
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' }]);
}

function responses(calls: JsonObject[], way: Way): JsonObject | string {
  const items = calls.map((call) => ({ type: 'function_call', name: 'lookup', arguments: '{"q":"a"}', status: 'completed', ...call }));
  if (way !== 'streamed') return { id: 'r', model: 'm', status: 'completed', output: [...items, { type: 'message', status: 'completed', content: [{ type: 'output_text', text: '{"a":"b"}' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return sse([{ type: 'response.created', response: { model: 'm' } }, ...items.map((item, at) => ({ type: 'response.output_item.done', output_index: at, item })), { type: 'response.completed', response: { status: 'completed', output: items, usage: { input_tokens: 1, output_tokens: 1 } } }]);
}

interface Seen { calls: ToolCall[]; errors: string[]; content: JsonObject }

async function receive(provider: 'anthropic' | 'openai', way: Way, reply: JsonObject | string): Promise<Seen> {
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply as JsonObject, rawBody: JSON.stringify(reply) });
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield reply as string; })() });
  const options = { apiKey: 'k', transport, streamTransport };
  const pending = Prism.text().using(provider, 'm', options).withTools([TOOL]).withMessages([new UserMessage('q')]);
  const seen: Seen = { calls: [], errors: [], content: {} };
  if (way === 'streamed') {
    for await (const event of pending.asStream()) {
      if (event instanceof ToolCallEvent) seen.calls.push(event.toolCall);
      if (event instanceof ErrorEvent) seen.errors.push(event.code);
      if (event instanceof StreamEndEvent) seen.content = { ...event.additionalContent };
    }
    return seen;
  }
  try {
    const response = way === 'structured' ? await Prism.structured().using(provider, 'm', options).withSchema(SCHEMA).withTools([TOOL]).withMessages([new UserMessage('q')]).asStructured() : await pending.asText();
    return { calls: [...response.toolCalls], errors: [], content: { ...response.additionalContent } };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { calls: [], errors: [error.code], content: {} };
  }
}

const NO_ID: [string, JsonObject][] = [['no id', {}], ['a null id', { id: null }], ['an empty id', { id: '' }], ['an invisible id', { id: '\u200b' }]];

describe.each(WAYS)('anthropic, %s', (way) => {
  it.each(NO_ID)('two calls with %s are given two ids', async (_label, id) => {
    const { calls, errors } = await receive('anthropic', way, anthropic([id, id], way));
    expect(errors).toEqual([]);
    expect(calls).toHaveLength(2);
    expect(new Set(calls.map((call) => call.id)).size).toBe(2);
    for (const call of calls) expect(call.id).toMatch(/^[\w-]{8,}$/);
  });

  it('control: a call with an id keeps it', async () => {
    expect((await receive('anthropic', way, anthropic([{ id: 'toolu_1' }], way))).calls.map((call) => call.id)).toEqual(['toolu_1']);
  });
});

/** The next request, from what was stored: its calls and results by their pairing id, or the refusal. */
async function next(provider: 'anthropic' | 'openai', messages: readonly Message[]): Promise<{ code: string | null; requests: number; calls: unknown[]; results: unknown[]; raw: string }> {
  let raw = '';
  let requests = 0;
  const reply = (provider === 'anthropic' ? anthropic([], 'whole') : responses([], 'whole')) as JsonObject;
  const transport: HttpTransport = (request) => { requests += 1; raw = String(request.body); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  let code: string | null = null;
  try {
    await Prism.text().using(provider, 'm', { apiKey: 'k', transport }).withTools([TOOL]).withMessages([...messages, new UserMessage('next')]).asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  const body = (raw === '' ? {} : JSON.parse(raw)) as JsonObject;
  if (provider === 'openai') {
    const items = (body.input ?? []) as JsonObject[];
    return { code, requests, raw, calls: items.filter((item) => item.type === 'function_call').map((item) => item.call_id), results: items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id) };
  }
  const blocks = ((body.messages ?? []) as JsonObject[]).flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : []));
  return { code, requests, raw, calls: blocks.filter((block) => block.type === 'tool_use').map((block) => block.id), results: blocks.filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id) };
}

/** What an app stores for a reply, read back from its record, with a result for each call. */
function stored(calls: readonly ToolCall[], content: JsonObject = {}): Message[] {
  const turn = AssistantMessage.fromObject(JSON.parse(JSON.stringify(new AssistantMessage('hi', calls, content).toObject())) as JsonObject);
  return [new UserMessage('q'), turn, new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, 'ran', call.resultId)))];
}

describe.each(WAYS)('anthropic, %s: the next request', (way) => {
  it.each(NO_ID)('two calls that came with %s go back, each with its result, under the ids the app was given', async (_label, id) => {
    const { calls, content } = await receive('anthropic', way, anthropic([id, { id: 'toolu_1' }, id], way));
    const ids = calls.map((call) => call.id);
    expect(ids).toHaveLength(3);
    expect(ids[1]).toBe('toolu_1');
    const sent = await next('anthropic', stored(calls, content));
    expect({ code: sent.code, calls: sent.calls, results: sent.results }).toEqual({ code: null, calls: ids, results: ids });
  });
});

it.each(NO_ID)('anthropic, whole: after a switch of models, a call that came with %s is stored and goes back under the id the app was given', async (_label, id) => {
  const reply = anthropic([id], 'whole') as JsonObject;
  const { calls, content } = await receive('anthropic', 'whole', { ...reply, content: [{ type: 'fallback', from: { model: 'a' }, to: { model: 'm' } }, ...(reply.content as JsonObject[])] });
  const ids = calls.map((call) => call.id);
  expect(ids).toHaveLength(1);
  expect((content.content_blocks as JsonObject[]).filter((block) => block.type === 'tool_use').map((block) => block.id)).toEqual(ids);
  const sent = await next('anthropic', stored(calls, content));
  expect({ code: sent.code, calls: sent.calls, results: sent.results }).toEqual({ code: null, calls: ids, results: ids });
});

describe.each(WAYS)('responses, %s', (way) => {
  it.each([
    ['neither a call_id nor an id', {}],
    ['a null call_id and no id', { call_id: null }],
    ['an empty call_id and no id', { call_id: '' }],
    ['an empty call_id and an id', { call_id: '', id: 'fc_2' }],
    ['an invisible call_id and an id', { call_id: '\u200b', id: 'fc_2' }],
    ['an empty call_id and an empty id', { call_id: '', id: '' }],
    ['an invisible call_id and no id', { call_id: '\u200b' }],
  ] as [string, JsonObject][])('a call with %s is refused, and the app gets no call', async (_label, ids) => {
    for (const calls of [[ids], [{ id: 'fc_1', call_id: 'call_1' }, ids]]) {
      const seen = await receive('openai', way, responses(calls, way));
      expect({ calls: seen.calls.length, errors: seen.errors }).toEqual({ calls: 0, errors: ['invalid_tool_call_id'] });
    }
  });

  it.each([
    ['a call_id and an id', { id: 'fc_1', call_id: 'call_1' }, 'call_1'],
    ['a call_id and no id', { call_id: 'call_1' }, 'call_1'],
    ['an id and no call_id', { id: 'fc_1' }, 'fc_1'],
  ] as [string, JsonObject, string][])('control: a call with %s is given to the app and goes back with its result', async (_label, ids, sentAs) => {
    const { calls, errors } = await receive('openai', way, responses([ids], way));
    expect({ calls: calls.length, errors }).toEqual({ calls: 1, errors: [] });
    const sent = await next('openai', stored(calls));
    expect({ code: sent.code, calls: sent.calls, results: sent.results }).toEqual({ code: null, calls: [sentAs], results: [sentAs] });
  });
});

describe.each(['anthropic', 'openai'] as const)('%s: a stored call without an id', (provider) => {
  const kept = (): ToolCall => new ToolCall('kept_1', 'lookup', { q: 'kept' }, provider === 'openai' ? 'kept_1' : null);
  const old = (id: string): ToolCall => new ToolCall(id, 'lookup', { q: 'gone' }, null);

  it.each([['an empty id', ''], ['an invisible id', '\u200b']])('with %s goes back under it with its result; an empty one is refused on OpenAI Responses, and nothing is sent', async (_label, id) => {
    const sent = await next(provider, stored([old(id), kept()]));
    expect({ code: sent.code, requests: sent.requests, calls: sent.calls, results: sent.results }).toEqual(provider === 'openai' && id === ''
      ? { code: 'unresolved_tool_result', requests: 0, calls: [], results: [] }
      : { code: null, requests: 1, calls: [id, 'kept_1'], results: [id, 'kept_1'] });
  });

  it('the conversation goes on once that call and its result are removed', async () => {
    const calls = [old(''), kept()];
    const sent = await next(provider, stored(calls.filter((call) => call.id !== '')));
    expect({ code: sent.code, requests: sent.requests, calls: sent.calls, results: sent.results }).toEqual({ code: null, requests: 1, calls: ['kept_1'], results: ['kept_1'] });
    expect(sent.raw).not.toContain('gone');
  });
});

describe('responses: a stored call that came with an empty call_id and an item id', () => {
  const call = (resultId: string | null): ToolCall => new ToolCall('fc_1', 'lookup', { q: 'gone' }, resultId);

  it('stored with its item id alone, goes on under that id', async () => {
    const sent = await next('openai', stored([call(null)]));
    expect({ code: sent.code, requests: sent.requests, calls: sent.calls, results: sent.results }).toEqual({ code: null, requests: 1, calls: ['fc_1'], results: ['fc_1'] });
  });

  it('stored with the empty call_id is refused, and goes on once the call and its result are removed', async () => {
    const kept = new ToolCall('fc_2', 'lookup', { q: 'kept' }, 'call_2');
    const refused = await next('openai', stored([call(''), kept]));
    expect({ code: refused.code, requests: refused.requests }).toEqual({ code: 'invalid_tool_call_id', requests: 0 });
    const sent = await next('openai', stored([kept]));
    expect({ code: sent.code, requests: sent.requests, calls: sent.calls, results: sent.results }).toEqual({ code: null, requests: 1, calls: ['call_2'], results: ['call_2'] });
    expect(sent.raw).not.toContain('gone');
  });
});
