import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, Tool, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// A tool call id a provider sends is kept as sent only when it is distinct
// from every other call id of the response and from the ids of the request's
// history it may not use: on Anthropic and OpenAI Responses every call and
// result id (on Responses not a result's whose call only the server holds:
// responses-result-without-its-call.test.ts), on Chat Completions and Mistral an id whose earlier use has not
// its one result directly after its turn (call-ids-used-again.test.ts has the
// others). These providers pair a result with its call by that id. A non-empty id that collides is refused when it is received, with
// duplicate_tool_call_id, stream and non-stream; it is never replaced. On
// OpenAI Responses a call has two ids, its item id and its call_id: each
// collides with both ids of every other call, of the reply and of the history.
// A streamed call is given under its call_id alone.
//
// A history the caller builds that reuses a call id in two turns is refused
// with duplicate_tool_call_id on Anthropic and OpenAI Responses, and nothing is
// sent.
//
// Assertions read only what a response or stream yields and what is sent.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const TOOL = new Tool().as('lookup').for('Look it up').using(() => Promise.resolve('ran'));
const ID: Record<Lane, string> = { anthropic: 'toolu_h1', responses: 'call_h1', chat: 'call_h1', mistral: 'abcDEF123' };
const OTHER: Record<Lane, string> = { anthropic: 'toolu_n2', responses: 'call_n2', chat: 'call_n2', mistral: 'xyzXYZ789' };

const using = (lane: Lane, options: Record<string, unknown>): [string, string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', 'm', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
  : [lane === 'responses' ? 'openai' : lane, 'm', { apiKey: 'k', ...options }]);

/** A reply whose calls carry these ids (on Responses, call_ids; item ids fc_<n> unless given). */
function reply(lane: Lane, ids: string[], itemIds: string[] = ids.map((_id, n) => `fc_${n}`)): JsonObject {
  if (lane === 'anthropic') return { id: 'msg_1', model: 'm', content: [...ids.map((id) => ({ type: 'tool_use', id, name: 'lookup', input: {} })), { type: 'text', text: 'done' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (lane === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [...ids.map((id, n) => ({ type: 'function_call', id: itemIds[n]!, call_id: id, name: 'lookup', arguments: '{}', status: 'completed' })), { type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'done' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: null, tool_calls: ids.map((id) => ({ id, type: 'function', function: { name: 'lookup', arguments: '{}' } })) }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

function frames(lane: Lane, ids: string[], itemIds: string[] = ids.map((_id, n) => `fc_${n}`)): string {
  const data = (events: JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
  const typed = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  if (lane === 'anthropic') return typed([{ type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    ...ids.flatMap((id, n) => [{ type: 'content_block_start', index: n, content_block: { type: 'tool_use', id, name: 'lookup', input: {} } }, { type: 'content_block_delta', index: n, delta: { type: 'input_json_delta', partial_json: '{}' } }, { type: 'content_block_stop', index: n }]),
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' }]);
  if (lane === 'responses') return typed([{ type: 'response.created', response: { model: 'm' } },
    ...ids.map((id, n) => ({ type: 'response.output_item.done', output_index: n, item_id: itemIds[n]!, item: { type: 'function_call', id: itemIds[n]!, call_id: id, name: 'lookup', arguments: '{}' } })),
    { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } }]);
  const chunk = (delta: JsonObject, finish: string | null = null, usage?: JsonObject): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }], ...(usage === undefined ? {} : { usage }) });
  return data([chunk({ role: 'assistant', tool_calls: ids.map((id, n) => ({ index: n, id, type: 'function', function: { name: 'lookup', arguments: '{}' } })) }), chunk({}, 'tool_calls', { prompt_tokens: 1, completion_tokens: 1 })]) + 'data: [DONE]\n\n';
}

/** A history whose call holds `id` so that no new call may: answered on Anthropic and Responses (its item id is fc_h and its call_id `id`), open on Chat Completions and Mistral. */
const history = (lane: Lane, id: string): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [lane === 'responses' ? new ToolCall('fc_h', 'lookup', {}, id) : new ToolCall(id, 'lookup', {})]),
  ...(lane === 'chat' || lane === 'mistral' ? [] : [new ToolResultMessage([lane === 'responses' ? new ToolResult('fc_h', 'lookup', {}, 'r', id) : new ToolResult(id, 'lookup', {}, 'r')])]),
  new UserMessage('again'),
];

async function received(lane: Lane, body: JsonObject, messages: Message[] | null): Promise<{ code: string | null; ids: string[] }> {
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, model, options] = using(lane, { transport });
  const pending = Prism.text().using(provider, model, options).withTools([TOOL]);
  try {
    const response = await (messages === null ? pending.withPrompt('q') : pending.withMessages(messages)).asText();
    return { code: null, ids: response.toolCalls.map((call) => call.resultId ?? call.id) };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, ids: [] };
  }
}

async function streamed(lane: Lane, text: string, messages: Message[] | null): Promise<string[]> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() });
  const [provider, model, options] = using(lane, { streamTransport });
  const pending = Prism.text().using(provider, model, options).withTools([TOOL]);
  const events: string[] = [];
  try {
    for await (const event of (messages === null ? pending.withPrompt('q') : pending.withMessages(messages)).asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) events.push(`call:${event.toolCall.resultId ?? event.toolCall.id}`);
      if (event instanceof ErrorEvent) events.push(`error:${String(event.toObject().code)}`);
    }
  } catch (error) {
    events.push(error instanceof PrismError ? `threw:${error.code}` : 'threw');
  }
  return events;
}

describe.each(LANES)('%s: a call id received that another id already holds', (lane) => {
  const id = ID[lane];

  it('two calls of one response with the same id: refused with duplicate_tool_call_id', async () => {
    expect(await received(lane, reply(lane, [id, id]), null)).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
  });

  it('stream: two calls with the same id yield duplicate_tool_call_id, and no call', async () => {
    const events = await streamed(lane, frames(lane, [id, id]), null);
    expect(events).toContain('error:duplicate_tool_call_id');
    expect(events.filter((event) => event.startsWith('call:'))).toEqual([]);
  });

  it('a call whose id a call or result of the history holds: refused with duplicate_tool_call_id', async () => {
    expect(await received(lane, reply(lane, [id]), history(lane, id))).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
  });

  it('stream: a call whose id the history holds yields duplicate_tool_call_id and no call', async () => {
    const events = await streamed(lane, frames(lane, [id]), history(lane, id));
    expect(events).toContain('error:duplicate_tool_call_id');
    expect(events).not.toContain(`call:${id}`);
  });

  it('control: a call whose id is new is kept as sent, stream and non-stream', async () => {
    expect(await received(lane, reply(lane, [OTHER[lane]]), history(lane, id))).toEqual({ code: null, ids: [OTHER[lane]] });
    expect(await streamed(lane, frames(lane, [OTHER[lane]]), history(lane, id))).toEqual([`call:${OTHER[lane]}`]);
  });
});

const REUSED = "A provider step reuses an id of an earlier step's call, so the step was refused.";
const SHARED = 'A provider step gives two of its calls the same id, so the step was refused.';

/** The refusal's text, thrown (non-stream) or yielded (stream). */
async function refusalText(lane: Lane, way: 'thrown' | 'streamed', ids: string[], itemIds?: string[]): Promise<string | null> {
  const options = way === 'thrown'
    ? { transport: () => Promise.resolve({ status: 200, headers: {}, body: reply(lane, ids, itemIds), rawBody: JSON.stringify(reply(lane, ids, itemIds)) }) }
    : { streamTransport: () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield frames(lane, ids, itemIds); })() }) };
  const [provider, model, config] = using(lane, options);
  const pending = Prism.text().using(provider, model, config).withTools([TOOL]).withMessages(history(lane, ID[lane]));
  let text: string | null = null;
  if (way === 'streamed') {
    for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) if (event instanceof ErrorEvent) text = String(event.toObject().message);
    return text;
  }
  await pending.asText().catch((error: unknown) => { text = error instanceof PrismError ? error.message : `not a PrismError: ${String(error)}`; });
  return text;
}

describe.each(LANES.flatMap((lane) => (['thrown', 'streamed'] as const).map((way) => ({ lane, way }))))('$lane, $way: the refusal says what was repeated', ({ lane, way }) => {
  it('an id an earlier step\'s call holds', async () => {
    expect(await refusalText(lane, way, [ID[lane]])).toBe(REUSED);
  });

  it('an id two calls of the step share', async () => {
    expect(await refusalText(lane, way, [OTHER[lane], OTHER[lane]])).toBe(SHARED);
  });

  it('both at once, one id: the step itself is what is reported', async () => {
    expect(await refusalText(lane, way, [ID[lane], ID[lane]])).toBe(SHARED);
  });

  it('both at once, one call reusing an earlier id and two others sharing one: the step itself is what is reported', async () => {
    expect(await refusalText(lane, way, [ID[lane], OTHER[lane], OTHER[lane]])).toBe(SHARED);
  });
});

describe.each(['thrown'] as const)('responses, %s: the refusal of item ids says the same', (way) => {
  it('an item id an earlier step\'s call holds', async () => {
    expect(await refusalText('responses', way, ['call_n2'], ['fc_h'])).toBe(REUSED);
  });

  it('an item id two calls of the step share', async () => {
    expect(await refusalText('responses', way, ['call_n2', 'call_n3'], ['fc_1', 'fc_1'])).toBe(SHARED);
  });

  it('both at once, a call_id reused from an earlier step and an item id shared: the step itself is what is reported', async () => {
    expect(await refusalText('responses', way, ['call_h1', 'call_n3'], ['fc_1', 'fc_1'])).toBe(SHARED);
  });
});

describe('responses: item ids and call_ids', () => {
  it('a received item id that a history item id holds: refused with duplicate_tool_call_id', async () => {
    expect(await received('responses', reply('responses', ['call_n2'], ['fc_h']), history('responses', 'call_h1'))).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
  });

  it('streamed, the same call is received under its new call_id', async () => {
    expect(await streamed('responses', frames('responses', ['call_n2'], ['fc_h']), history('responses', 'call_h1'))).toEqual(['call:call_n2']);
  });

  it('a received call_id equal to a history item id: refused with duplicate_tool_call_id, whole and streamed', async () => {
    expect(await received('responses', reply('responses', ['fc_h']), history('responses', 'call_h1'))).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
    expect(await streamed('responses', frames('responses', ['fc_h']), history('responses', 'call_h1'))).toEqual(['error:duplicate_tool_call_id']);
  });

  it('a received item id equal to a history call_id: refused with duplicate_tool_call_id', async () => {
    expect(await received('responses', reply('responses', ['call_n2'], ['call_h1']), history('responses', 'call_h1'))).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
  });

  it('one call\'s item id equal to another call\'s call_id, in one reply: refused with duplicate_tool_call_id, in either order', async () => {
    expect(await received('responses', reply('responses', ['call_n2', 'call_n3'], ['fc_1', 'call_n2']), null)).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
    expect(await received('responses', reply('responses', ['call_n2', 'call_n3'], ['call_n3', 'fc_2']), null)).toEqual({ code: 'duplicate_tool_call_id', ids: [] });
  });

  it('control: a server that gives each call one value as both its ids: the calls are given', async () => {
    expect(await received('responses', reply('responses', ['call_n2', 'call_n3'], ['call_n2', 'call_n3']), history('responses', 'call_h1'))).toEqual({ code: null, ids: ['call_n2', 'call_n3'] });
    expect(await streamed('responses', frames('responses', ['call_n2', 'call_n3'], ['call_n2', 'call_n3']), history('responses', 'call_h1'))).toEqual(['call:call_n2', 'call:call_n3']);
  });
});

describe.each(['anthropic', 'responses'] as Lane[])('%s: a history that reuses a call id in two turns', (lane) => {
  const id = ID[lane];
  const pair = (turn: number): Message[] => (lane === 'responses'
    ? [new AssistantMessage('', [new ToolCall(`fc_${turn}`, 'lookup', {}, id)]), new ToolResultMessage([new ToolResult(`fc_${turn}`, 'lookup', {}, 'r', id)])]
    : [new AssistantMessage('', [new ToolCall(id, 'lookup', {})]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r')])]);
  const reused = (): Message[] => [new UserMessage('q'), ...pair(1), new UserMessage('q2'), ...pair(2), new UserMessage('q3')];

  it.each(['text', 'structured', 'stream'] as const)('%s: refused with duplicate_tool_call_id, and nothing is sent', async (way) => {
    let requests = 0;
    const count = (): never => { requests += 1; throw new Error('sent'); };
    const [provider, model, options] = using(lane, { transport: count as unknown as HttpTransport, streamTransport: count as unknown as HttpStreamTransport });
    let code: string | null = null;
    try {
      if (way === 'text') await Prism.text().using(provider, model, options).withTools([TOOL]).withMessages(reused()).asText();
      else if (way === 'structured') await Prism.structured().using(provider, model, options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withTools([TOOL]).withMessages(reused()).asStructured();
      else for await (const event of Prism.text().using(provider, model, options).withTools([TOOL]).withMessages(reused()).asStream() as AsyncIterable<StreamEvent>) { if (event instanceof ErrorEvent) code = String(event.toObject().code); }
    } catch (error) {
      code = error instanceof PrismError ? error.code : `not a PrismError: ${String(error)}`;
    }
    expect({ code, requests }).toEqual({ code: 'duplicate_tool_call_id', requests: 0 });
  });
});

describe('responses: a streamed call keeps its call_id as its id', () => {
  const sentItems = async (call: ToolCall): Promise<JsonObject[]> => {
    let body: JsonObject = {};
    const transport: HttpTransport = (request: HttpRequest) => { body = JSON.parse(String(request.body)) as JsonObject; const sent = reply('responses', []); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
    const [provider, model, options] = using('responses', { transport });
    await Prism.text().using(provider, model, options).withMessages([new UserMessage('q'), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult(call.id, 'lookup', {}, 'r', call.resultId)])]).asText();
    return (body.input as JsonObject[]).filter((item) => item.type === 'function_call' || item.type === 'function_call_output');
  };

  it('the stream gives the call_id as the id and no result id, and its result goes out under the call_id, as the non-stream twin\'s does', async () => {
    const body = reply('responses', ['call_A']);
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
    const [provider, model, options] = using('responses', { transport });
    const twin = (await Prism.text().using(provider, model, options).withPrompt('q').asText()).toolCalls[0]!;
    let streamedCall: ToolCall | null = null;
    const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield frames('responses', ['call_A']); })() });
    const [, , streamOptions] = using('responses', { streamTransport });
    for await (const event of Prism.text().using(provider, model, streamOptions).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) if (event instanceof ToolCallEvent) streamedCall = event.toolCall;
    expect({ id: streamedCall!.id, resultId: streamedCall!.resultId }).toEqual({ id: 'call_A', resultId: null });
    const [call, output] = await sentItems(twin);
    // The streamed call names no item, so its item id is left out; all else is the twin's.
    const { id: itemId, ...withoutItemId } = call!;
    expect(itemId).toBe(twin.id);
    expect(await sentItems(streamedCall!)).toEqual([withoutItemId, output]);
  });

  it('control: a stored call with its call_id as the id and no result id replays as before', async () => {
    expect(await sentItems(new ToolCall('call_A', 'lookup', {}))).toEqual([
      { call_id: 'call_A', type: 'function_call', name: 'lookup', arguments: '{}' },
      { type: 'function_call_output', call_id: 'call_A', output: 'r' },
    ]);
  });
});
