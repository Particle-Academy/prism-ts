import { describe, expect, it } from 'vitest';
import { FinishReason } from '../src/enums.js';
import { AssistantMessage, ErrorEvent, Image, messageFromObject, Prism, PrismError, StreamEndEvent, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent, ToolCall } from '../src/index.js';

// Which calls of a reply reach the app, and under which id: on every format,
// whole and streamed. A reply that could not be sent back as it is stored, or
// that holds a key its reader could take for another field, gives none.
//
// Assertions read only the calls a reply gives and the codes it is refused with.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
type Way = 'whole' | 'stream';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const FORMS = LANES.flatMap((lane) => (['whole', 'stream'] as const).map((way) => ({ lane, way })));
const ID: Record<Lane, string> = { anthropic: 'toolu_1', responses: 'call_1', chat: 'call_1', mistral: 'abcDEF123' };
const USAGE = { input_tokens: 1, output_tokens: 1 };
const CHAT_USAGE = { prompt_tokens: 1, completion_tokens: 1 };

const using = (lane: Lane, options: Record<string, unknown>): [string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
  : [lane === 'responses' ? 'openai' : lane, { apiKey: 'k', ...options }]);

/** One call as the format holds it, its arguments as text. */
const callOf = (lane: Lane, id: string, args = '{}'): JsonObject => {
  if (lane === 'anthropic') return { type: 'tool_use', id, name: 'lookup', input: JSON.parse(args) as JsonValue };
  if (lane === 'responses') return { type: 'function_call', id: `fc_${id}`, call_id: id, name: 'lookup', arguments: args, status: 'completed' };
  return { id, type: 'function', function: { name: 'lookup', arguments: args } };
};

const wholeReply = (lane: Lane, calls: JsonObject[], over: JsonObject = {}): JsonObject => {
  if (lane === 'anthropic') return { id: 'm', model: 'm', content: [...calls, { type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: USAGE, ...over };
  if (lane === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [...calls, { type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: USAGE, ...over };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok', tool_calls: calls }, finish_reason: 'stop' }], usage: CHAT_USAGE, ...over };
};

const streamOf = (lane: Lane, calls: JsonObject[]): JsonObject[] => {
  if (lane === 'anthropic') {
    return [
      { type: 'message_start', message: { id: 'm', model: 'm', usage: USAGE } },
      ...calls.flatMap(({ input, ...block }, index): JsonObject[] => [
        { type: 'content_block_start', index, content_block: { ...block, input: {} } },
        { type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: JSON.stringify(input) } },
        { type: 'content_block_stop', index },
      ]),
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ];
  }
  if (lane === 'responses') return [...calls.map((item, output_index) => ({ type: 'response.output_item.done', output_index, item })), { type: 'response.completed', response: { status: 'completed', usage: USAGE } }];
  const chunk = (delta: JsonObject, finish_reason: string | null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason }] });
  return [chunk({ role: 'assistant', tool_calls: calls.map((call, index) => ({ index, ...call })) }, null), { ...chunk({}, 'tool_calls'), usage: CHAT_USAGE }];
};

interface Received { code: string | null; calls: ToolCall[]; ends: number }

async function whole(lane: Lane, body: JsonObject, messages: Message[] = [new UserMessage('q')], status = 200): Promise<Received> {
  const transport: HttpTransport = () => Promise.resolve({ status, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, options] = using(lane, { transport });
  try {
    return { code: null, calls: [...(await Prism.text().using(provider, 'm', options).withMessages(messages).asText()).toolCalls], ends: 0 };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, calls: [], ends: 0 };
  }
}

async function streamed(lane: Lane, events: JsonObject[], messages: Message[] = [new UserMessage('q')]): Promise<Received> {
  const text = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + (lane === 'chat' || lane === 'mistral' ? 'data: [DONE]\n\n' : '');
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() });
  const [provider, options] = using(lane, { streamTransport });
  const got: Received = { code: null, calls: [], ends: 0 };
  for await (const event of Prism.text().using(provider, 'm', options).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) got.calls.push(event.toolCall);
    if (event instanceof ErrorEvent) got.code = event.code;
    if (event instanceof StreamEndEvent) got.ends += 1;
  }
  return got;
}

const receive = (lane: Lane, way: Way, calls: JsonObject[], messages: Message[] = [new UserMessage('q')]): Promise<Received> => (way === 'whole' ? whole(lane, wholeReply(lane, calls), messages) : streamed(lane, streamOf(lane, calls), messages));
const seen = ({ code, calls }: Received): { code: string | null; ids: string[] } => ({ code, ids: calls.map((call) => call.id) });
const label = ({ lane, way }: { lane: Lane; way: Way }): string => `${lane}, ${way}`;

describe('responses, whole: a call whose item has no usable id', () => {
  it.each([['missing', undefined], ['null', null], ['empty', ''], ['invisible', '\u200b']] as const)('%s: each call is given under its call_id', async (_label, id) => {
    const items = ['call_1', 'call_2'].map((callId) => { const { id: _id, ...item } = callOf('responses', callId); return id === undefined ? item : { id, ...item }; });
    const { code, calls } = await whole('responses', wholeReply('responses', items));
    expect({ code, ids: calls.map((call) => [call.id, call.resultId]) }).toEqual({ code: null, ids: [['call_1', 'call_1'], ['call_2', 'call_2']] });
  });
});

describe('responses: a reply that is not finished', () => {
  const call = callOf('responses', 'call_1', '{"q":"a"}');

  it('cut off by the limit: refused, and no call is given', async () => {
    expect(seen(await whole('responses', wholeReply('responses', [call], { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' } })))).toEqual({ code: 'max_tokens_exceeded', ids: [] });
  });

  it('cut off by a content filter: its text is given with that finish reason, and no call, also one marked completed', async () => {
    const body = wholeReply('responses', [call], { status: 'incomplete', incomplete_details: { reason: 'content_filter' } });
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
    const response = await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').asText();
    expect({ text: response.text, reason: response.finishReason, calls: response.toolCalls.length }).toEqual({ text: 'ok', reason: FinishReason.ContentFilter, calls: 0 });
  });

  it.each(['failed', 'cancelled', 'in_progress', 'queued'])('status %s with a call: refused, and no call is given', async (status) => {
    expect(seen(await whole('responses', wholeReply('responses', [call], { status })))).toEqual({ code: 'provider_response_error', ids: [] });
  });

  it('control: completed, or with no status: the call is given', async () => {
    expect(seen(await whole('responses', wholeReply('responses', [call])))).toEqual({ code: null, ids: ['fc_call_1'] });
    const { status: _status, ...noStatus } = wholeReply('responses', [call]);
    expect(seen(await whole('responses', noStatus))).toEqual({ code: null, ids: ['fc_call_1'] });
  });

  it('a call marked incomplete in a completed response: refused, and the one beside it is not given either', async () => {
    const calls = [{ ...call, status: 'incomplete' }, callOf('responses', 'call_2')];
    expect(seen(await whole('responses', wholeReply('responses', calls)))).toEqual({ code: 'provider_response_error', ids: [] });
    expect(seen(await streamed('responses', streamOf('responses', calls)))).toEqual({ code: 'stream_decode_error', ids: [] });
  });
});

describe('responses, stream: which call an item belongs to', () => {
  const added = (item: JsonObject, output_index = 0): JsonObject => ({ type: 'response.output_item.added', output_index, item: { ...item, arguments: '', status: 'in_progress' } });
  const done = (item: JsonObject, output_index = 0): JsonObject => ({ type: 'response.output_item.done', output_index, item });
  const completed = (output?: JsonObject[]): JsonObject => ({ type: 'response.completed', response: { status: 'completed', usage: USAGE, ...(output === undefined ? {} : { output }) } });

  it('a finished item without the call_id its opened item gave: the call keeps that call_id', async () => {
    const { call_id: _callId, ...finished } = callOf('responses', 'call_1');
    expect(seen(await streamed('responses', [added(callOf('responses', 'call_1')), done(finished), completed()]))).toEqual({ code: null, ids: ['call_1'] });
  });

  it('many calls at one place in the output: each is given once, in order', async () => {
    const calls = Array.from({ length: 300 }, (_, n) => callOf('responses', `call_${n}`));
    expect(seen(await streamed('responses', [...calls.map((call) => added(call)), ...calls.map((call) => done(call)), completed(calls)]))).toEqual({ code: null, ids: calls.map((call) => call.call_id) });
  });

  it('many calls under one item id: each is given once, under its own call_id', async () => {
    const calls = Array.from({ length: 300 }, (_, n) => ({ ...callOf('responses', `call_${n}`), id: 'fc' }) as JsonObject);
    expect(seen(await streamed('responses', [...calls.map(added), ...calls.map(done), completed(calls)]))).toEqual({ code: null, ids: calls.map((call) => call.call_id) });
  });

  it('one call_id under two names is not one call: the stream fails', async () => {
    const call = callOf('responses', 'call_1');
    expect(seen(await streamed('responses', [added({ ...call, name: 'other' }), done(call), completed()]))).toEqual({ code: 'stream_decode_error', ids: [] });
  });
});

describe('a reply that could not be sent back', () => {
  it.each(FORMS.map((form) => ({ ...form, title: label(form) })))('$title: a call id that is not well-formed text: refused, and no call is given', async ({ lane, way }) => {
    const call = lane === 'responses' ? { ...callOf(lane, 'x\ud800'), id: 'fc_1' } : callOf(lane, 'x\ud800');
    expect(seen(await receive(lane, way, [call, callOf(lane, ID[lane])]))).toEqual({ code: 'invalid_tool_call_id', ids: [] });
  });

  const LATER: JsonObject = { type: 'later_kind', id: 'l1', name: 'lookup' };
  it('anthropic, whole: a block of a kind not known here that holds an id and a name: refused, with a call beside it or without', async () => {
    expect(seen(await whole('anthropic', wholeReply('anthropic', [LATER, callOf('anthropic', ID.anthropic)])))).toEqual({ code: 'unreplayable_stored_content', ids: [] });
    expect(seen(await whole('anthropic', wholeReply('anthropic', [LATER])))).toEqual({ code: 'unreplayable_stored_content', ids: [] });
  });

  it('control: a block of a kind not known here that holds only text is kept', async () => {
    expect(seen(await whole('anthropic', wholeReply('anthropic', [{ type: 'later_kind', text: 'x' }, callOf('anthropic', ID.anthropic)])))).toEqual({ code: null, ids: [ID.anthropic] });
  });

  it('responses, whole: a message of another role than the assistant\'s: refused', async () => {
    expect(seen(await whole('responses', wholeReply('responses', [callOf('responses', 'call_1'), { type: 'message', role: 'user', content: [] }])))).toEqual({ code: 'unreplayable_stored_content', ids: [] });
  });
});

describe.each(FORMS.map((form) => ({ ...form, title: label(form) })))('$title: the keys of a call', ({ lane, way }) => {
  const refused = { code: way === 'whole' ? 'provider_response_error' : 'stream_decode_error', ids: [] };
  const given = async (call: JsonObject): Promise<{ code: string | null; ids: string[] }> => seen(await receive(lane, way, [call]));
  const own = callOf(lane, ID[lane]);
  const called = { code: null, ids: [lane === 'responses' && way === 'whole' ? `fc_${ID[lane]}` : ID[lane]] };
  const renamed = (object: JsonObject, from: string, to: string): JsonObject => Object.fromEntries(Object.entries(object).map(([key, value]) => [key === from ? to : key, value]));

  it('one outside ASCII beside all fields: refused', async () => {
    expect(await given({ ...own, größe: 1 })).toEqual(refused);
  });

  it.each(['ID', 'i_d', ' id'])('%j in place of the id: refused', async (key) => {
    expect(await given(renamed(own, 'id', key))).toEqual(refused);
  });

  it('a name under another spelling: refused', async () => {
    const call = lane === 'chat' || lane === 'mistral' ? { ...own, function: renamed(own.function as JsonObject, 'name', 'Name') } : renamed(own, 'name', 'Name');
    expect(await given(call)).toEqual(refused);
  });

  it('any other key beside the fields: the call is given', async () => {
    expect(await given({ ...own, extra_note: 'x', 'x-trace': { größe: 1 } })).toEqual(called);
  });

  it('a key outside ASCII in the arguments is the tool\'s own: the call is given with it', async () => {
    const got = await receive(lane, way, [callOf(lane, ID[lane], '{"größe":3}')]);
    expect(seen(got)).toEqual(called);
    expect(got.calls[0]!.parsedArguments()).toEqual({ größe: 3 });
  });
});

// A value that is not text, where text belongs. An object with a key `toString` cannot be turned into text at all.
const NOT_TEXT: [string, JsonValue][] = [['a list', ['x']], ['an object', { a: 1 }], ['an object with a key toString', { toString: 1 }], ['a list of such objects', [{ toString: 1 }]], ['a number', 5], ['null', null]];
const isOdd = (value: JsonValue): boolean => typeof value === 'object' && value !== null;

describe.each(FORMS.map((form) => ({ ...form, title: label(form) })))('$title: a field of a call that is not text', ({ lane, way }) => {
  const own = callOf(lane, ID[lane]);
  const inFunction = lane === 'chat' || lane === 'mistral';

  it.each(NOT_TEXT)('its type is %s: a list or an object is refused, and nothing fails without a name', async (_label, value) => {
    const { code, calls } = await receive(lane, way, [{ ...own, type: value }]);
    if (isOdd(value)) expect({ code, calls: calls.length }).toEqual({ code: way === 'whole' ? 'provider_response_error' : 'stream_decode_error', calls: 0 });
    // The chat formats have one kind of call, so its type says nothing.
    else expect(calls).toHaveLength(inFunction ? 1 : 0);
  });

  it.each(NOT_TEXT)('its id is %s: the call has an id that is text, or a chat-format stream fails', async (_label, value) => {
    const { code, calls } = await receive(lane, way, [{ ...own, id: value }]);
    // There the id also says which call a piece is for.
    if (inFunction && way === 'stream' && value !== null) { expect({ code, calls }).toEqual({ code: 'stream_decode_error', calls: [] }); return; }
    expect({ code, calls: calls.length }).toEqual({ code: null, calls: 1 });
    expect(calls[0]!.id).toMatch(/^[A-Za-z0-9_]+$/);
  });

  it.each(NOT_TEXT)('its name is %s: refused', async (_label, value) => {
    expect(seen(await receive(lane, way, [inFunction ? { ...own, function: { ...(own.function as JsonObject), name: value } } : { ...own, name: value }]))).toEqual({ code: 'invalid_tool_call_id', ids: [] });
  });
});

describe.each(['whole', 'stream'] as const)('responses, %s: a call_id that is not text', (way) => {
  it.each(NOT_TEXT)('%s: the call goes under its item id', async (_label, value) => {
    expect(seen(await receive('responses', way, [{ ...callOf('responses', 'call_1'), call_id: value }]))).toEqual({ code: null, ids: ['fc_call_1'] });
  });

  it.each(NOT_TEXT)('%s: stored and sent back, the call and its result go out under that same id', async (_label, value) => {
    const [call] = (await receive('responses', way, [{ ...callOf('responses', 'call_1'), call_id: value }])).calls;
    const turn = [new AssistantMessage('ok', [call!]), new ToolResultMessage([new ToolResult(call!.id, call!.name, {}, 'r', call!.resultId)])];
    const stored = turn.map((message) => messageFromObject(JSON.parse(JSON.stringify(message.toObject())) as JsonObject));
    let input: JsonObject[] = [];
    const body = wholeReply('responses', []);
    const transport: HttpTransport = (request) => { input = (JSON.parse(String(request.body)) as { input: JsonObject[] }).input; return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
    await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withMessages([new UserMessage('q'), ...stored, new UserMessage('go on')]).asText();
    expect(input.filter((item) => item.type === 'function_call' || item.type === 'function_call_output').map((item) => [item.type, item.call_id])).toEqual([['function_call', 'fc_call_1'], ['function_call_output', 'fc_call_1']]);
  });
});

describe('responses, stream: an event that names its item or its part with something else than text or a number', () => {
  it.each(['item_id', 'content_index'])('%s: a list or an object: the stream fails, and no call is given', async (field) => {
    for (const [, value] of NOT_TEXT.filter(([, odd]) => isOdd(odd))) {
      const event: JsonObject = { type: 'response.refusal.delta', item_id: 'msg_1', content_index: 0, delta: 'no', [field]: value };
      expect(seen(await streamed('responses', [event, ...streamOf('responses', [callOf('responses', 'call_1')])]))).toEqual({ code: 'stream_decode_error', ids: [] });
    }
  });
});

describe.each(FORMS.map((form) => ({ ...form, title: label(form) })))('$title: around a healthy reply', ({ lane, way }) => {
  it.each([['an empty user message', new UserMessage('')], ['a user message that is only an image', new UserMessage('', [Image.fromUrl('https://img.example.test/a.png')])]])('after %s: the call is given', async (_label, message) => {
    const { code, calls } = await receive(lane, way, [callOf(lane, ID[lane])], [message]);
    expect({ code, calls: calls.length }).toEqual({ code: null, calls: 1 });
  });
});

it.each(LANES)('%s: an error answer whose message is not text: a named error', async (lane) => {
  for (const [, message] of NOT_TEXT) expect((await whole(lane, { error: { type: 'x', message } }, undefined, 400)).code).toBe('provider_response_error');
});

describe('the pieces of a streamed call', () => {
  it('anthropic: input under another spelling: the stream fails, and no call is given', async () => {
    const events = streamOf('anthropic', [callOf('anthropic', ID.anthropic, '{"q":1}')]);
    events[2] = { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partialJson: '{"q":1}' } };
    expect(seen(await streamed('anthropic', events))).toEqual({ code: 'stream_decode_error', ids: [] });
  });

  it('responses: arguments under another spelling: the stream fails, and no call is given', async () => {
    const [done, end] = streamOf('responses', [callOf('responses', 'call_1')]);
    expect(seen(await streamed('responses', [{ type: 'response.function_call_arguments.done', item_id: 'fc_call_1', output_index: 0, Arguments: '{"q":1}' }, done!, end!]))).toEqual({ code: 'stream_decode_error', ids: [] });
  });

  it.each(['chat', 'mistral'] as const)('%s: calls under another spelling: the stream fails, and no call is given', async (lane) => {
    const events = streamOf(lane, []);
    events[0] = { id: 'c', model: 'm', choices: [{ index: 0, delta: { role: 'assistant', toolCalls: [{ index: 0, ...callOf(lane, ID[lane]) }] }, finish_reason: null }] };
    expect(seen(await streamed(lane, events))).toEqual({ code: 'stream_decode_error', ids: [] });
  });
});

describe('a server that numbers its call ids anew in every reply', () => {
  // The app: three turns, each with a call under the same id, its result stored before the next.
  const turns = async (lane: Lane, way: Way): Promise<{ codes: (string | null)[]; ran: JsonObject[] }> => {
    const messages: Message[] = [new UserMessage('q')];
    const got: { codes: (string | null)[]; ran: JsonObject[] } = { codes: [], ran: [] };
    for (const n of [1, 2, 3]) {
      const { code, calls } = await receive(lane, way, [callOf(lane, ID[lane], `{"turn":${n}}`)], messages);
      got.codes.push(code);
      if (code !== null) break;
      for (const call of calls) got.ran.push(call.parsedArguments());
      messages.push(new AssistantMessage('', calls), new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, 'done', call.resultId))), new UserMessage('go on'));
    }
    return got;
  };

  it.each((['chat', 'mistral'] as const).flatMap((lane) => (['whole', 'stream'] as const).map((way) => ({ lane, way, title: label({ lane, way }) }))))('$title: each earlier call has its result, so the conversation goes on', async ({ lane, way }) => {
    expect(await turns(lane, way)).toEqual({ codes: [null, null, null], ran: [{ turn: 1 }, { turn: 2 }, { turn: 3 }] });
  });

  it.each(['whole', 'stream'] as const)('responses, %s: the second reply with a call is refused', async (way) => {
    expect(await turns('responses', way)).toEqual({ codes: [null, 'duplicate_tool_call_id'], ran: [{ turn: 1 }] });
  });
});

it('a stored conversation still goes on: an earlier turn\'s calls do not hold back a new one', async () => {
  const messages = [new UserMessage('q'), new AssistantMessage('hello'), new UserMessage('next')];
  expect(seen(await streamed('responses', streamOf('responses', [callOf('responses', 'call_1')]), messages))).toEqual({ code: null, ids: ['call_1'] });
});
