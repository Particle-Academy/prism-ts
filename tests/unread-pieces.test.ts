import { describe, expect, it } from 'vitest';
import { FinishReason } from '../src/enums.js';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, ToolCallEvent, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, JsonValue, StreamEvent, ToolCall } from '../src/index.js';

// A reply that holds something this package cannot read where a call, its
// arguments, its words or its status belong: it is refused, and never read as
// if that were not there. A reply that was cut off gives its words and no call.
//
// Assertions read only the calls and the words a reply gives, and its code.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const CHATS = ['chat', 'mistral'] as const;
const USAGE = { input_tokens: 1, output_tokens: 1 };
const CHAT_USAGE = { prompt_tokens: 1, completion_tokens: 1 };
const ID = 'abcDEF123';

interface Received { code: string | null; calls: ToolCall[]; text: string; reason: FinishReason | null }

const using = (lane: Lane, options: Record<string, unknown>): [string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
  : [lane === 'responses' ? 'openai' : lane, { apiKey: 'k', ...options }]);

async function whole(lane: Lane, body: JsonObject): Promise<Received> {
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, options] = using(lane, { transport });
  try {
    const { toolCalls, text, finishReason } = await Prism.text().using(provider, 'm', options).withMessages([new UserMessage('q')]).asText();
    return { code: null, calls: [...toolCalls], text, reason: finishReason };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, calls: [], text: '', reason: null };
  }
}

async function streamed(lane: Lane, events: readonly JsonValue[]): Promise<Received> {
  const text = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + (lane === 'chat' || lane === 'mistral' ? 'data: [DONE]\n\n' : '');
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() });
  const [provider, options] = using(lane, { streamTransport });
  const got: Received = { code: null, calls: [], text: '', reason: null };
  for await (const event of Prism.text().using(provider, 'm', options).withMessages([new UserMessage('q')]).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) got.calls.push(event.toolCall);
    if (event instanceof ErrorEvent) got.code = event.code;
    if (event instanceof StreamEndEvent) got.reason = event.finishReason;
  }
  return got;
}

/** What the app gets: the code, and each call's arguments as its tool would get them. */
const seen = ({ code, calls }: Received): { code: string | null; args: JsonObject[] } => ({ code, args: calls.map((call) => call.parsedArguments()) });
const FAILED = { code: 'stream_decode_error', args: [] };
const REFUSED = { code: 'provider_response_error', args: [] };
const CUT_SHORT = { code: 'incomplete_stream', args: [] };
const NOTHING = { code: null, args: [] };
const GIVEN = { code: null, args: [{ q: 1 }] };

const chunk = (choices: JsonValue, over: JsonObject = {}): JsonObject => ({ id: 'c', model: 'm', choices, ...over });
const choice = (delta: JsonValue, over: JsonObject = {}): JsonObject => ({ index: 0, delta, finish_reason: null, ...over });
const opening = chunk([choice({ tool_calls: [{ index: 0, id: ID, type: 'function', function: { name: 'pay', arguments: '' } }] })]);
const piece = (args: string, index = 0): JsonObject => ({ index, function: { arguments: args } });
const finish = chunk([choice({}, { finish_reason: 'tool_calls' })], { usage: CHAT_USAGE });
const ARGS = '{"q":1}';

describe.each(CHATS)('%s, stream: a chunk that may hold a piece of a call', (lane) => {
  it.each<[string, JsonObject]>([
    ['its calls are an object', chunk([choice({ tool_calls: { 0: piece(ARGS) } })])],
    ['its calls are a text', chunk([choice({ tool_calls: ARGS })])],
    ...[5, true, false].map((calls): [string, JsonObject] => [`its calls are ${calls}`, chunk([choice({ tool_calls: calls })])]),
    ['a piece is a text', chunk([choice({ tool_calls: [ARGS] })])],
    ['a piece is null', chunk([choice({ tool_calls: [null] })])],
    ['the function is a text', chunk([choice({ tool_calls: [{ index: 0, function: ARGS }] })])],
    ['the function is a list', chunk([choice({ tool_calls: [{ index: 0, function: [ARGS] }] })])],
    ['the delta is a text', chunk([choice(ARGS)])],
    ['the delta is a list that holds something', chunk([choice([{ tool_calls: [piece(ARGS)] }])])],
    ['the delta has another spelling', chunk([{ index: 0, Delta: { tool_calls: [piece(ARGS)] }, finish_reason: null }])],
    ['the choices have another spelling', { id: 'c', model: 'm', Choices: [choice({ tool_calls: [piece(ARGS)] })] }],
    ...[{ 0: choice({ tool_calls: [piece(ARGS)] }) }, ARGS, 5, true, false].map((choices): [string, JsonObject] => [`its choices are ${JSON.stringify(choices)}`, chunk(choices)]),
    ['two choices have index 0', chunk([choice({}), choice({ tool_calls: [piece(ARGS)] })])],
    ['two choices have no index', chunk([{ delta: {} }, { delta: { tool_calls: [piece(ARGS)] } }])],
    ['one choice has index 0, and one has none', chunk([choice({}), { delta: { tool_calls: [piece(ARGS)] } }])],
    ['one choice has index 0, and one has an index that is null', chunk([choice({}), choice({ tool_calls: [piece(ARGS)] }, { index: null })])],
  ])('%s: the stream fails, and no call is given', async (_label, event) => {
    expect(seen(await streamed(lane, [opening, event, finish]))).toEqual(FAILED);
  });

  it.each<[string, JsonObject]>([
    ['calls that are null', chunk([choice({ tool_calls: null })])],
    ['an empty list of calls', chunk([choice({ tool_calls: [] })])],
    ['calls that are an empty object', chunk([choice({ tool_calls: {} })])],
    ['calls that are an empty text', chunk([choice({ tool_calls: '' })])],
    ['a delta that is null', chunk([choice(null)])],
    ['no delta', chunk([{ index: 0, finish_reason: null }])],
    ['a delta that is an empty list', chunk([choice([])])],
    ['a function that is null', chunk([choice({ tool_calls: [{ index: 0, function: null }] })])],
    ['no choice', chunk([])],
    ['choices that are null', chunk(null)],
    ['choices that are an empty object', chunk({})],
    ['choices that are an empty text', chunk('')],
    ['a further key outside ASCII beside the choices', chunk([choice({})], { größe: 1 })],
  ])('%s say nothing: the call is given', async (_label, event) => {
    expect(seen(await streamed(lane, [opening, event, chunk([choice({ tool_calls: [piece(ARGS)] })]), finish]))).toEqual(GIVEN);
  });

  it.each<[string, (delta: JsonObject) => JsonObject]>([
    ['no index', (delta) => ({ delta, finish_reason: null })],
    ['an index that is null', (delta) => ({ index: null, delta, finish_reason: null })],
  ])('a choice with %s is read', async (_label, made) => {
    expect(seen(await streamed(lane, [opening, chunk([made({ tool_calls: [piece(ARGS)] })]), finish]))).toEqual(GIVEN);
  });

  const BAD = ['0', '1', '', true, false, 0.5, [], [0], {}, { 0: 0 }] as JsonValue[];

  it.each(BAD)('a choice whose index is %j, alone in its chunk: the stream fails, and no call is given', async (index) => {
    expect(seen(await streamed(lane, [opening, chunk([choice({ tool_calls: [piece(ARGS)] }, { index })]), finish]))).toEqual(FAILED);
  });

  it.each(BAD)('a choice whose index is %j, beside a good one: the stream fails, and no call is given', async (index) => {
    const [good, bad] = [choice({ tool_calls: [piece(ARGS)] }), choice({}, { index })];
    for (const choices of [[good, bad], [bad, good]]) expect(seen(await streamed(lane, [opening, chunk(choices), finish]))).toEqual(FAILED);
  });

  it.each([null, ARGS, '', 5, true, false, [], [choice({})]] as JsonValue[])('a choice that is %j, alone and beside a good one: the stream fails, and no call is given', async (bad) => {
    const good = choice({ tool_calls: [piece(ARGS)] });
    for (const choices of [[bad], [good, bad], [bad, good]]) expect(seen(await streamed(lane, [opening, chunk(choices), chunk([good]), finish]))).toEqual(FAILED);
  });

  it.each([1, 7, -1])('the pieces of the choice with index %d never join the call: before it in its chunk, after it, or alone', async (index) => {
    const own = choice({ tool_calls: [piece(ARGS)] });
    const other = choice({ tool_calls: [piece('{"q":9999}')] }, { index });
    for (const events of [[chunk([other, own])], [chunk([own, other])], [chunk([other]), chunk([own])], [chunk([own]), chunk([other])]]) {
      expect(seen(await streamed(lane, [opening, ...events, finish]))).toEqual(GIVEN);
    }
  });

  // The calls are opened in two chunks, so that a piece with no index would go to the second.
  const second = chunk([choice({ tool_calls: [{ index: 1, id: 'xyzXYZ789', type: 'function', function: { name: 'mail', arguments: '' } }] })]);
  const NO_INDEX = [...BAD.filter((index) => index !== 0.5), 0.5, -1, 9007199254740992];

  it.each(NO_INDEX)('a piece of a call whose index is %j: the stream fails, and no call gets it', async (index) => {
    const odd = { index, function: { arguments: ARGS } };
    expect(seen(await streamed(lane, [opening, second, chunk([choice({ tool_calls: [odd] })]), finish]))).toEqual(FAILED);
    expect(seen(await streamed(lane, [opening, chunk([choice({ tool_calls: [{ ...odd, id: ID }] })]), finish]))).toEqual(FAILED);
  });

  it.each([5, 0, true, false, [], [ID], {}, { toString: 1 }] as JsonValue[])('a piece of a call whose id is %j: the stream fails, and no call gets it, with an index or without', async (id) => {
    for (const at of [{ index: 0 }, { index: null }, {}]) {
      expect(seen(await streamed(lane, [opening, second, chunk([choice({ tool_calls: [{ ...at, id, function: { arguments: ARGS } }] })]), finish]))).toEqual(FAILED);
    }
  });

  it('a piece whose id is null or empty, or whose index is null, is read as one without', async () => {
    for (const own of [{ index: 0, id: null }, { index: 0, id: '' }, { index: null }, { index: null, id: ID }]) {
      expect(seen(await streamed(lane, [opening, chunk([choice({ tool_calls: [{ ...own, function: { arguments: ARGS } }] })]), finish]))).toEqual(GIVEN);
    }
  });

  it.each<[string, JsonObject]>([
    ['the choices', { ...chunk(null), Choices: [choice({ tool_calls: [piece(ARGS)] })] }],
    ['the index of the choice', chunk([{ index: null, Index: 1, delta: { tool_calls: [piece(ARGS)] }, finish_reason: null }])],
    ['the delta', chunk([choice(null, { Delta: { tool_calls: [piece(ARGS)] } })])],
    ['the calls', chunk([choice({ tool_calls: null, toolCalls: [piece(ARGS)] })])],
    ['the index of the piece', chunk([choice({ tool_calls: [{ index: null, Index: 0, function: { arguments: ARGS } }] })])],
    ['the function', chunk([choice({ tool_calls: [{ index: 0, function: null, Function: { arguments: ARGS } }] })])],
    ['the arguments', chunk([choice({ tool_calls: [{ index: 0, function: { arguments: null, Arguments: ARGS } }] })])],
  ])('%s: null, beside another spelling that holds it: the stream fails, and no call is given', async (_label, event) => {
    expect(seen(await streamed(lane, [opening, event, finish]))).toEqual(FAILED);
  });

  it('the index of a choice under another spelling: the stream fails, and no call is given', async () => {
    expect(seen(await streamed(lane, [opening, chunk([{ Index: 1, delta: { tool_calls: [piece(ARGS)] }, finish_reason: null }]), finish]))).toEqual(FAILED);
  });

  it.each([[chunk([choice({ tool_calls: [piece(ARGS)] })])], [null], ARGS, 5, true, false] as JsonValue[])('a chunk that is %j: the stream fails, and no call is given', async (event) => {
    expect(seen(await streamed(lane, [opening, event, finish]))).toEqual(FAILED);
  });

  it.each([null, [], {}, ''] as JsonValue[])('a chunk that is %j says nothing: the call is given', async (event) => {
    expect(seen(await streamed(lane, [opening, event, chunk([choice({ tool_calls: [piece(ARGS)] })]), finish]))).toEqual(GIVEN);
  });

  it.each([1, 7, -1])('a stream that holds only the choice with index %d: it fails, and is no empty reply', async (index) => {
    const only = (delta: JsonObject, finish_reason: string | null = null): JsonObject => chunk([choice(delta, { index, finish_reason })]);
    const call = { index: 0, id: ID, type: 'function', function: { name: 'pay', arguments: ARGS } };
    expect(seen(await streamed(lane, [chunk([]), only({ tool_calls: [call] }), only({}, 'tool_calls'), chunk([])]))).toEqual(CUT_SHORT);
    expect(seen(await streamed(lane, [only({ content: 'ok' }), only({}, 'stop')]))).toEqual(CUT_SHORT);
  });

  it('control: a stream that holds no choice at all, or its own beside another, ends as before', async () => {
    expect(await streamed(lane, [chunk([])])).toMatchObject({ code: null, calls: [], reason: FinishReason.Stop });
    expect(await streamed(lane, [chunk([choice({ content: 'x' }, { index: 1 })]), chunk([choice({ content: 'ok' })])])).toMatchObject({ code: null, calls: [], reason: FinishReason.Stop });
  });

  it('the finish of another choice does not finish the reply', async () => {
    const events = [opening, chunk([choice({}, { index: 1, finish_reason: 'tool_calls' })]), chunk([choice({ tool_calls: [piece(ARGS)] })]), finish];
    expect(seen(await streamed(lane, events))).toEqual(GIVEN);
  });
});

describe('anthropic, stream: an event at a tool call\'s block', () => {
  const start = (input: JsonObject = {}): JsonObject => ({ type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: ID, name: 'pay', input } });
  const at = (delta: JsonValue, over: JsonObject = {}): JsonObject => ({ type: 'content_block_delta', index: 0, delta, ...over });
  const input = (partial_json: JsonValue): JsonObject => at({ type: 'input_json_delta', partial_json });
  const run = (...events: JsonObject[]): Promise<Received> => streamed('anthropic', [
    { type: 'message_start', message: { id: 'm', model: 'm', usage: USAGE } }, ...events, { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' },
  ]);

  it.each<[string, JsonObject]>([
    ['a delta under another spelling', { type: 'content_block_delta', index: 0, Delta: { type: 'input_json_delta', partial_json: ARGS } }],
    ['no delta', { type: 'content_block_delta', index: 0 }],
    ['a delta that is null', at(null)],
    ['a delta that is a text', at(ARGS)],
    ['a delta that is a list', at([])],
    ['a delta without a type', at({ partial_json: ARGS })],
    ['a delta of a kind not known here', at({ type: 'later_delta', input: ARGS })],
    ['a text delta', at({ type: 'text_delta', text: ARGS })],
    ['input without its text', at({ type: 'input_json_delta' })],
    ['input that is null', input(null)],
    ['input that is an object', input({ q: 1 })],
  ])('%s: the stream fails, and no call is given', async (_label, event) => {
    expect(seen(await run(start(), event))).toEqual(FAILED);
    expect(seen(await run(start(), event, input(ARGS)))).toEqual(FAILED);
  });

  it('its block under another spelling: the stream fails, and no call is given', async () => {
    expect(seen(await run({ type: 'content_block_start', index: 0, Content_block: { type: 'tool_use', id: ID, name: 'pay', input: { q: 1 } } }))).toEqual(FAILED);
  });

  it('an empty piece says nothing: the call is given', async () => {
    expect(seen(await run(start(), input(''), input(ARGS)))).toEqual(GIVEN);
    expect(seen(await run(start({ q: 1 }), input('')))).toEqual(GIVEN);
  });

  it.each<[string, JsonObject]>([['no delta', {}], ['a delta that is null', { delta: null }]])('%s at a text says nothing, as before: the call beside it is given', async (_label, own) => {
    const text = [{ type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } }, { type: 'content_block_delta', index: 1, ...own }, { type: 'content_block_stop', index: 1 }];
    expect(seen(await run(...text, start(), input(ARGS)))).toEqual(GIVEN);
  });

  const beside = (block: JsonObject, delta: JsonObject): JsonObject[] => [{ type: 'content_block_start', index: 1, content_block: block }, delta, { type: 'content_block_stop', index: 1 }];

  it.each<[string, JsonObject]>([['text', { text: '' }], ['thinking', { thinking: '' }], ['redacted_thinking', { data: 'x' }], ['fallback', {}]])('tool input at a block of type %s: the stream fails, and the call beside it is not given', async (type, own) => {
    const events = beside({ type, ...own }, { ...input(ARGS), index: 1 });
    expect(seen(await run(...events, start()))).toEqual(FAILED);
    expect(seen(await run(...events, start(), input(ARGS)))).toEqual(FAILED);
  });

  const RESULTS = ['web_search', 'web_fetch', 'advisor', 'code_execution', 'bash_code_execution', 'text_editor_code_execution', 'tool_search', 'mcp', 'later'].map((tool) => `${tool}_tool_result`);
  it.each([...RESULTS, 'container_upload', 'compaction', 'mcp_tool_listing', 'connector_text', 'image', 'document', 'search_result'])('tool input at a block of type %s, which takes none: the stream fails, and the call beside it is not given', async (type) => {
    const events = beside({ type, tool_use_id: 'srvtoolu_1', content: [] }, { ...input(ARGS), index: 1 });
    expect(seen(await run(...events, start()))).toEqual(FAILED);
    expect(seen(await run(...events, start(), input(ARGS)))).toEqual(FAILED);
  });

  it('input in a delta without a type at a web search result: the stream fails, and the call beside it is not given', async () => {
    expect(seen(await run(...beside({ type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }, at({ partial_json: ARGS }, { index: 1 })), start()))).toEqual(FAILED);
  });

  it('control, a web search with its input and its result, then a call with its input: the call is given', async () => {
    const search = beside({ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, { ...input('{"query":"x"}'), index: 1 });
    const result = { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [{ type: 'web_search_result', url: 'https://example.test', title: 't', encrypted_content: 'e' }] };
    expect(seen(await run(...search, { type: 'content_block_start', index: 2, content_block: result }, { type: 'content_block_stop', index: 2 }, start(), input(ARGS)))).toEqual(GIVEN);
  });

  it('control, a compaction with its own delta: the call beside it is given', async () => {
    expect(seen(await run(...beside({ type: 'compaction', content: null }, at({ type: 'compaction_delta', content: 'summary' }, { index: 1 })), start(), input(ARGS)))).toEqual(GIVEN);
  });

  it('tool input without an index while only a text is open: the stream fails, and the call beside it is not given', async () => {
    const { index: _index, ...delta } = input(ARGS);
    expect(seen(await run(...beside({ type: 'text', text: '' }, delta), start()))).toEqual(FAILED);
  });

  it.each(['server_tool_use', 'mcp_tool_use', 'later_block'])('control, input at a block of type %s: the call beside it is given', async (type) => {
    expect(seen(await run(...beside({ type, id: 'x', name: 'search', input: {} }, { ...input('{"query":"x"}'), index: 1 }), start(), input(ARGS)))).toEqual(GIVEN);
  });

  const UNTYPED: [string, JsonObject][] = [['no type', {}], ['a type not known here', { type: 'later_delta' }]];
  const held = (own: JsonObject, partial_json: JsonValue, index = 1): JsonObject => at({ ...own, partial_json }, { index });

  describe.each(UNTYPED)('input in a delta with %s', (_kind, own) => {
    it.each<[string, JsonObject]>([['text', { text: '' }], ['thinking', { thinking: '' }], ['redacted_thinking', { data: 'x' }], ['fallback', {}]])('at a block of type %s: the stream fails, and the call beside it is not given', async (type, block) => {
      expect(seen(await run(...beside({ type, ...block }, held(own, ARGS)), start()))).toEqual(FAILED);
    });

    it('at a block that is not open, or never was: the stream fails, and the call beside it is not given', async () => {
      const text = { type: 'text', text: '' };
      expect(seen(await run(...beside(text, at({ type: 'text_delta', text: 'ok' }, { index: 1 })), held(own, ARGS), start()))).toEqual(FAILED);
      expect(seen(await run(start(), held(own, ARGS, 5)))).toEqual(FAILED);
    });

    it.each<[JsonValue]>([[{ q: 1 }], [0], [false], [[]]])('that is %j, no text, at a text: the stream fails, and the call beside it is not given', async (value) => {
      expect(seen(await run(...beside({ type: 'text', text: '' }, held(own, value)), start()))).toEqual(FAILED);
    });
  });

  it.each(['server_tool_use', 'mcp_tool_use', 'later_block'])('control, input in a delta without a known type at a block of type %s: the call beside it is given', async (type) => {
    for (const [, own] of UNTYPED) expect(seen(await run(...beside({ type, id: 'x', name: 'search', input: {} }, held(own, '{"query":"x"}')), start(), input(ARGS)))).toEqual(GIVEN);
  });

  it('control, a text delta that also carries input, at a text: it is read as what it says, and the call beside it is given', async () => {
    expect(seen(await run(...beside({ type: 'text', text: '' }, held({ type: 'text_delta', text: 'ok' }, ARGS)), start(), input(ARGS)))).toEqual(GIVEN);
  });

  it('control, a delta of a kind not known here that holds no input, at a text or at no open block: the call beside it is given', async () => {
    const text = { type: 'text', text: '' };
    for (const own of [{ type: 'later_delta', x: 1 }, { type: 'later_delta', partial_json: null }, { type: 'later_delta', partial_json: '' }]) {
      expect(seen(await run(...beside(text, at(own, { index: 1 })), start(), input(ARGS)))).toEqual(GIVEN);
      expect(seen(await run(at(own, { index: 5 }), start(), input(ARGS)))).toEqual(GIVEN);
    }
  });

  it('pieces that were all read, and join to no valid JSON: the call is given, and its arguments cannot be read', async () => {
    const { code, calls } = await run(start(), input('{"q"'), input(':'));
    expect({ code, args: calls.map((call) => [call.arguments, call.hasMalformedArguments()]) }).toEqual({ code: null, args: [['{"q":', true]] });
  });

  it('a delta of a kind not known here at a text is left out, as before', async () => {
    const text = [{ type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } }, { type: 'content_block_delta', index: 1, delta: { type: 'later_delta', x: 1 } }, { type: 'content_block_stop', index: 1 }];
    expect(seen(await run(...text, start(), input(ARGS)))).toEqual(GIVEN);
  });
});

describe('anthropic, stream: an event that cannot be read as what it is', () => {
  const events: JsonObject[] = [
    { type: 'message_start', message: { id: 'm', model: 'm', usage: USAGE } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: ID, name: 'pay', input: {} } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: ARGS } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ];
  const put = (at: number, event: JsonValue): JsonValue[] => [...events.slice(0, at), event, ...events.slice(at + 1)];
  const places = events.map((event, at) => [String(event.type), at] as const);

  it('control: as documented, the call is given', async () => {
    expect(seen(await streamed('anthropic', events))).toEqual(GIVEN);
  });

  it.each(places)('%s, its type under another spelling, named or null beside it: the stream fails, and no call is given', async (_type, at) => {
    const { type, ...rest } = events[at]!;
    expect(seen(await streamed('anthropic', put(at, { Type: type!, ...rest })))).toEqual(FAILED);
    expect(seen(await streamed('anthropic', put(at, { type: null, Type: type!, ...rest })))).toEqual(FAILED);
  });

  it.each(places)('%s, spelled another way as the type: the stream fails, and no call is given', async (type, at) => {
    for (const other of [type.toUpperCase(), type.replaceAll('_', '-'), type.replaceAll('_', '.'), ` ${type}`]) expect(seen(await streamed('anthropic', put(at, { ...events[at]!, type: other })))).toEqual(FAILED);
  });

  it('an error under another spelling of its type: the stream fails, and no call is given', async () => {
    const error = { error: { type: 'overloaded_error', message: 'made up' } };
    for (const event of [{ Type: 'error', ...error }, { type: 'Error', ...error }]) expect(seen(await streamed('anthropic', [...events.slice(0, 5), event, events[5]!]))).toEqual(FAILED);
  });

  it('the start of a fallback under another spelling of its type: the stream fails, and a call that was declined is not given', async () => {
    const start = { index: 1, content_block: { type: 'fallback' } };
    const run = (event: JsonObject): Promise<Received> => streamed('anthropic', [...events.slice(0, 4), event, { type: 'content_block_stop', index: 1 }, ...events.slice(4)]);
    expect(seen(await run({ type: 'content_block_start', ...start }))).toEqual(NOTHING);
    for (const event of [{ Type: 'content_block_start', ...start }, { type: 'Content_Block_Start', ...start }]) expect(seen(await run(event))).toEqual(FAILED);
  });

  it.each(['ping', 'later_event', 'content_block', 5, null])('an event whose type is %j is not known here, and is left out: the call is given', async (type) => {
    expect(seen(await streamed('anthropic', [...events.slice(0, 2), { type, index: 0 }, ...events.slice(2)]))).toEqual(GIVEN);
  });

  it.each([1, 2, 3])('event %d, its index under another spelling, alone or beside null: the stream fails, and no call is given', async (at) => {
    const { index, ...rest } = events[at]!;
    expect(seen(await streamed('anthropic', put(at, { Index: index!, ...rest })))).toEqual(FAILED);
    expect(seen(await streamed('anthropic', put(at, { index: null, Index: index!, ...rest })))).toEqual(FAILED);
  });

  it.each<[string, JsonObject]>([['missing', {}], ...([null, 'tool_use', 5, [], [events[1]!.content_block!]] as JsonValue[]).map((block): [string, JsonObject] => [JSON.stringify(block), { content_block: block }])])('a block that is %s at its start: the stream fails, and no call is lost without a sign', async (_label, own) => {
    const start = { type: 'content_block_start', index: 0, ...own };
    expect(seen(await streamed('anthropic', put(1, start)))).toEqual(FAILED);
    expect(seen(await streamed('anthropic', [events[0]!, start, ...events.slice(3)]))).toEqual(FAILED);
  });

  it('input that is null beside another spelling that holds it: the stream fails, and no call is given', async () => {
    const start = { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: ID, name: 'pay', input: null, Input: { q: 1 } } };
    expect(seen(await streamed('anthropic', [events[0]!, start, ...events.slice(3)]))).toEqual(FAILED);
  });

  it.each([[events[2]!], [null], ARGS, 5, true, false] as JsonValue[])('an event that is %j: the stream fails, and no call is given', async (event) => {
    expect(seen(await streamed('anthropic', put(2, event)))).toEqual(FAILED);
  });

  it.each([null, [], {}, ''] as JsonValue[])('an event that is %j says nothing: the call is given', async (event) => {
    expect(seen(await streamed('anthropic', [...events.slice(0, 2), event, ...events.slice(2)]))).toEqual(GIVEN);
  });
});

const message = (content: JsonValue = [{ type: 'output_text', text: 'ok' }], over: JsonObject = {}): JsonObject => ({ type: 'message', role: 'assistant', status: 'completed', content, ...over });
const call = (over: JsonObject = {}): JsonObject => ({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'pay', arguments: ARGS, status: 'completed', ...over });
const { status: _status, ...unmarked } = call();
const response = (output: JsonObject[], over: JsonObject = {}): JsonObject => ({ id: 'r', model: 'm', status: 'completed', output, usage: USAGE, ...over });
const { output: _output, ...noOutput } = response([]);
const { status: _responseStatus, ...noStatus } = response([call(), message()]);
const { status: _messageStatus, ...plainMessage } = message();
const claude = (content: JsonValue, over: JsonObject = {}): JsonObject => ({ id: 'm', model: 'm', content, stop_reason: 'end_turn', usage: USAGE, ...over });
const toolUse: JsonObject = { type: 'tool_use', id: ID, name: 'pay', input: { q: 1 } };
const chatCall: JsonObject = { id: ID, type: 'function', function: { name: 'pay', arguments: ARGS } };
const chatReply = (own: JsonObject, over: JsonObject = {}): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', ...own }, finish_reason: 'stop', ...over }], usage: CHAT_USAGE });

describe('a whole reply that spells a field another way, or holds its calls in another form', () => {
  it.each<[string, Lane, JsonObject]>([
    ['the text of a block', 'anthropic', claude([{ type: 'text', Text: 'ok' }, toolUse])],
    ['the content', 'anthropic', { id: 'm', model: 'm', Content: [toolUse], stop_reason: 'end_turn', usage: USAGE }],
    ['the output', 'responses', { ...noOutput, Output: [call(), message()] }],
    ['the status of the response', 'responses', { ...noStatus, Status: 'incomplete' }],
    ['the status of a call', 'responses', response([{ ...unmarked, Status: 'incomplete' }, message()])],
    ['the status of a message', 'responses', response([call(), { ...plainMessage, Status: 'incomplete' }])],
    ['the content of a message', 'responses', response([call(), { type: 'message', role: 'assistant', status: 'completed', Content: [] }])],
    ['the text of a message', 'responses', response([call(), message([{ type: 'output_text', Text: 'ok' }])])],
    ['the refusal of a message', 'responses', response([call(), message([{ type: 'refusal', Refusal: 'no' }])])],
    ['the output, null beside it', 'responses', { ...noOutput, output: null, Output: [call(), message()] }],
    ['the status of the response, null beside it', 'responses', { ...noStatus, status: null, Status: 'incomplete' }],
    ['the status of a call, null beside it', 'responses', response([call({ status: null, Status: 'incomplete' }), message()])],
    ['the arguments of a call, null beside it', 'responses', response([call({ arguments: null, Arguments: ARGS }), message()])],
    ['the input of a call, null beside it', 'anthropic', claude([{ ...toolUse, input: null, Input: { q: 1 } }])],
    ...CHATS.flatMap((lane): [string, Lane, JsonObject][] => [
      ['the choices, null beside it', lane, { ...chatReply({}), choices: null, Choices: chatReply({ content: 'ok', tool_calls: [chatCall] }).choices! }],
      ['the message, null beside it', lane, { ...chatReply({}), choices: [{ index: 0, message: null, Message: { content: 'ok', tool_calls: [chatCall] }, finish_reason: 'stop' }] }],
      ['the calls, null beside it', lane, chatReply({ content: 'ok', tool_calls: null, toolCalls: [chatCall] })],
      ['the arguments of a call, null beside it', lane, chatReply({ content: 'ok', tool_calls: [{ ...chatCall, function: { name: 'pay', arguments: null, Arguments: ARGS } }] })],
      ['the choices', lane, { id: 'c', model: 'm', Choices: chatReply({ content: 'ok', tool_calls: [chatCall] }).choices!, usage: CHAT_USAGE }],
      ['the message', lane, { id: 'c', model: 'm', choices: [{ index: 0, Message: { content: 'ok', tool_calls: [chatCall] }, finish_reason: 'stop' }], usage: CHAT_USAGE }],
      ['the refusal', lane, chatReply({ content: 'ok', Refusal: 'no', tool_calls: [chatCall] })],
      ['the text of a block', lane, chatReply({ content: [{ type: 'text', Text: 'ok' }], tool_calls: [chatCall] })],
      ['calls that are an object', lane, chatReply({ content: 'ok', tool_calls: { 0: chatCall } })],
      ...[5, true, false].map((calls): [string, Lane, JsonObject] => [`calls that are ${calls}`, lane, chatReply({ content: 'ok', tool_calls: calls })]),
      ['calls that are a text', lane, chatReply({ content: 'ok', tool_calls: ARGS })],
      ['calls that are texts', lane, chatReply({ content: 'ok', tool_calls: [ARGS] })],
    ]),
  ])('%s, %s: refused, and no call is given', async (_label, lane, body) => {
    expect(seen(await whole(lane, body))).toEqual(REFUSED);
  });

  it.each<[Lane, JsonObject]>([
    ['anthropic', claude([toolUse], { größe: 1 })],
    ['responses', response([call(), message()], { größe: 1 })],
    ['chat', { ...chatReply({ content: 'ok', tool_calls: [chatCall] }, { größe: 1 }), größe: 1 }],
    ['mistral', { ...chatReply({ content: 'ok', tool_calls: [chatCall] }, { größe: 1 }), größe: 1 }],
  ])('%s: a further key outside ASCII around the reply is not refused: the call is given', async (lane, body) => {
    expect(seen(await whole(lane, body))).toEqual(GIVEN);
  });

  it.each(CHATS)('%s: calls that are null, or an empty list, object or text: none, and the text is given', async (lane) => {
    for (const tool_calls of [null, [], {}, '']) expect(await whole(lane, chatReply({ content: 'ok', tool_calls }))).toMatchObject({ code: null, calls: [], text: 'ok' });
  });
});

describe('a whole reply whose outer list has another form', () => {
  const holding = (lane: Lane, list: JsonValue): JsonObject => (lane === 'anthropic' ? claude(list) : lane === 'responses' ? { ...response([]), output: list } : { ...chatReply({}), choices: list });
  const one = (lane: Lane): JsonObject => (lane === 'anthropic' ? toolUse : lane === 'responses' ? call() : (chatReply({ content: 'ok', tool_calls: [chatCall] }).choices as JsonObject[])[0]!);
  const LANES = ['anthropic', 'responses', 'chat', 'mistral'] as const;

  it.each(LANES)('%s: an object that holds something, a text, a number, true or false: refused, and no call is given', async (lane) => {
    for (const list of [{ 0: one(lane) }, 'ok', 5, true, false]) expect(seen(await whole(lane, holding(lane, list)))).toEqual(REFUSED);
  });

  it.each(LANES)('%s: null, an empty object or an empty text is read as an empty list', async (lane) => {
    const empty = await whole(lane, holding(lane, []));
    expect(empty.calls).toEqual([]);
    for (const list of [null, {}, '']) expect(await whole(lane, holding(lane, list))).toEqual(empty);
  });

  it('responses, stream: the output of the completed response in such a form: the stream fails, and no call is given', async () => {
    const events = (output: JsonValue): JsonObject[] => [{ type: 'response.output_item.done', output_index: 0, item: call() }, { type: 'response.completed', response: { status: 'completed', output, usage: USAGE } }];
    for (const output of [{ 0: call() }, 'ok', 5, true, false]) expect(seen(await streamed('responses', events(output)))).toEqual(FAILED);
    for (const output of [null, [], {}, '']) expect(seen(await streamed('responses', events(output)))).toEqual(GIVEN);
  });
});

describe('responses, stream: an event that spells a field another way', () => {
  const done: JsonObject = { type: 'response.output_item.done', output_index: 0, item: call() };
  const completed = (over: JsonObject = {}): JsonObject => ({ type: 'response.completed', response: { status: 'completed', usage: USAGE }, ...over });
  const words = { item_id: 'msg_1', output_index: 1, content_index: 0 };

  it.each<[string, JsonObject[]]>([
    ['the response at the end', [done, { type: 'response.completed', Response: { status: 'incomplete', usage: USAGE } }]],
    ['the response of an incomplete end', [done, { type: 'response.incomplete', Response: { status: 'incomplete', usage: USAGE } }]],
    ['the status of the response', [done, completed({ response: { Status: 'incomplete', usage: USAGE } })]],
    ['the status of the response, null beside it', [done, completed({ response: { status: null, Status: 'incomplete', usage: USAGE } })]],
    ['the status of a finished call, null beside it', [{ ...done, item: call({ status: null, Status: 'incomplete' }) }, completed()]],
    ['the item, null beside it', [{ ...done, item: null, Item: call() }, completed()]],
    ['the type of a finished item', [{ Type: 'response.output_item.done', output_index: 0, item: call() }, completed()]],
    ['the type of a finished item, null beside it', [{ ...done, type: null, Type: 'response.output_item.done' }, completed()]],
    ['the type of a finished item, as another word', [{ ...done, type: 'response.output-item.done' }, completed()]],
    ['the type of an opened item', [{ Type: 'response.output_item.added', output_index: 0, item: call({ status: 'in_progress', arguments: '' }) }, done, completed()]],
    ['the type of the arguments', [{ Type: 'response.function_call_arguments.done', output_index: 0, item_id: 'fc_1', arguments: ARGS }, done, completed()]],
    ['the type of a piece of the arguments', [{ type: 'Response.Function_Call_Arguments.Delta', output_index: 0, item_id: 'fc_1', delta: ARGS }, done, completed()]],
    ['the type of the end', [done, { Type: 'response.completed', response: { status: 'completed', usage: USAGE } }]],
    ['the type of a failure', [done, { Type: 'response.failed', response: { status: 'failed' } }, completed()]],
    ['the output of the response', [completed({ response: { status: 'completed', Output: [call()], usage: USAGE } })]],
    ['the status of a finished call', [{ ...done, item: { ...unmarked, Status: 'incomplete' } }, completed()]],
    ['a piece of text', [{ type: 'response.output_text.delta', ...words, Delta: 'ok' }, done, completed()]],
    ['the whole text', [{ type: 'response.output_text.done', ...words, Text: 'ok' }, done, completed()]],
    ['a piece of a refusal', [{ type: 'response.refusal.delta', ...words, Delta: 'no' }, done, completed()]],
    ['the whole refusal', [{ type: 'response.refusal.done', ...words, Refusal: 'no' }, done, completed()]],
  ])('%s: the stream fails, and no call is given', async (_label, events) => {
    expect(seen(await streamed('responses', events))).toEqual(FAILED);
  });

  it.each([[done], [null], ARGS, 5, true, false] as JsonValue[])('an event that is %j: the stream fails, and no call is given', async (event) => {
    expect(seen(await streamed('responses', [event, completed()]))).toEqual(FAILED);
  });

  it.each([null, [], {}, '', { type: 'response.later_event' }, { type: 'response.in_progress' }, { type: 5 }] as JsonValue[])('an event that is %j says nothing: the call is given', async (event) => {
    expect(seen(await streamed('responses', [event, done, completed()]))).toEqual(GIVEN);
  });

  it('control: the same events as documented, with a further key outside ASCII around them: the call is given', async () => {
    const events = [{ type: 'response.output_text.delta', ...words, delta: 'ok', größe: 1 }, { type: 'response.output_text.done', ...words, text: 'ok' }, done, completed({ größe: 1, response: { status: 'completed', usage: USAGE, größe: 1 } })];
    expect(seen(await streamed('responses', events))).toEqual(GIVEN);
  });
});

describe('responses: a reply that a content filter cut off', () => {
  const cut = (output: JsonObject[]): JsonObject => response(output, { status: 'incomplete', incomplete_details: { reason: 'content_filter' } });

  it.each<[string, JsonObject[]]>([
    ['the call first', [call(), message()]],
    ['the call last', [message(), call()]],
    ['a half call last', [message(), call({ arguments: '{"q":', status: 'incomplete' })]],
    ['a half call last, without a status', [message(), { ...unmarked, arguments: '{"q":' }]],
    ['a half call last, without a name', [message(), { type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: '' }]],
    ['a half call last, without a name or an id', [message(), { type: 'function_call', arguments: '{"' }]],
    ['two half calls last, under one id', [message(), call(), call()]],
    ['reasoning last', [message(), { type: 'reasoning', id: 'rs_1', summary: [] }]],
  ])('%s: the text of its last message is given with that finish reason, and no call', async (_label, output) => {
    expect(await whole('responses', cut(output))).toEqual({ code: null, calls: [], text: 'ok', reason: FinishReason.ContentFilter });
  });

  it('two messages, a half call last: the text of both is given with that finish reason, and no call', async () => {
    expect(await whole('responses', cut([message([{ type: 'output_text', text: 'first' }]), message(), call()]))).toEqual({ code: null, calls: [], text: 'firstok', reason: FinishReason.ContentFilter });
  });

  it('no message at all: no text and no call', async () => {
    expect(await whole('responses', cut([call()]))).toEqual({ code: null, calls: [], text: '', reason: FinishReason.ContentFilter });
  });
});

describe('responses: the status of a call', () => {
  const second = call({ id: 'fc_2', call_id: 'call_2' });
  const ends = (output?: JsonObject[]): JsonObject => ({ type: 'response.completed', response: { status: 'completed', usage: USAGE, ...(output === undefined ? {} : { output }) } });
  const done = (item: JsonObject, output_index = 0): JsonObject => ({ type: 'response.output_item.done', output_index, item });
  const OTHERS = ['incomplete', 'in_progress', 'failed', 'queued', 'cancelled', 'later_status', '', 5, false, {}] as JsonValue[];

  it.each(OTHERS)('%j in the finished item of a completed reply: the reply fails, alone and beside another call, and no call is lost without a sign', async (status) => {
    const { arguments: _arguments, ...bare } = call({ status });
    // A whole reply whose last item is incomplete has a code of its own, as before.
    const atTheEnd = status === 'incomplete' ? { code: 'max_tokens_exceeded', args: [] } : REFUSED;
    for (const item of [call({ status }), bare]) {
      for (const output of [[item, message()], [item, second, message()], [second, item, message()]]) expect(seen(await whole('responses', response(output)))).toEqual(REFUSED);
      for (const output of [[item], [second, item]]) expect(seen(await whole('responses', response(output)))).toEqual(atTheEnd);
      expect(seen(await streamed('responses', [done(item), ends()]))).toEqual(FAILED);
      expect(seen(await streamed('responses', [done(item), done(second, 1), ends()]))).toEqual(FAILED);
    }
  });

  // An unfinished reply is where unfinished calls stand.
  it.each(['in_progress', 'queued', 'failed', 'cancelled'])('the reply and its call are both %s: refused, whole and streamed', async (status) => {
    for (const own of [{ status }, { status, arguments: '' }, { status: 'incomplete' }, {}] as JsonObject[]) {
      expect(seen(await whole('responses', response([call(own), message()], { status, error: null })))).toEqual(REFUSED);
      if (own.status === status) for (const output of [[message(), call(own)], [call(own)]]) expect(seen(await whole('responses', response(output, { status, error: null })))).toEqual(REFUSED);
      for (const output of [undefined, [call(own)]]) {
        const end = { type: 'response.completed', response: { status, usage: USAGE, ...(output === undefined ? {} : { output }) } };
        expect(seen(await streamed('responses', [done(call(own)), end]))).toEqual(FAILED);
      }
    }
  });

  it.each(['in_progress', 'queued', 'failed', 'cancelled'])('control: a reply that is %s and holds no call is read as before', async (status) => {
    expect(await whole('responses', response([message()], { status, error: null }))).toMatchObject({ code: null, calls: [], text: 'ok' });
    expect(seen(await streamed('responses', [{ type: 'response.completed', response: { status, usage: USAGE } }]))).toEqual(NOTHING);
  });

  it('a stream whose completed event holds an incomplete response gives no call, and its end says that it was cut off', async () => {
    const end = { type: 'response.completed', response: { status: 'incomplete', incomplete_details: { reason: 'max_output_tokens' }, usage: USAGE } };
    expect(await streamed('responses', [done(call()), end])).toMatchObject({ code: null, calls: [], reason: FinishReason.Length });
  });

  it.each<[string, JsonObject]>([['completed', call()], ['null', call({ status: null })], ['missing', unmarked]])('%s: given', async (_label, item) => {
    expect(seen(await whole('responses', response([item, message()])))).toEqual(GIVEN);
    expect(seen(await streamed('responses', [done(item), ends()]))).toEqual(GIVEN);
  });

  it.each<[string, JsonObject[] | undefined, { code: string | null; args: JsonObject[] }]>([
    ['is not told', undefined, GIVEN],
    ['does not list it', [message()], GIVEN],
    ['lists it as completed', [call()], GIVEN],
    ['lists it without a status', [unmarked], GIVEN],
    ['lists it as incomplete', [call({ status: 'incomplete' })], FAILED],
    ['lists it as in_progress', [call({ status: 'in_progress' })], FAILED],
  ])('streamed, a call opened and its arguments finished, but no finished item; the output of the completed response %s', async (_label, output, wanted) => {
    const events = [
      { type: 'response.output_item.added', output_index: 0, item: call({ arguments: '', status: 'in_progress' }) },
      { type: 'response.function_call_arguments.done', output_index: 0, item_id: 'fc_1', arguments: ARGS },
      ends(output),
    ];
    expect(seen(await streamed('responses', events))).toEqual(wanted);
  });

  it('streamed, a finished item without a status that the completed response lists as in_progress: the stream fails', async () => {
    expect(seen(await streamed('responses', [done(unmarked), ends([call({ status: 'in_progress' })])]))).toEqual(FAILED);
  });
});
