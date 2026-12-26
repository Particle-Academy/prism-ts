import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, StreamEndEvent, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// OpenAI Responses: a server may open a call under one pair of ids and finish
// it under another. At one place in the output that is one call: the app gets it
// once, under the ids it was finished under. When the place does not say which
// items belong together, the stream fails and gives no call. At two places they
// are two calls only when the completed response lists both.

const ANN = '{"to":"Ann"}';
const item = (id: string, callId: string, over: JsonObject = {}): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'mail', status: 'completed', arguments: ANN, ...over });
/** The call as it is opened, as it is finished, and under ids no event names. */
const first = (n: number, over: JsonObject = {}): JsonObject => item(`fc_${n}`, `call_${n}`, over);
const last = (n: number, over: JsonObject = {}): JsonObject => item(`other_${n}`, `another_${n}`, over);
const third = (n: number): JsonObject => item(`third_${n}`, `thirds_${n}`);

const at = (place: number | null): JsonObject => (place === null ? {} : { output_index: place });
const added = (n: number, place: number | null = n, over: JsonObject = {}): JsonObject => ({ type: 'response.output_item.added', ...at(place), item: first(n, { status: 'in_progress', arguments: '', ...over }) });
const pieces = (n: number, place: number | null = n, over: JsonObject = {}): JsonObject[] => ['{"to":', '"Ann"}'].map((delta) => ({ type: 'response.function_call_arguments.delta', ...at(place), item_id: `fc_${n}`, delta, ...over }));
const whole = (n: number, place: number | null = n): JsonObject => ({ type: 'response.function_call_arguments.done', ...at(place), item_id: `fc_${n}`, arguments: ANN });
const done = (one: JsonObject, place: number | null): JsonObject => ({ type: 'response.output_item.done', ...at(place), item: one });
/** Opened and told in pieces under one pair of ids; the finished item is not in it. */
const opening = (n: number, place: number | null = n): JsonObject[] => [added(n, place), ...pieces(n, place), whole(n, place)];

async function app(events: JsonObject[], output?: JsonObject[], history: Message[] = []): Promise<JsonObject> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', status: 'completed', ...(output === undefined ? {} : { output }), usage: { input_tokens: 1, output_tokens: 1 } } }];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const calls: JsonValue[] = [];
  const errors: string[] = [];
  let ended = false;
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withMessages([...history, new UserMessage('q')]).asStream()) {
    if (event instanceof ToolCallEvent) calls.push([event.toolCall.id, event.toolCall.resultId, event.messageId, JSON.stringify(event.toolCall.parsedArguments())]);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof StreamEndEvent) ended = true;
  }
  return { calls, errors, ended };
}

const asOpened = (n: number): JsonValue => [`call_${n}`, null, `fc_${n}`, ANN];
const asFinished = (n: number): JsonValue => [`another_${n}`, null, `other_${n}`, ANN];
const gives = (...calls: JsonValue[]): JsonObject => ({ calls, errors: [], ended: true });
const FAILED: JsonObject = { calls: [], errors: ['stream_decode_error'], ended: false };

describe('a call opened under one pair of ids and finished under another, at one place', () => {
  it.each<[string, JsonObject[] | undefined]>([
    ['nothing', undefined],
    ['an empty output', []],
    ['the ids it was finished under', [last(0)]],
    ['the ids it was opened under', [first(0)]],
    ['ids no event named', [third(0)]],
    ['the ids it was finished under, without its arguments', [last(0, { arguments: null })]],
    ['the ids it was opened under, without its arguments', [first(0, { arguments: null })]],
  ])('the end lists %s: one call, under the ids it was finished under, with and without arguments.done', async (_label, output) => {
    expect(await app([...opening(0), done(last(0), 0)], output)).toEqual(gives(asFinished(0)));
    expect(await app([added(0), ...pieces(0), done(last(0), 0)], output)).toEqual(gives(asFinished(0)));
  });

  it.each<[string, JsonObject[]]>([
    ['with no piece, and arguments in the finished item alone', [added(0), done(last(0), 0)]],
    ['with its arguments in pieces alone', [added(0), ...pieces(0), done(last(0, { arguments: '' }), 0)]],
    ['with no output_index on any event', [...opening(0, null), done(last(0), null)]],
    ['opened without a name', [added(0, 0, { name: null }), ...pieces(0), done(last(0), 0)]],
    ['with the call_id it was opened under on its pieces', [added(0), ...pieces(0, 0, { call_id: 'call_0' }), done(last(0), 0)]],
  ])('%s: one call, under the ids it was finished under', async (_label, events) => {
    expect(await app(events)).toEqual(gives(asFinished(0)));
  });

  it('two equal calls at two places: two, under the ids they were finished under', async () => {
    expect(await app([...opening(0), ...opening(1), done(last(0), 0), done(last(1), 1)])).toEqual(gives(asFinished(0), asFinished(1)));
  });
});

describe('a call opened under one pair of ids, and one finished under another, with no output_index on any event', () => {
  const told = opening(0, null);
  const ends = done(last(0), null);
  const empty = done(last(0, { arguments: '' }), null);

  it.each<[string, JsonObject[] | undefined]>([
    ['nothing', undefined],
    ['an empty output', []],
    ['only the finished one', [last(0)]],
    ['only the opened one', [first(0)]],
    ['only one, under ids no event named', [third(0)]],
  ])('no arguments were sent for the opened one, and the end lists %s: the stream fails, with no call', async (_label, output) => {
    expect(await app([added(0, null), ends], output)).toEqual(FAILED);
  });

  it.each<[string, JsonObject[]]>([
    ['neither has arguments', [added(0, null), empty]],
    ['neither has arguments, and an empty arguments.done', [added(0, null), { ...whole(0, null), arguments: '' }, empty]],
    ['the pieces name the finished one', [added(0, null), ...pieces(0, null, { item_id: 'other_0' }), ends]],
    ['the arguments are in the opened item alone', [added(0, null, { arguments: ANN }), ends]],
    ['the opened one has no ids', [added(0, null, { id: null, call_id: null }), ends]],
    ['pieces were sent for the opened one, and the finished one has no arguments', [added(0, null), ...pieces(0, null), empty]],
    ['a piece sent for the opened one is no text', [added(0, null), ...pieces(0, null), { ...pieces(0, null)[0]!, delta: { toString: 1 } }, ends]],
    ['pieces were sent for the opened one, and the finished one has others', [added(0, null), ...pieces(0, null), done(last(0, { arguments: '{"to":"Bob"}' }), null)]],
  ])('%s: the stream fails, with no call', async (_label, events) => {
    expect(await app(events)).toEqual(FAILED);
  });

  it.each<[string, JsonObject[]]>([
    ['in pieces', [added(0, null), ...pieces(0, null), ends]],
    ['whole', [added(0, null), whole(0, null), ends]],
    ['in pieces and whole, with other spaces in the finished one', [...told, done(last(0, { arguments: '{ "to": "Ann" }' }), null)]],
  ])('the arguments of the finished one were sent for the opened one, %s: one call, under the ids it was finished under', async (_label, events) => {
    expect(await app(events)).toEqual(gives(asFinished(0)));
  });

  it('no arguments were sent for the opened one, and the end lists both: two calls', async () => {
    expect(await app([added(0, null), ends], [first(0), last(0)])).toEqual(gives(asFinished(0), asOpened(0)));
  });

  it('control, the same two items with an output_index: one call', async () => {
    expect(await app([added(0, 0), done(last(0), 0)])).toEqual(gives(asFinished(0)));
  });
});

describe('the call_id of a call finished under another item id, at one place', () => {
  const PAID = '{"n":1}';
  const opens: JsonObject = { type: 'response.output_item.added', output_index: 0, item: { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'pay' } };
  const ends = (over: JsonObject = {}): JsonObject => ({ type: 'response.output_item.done', output_index: 0, item: { type: 'function_call', id: 'fc_2', name: 'pay', arguments: PAID, status: 'completed', ...over } });

  it.each<[string, JsonObject]>([['has none', {}], ['has null', { call_id: null }]])('the finished item %s: the call keeps the one it was opened with', async (_label, over) => {
    expect(await app([opens, ends(over)])).toEqual(gives(['call_1', null, 'fc_2', PAID]));
  });

  it('the finished item has its own: the call goes under that one', async () => {
    expect(await app([opens, ends({ call_id: 'call_2' })])).toEqual(gives(['call_2', null, 'fc_2', PAID]));
  });

  it('the one it was opened with is that of an earlier call of the conversation: a repeated id, and no call', async () => {
    const history = [new UserMessage('p'), new AssistantMessage('', [new ToolCall('call_1', 'pay', {})]), new ToolResultMessage([new ToolResult('call_1', 'pay', {}, 'paid')])];
    expect(await app([opens, ends()], undefined, history)).toEqual({ calls: [], errors: ['duplicate_tool_call_id'], ended: false });
  });
});

describe('the message_id of the event of a call', () => {
  const under = (id: string | null): JsonObject => first(0, { id });

  it.each<[string, JsonObject[], JsonObject[], string]>([
    ['finished under another item id with the same call_id: the finished one', [...opening(0), done(under('late_0'), 0)], [], 'late_0'],
    ['the same, and listed under the id it was opened under', [...opening(0), done(under('late_0'), 0)], [first(0)], 'late_0'],
    ['finished by an event that names the item itself: that id', [added(0), ...pieces(0), { ...done(first(0), 0), item_id: 'event_0' }], [], 'event_0'],
    ['finished without an item id: the one it was opened under', [...opening(0), done(under(null), 0)], [], 'fc_0'],
    ['never finished, its arguments told whole: the one it was opened under', opening(0), [], 'fc_0'],
    ['never finished, and listed under another item id: the one it was opened under', [added(0), ...pieces(0)], [under('late_0')], 'fc_0'],
    ['only listed: the listed one', [], [first(0)], 'fc_0'],
  ])('%s', async (_label, events, output, id) => {
    expect(await app(events, output)).toEqual(gives(['call_0', null, id, ANN]));
  });
});

describe('an opened and a finished item at one place that are not one call', () => {
  it.each<[string, JsonObject[]]>([
    ['other arguments', [...opening(0), done(last(0, { arguments: '{"to":"Bob"}' }), 0)]],
    ['another name', [...opening(0), done(last(0, { name: 'pay' }), 0)]],
    ['two of each at one place', [...opening(0, 0), ...opening(1, 0), done(last(0), 0), done(last(1), 0)]],
    ['one opened and two finished', [...opening(0), done(last(0), 0), done(last(1), 0)]],
    ['two opened and one finished', [...opening(0, 0), ...opening(1, 0), done(last(0), 0)]],
  ])('%s: the stream fails, with no call', async (_label, events) => {
    expect(await app(events)).toEqual(FAILED);
  });
});

describe('a call that is only opened, and one at another place that is only finished', () => {
  const apart = [...opening(0), done(last(1), 1)];

  it.each<[string, JsonObject[] | undefined]>([
    ['nothing', undefined],
    ['an empty output', []],
    ['only the opened one', [first(0)]],
    ['only the finished one', [last(1)]],
    ['only one, under ids no event named', [third(0)]],
  ])('the end lists %s: the stream fails, with no call', async (_label, output) => {
    expect(await app(apart, output)).toEqual(FAILED);
  });

  it.each<[string, JsonObject[]]>([
    ['the opened item has no output_index', [...opening(0, null), done(last(0), 0)]],
    ['the finished item has no output_index', [...opening(0), done(last(0), null)]],
  ])('%s: the stream fails, with no call', async (_label, events) => {
    expect(await app(events)).toEqual(FAILED);
  });

  it('control, the end lists both: two calls', async () => {
    expect(await app(apart, [first(0), last(1)])).toEqual(gives(asFinished(1), asOpened(0)));
  });

  it('control, the end lists both, and there is no arguments.done: two calls', async () => {
    expect(await app([added(0), ...pieces(0), done(last(1), 1)], [first(0), last(1)])).toEqual(gives(asFinished(1), asOpened(0)));
  });

  it('the end lists two such calls under ids no event named: two calls', async () => {
    expect(await app(apart, [third(0), third(1)])).toEqual(gives(asFinished(1), asOpened(0)));
  });
});

describe('controls', () => {
  it('two calls at two places, each finished under its own ids', async () => {
    expect(await app([...opening(0), done(first(0), 0), ...opening(1), done(first(1), 1)], [first(0), first(1)])).toEqual(gives(asOpened(0), asOpened(1)));
  });

  it('two calls at one place, each finished under its own ids', async () => {
    expect(await app([...opening(0, 0), done(first(0), 0), ...opening(1, 0), done(first(1), 0)], [first(0), first(1)])).toEqual(gives(asOpened(0), asOpened(1)));
  });
});
