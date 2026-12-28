import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, JsonValue, ToolCall } from '../src/index.js';

// OpenAI Responses: a completed reply that declines, or that names the token
// limit, may have stopped before the arguments of its last call arrived. That
// call then has unusable arguments, never {}. The last call is the one at the
// last place in the output, whatever order the calls arrived in.

const ANN = '{"to":"Ann"}';
const BOB = '{"to":"Bob"}';
const UNUSABLE = 'malformed_tool_call_arguments';
const NONE = '{}';
type Args = JsonValue | undefined;
const call = (at: number, args: Args): JsonObject => ({ type: 'function_call', id: `fc_${at}`, call_id: `call_${at}`, name: 'mail', status: 'completed', ...(args === undefined ? {} : { arguments: args }) });
const place = (at: number | null): JsonObject => (at === null ? {} : { output_index: at });
const opened = (item: JsonObject, at: number | null): JsonObject => ({ type: 'response.output_item.added', ...place(at), item: { ...item, status: 'in_progress', arguments: '' } });
const argsDone = (item: JsonObject, at: number | null, args: string): JsonObject => ({ type: 'response.function_call_arguments.done', ...place(at), item_id: item.id!, arguments: args });
const done = (item: JsonObject, at: number | null): JsonObject => ({ type: 'response.output_item.done', ...place(at), item });

const WORDS = 'I cannot help.';
const DECLINED: JsonObject = { type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'refusal', refusal: WORDS }] };
const TEXT: JsonObject = { type: 'message', id: 'msg_2', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] };
const LIMIT: JsonObject = { incomplete_details: { reason: 'max_output_tokens' } };
const usage = { input_tokens: 1, output_tokens: 1 };

const readable = (toolCall: ToolCall): string => {
  try { return JSON.stringify(toolCall.parsedArguments()); } catch (error) { return error instanceof PrismError ? error.code : String(error); }
};

interface Seen { calls: Record<string, string>; end: string }

async function streamed(events: JsonObject[], response: JsonObject): Promise<Seen> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', status: 'completed', usage, ...response } }];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const seen: Seen = { calls: {}, end: '' };
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) seen.calls[event.toolCall.id] = readable(event.toolCall);
    if (event instanceof ErrorEvent) seen.end += `error:${event.code}`;
    if (event instanceof StreamEndEvent) seen.end += event.finishReason;
  }
  return seen;
}

async function whole(output: JsonObject[], response: JsonObject): Promise<Seen> {
  const body: JsonObject = { id: 'r', model: 'm', status: 'completed', output, usage, ...response };
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  try {
    const reply = await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').asText();
    return { calls: Object.fromEntries(reply.toolCalls.map((toolCall) => [String(toolCall.resultId), readable(toolCall)])), end: reply.finishReason };
  } catch (error) {
    return { calls: {}, end: error instanceof PrismError ? `error:${error.code}` : String(error) };
  }
}

const FORMS: [string, Args, string][] = [['missing', undefined, UNUSABLE], ['null', null, UNUSABLE], ['an empty text', '', UNUSABLE], ['{} as text', NONE, NONE]];
/** How the stream gives a call: in a finished item, in the completed response, or in both. */
const WAYS: [string, boolean, boolean][] = [['finished', true, false], ['listed', false, true], ['finished and listed', true, true]];
const ENDS: [string, JsonObject[], JsonObject, string][] = [['at the token limit', [], LIMIT, 'length'], ['declined', [DECLINED], {}, 'refusal']];

describe.each(WAYS)('a stream, its calls %s', (_way, finishes, lists) => {
  const send = (calls: JsonObject[], message: JsonObject[], reason: JsonObject): Promise<Seen> =>
    streamed(finishes ? calls.flatMap((item, at) => [opened(item, at), done(item, at)]) : [], { ...reason, output: [...(lists ? calls : []), ...message] });

  describe.each(FORMS)('arguments %s', (_form, args, last) => {
    it.each(ENDS)('%s: the last call', async (_end, message, reason, end) => {
      expect(await send([call(0, ANN), call(1, args)], message, reason)).toEqual({ calls: { call_0: ANN, call_1: last }, end });
    });

    it.each(ENDS)('%s: a call before the last one takes none', async (_end, message, reason, end) => {
      expect(await send([call(0, args), call(1, BOB)], message, reason)).toEqual({ calls: { call_0: NONE, call_1: BOB }, end });
    });

    it('with a normal end: the last call takes none', async () => {
      expect(await send([call(0, ANN), call(1, args)], [], {})).toEqual({ calls: { call_0: ANN, call_1: NONE }, end: 'stop' });
    });
  });
});

describe.each(ENDS)('a stream, %s: which call is the last', (_end, message, reason, end) => {
  const BARE = (at: number): JsonObject => call(at, '');
  const begun = call(1, '');

  it.each<[string, JsonObject[], JsonObject[], Record<string, string>]>([
    ['the last call arrives first', [done(BARE(1), 1), done(call(0, ANN), 0)], [], { call_0: ANN, call_1: UNUSABLE }],
    ['the first call arrives last', [done(call(1, BOB), 1), done(BARE(0), 0)], [], { call_0: NONE, call_1: BOB }],
    ['the earlier call is only listed', [done(BARE(1), 1)], [call(0, ANN), BARE(1)], { call_0: ANN, call_1: UNUSABLE }],
    ['the earlier call, without arguments, is only listed', [done(call(1, BOB), 1)], [BARE(0), call(1, BOB)], { call_0: NONE, call_1: BOB }],
    ['no places: the last to arrive', [done(call(0, ANN), null), done(BARE(1), null)], [], { call_0: ANN, call_1: UNUSABLE }],
    ['no places: not the first to arrive', [done(BARE(0), null), done(call(1, BOB), null)], [], { call_0: NONE, call_1: BOB }],
    ['no places in the events: the list tells', [done(BARE(1), null), done(call(0, ANN), null)], [call(0, ANN), BARE(1)], { call_0: ANN, call_1: UNUSABLE }],
    ['one place for both: the list tells', [done(BARE(1), 0), done(call(0, ANN), 0)], [call(0, ANN), BARE(1)], { call_0: ANN, call_1: UNUSABLE }],
    ['only the last to arrive has no place', [done(BARE(0), 5), done(BARE(1), null)], [], { call_0: NONE, call_1: UNUSABLE }],
    ['a call only begun at the next place is not given and does not count', [opened(BARE(0), 0), done(BARE(0), 0), opened(begun, 1)], [], { call_0: UNUSABLE }],
    ['the same, with arguments.done', [opened(BARE(0), 0), done(BARE(0), 0), opened(begun, 1), argsDone(begun, 1, BOB)], [], { call_0: UNUSABLE }],
    ['a call only begun without a place does not count', [opened(BARE(0), 0), done(BARE(0), 0), opened(begun, null)], [], { call_0: UNUSABLE }],
    ['the same, with arguments.done, without a place', [opened(BARE(0), 0), done(BARE(0), 0), opened(begun, null), argsDone(begun, null, BOB)], [], { call_0: UNUSABLE }],
    ['{} came in arguments.done alone', [opened(BARE(0), 0), argsDone(BARE(0), 0, NONE), done(BARE(0), 0)], [], { call_0: NONE }],
    ['arguments came in arguments.done alone', [opened(BARE(0), 0), argsDone(BARE(0), 0, ANN), done(BARE(0), 0)], [], { call_0: ANN }],
  ])('%s', async (_name, events, output, calls) => {
    expect(await streamed(events, { ...reason, output: [...output, ...message] })).toEqual({ calls, end });
  });
});

// The stream opens call 0 and never finishes it, finishes or only lists call 1,
// which nothing opened, without arguments, and gives call 2 whole. Arguments
// sent for call 0 may be those of call 1, which must not be given as a call
// that takes none.
describe.each(ENDS)('a stream, %s: a call only opened, and one that nothing opened, without arguments', (_end, message, reason, end) => {
  const begun = call(0, '');
  const bare = call(1, '');
  const next = call(2, BOB);
  const piece = (item: JsonObject, at: number | null, delta: string): JsonObject => ({ type: 'response.function_call_arguments.delta', ...place(at), item_id: item.id!, delta });
  const sent = (at: number | null): JsonObject[] => [opened(begun, at), piece(begun, at, '{"to":'), piece(begun, at, '"Ann"}')];
  const after = (at: number | null): JsonObject[] => [opened(next, at), done(next, at)];
  const send = (events: JsonObject[], output: JsonObject[] = []): Promise<Seen> => streamed(events, { ...reason, output: [...output, ...message] });
  /** Call 1 under the item id of call 0. */
  const twin = (args: string): JsonObject => ({ ...call(1, args), id: 'fc_0' });
  const under = (callId: string, event: JsonObject): JsonObject => ({ ...event, call_id: callId });

  it.each<[string, JsonObject[], JsonObject[]]>([
    ['in a piece without a place, and the finished one has the same item id', [opened(begun, 0), piece(begun, null, ANN), done(twin(''), 1)], []],
    ['in a piece without a place, and the finished one has the same item id and another name', [opened(begun, 0), piece(begun, null, ANN), done({ ...twin(''), name: 'pay' }, 1)], []],
    ['in a piece without a place, and the finished one has the same item id and was opened after it', [opened(begun, 0), piece(begun, null, ANN), opened(twin(''), 1), done(twin(''), 1)], []],
    ['in a piece without a place that has its call_id, and the finished one has the same item id', [opened(begun, 0), under('call_0', piece(begun, null, ANN)), done(twin(''), 1)], []],
    ['in a piece with the call_id of the finished one, which was opened too', [opened(begun, 0), opened(bare, 1), under('call_1', piece(begun, 0, ANN)), done(bare, 1), ...after(2)], []],
    ['in arguments.done with the call_id of the finished one, which was opened too', [opened(begun, 0), opened(bare, 1), under('call_1', argsDone(begun, 0, ANN)), done(bare, 1), ...after(2)], []],
    ['in pieces, and neither has a place', [...sent(null), done(bare, null), ...after(null)], []],
    ['in pieces, and only the opened one has a place', [...sent(0), done(bare, null), ...after(2)], []],
    ['in pieces, and only the finished one has a place', [...sent(null), done(bare, 1), ...after(2)], []],
    ['in arguments.done', [opened(begun, null), argsDone(begun, null, ANN), done(bare, null), ...after(null)], []],
    ['in the opened item', [{ type: 'response.output_item.added', item: { ...begun, arguments: ANN } }, done(bare, null), ...after(null)], []],
    ['in one piece, which is half an object', [opened(begun, null), piece(begun, null, '{"to":'), done(bare, null), ...after(null)], []],
    ['in pieces, and the opened one has no name', [opened({ ...begun, name: null }, null), piece(begun, null, ANN), done(bare, null), ...after(null)], []],
    ['in pieces, and the end lists the finished one without arguments', [...sent(null), done(bare, null), ...after(null)], [bare, next]],
    ['in pieces, and the finished one is the last call', [...sent(null), done(bare, null)], []],
    ['in pieces, and the other one is only listed', [...sent(null), ...after(null)], [bare, next]],
    ['in pieces, and the other one is only listed, at the place of the opened one', [...sent(0), ...after(2)], [bare, next]],
    ['in pieces, and the other one is only listed, after the opened one', [...sent(0), ...after(2)], [next, bare]],
    ['in pieces that stand at the place of the finished one', [opened(begun, 0), piece(begun, 1, ANN), done(bare, 1), ...after(2)], []],
    ['in arguments.done that stands at the place of the finished one', [opened(begun, 0), argsDone(begun, 1, ANN), done(bare, 1), ...after(2)], []],
    ['in pieces that stand at the place of a finished one with arguments', [opened(begun, 0), piece(begun, 1, ANN), done(call(1, BOB), 1), ...after(2)], []],
  ])('arguments came for the opened one %s: the stream fails, with no call', async (_name, events, output) => {
    expect(await send(events, output)).toEqual({ calls: {}, end: 'error:stream_decode_error' });
  });

  it.each<[string, JsonObject[], JsonObject[], Record<string, string>]>([
    ['nothing came for the opened one', [opened(begun, null), done(bare, null), ...after(null)], [], { call_1: NONE, call_2: BOB }],
    ['{} came for the opened one', [opened(begun, null), piece(begun, null, '{'), piece(begun, null, '}'), argsDone(begun, null, NONE), done(bare, null), ...after(null)], [], { call_1: NONE, call_2: BOB }],
    ['the finished one has arguments', [...sent(null), done(call(1, BOB), null), ...after(null)], [], { call_1: BOB, call_2: BOB }],
    ['the end lists the finished one with arguments', [...sent(null), done(bare, null), ...after(null)], [call(1, BOB), next], { call_1: BOB, call_2: BOB }],
    ['the finished one has its arguments in pieces under its own id', [...sent(null), piece(bare, null, BOB), done(bare, null), ...after(null)], [], { call_1: BOB, call_2: BOB }],
    ['the finished one says {}', [...sent(null), done(call(1, NONE), null), ...after(null)], [], { call_1: NONE, call_2: BOB }],
    ['the other one is only listed, with arguments', [...sent(0), ...after(2)], [call(1, BOB), next], { call_1: BOB, call_2: BOB }],
    ['they stand at two places', [...sent(0), done(bare, 1), ...after(2)], [], { call_1: NONE, call_2: BOB }],
    ['they have two names', [...sent(0), done({ ...bare, name: 'pay' }, null), ...after(2)], [], { call_1: NONE, call_2: BOB }],
    ['every item stands at one place, and the opened one was cut off', [...after(0), opened(begun, 0), piece(begun, 0, '{"to":')], [], { call_2: BOB }],
    ['every item stands at one place, and arguments.done of the opened one is empty', [...after(0), opened(begun, 0), argsDone(begun, 0, '')], [], { call_2: BOB }],
    ['both have one item id, and the place of the piece tells them apart', [opened(begun, 0), piece(begun, 0, ANN), done(twin(BOB), 1), ...after(2)], [], { call_1: BOB, call_2: BOB }],
    ['both have one item id, and the call_id of the piece is that of the finished one', [opened(begun, 0), under('call_1', piece(begun, null, ANN)), done(twin(''), 1), ...after(2)], [], { call_1: ANN, call_2: BOB }],
    ['both have one item id, and an arguments.done without a place is empty', [opened(begun, 0), argsDone(begun, null, ''), done(twin(BOB), 1), ...after(2)], [], { call_1: BOB, call_2: BOB }],
    ['the end lists both', [...sent(null), done(bare, null), ...after(null)], [call(0, ANN), bare, next], { call_0: ANN, call_1: NONE, call_2: BOB }],
  ])('control, %s: the calls are given', async (_name, events, output, calls) => {
    expect(await send(events, output)).toEqual({ calls, end });
  });
});

describe.each<[string, JsonObject[], JsonObject, string]>([...ENDS, ['with a normal end', [], {}, 'stop']])('a stream, %s: whose arguments they are', (_end, message, reason, end) => {
  const [one, two] = [call(0, ''), call(1, '')];
  const piece = (item: JsonObject, at: number | null, delta: string): JsonObject => ({ type: 'response.function_call_arguments.delta', ...place(at), item_id: item.id!, delta });
  const whole = (item: JsonObject, at: number | null): JsonObject[] => [opened(item, at), done(item, at)];
  const next = whole(call(2, BOB), 2);
  const send = (events: JsonObject[], output: JsonObject[] = [], over: JsonObject = {}): Promise<Seen> => streamed(events, { ...reason, ...over, output: [...output, ...message] });
  const FAILED: Seen = { calls: {}, end: 'error:stream_decode_error' };

  it.each<[string, JsonObject[]]>([
    ['a piece', [opened(one, null), piece(one, 1, ANN), done(one, null), ...whole(two, 1), ...next]],
    ['an arguments.done', [opened(one, null), argsDone(one, 1, ANN), done(one, null), ...whole(two, 1), ...next]],
    ['a piece, where the other call has its own arguments', [opened(one, null), piece(one, 1, ANN), done(one, null), ...whole(call(1, BOB), 1), ...next]],
    ['a piece, where the other call is only opened', [opened(two, 1), opened(one, null), piece(one, 1, ANN), done(one, null), ...next]],
  ])('%s for a call without a place stands at the place of another call: the stream fails, with no call', async (_name, events) => {
    expect(await send(events)).toEqual(FAILED);
  });

  it.each<[string, JsonObject[], Record<string, string>]>([
    ['only the pieces have a place', [opened(one, null), piece(one, 0, ANN), done(one, null), opened(call(2, ''), null), piece(call(2, ''), 1, BOB), done(call(2, ''), null)], { call_0: ANN, call_2: BOB }],
    ['each piece stands at the place of its call', [opened(one, 0), piece(one, 0, ANN), done(one, 0), opened(two, 1), piece(two, 1, BOB), done(two, 1), ...next], { call_0: ANN, call_1: BOB, call_2: BOB }],
    ['an arguments.done at the place of another call is empty', [opened(one, null), piece(one, null, ANN), argsDone(one, 1, ''), done(one, null), ...whole(call(1, BOB), 1), ...next], { call_0: ANN, call_1: BOB, call_2: BOB }],
    ['two calls have one item id, and the piece stands at the place of the second', [opened(one, 0), opened({ ...two, id: 'fc_0' }, 1), piece(one, 1, ANN), done(one, 0), done({ ...two, id: 'fc_0' }, 1), ...next], { call_0: NONE, call_1: ANN, call_2: BOB }],
  ])('control, %s: the calls are given', async (_name, events, calls) => {
    expect(await send(events)).toEqual({ calls, end });
  });

  it('control, the reply has no status, and only the listed item has the arguments: the call gets them', async () => {
    expect(await send([...whole(one, 0), ...next], [call(0, ANN), call(2, BOB)], { status: null })).toEqual({ calls: { call_0: ANN, call_2: BOB }, end });
  });

  // The pieces of one call, each named as the row says, with a piece of another call between them.
  // Joined by the way they are named, the last text would still be JSON: {"a":120}.
  const CUTS = [['{"to"', ':"A', 'nn"}'], ['{"a":1', '0', '}'], ['{"a":1', '0', '2', '}']];
  const byItem: JsonObject = { item_id: 'fc_0' };
  const byPlace: JsonObject = { output_index: 0 };
  it.each<[string, JsonObject[], boolean]>([
    ['item id / item id and place / item id', [byItem, { ...byItem, ...byPlace }], false],
    ['item id / item id and place / item id, and finished whole', [byItem, { ...byItem, ...byPlace }], true],
    ['item id / item id and call_id / item id', [byItem, { ...byItem, call_id: 'call_0' }], false],
    ['item id / item id and call_id / item id, and finished whole', [byItem, { ...byItem, call_id: 'call_0' }], true],
    ['place / item id / place, and finished whole', [byPlace, byItem], true],
  ])('control, the pieces of one call named by %s: they are joined in the order they came', async (_name, ways, isWhole) => {
    for (const cut of CUTS) {
      const [first, ...rest] = cut.map((delta, at): JsonObject => ({ type: 'response.function_call_arguments.delta', ...ways[at % 2], delta }));
      const events = [opened(one, 0), opened(two, 1), first!, piece(two, 1, BOB), ...rest, done(call(0, isWhole ? cut.join('') : null), 0), done(two, 1)];
      expect(await send(events)).toEqual({ calls: { call_0: cut.join(''), call_1: BOB }, end });
    }
  });

  it('control, an item finished as incomplete with arguments, listed as completed without: the stream fails, with no call', async () => {
    expect(await send([done({ ...call(0, ANN), status: 'incomplete' }, 0), ...next], [one, call(2, BOB)])).toEqual(FAILED);
  });
});

describe.each<[string, JsonObject]>([['completed', {}], ['missing', { status: null }]])('a reply that is not streamed, its status %s', (_status, status) => {
  describe.each(FORMS)('arguments %s', (_form, args, last) => {
    // Without an item status the reply is not taken for one that asks for tools.
    const bare = (at: number, given: Args): JsonObject => ({ ...call(at, given), status: null });

    it('at the token limit, a message after the last call', async () => {
      expect(await whole([call(0, ANN), call(1, args), TEXT], { ...status, ...LIMIT })).toEqual({ calls: { call_0: ANN, call_1: last }, end: 'stop' });
    });

    it('at the token limit, the last call at the end', async () => {
      expect(await whole([call(0, ANN), bare(1, args)], { ...status, ...LIMIT })).toEqual({ calls: { call_0: ANN, call_1: last }, end: 'unknown' });
    });

    it('declined, a message after the last call', async () => {
      expect(await whole([call(0, ANN), call(1, args), DECLINED], status)).toEqual({ calls: { call_0: ANN, call_1: last }, end: 'refusal' });
    });

    it('declined, the last call at the end', async () => {
      expect(await whole([DECLINED, call(0, ANN), call(1, args)], status)).toEqual({ calls: { call_0: ANN, call_1: last }, end: 'refusal' });
    });

    it('a call before the last one takes none', async () => {
      expect(await whole([call(0, args), call(1, BOB), TEXT], { ...status, ...LIMIT })).toEqual({ calls: { call_0: NONE, call_1: BOB }, end: 'stop' });
      expect(await whole([DECLINED, call(0, args), call(1, BOB)], status)).toEqual({ calls: { call_0: NONE, call_1: BOB }, end: 'refusal' });
    });

    it('with a normal end: the last call takes none', async () => {
      expect(await whole([call(0, ANN), call(1, args), TEXT], status)).toEqual({ calls: { call_0: ANN, call_1: NONE }, end: 'stop' });
      expect(await whole([call(0, ANN), bare(1, args)], status)).toEqual({ calls: { call_0: ANN, call_1: NONE }, end: 'unknown' });
    });

    it('at the token limit, a completed call at the end: refused, as with any reason', async () => {
      expect(await whole([call(0, ANN), call(1, args)], { ...status, ...LIMIT })).toEqual({ calls: {}, end: 'error:tool_loop_not_supported' });
    });
  });
});
