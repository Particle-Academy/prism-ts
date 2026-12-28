import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent } from '../src/index.js';

// OpenAI Responses gives a function_call an item id beside its call_id. Two
// calls of a whole reply under one item id are refused when they are received:
// the item id is the id the app gets. A streamed call comes under its call_id,
// so there both are received. Only a call's own item id counts: one that is missing, null
// or empty is the same as no other, and a stream event's own item_id is not
// read as the call's. What is checked is the calls received and the bytes sent.

const WAYS = ['text', 'structured', 'stream'] as const;
type Way = (typeof WAYS)[number];
const SHARED = 'A provider step gives two of its calls the same id, so the step was refused.';
const ABSENT = Symbol('no id');

/** A function_call item; its item id is left out when ABSENT. */
const item = (id: JsonValue | typeof ABSENT, callId: string): JsonObject => ({ type: 'function_call', ...(typeof id === 'symbol' ? {} : { id }), call_id: callId, name: 'lookup', arguments: `{"q":"${callId}"}`, status: 'completed' });

type Outcome = { code: string | null; text: string | null; requests: number; calls: ToolCall[]; items: string[] };

async function send(way: Way, messages: Message[], reply: JsonObject[], eventItemId: string | null = null, told: JsonObject[] | null = null): Promise<Outcome> {
  const sent: HttpRequest[] = [];
  const body: JsonObject = { id: 'r', model: 'm', status: 'completed', output: [...reply, { type: 'message', status: 'completed', role: 'assistant', content: [{ type: 'output_text', text: '{"v":"x"}' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  const events: JsonObject[] = [...(told ?? reply.map((one, n) => ({ type: 'response.output_item.done', output_index: n, ...(eventItemId === null ? {} : { item_id: eventItemId }), item: one }))), { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } }];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })() }); };
  const config = { apiKey: 'k', transport, streamTransport };
  let code: string | null = null;
  let text: string | null = null;
  let calls: ToolCall[] = [];
  try {
    if (way === 'text') calls = [...(await Prism.text().using('openai', 'm', config).withMessages(messages).asText()).toolCalls];
    else if (way === 'structured') calls = [...(await Prism.structured().using('openai', 'm', config).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).asStructured()).toolCalls];
    else {
      for await (const event of Prism.text().using('openai', 'm', config).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) {
        if (event instanceof ToolCallEvent) calls.push(event.toolCall);
        if (event instanceof ErrorEvent) { code = String(event.toObject().code); text = String(event.toObject().message); }
      }
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
    text = error.message;
  }
  const input = sent[0] === undefined ? [] : (JSON.parse(String(sent[0].body)) as JsonObject).input as JsonObject[];
  const items = input.flatMap((one) => (one.type === 'function_call' ? [`call ${String(one.id ?? 'no item id')} ${String(one.call_id)} ${String(one.arguments)}`] : one.type === 'function_call_output' ? [`output ${String(one.call_id)} ${String(one.output)}`] : []));
  return { code, text, requests: sent.length, calls, items };
}

const Q = (): Message[] => [new UserMessage('q')];
/** The call_id a call's result is sent under. */
const key = (call: ToolCall): string => call.resultId ?? call.id;
/** The turn that made these calls, and a result for each, built from what was received. */
const answered = (calls: ToolCall[]): Message[] => [new AssistantMessage('', [...calls]), new ToolResultMessage(calls.map((call) => new ToolResult(call.id, 'lookup', {}, `r ${key(call)}`, call.resultId)))];

/** An earlier step of a whole reply: item id fc_1, call_id call_1. */
const wholeStep = (): Message[] => [...Q(), ...answered([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')])];

describe.each(['text', 'structured'] as const)('%s: two calls of one whole reply under one item id', (way) => {
  it('two calls sharing one: refused as one step, and no call is received', async () => {
    expect(await send(way, Q(), [item('fc_1', 'call_1'), item('fc_1', 'call_2')])).toMatchObject({ code: 'duplicate_tool_call_id', text: SHARED, calls: [] });
  });

  it('two of three calls sharing one, not next to each other: refused the same', async () => {
    expect(await send(way, Q(), [item('fc_1', 'call_1'), item('fc_2', 'call_2'), item('fc_1', 'call_3')])).toMatchObject({ code: 'duplicate_tool_call_id', text: SHARED, calls: [] });
  });

  it('an item id of an earlier whole call, under a new call_id: refused, and no call is received', async () => {
    expect(await send(way, wholeStep(), [item('fc_1', 'call_2')])).toMatchObject({ code: 'duplicate_tool_call_id', calls: [] });
  });
});

describe('stream: item ids used again', () => {
  const told = (n: number, id: string, callId: string, pieces: string[], placed = true): JsonObject[] => {
    const at = placed ? { output_index: n } : {};
    return [
      { type: 'response.output_item.added', output_index: n, item: { ...item(id, callId), arguments: '', status: 'in_progress' } },
      ...pieces.map((delta) => ({ type: 'response.function_call_arguments.delta', ...at, item_id: id, delta })),
      { type: 'response.function_call_arguments.done', ...at, item_id: id, arguments: pieces.join('') },
      { type: 'response.output_item.done', output_index: n, item: { ...item(id, callId), arguments: pieces.join('') } },
    ];
  };
  const one = ['{"q":', '"one"}'];
  const two = ['{"q":', '"two"}'];
  /** Both calls told at the same time, piece by piece. */
  const mixed = (left: JsonObject[], right: JsonObject[]): JsonObject[] => left.flatMap((event, n) => [event, right[n]!]);

  it.each([
    ['one after the other', [...told(0, 'fc_1', 'call_1', one), ...told(1, 'fc_1', 'call_2', two)]],
    ['at the same time', mixed(told(0, 'fc_1', 'call_1', one), told(1, 'fc_1', 'call_2', two))],
  ])('two calls of one reply under one item id, told %s: both are received under their own call_id with their own arguments, and each output goes out under its own', async (_label, events) => {
    const { code, calls } = await send('stream', Q(), [], null, events);
    expect({ code, calls: calls.map((call) => [call.id, call.resultId, call.parsedArguments()]) }).toEqual({ code: null, calls: [['call_1', null, { q: 'one' }], ['call_2', null, { q: 'two' }]] });
    const next = await send('text', [...Q(), ...answered(calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call no item id call_1 {"q":"one"}', 'call no item id call_2 {"q":"two"}', 'output call_1 r call_1', 'output call_2 r call_2']);
  });

  const nowhere = (events: JsonObject[]): JsonObject[] => events.map((event) => { const { output_index: _place, ...rest } = event; return rest; });
  const unplaced = [...told(0, 'fc_1', 'call_1', one, false), ...told(1, 'fc_1', 'call_2', two, false)];
  const placed = [...told(0, 'fc_1', 'call_1', one), ...told(1, 'fc_1', 'call_2', two)];
  /** The finished items hold these arguments instead, and the pieces are the only other source. */
  const finishedWith = (events: JsonObject[], args: string): JsonObject[] => events.filter((event) => event.type !== 'response.function_call_arguments.done')
    .map((event) => (event.type === 'response.output_item.done' ? { ...event, item: { ...(event.item as JsonObject), arguments: args } } : event));

  it.each([
    ['whose pieces have no place', unplaced],
    ['where one piece has no place', placed.map((event, at) => (at === 2 ? nowhere([event])[0]! : event))],
    ['in a stream without any place', nowhere(unplaced)],
  ])('two calls under one item id %s, each finished with its whole arguments: what is shown, run and sent back is the finished arguments', async (_label, events) => {
    const { code, calls } = await send('stream', Q(), [], null, events);
    expect({ code, calls: calls.map((call) => [call.id, call.resultId, call.parsedArguments()]) }).toEqual({ code: null, calls: [['call_1', null, { q: 'one' }], ['call_2', null, { q: 'two' }]] });
    const next = await send('text', [...Q(), ...answered(calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call no item id call_1 {"q":"one"}', 'call no item id call_2 {"q":"two"}', 'output call_1 r call_1', 'output call_2 r call_2']);
  });

  it.each([
    ['the arguments are only in pieces without a place', finishedWith(unplaced, '')],
    ['the arguments are only in the pieces of a stream without any place', finishedWith(nowhere(unplaced), '')],
    ['the finished items have none, and pieces without a place have some', finishedWith(unplaced, '{}')],
    ['the pieces of each stand at the place of the other', placed.map((event) => (String(event.type).startsWith('response.function_call_arguments') ? { ...event, output_index: 1 - Number(event.output_index) } : event))],
  ])('two calls under one item id, and %s: the stream fails, and no call is received', async (_label, events) => {
    expect(await send('stream', Q(), [], null, events)).toMatchObject({ code: 'stream_decode_error', calls: [] });
  });

  it('two calls under one item id and one call_id: refused, and no call is received', async () => {
    expect(await send('stream', Q(), [], null, [...told(0, 'fc_1', 'call_1', one), ...told(1, 'fc_1', 'call_1', two)])).toMatchObject({ code: 'duplicate_tool_call_id', calls: [] });
  });

  it('the item id of an earlier whole call under a new call_id: received, and each output goes out under its own call_id', async () => {
    const { code, calls } = await send('stream', wholeStep(), [], null, told(0, 'fc_1', 'call_2', two));
    expect({ code, ids: calls.map((call) => [call.id, call.resultId]) }).toEqual({ code: null, ids: [['call_2', null]] });
    const next = await send('text', [...wholeStep(), ...answered(calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call fc_1 call_1 {"q":"a"}', 'output call_1 r call_1', 'call no item id call_2 {"q":"two"}', 'output call_2 r call_2']);
  });

  it('the call_id of an earlier call, a new item id: refused, and no call is received', async () => {
    expect(await send('stream', wholeStep(), [], null, told(0, 'fc_2', 'call_1', two))).toMatchObject({ code: 'duplicate_tool_call_id', calls: [] });
  });
});

describe.each(WAYS)('%s: the item ids of one reply', (way) => {

  it.each([['missing', ABSENT], ['null', null], ['empty', '']] as [string, JsonValue | typeof ABSENT][])('two calls whose item ids are both %s: both are received, and each output goes out under its own call_id', async (_label, id) => {
    const { code, calls } = await send(way, Q(), [item(id, 'call_1'), item(id, 'call_2')]);
    expect(code).toBeNull();
    expect(calls.map(key)).toEqual(['call_1', 'call_2']);
    const next = await send(way, [...Q(), ...answered(calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call no item id call_1 {"q":"call_1"}', 'call no item id call_2 {"q":"call_2"}', 'output call_1 r call_1', 'output call_2 r call_2']);
  });

  it('control: two calls with an item id each are received', async () => {
    const { code, calls } = await send(way, Q(), [item('fc_1', 'call_1'), item('fc_2', 'call_2')]);
    expect(code).toBeNull();
    expect(calls.map(key)).toEqual(['call_1', 'call_2']);
  });

  it('a stored turn whose two calls share one: refused with the text for a history, sending nothing', async () => {
    const stored = [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_1', 'lookup', { q: 'b' }, 'call_2')];
    const outcome = await send(way, [...Q(), ...answered(stored)], []);
    expect(outcome).toMatchObject({ code: 'duplicate_tool_call_id', requests: 0 });
    expect(outcome.text).toBe('Two tool calls or two tool results in this request would be sent with the same id, so they could not be told apart.');
  });
});

describe('stream: what is not a call\'s own item id', () => {
  it('a stream whose calls have no item id and whose events repeat one item_id is accepted, and each output goes out under its own call_id', async () => {
    const { code, calls } = await send('stream', Q(), [item(ABSENT, 'call_1'), item(ABSENT, 'call_2')], 'fc_1');
    expect(code).toBeNull();
    const next = await send('text', [...Q(), ...answered(calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call no item id call_1 {"q":"call_1"}', 'call no item id call_2 {"q":"call_2"}', 'output call_1 r call_1', 'output call_2 r call_2']);
  });

  // A streamed call keeps no item id, so an earlier one's is not known.
  it('a later reply repeating the item id of an earlier streamed call is accepted, and each output goes out under its own call_id', async () => {
    const first = await send('stream', Q(), [item('fc_1', 'call_1')]);
    const history = [...Q(), ...answered(first.calls)];
    const second = await send('stream', history, [item('fc_1', 'call_2')]);
    expect(second.code).toBeNull();
    const next = await send('text', [...history, ...answered(second.calls)], []);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(next.items).toEqual(['call no item id call_1 {"q":"call_1"}', 'output call_1 r call_1', 'call no item id call_2 {"q":"call_2"}', 'output call_2 r call_2']);
  });
});
