import { describe, expect, it } from 'vitest';
import { AssistantMessage, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// OpenAI Responses pairs a result with its call by call_id: the result id, else
// the id. An empty item id is never a pairing key and is never sent. Any other
// item id, one made only of invisible codepoints included, is sent as given, and
// two calls cannot share it. A conversation whose server omits the
// function_call item id keeps working from its second step on. Assertions read
// only the refusal code, the request count and the items sent.

const INVISIBLE = [
  0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
  0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
];
const label = (codepoint: number): string => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`;
const OK = { id: 'x', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };

type Entry = 'text' | 'structured' | 'stream';
async function send(messages: Message[], entry: Entry = 'text'): Promise<{ code: string | null; requests: number; items: JsonValue[] }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) }); };
  const streamTransport = (request: HttpRequest) => {
    sent.push(request);
    const events = [{ type: 'response.completed', response: OK }];
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((e) => `event: ${e.type}\ndata: ${JSON.stringify(e)}\n\n`).join(''); })() });
  };
  const config = { apiKey: 'k', transport, streamTransport };
  try {
    if (entry === 'text') await Prism.text().using('openai', 'm', config).withMessages(messages).asText();
    else if (entry === 'structured') await Prism.structured().using('openai', 'm', config).withSchema(new ObjectSchema('result', 'Result', [new StringSchema('value', 'Value')])).withMessages(messages).asStructured();
    else for await (const event of Prism.text().using('openai', 'm', config).withMessages(messages).asStream()) void event;
  } catch (error) {
    if (sent.length === 0) return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: 0, items: [] };
  }
  const body = JSON.parse(String(sent[0]?.body)) as JsonObject;
  return { code: null, requests: sent.length, items: (body.input as JsonObject[]).filter((item) => item.type !== undefined) };
}

const U = (text = 'q'): UserMessage => new UserMessage(text);
const fc = (callId: string, extra: JsonObject = {}): JsonObject => ({ type: 'function_call', ...extra, call_id: callId, name: 'lookup', arguments: '{"q":"a"}' });
const out = (callId: string, output: string): JsonObject => ({ type: 'function_call_output', call_id: callId, output });

/** Two steps; each call and its result carry `id` as their id and call_N as their result id. */
function twoSteps(id: string, stored: (callId: string) => JsonObject | null = () => null): Message[] {
  const step = (n: number): Message[] => {
    const callId = `call_${n}`;
    const item = stored(callId);
    return [
      new AssistantMessage('', [new ToolCall(id, 'lookup', { q: 'a' }, callId)], item === null ? {} : { output_items: [item] }),
      new ToolResultMessage([new ToolResult(id, 'lookup', {}, `r${n}`, callId)]),
    ];
  };
  return [U(), ...step(1), U('m'), ...step(2), U('e')];
}
const expectedTwoSteps = [fc('call_1'), out('call_1', 'r1'), fc('call_2'), out('call_2', 'r2')];

describe('Responses: an empty id is no pairing key', () => {
  it.each(['text', 'structured', 'stream'] as const)('two steps whose calls and results have an empty id are sent under their call_ids (%s)', async (entry) => {
    expect(await send(twoSteps(''), entry)).toEqual({ code: null, requests: 1, items: expectedTwoSteps });
  });

  it.each(INVISIBLE.map((codepoint) => [label(codepoint), String.fromCodePoint(codepoint)] as const))('two steps whose calls share the id %s alone are refused, sending nothing', async (_label, id) => {
    expect(await send(twoSteps(id))).toEqual({ code: 'duplicate_tool_call_id', requests: 0, items: [] });
  });

  it('control: two steps whose calls share a visible id are refused the same way', async () => {
    expect(await send(twoSteps('fc_1'))).toEqual({ code: 'duplicate_tool_call_id', requests: 0, items: [] });
  });

  it('stored function_calls with an empty item id are sent under their call_ids, without the item id', async () => {
    expect(await send(twoSteps('', (callId) => fc(callId, { id: '' })))).toEqual({ code: null, requests: 1, items: expectedTwoSteps });
  });

  it.each([['U+200B', '\u200b'], ['fc_1', 'fc_1']] as const)('two stored function_calls that share the item id %s are refused, sending nothing', async (_label, itemId) => {
    expect(await send(twoSteps('', (callId) => fc(callId, { id: itemId })))).toEqual({ code: 'unreplayable_stored_content', requests: 0, items: [] });
  });

  it('stored function_calls with item ids are sent with them, under their call_ids', async () => {
    const result = await send(twoSteps('', (callId) => fc(callId, { id: `fc_${callId}` })));
    expect(result).toEqual({ code: null, requests: 1, items: [fc('call_1', { id: 'fc_call_1' }), out('call_1', 'r1'), fc('call_2', { id: 'fc_call_2' }), out('call_2', 'r2')] });
  });

  it('a conversation built from parsed replies with no item id keeps working', async () => {
    const reply = (callId: string): JsonObject => ({ id: 'resp', model: 'm', status: 'completed', output: [{ type: 'function_call', call_id: callId, name: 'lookup', arguments: '{"q":"a"}' }], usage: { input_tokens: 1, output_tokens: 1 } });
    let history: Message[] = [U()];
    for (const n of [1, 2]) {
      const body = reply(`call_${n}`);
      const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
      const response = await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withMessages(history).asText().catch((error: unknown) => error);
      expect(response).not.toBeInstanceOf(Error);
      const parsed = response as { messages: Message[]; toolCalls: ToolCall[] };
      const call = parsed.toolCalls[0]!;
      history = [...parsed.messages, new ToolResultMessage([new ToolResult(call.id, call.name, {}, `r${n}`, call.resultId)]), U(`m${n}`)];
    }
    for (const entry of ['text', 'structured', 'stream'] as const) {
      const result = await send(history, entry);
      expect(result).toMatchObject({ code: null, requests: 1 });
      expect(result.items.filter((item) => (item as JsonObject).type !== 'message')).toEqual(expectedTwoSteps);
    }
  });

  it('control: a result whose own id names another call is still refused', async () => {
    const messages = [U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')]), new ToolResultMessage([new ToolResult('fc_other', 'lookup', {}, 'r', 'call_1')]), U('e')];
    expect(await send(messages)).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  });

  it('a result with an empty id and no result id answers the one call with an empty id, and is sent under its call_id', async () => {
    const messages = [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' }, 'call_1')]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r')]), U('e')];
    expect(await send(messages)).toEqual({ code: null, requests: 1, items: [fc('call_1'), out('call_1', 'r')] });
  });

  // A result with an empty id is filed only under a call whose id is empty too:
  // its result id may not be the call_id of a call with an id.
  it.each(['text', 'structured', 'stream'] as const)('a result with an empty id whose result id is the call_id of a call with an id is refused, sending nothing (%s)', async (entry) => {
    const messages = [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('call_2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r1', 'call_1'), new ToolResult('', 'lookup', {}, 'r2', 'call_2')]), U('e')];
    expect(await send(messages, entry)).toEqual({ code: 'unresolved_tool_result', requests: 0, items: [] });
  });

  it.each(['text', 'structured', 'stream'] as const)('a result with an empty id answering the only call, which has an id, is refused, sending nothing (%s)', async (entry) => {
    const messages = [U(), new AssistantMessage('', [new ToolCall('call_2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r2', 'call_2')]), U('e')];
    expect(await send(messages, entry)).toEqual({ code: 'unresolved_tool_result', requests: 0, items: [] });
  });

  it('control: the same call answered under its own id is sent', async () => {
    const messages = [U(), new AssistantMessage('', [new ToolCall('call_2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('call_2', 'lookup', {}, 'r2')]), U('e')];
    expect(await send(messages)).toEqual({ code: null, requests: 1, items: [{ type: 'function_call', call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' }, out('call_2', 'r2')] });
  });
});

// Every stored item type: an empty item id is never sent, and the item is sent
// without it; one made of an invisible codepoint is sent as given. A reasoning
// id that is empty adds no reasoning item; any other adds one under it.
const INVISIBLE_IDS: readonly (readonly [string, string])[] = INVISIBLE.map((codepoint) => [label(codepoint), String.fromCodePoint(codepoint)] as const);
const ITEM_IDS: readonly (readonly [string, string, JsonObject])[] = [['an empty id is sent without it', '', {}], ...INVISIBLE_IDS.map(([name, id]) => [`the id ${name} is sent with it`, id, { id }] as const)];
const REASONING_IDS: readonly (readonly [string, string, readonly JsonObject[]])[] = [['empty adds no reasoning item', '', []], ...INVISIBLE_IDS.map(([name, id]): readonly [string, string, readonly JsonObject[]] => [`${name} adds one under it`, id, [{ type: 'reasoning', id, summary: [] }]])];
const message = (extra: JsonObject): JsonObject => ({ type: 'message', ...extra, role: 'assistant', content: [{ type: 'output_text', text: 'hi' }] });
const reasoning = (extra: JsonObject): JsonObject => ({ type: 'reasoning', ...extra, summary: [] });

describe('Responses: an empty item id is never sent and any other is sent as given, on any item type', () => {
  it.each(ITEM_IDS)('a stored message item with %s', async (_label, id, sentId) => {
    const result = await send([U(), new AssistantMessage('hi', [], { output_items: [message({ id })] }), U('e')]);
    expect(result).toMatchObject({ code: null, requests: 1 });
    expect(result.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([message(sentId)]);
  });

  it.each(ITEM_IDS)('a stored reasoning item with %s', async (_label, id, sentId) => {
    const result = await send([U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [reasoning({ id }), fc('call_1', { id: 'fc_1' })] }), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'r1', 'call_1')]), U('e')]);
    expect(result).toMatchObject({ code: null, requests: 1 });
    expect(result.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([reasoning(sentId), fc('call_1', { id: 'fc_1' }), out('call_1', 'r1')]);
  });

  it.each(REASONING_IDS)('a call whose reasoning id is %s', async (_label, id, added) => {
    const call = new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1', id, []);
    const result = await send([U(), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'r1', 'call_1')]), U('e')]);
    expect(result).toMatchObject({ code: null, requests: 1 });
    expect(result.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([...added, fc('call_1', { id: 'fc_1' }), out('call_1', 'r1')]);
  });

  it('control: stored message and reasoning items keep their ids, and a reasoning id adds its item', async () => {
    const stored = await send([U(), new AssistantMessage('hi', [], { output_items: [reasoning({ id: 'rs_1' }), message({ id: 'msg_1' })] }), U('e')]);
    expect(stored.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([reasoning({ id: 'rs_1' }), message({ id: 'msg_1' })]);
    const call = new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1', 'rs_2', []);
    const built = await send([U(), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'r1', 'call_1')]), U('e')]);
    expect(built.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([{ type: 'reasoning', id: 'rs_2', summary: [] }, fc('call_1', { id: 'fc_1' }), out('call_1', 'r1')]);
  });
});

// Turn 2 holds a stored item whose own id is the call_id of turn 1's call. An
// item id and a call_id name different things, so this alone refuses nothing:
// each output goes out under its own call_id. Only where both CALLS carry that
// value as their id can a result not say which one it answers.
describe('Responses: a stored item whose id is the call_id of an earlier call', () => {
  /** How the first call names itself: with an item id, as a whole reply without item ids gives it, or as a stream gives it. */
  const FIRST: Record<string, [string, string | null]> = { 'its own item id': ['fc_1', 'call_1'], 'an empty id beside its call_id': ['', 'call_1'], 'its call_id as its id': ['call_1', null] };
  /** The second call is read from a whole reply (its id is the item id), or from a stream (its id is its call_id). */
  const SECOND: Record<string, [string, string | null]> = { 'the item id': ['call_1', 'call_2'], 'its call_id': ['call_2', null] };
  const chat = ([id, resultId]: [string, string | null], [secondId, secondResultId]: [string, string | null], answered: boolean, result: [string, string | null] = [secondId, secondResultId]): Message[] => [
    U(), new AssistantMessage('', [new ToolCall(id, 'lookup', { q: 'a' }, resultId)]), ...(answered ? [new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r1', resultId)])] : []),
    U('m'), new AssistantMessage('', [new ToolCall(secondId, 'lookup', { q: 'b' }, secondResultId)], { output_items: [{ type: 'function_call', id: 'call_1', call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' }] }),
    new ToolResultMessage([new ToolResult(result[0], 'lookup', {}, 'r2', result[1])]), U('e'),
  ];
  const second = { type: 'function_call', id: 'call_1', call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' };

  it.each<[string, string, boolean]>([
    ['its own item id', 'the item id', true],
    ['its own item id', 'the item id', false],
    ['an empty id beside its call_id', 'the item id', true],
    ['an empty id beside its call_id', 'the item id', false],
    ['its own item id', 'its call_id', true],
    ['its own item id', 'its call_id', false],
    ['an empty id beside its call_id', 'its call_id', true],
    ['an empty id beside its call_id', 'its call_id', false],
    ['its call_id as its id', 'its call_id', true],
    ['its call_id as its id', 'its call_id', false],
  ])('the first call has %s, the second has %s as its id, the first is answered: %s: sent, each output under its own call_id', async (first, other, answered) => {
    const own = first === 'its own item id' ? { id: 'fc_1' } : {};
    expect(await send(chat(FIRST[first]!, SECOND[other]!, answered))).toEqual({
      code: null, requests: 1, items: [fc('call_1', own), ...(answered ? [out('call_1', 'r1')] : []), second, out('call_2', 'r2')],
    });
  });

  it.each([true, false])('both calls have that value as their id, the first is answered: %s: refused, sending nothing', async (answered) => {
    expect(await send(chat(FIRST['its call_id as its id']!, SECOND['the item id']!, answered))).toEqual({ code: 'duplicate_tool_call_id', requests: 0, items: [] });
  });

  // The second call's id is the first call's call_id, and its result has that id and no result id: it could answer either.
  it.each<[string, boolean]>([
    ['its own item id', true],
    ['its own item id', false],
    ['an empty id beside its call_id', true],
    ['an empty id beside its call_id', false],
  ])('the first call has %s, the first is answered: %s, the second is answered under the shared value without a result id: refused, sending nothing', async (first, answered) => {
    expect(await send(chat(FIRST[first]!, SECOND['the item id']!, answered, ['call_1', null]))).toEqual({ code: 'unresolved_tool_result', requests: 0, items: [] });
  });
});

describe('a host-built call with a non-string id field', () => {
  it.each([5, null, { id: 'rs_1' }, ['rs_1']] as const)('a reasoning id of %j adds no reasoning item, and nothing throws', async (value) => {
    const call = new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1', value as unknown as string, []);
    const result = await send([U(), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'r1', 'call_1')]), U('e')]);
    expect(result).toMatchObject({ code: null, requests: 1 });
    expect(result.items.filter((item) => (item as JsonObject).role !== 'user')).toEqual([fc('call_1', { id: 'fc_1' }), out('call_1', 'r1')]);
  });
});

describe('Responses: a result pairs by its call_id, and an id it carries must be its call\'s', () => {
  const two = (result: ToolResult): Message[] => [U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_2')]), new ToolResultMessage([result, new ToolResult('fc_2', 'lookup', {}, 'r2', 'call_2')]), U('e')];
  const refused = { code: 'unresolved_tool_result', requests: 0 };

  it.each(['text', 'structured', 'stream'] as const)('an id naming no call of the request, beside call_1\'s call_id, is refused (%s)', async (entry) => {
    expect(await send(two(new ToolResult('zz', 'lookup', {}, 'r1', 'call_1')), entry)).toMatchObject(refused);
  });

  it.each(['text', 'structured', 'stream'] as const)('an id naming another call, beside call_1\'s call_id, is refused (%s)', async (entry) => {
    expect(await send([U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_2')]), new ToolResultMessage([new ToolResult('fc_2', 'lookup', {}, 'r1', 'call_1'), new ToolResult('fc_2', 'lookup', {}, 'r2', 'call_2')]), U('e')], entry)).toMatchObject({ requests: 0 });
    expect(await send([U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_2')]), new ToolResultMessage([new ToolResult('fc_2', 'lookup', {}, 'r1', 'call_1')]), U('e')], entry)).toMatchObject(refused);
  });

  it.each(['text', 'structured', 'stream'] as const)('the call\'s own id, beside its call_id, is sent under the call_id (%s)', async (entry) => {
    const outcome = await send(two(new ToolResult('fc_1', 'lookup', {}, 'r1', 'call_1')), entry);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.items.filter((item) => (item as JsonObject).type === 'function_call_output')).toEqual([out('call_1', 'r1'), out('call_2', 'r2')]);
  });

  it.each([['an empty', ''], ...INVISIBLE.map((codepoint) => [label(codepoint), String.fromCodePoint(codepoint)] as const)] as const)('%s id, beside call_1\'s call_id, names no call: refused, sending nothing', async (_label, id) => {
    const outcome = await send(two(new ToolResult(id, 'lookup', {}, 'r1', 'call_1')));
    expect(outcome).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  });
});
