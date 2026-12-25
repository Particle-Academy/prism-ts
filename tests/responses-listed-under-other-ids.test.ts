import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, StreamEndEvent, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// OpenAI Responses: the completed response lists the calls of its stream once
// more. A server may list them under other ids than it streamed. Such a call is
// the streamed one: the app gets it once, under the ids it was streamed under.

const ANN = '{"to":"Ann","cc":"Bob"}';
const item = (n: number, over: JsonObject = {}): JsonObject => ({ type: 'function_call', id: `fc_${n}`, call_id: `call_${n}`, name: 'mail', status: 'completed', arguments: ANN, ...over });
/** The same call as the completed response lists it: under ids no event named. */
const other = (n: number, over: JsonObject = {}): JsonObject => item(n, { id: `other_${n}`, call_id: `another_${n}`, ...over });
const added = (n: number): JsonObject => ({ type: 'response.output_item.added', output_index: n, item: item(n, { status: 'in_progress', arguments: '' }) });
const pieces = (n: number): JsonObject[] => [ANN.slice(0, 9), ANN.slice(9)].map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: n, item_id: `fc_${n}`, delta }));
const whole = (n: number): JsonObject => ({ type: 'response.function_call_arguments.done', output_index: n, item_id: `fc_${n}`, arguments: ANN });
const done = (n: number, over: JsonObject = {}): JsonObject => ({ type: 'response.output_item.done', output_index: n, item: item(n, over) });

/** An app that runs each call it gets once the stream has ended. */
async function app(events: JsonObject[], output: JsonObject[], history: Message[] = []): Promise<JsonObject> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', status: 'completed', output, usage: { input_tokens: 1, output_tokens: 1 } } }];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const calls: ToolCallEvent[] = [];
  const errors: string[] = [];
  let ended = false;
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withMessages([...history, new UserMessage('q')]).asStream()) {
    if (event instanceof ToolCallEvent) calls.push(event);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof StreamEndEvent) ended = true;
  }
  const ran = ended ? calls.filter(({ toolCall }) => !toolCall.hasMalformedArguments()).map(({ toolCall }) => JSON.stringify(toolCall.parsedArguments())) : [];
  return { calls: calls.map(({ toolCall, messageId }) => [toolCall.id, toolCall.resultId, messageId]), ran, errors, ended };
}

const streamedAs = (n: number): JsonValue => [`call_${n}`, null, `fc_${n}`];
const listedAs = (n: number): JsonValue => [`another_${n}`, null, `other_${n}`];
const gives = (calls: JsonValue[], ran: string[] = calls.map(() => ANN)): JsonObject => ({ calls, ran, errors: [], ended: true });
const fails = (code: string): JsonObject => ({ calls: [], ran: [], errors: [code], ended: false });

describe('a listed call with the ids it was streamed under', () => {
  it('control, the ordinary stream: opened, its pieces, finished, listed: one call', async () => {
    expect(await app([added(0), ...pieces(0), whole(0), done(0)], [item(0)])).toEqual(gives([streamedAs(0)]));
  });

  it('control: two equal calls are two', async () => {
    expect(await app([done(0), done(1)], [item(0), item(1)])).toEqual(gives([streamedAs(0), streamedAs(1)]));
  });
});

describe('a listed call under other ids, with the name and arguments of a streamed one', () => {
  it.each<[string, JsonObject[]]>([
    ['opened, its pieces, finished', [added(0), ...pieces(0), whole(0), done(0)]],
    ['finished only', [done(0)]],
    ['opened, its pieces and its whole arguments, with no finished item', [added(0), ...pieces(0), whole(0)]],
    ['opened and its pieces, and nothing that finishes it', [added(0), ...pieces(0)]],
    ['its pieces, and a finished item without arguments', [added(0), ...pieces(0), done(0, { arguments: '' })]],
  ])('streamed as %s: one call, under the ids it was streamed under', async (_label, events) => {
    expect(await app(events, [other(0)])).toEqual(gives([streamedAs(0)]));
  });

  it.each<[string, JsonValue, JsonValue, string]>([
    ['with its keys in another order and with spaces', ANN, '{ "cc": "Bob", "to": "Ann" }', ANN],
    ['as an object', ANN, { to: 'Ann', cc: 'Bob' }, ANN],
    ['with an escaped letter', ANN, String.raw`{"to":"\u0041nn","cc":"Bob"}`, ANN],
    ['with a number written another way', '{"n":1}', '{"n":1.0}', '{"n":1}'],
    ['missing, where it was streamed as an empty object', '{}', null, '{}'],
    ['empty, where it was streamed as an empty object', '{}', '', '{}'],
  ])('its arguments %s: one call', async (_label, streamed, listed, ran) => {
    expect(await app([done(0, { arguments: streamed })], [other(0, { arguments: listed })])).toEqual(gives([streamedAs(0)], [ran]));
  });

  it('the same text that cannot be read: one call, marked so', async () => {
    expect(await app([done(0, { arguments: '{"to":' })], [other(0, { arguments: '{"to":' })])).toEqual(gives([streamedAs(0)], []));
  });

  it.each<[string, JsonObject]>([['no id at all', { id: null, call_id: null }], ['an empty call_id', { call_id: '' }]])('listed with %s: one call, under the ids it was streamed under', async (_label, ids) => {
    expect(await app([done(0)], [other(0, ids)])).toEqual(gives([streamedAs(0)]));
  });

  it('two equal calls, both listed under other ids: two, not four and not one', async () => {
    expect(await app([done(0), done(1)], [other(0), other(1)])).toEqual(gives([streamedAs(0), streamedAs(1)]));
  });

  it('two equal calls, one listed under its own ids and one under others: two', async () => {
    expect(await app([done(0), done(1)], [other(0), item(1)])).toEqual(gives([streamedAs(0), streamedAs(1)]));
  });

  it('two calls listed the other way round under other ids: each keeps its own arguments', async () => {
    const bob = '{"to":"Bob"}';
    expect(await app([done(0), done(1, { arguments: bob })], [other(1, { arguments: bob }), other(0)])).toEqual(gives([streamedAs(0), streamedAs(1)], [ANN, bob]));
  });

  it('listed under the ids of an earlier call of the conversation: one call, under the ids it was streamed under', async () => {
    const history = [new UserMessage('p'), new AssistantMessage('', [new ToolCall('other_0', 'mail', {}, 'another_0')]), new ToolResultMessage([new ToolResult('other_0', 'mail', {}, 'sent', 'another_0')])];
    expect(await app([done(0)], [other(0)], history)).toEqual(gives([streamedAs(0)]));
  });

  it('listed as incomplete: the stream fails, with no call', async () => {
    expect(await app([done(0)], [other(0, { status: 'incomplete' })])).toEqual(fails('stream_decode_error'));
  });

  it('streamed with a key twice, listed with it once: the stream fails, with no call', async () => {
    expect(await app([done(0, { arguments: '{"to":"Bob","to":"Ann"}' })], [other(0, { arguments: '{"to":"Ann"}' })])).toEqual(fails('stream_decode_error'));
  });
});

describe('listed calls that no streamed call is left for', () => {
  it('beside a streamed call listed under its own ids: each is given, also when they are equal', async () => {
    expect(await app([done(0)], [item(0), other(1)])).toEqual(gives([streamedAs(0), listedAs(1)]));
  });

  it('two equal ones under other ids, and one was streamed: two calls', async () => {
    expect(await app([done(0)], [other(0), other(1)])).toEqual(gives([streamedAs(0), listedAs(1)]));
  });

  it('nothing was streamed: given', async () => {
    expect(await app([], [other(0)])).toEqual(gives([listedAs(0)]));
  });

  it.each<[string, JsonObject, string]>([
    ['no name', { name: '' }, 'invalid_tool_call_id'],
    ['an empty call_id', { call_id: '' }, 'invalid_tool_call_id'],
    ['the status incomplete', { status: 'incomplete' }, 'stream_decode_error'],
  ])('one with %s is checked as any other: refused, with no call', async (_label, over, code) => {
    expect(await app([done(0)], [item(0), other(1, over)])).toEqual(fails(code));
  });
});

describe('streamed calls that the completed response does not list', () => {
  it.each<[string, JsonObject[]]>([['lists nothing', []], ['lists the other one', [item(1)]], ['lists the other one under other ids', [other(1)]]])('it %s: both are given', async (_label, output) => {
    expect(await app([done(0), done(1)], output)).toEqual(gives([streamedAs(0), streamedAs(1)]));
  });
});

describe('a streamed call and a listed one are both left', () => {
  it.each<[string, JsonObject]>([
    ['other arguments', { arguments: '{"to":"Bob"}' }],
    ['no arguments', { arguments: null }],
    ['arguments that cannot be read', { arguments: '{"to":' }],
    ['another name', { name: 'pay' }],
    ['no name', { name: '' }],
  ])('the listed one has %s: the stream fails, with no call', async (_label, over) => {
    expect(await app([done(0)], [other(0, over)])).toEqual(fails('stream_decode_error'));
    expect(await app([done(0), done(1)], [other(0, over), item(1)])).toEqual(fails('stream_decode_error'));
  });
});
