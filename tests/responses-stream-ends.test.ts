import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject } from '../src/index.js';

// OpenAI Responses: how a stream ends whose last event is response.completed,
// for each status and reason of the response, and for what the stream and the
// response say of a call. A completed reply that declines, or stops at the
// token limit, drops a call it only opened; any other completed reply fails.

const ANN = '{"to":"Ann"}';
const BOB = '{"to":"Bob"}';
const item = (id: string, callId: string, args: string, over: JsonObject = {}): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'mail', status: 'completed', arguments: args, ...over });
const ann = (over: JsonObject = {}): JsonObject => item('fc_0', 'call_0', ANN, over);
const bob = (over: JsonObject = {}): JsonObject => item('fc_1', 'call_1', BOB, over);
const at = (place: number | null): JsonObject => (place === null ? {} : { output_index: place });
const added = (call: JsonObject, place: number | null): JsonObject => ({ type: 'response.output_item.added', ...at(place), item: { ...call, status: 'in_progress', arguments: '' } });
const pieces = (place: number | null): JsonObject[] => ['{"to":', '"Ann"}'].map((delta) => ({ type: 'response.function_call_arguments.delta', ...at(place), item_id: 'fc_0', delta }));
const whole = (place: number | null): JsonObject => ({ type: 'response.function_call_arguments.done', ...at(place), item_id: 'fc_0', arguments: ANN });
const done = (call: JsonObject, place: number | null): JsonObject => ({ type: 'response.output_item.done', ...at(place), item: call });
const told = (place: number | null): JsonObject[] => [added(ann(), place), ...pieces(place), whole(place)];

const ERROR = 'stream_decode_error';
const A = ['call_0', ANN];
const B = ['call_1', BOB];

interface Shape { name: string; events: JsonObject[]; output: JsonObject[]; /** The calls of a completed reply, or ERROR. */ plain: string[][] | typeof ERROR; /** The same when it declined or stopped at the token limit. */ stopped: string[][] | typeof ERROR }
const NONE: Shape = { name: 'no call', events: [], output: [], plain: [], stopped: [] };
const SHAPES: Shape[] = [
  { name: 'only opened, without pieces', events: [added(ann(), 0)], output: [], plain: ERROR, stopped: [] },
  { name: 'only opened, with pieces', events: [added(ann(), 0), ...pieces(0)], output: [], plain: ERROR, stopped: [] },
  { name: 'only opened, with arguments.done', events: told(0), output: [], plain: [A], stopped: [] },
  { name: 'opened and listed', events: [added(ann(), 0), ...pieces(0)], output: [ann()], plain: [A], stopped: [A] },
  { name: 'only listed', events: [], output: [ann()], plain: [A], stopped: [A] },
  { name: 'finished', events: [...told(0), done(ann(), 0)], output: [], plain: [A], stopped: [A] },
  { name: 'finished and listed', events: [...told(0), done(ann(), 0)], output: [ann()], plain: [A], stopped: [A] },
  { name: 'one only opened, another only finished at another place', events: [...told(0), done(bob(), 1)], output: [], plain: ERROR, stopped: [B] },
  { name: 'one only opened, another only finished, with no output_index and nothing sent for the opened one', events: [added(ann(), null), done(bob(), null)], output: [], plain: ERROR, stopped: [B] },
  { name: 'one only opened, another only finished, with no output_index and other arguments sent for the opened one', events: [...told(null), done(bob(), null)], output: [], plain: ERROR, stopped: [B] },
  { name: 'opened and finished under other ids, with no output_index and the same arguments sent for the opened one', events: [...told(null), done(ann({ id: 'other_0', call_id: 'another_0' }), null)], output: [], plain: [['another_0', ANN]], stopped: [['another_0', ANN]] },
  { name: 'finished as incomplete', events: [...told(0), done(ann({ status: 'incomplete' }), 0)], output: [], plain: ERROR, stopped: ERROR },
  { name: 'listed as incomplete', events: [], output: [ann({ status: 'incomplete' })], plain: ERROR, stopped: ERROR },
  { name: 'one only opened, beside a finished one', events: [added(ann(), 0), ...pieces(0), added(bob(), 1), done(bob(), 1)], output: [], plain: ERROR, stopped: [B] },
  { name: 'one only opened, beside a listed one', events: [added(ann(), 0), ...pieces(0), added(bob(), 1)], output: [bob()], plain: ERROR, stopped: [B] },
];

const WORDS = 'I cannot help.';
const SAID: JsonObject[] = [{ type: 'response.refusal.delta', output_index: 9, item_id: 'msg_1', content_index: 0, delta: WORDS }, { type: 'response.refusal.done', output_index: 9, item_id: 'msg_1', content_index: 0, refusal: WORDS }];
const DECLINED: JsonObject = { type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'refusal', refusal: WORDS }] };
const LIMIT: JsonObject = { incomplete_details: { reason: 'max_output_tokens' } };

async function read(events: JsonObject[], response: JsonObject): Promise<JsonObject> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', usage: { input_tokens: 1, output_tokens: 1 }, ...response } }];
  return collect(() => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() }));
}

async function collect(streamTransport: HttpStreamTransport): Promise<JsonObject> {
  const seen: { calls: string[][]; errors: string[]; ends: string[][] } = { calls: [], errors: [], ends: [] };
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) seen.calls.push([event.toolCall.id, String(event.toolCall.arguments)]);
    if (event instanceof ErrorEvent) seen.errors.push(event.code);
    if (event instanceof StreamEndEvent) seen.ends.push([event.finishReason, ...(typeof event.additionalContent.refusal === 'string' ? [event.additionalContent.refusal] : [])]);
  }
  return seen as unknown as JsonObject;
}

const wanted = (calls: string[][] | typeof ERROR, ...end: string[]): JsonObject => (calls === ERROR ? { calls: [], errors: [ERROR], ends: [] } : { calls, errors: [], ends: [end] });

describe.each<[string, JsonObject]>([['completed', { status: 'completed' }], ['missing', {}]])('a reply whose status is %s', (_status, status) => {
  describe.each<[string, JsonObject[], JsonObject[], JsonObject, 'plain' | 'stopped', string[]]>([
    ['nothing else', [], [], {}, 'plain', ['stop']],
    ['refusal words in its events', SAID, [], {}, 'stopped', ['refusal', WORDS]],
    ['refusal words in the response', [], [DECLINED], {}, 'stopped', ['refusal', WORDS]],
    ['refusal words in both', SAID, [DECLINED], {}, 'stopped', ['refusal', WORDS]],
    ['the token limit as its reason', [], [], LIMIT, 'stopped', ['length']],
    ['the token limit as its reason, and refusal words', SAID, [DECLINED], LIMIT, 'stopped', ['refusal', WORDS]],
  ])('with %s', (_end, words, message, reason, kind, end) => {
    it.each([NONE, ...SHAPES].map((shape) => [shape.name, shape] as const))('%s', async (_name, shape) => {
      expect(await read([...shape.events, ...words], { ...status, ...reason, output: [...shape.output, ...message] })).toEqual(wanted(shape[kind], ...end));
    });
  });
});

describe('a reply whose status is incomplete', () => {
  it.each([NONE, ...SHAPES].map((shape) => [shape.name, shape] as const))('ends with length, and gives no call: %s', async (_name, shape) => {
    expect(await read(shape.events, { status: 'incomplete', ...LIMIT, output: shape.output })).toEqual(wanted([], 'length'));
  });
});

describe.each<[string, JsonObject]>([['no reason', {}], ['the token limit as its reason', LIMIT]])('a reply whose status is in_progress, with %s', (_label, reason) => {
  it.each(SHAPES.map((shape) => [shape.name, shape] as const))('fails, and gives no call: %s', async (_name, shape) => {
    expect(await read(shape.events, { status: 'in_progress', ...reason, output: shape.output })).toEqual(wanted(ERROR));
  });
});

describe('a call opened with its whole arguments, beside an item finished as incomplete under other ids', () => {
  const other = (over: JsonObject = {}): JsonObject => item('other_0', 'another_0', ANN, { status: 'incomplete', ...over });

  it.each<[string, JsonObject[]]>([
    ['at the same place', [...told(0), done(other(), 0)]],
    ['at the same place, with another name', [...told(0), done(other({ name: 'pay' }), 0)]],
    ['at another place', [...told(0), done(other(), 1)]],
    ['with no output_index on either', [...told(null), done(other(), null)]],
    ['with an output_index on the opened one alone', [...told(0), done(other(), null)]],
  ])('%s: the stream fails, and gives no call', async (_label, events) => {
    expect(await read(events, { status: 'completed' })).toEqual(wanted(ERROR));
  });
});

// An app may put its own transport in front of the server's, and leave events out.
describe("an app's own streamTransport that leaves out events of a call", () => {
  const server: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () {
    for (const event of [...told(0), done(ann(), 0), { type: 'response.completed', response: { id: 'r', status: 'completed', output: [ann()], usage: { input_tokens: 1, output_tokens: 1 } } }]) yield `data: ${JSON.stringify(event)}\n\n`;
  })() });
  /** The server's stream without the events of these types, and with or without the call in the completed response. */
  const own = (leftOut: string[], listed: boolean): HttpStreamTransport => async (request) => {
    const response = await server(request);
    return { ...response, chunks: (async function* () {
      for await (const chunk of response.chunks) {
        const event = JSON.parse(chunk.slice('data: '.length)) as JsonObject;
        if (leftOut.includes(String(event.type))) continue;
        yield listed || event.type !== 'response.completed' ? chunk : `data: ${JSON.stringify({ ...event, response: { ...(event.response as JsonObject), output: [] } })}\n\n`;
      }
    })() };
  };
  const FINISHED = 'response.output_item.done';
  const TOLD = ['response.output_item.added', 'response.function_call_arguments.delta', 'response.function_call_arguments.done'];

  it.each<[string, string[], boolean, string[][]]>([
    ['control, nothing left out: once', [], true, [A]],
    ['the finished item: once', [FINISHED], true, [A]],
    ['the finished item, and the completed response does not list it: once', [FINISHED], false, [A]],
    ['every event but the completed response, which lists it: once', [FINISHED, ...TOLD], true, [A]],
    ['every event, and the completed response does not list it: no call', [FINISHED, ...TOLD], false, []],
  ])('%s', async (_label, leftOut, listed, calls) => {
    expect(await collect(own(leftOut, listed))).toEqual(wanted(calls, 'stop'));
  });
});
