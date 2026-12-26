import { describe, expect, it } from 'vitest';
import { Prism, ToolCallEvent, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, JsonValue, StreamEvent } from '../src/index.js';

// Anthropic sends the content of a message in block events, after a
// message_start whose content is empty. A tool call that stands in
// message_start and does not arrive in block events fails the stream. One that
// arrives there too is given once, as its events say.
//
// Assertions compare the whole list of events an app gets.

const call = (id: string, q: number): JsonObject => ({ type: 'tool_use', id, name: 'pay', input: { q } });
const TEXT: JsonObject = { type: 'text', text: 'there' };
// A call without a usable id. One that arrives is given an id by this package.
const nameless = (own: JsonObject, q: number): JsonObject => ({ type: 'tool_use', name: 'pay', input: { q }, ...own });
const NAMELESS: [string, JsonObject][] = [['no id', {}], ['an empty id', { id: '' }], ['an id of invisible characters', { id: '\u200b' }]];
const MADE = expect.stringMatching(/^call_[0-9a-f]{32}$/) as unknown;

const opened = (content: JsonValue): JsonObject => ({ type: 'message_start', message: { id: 'msg_1', model: 'm', content, usage: { input_tokens: 3 } } });
const block = (index: number, content_block: JsonObject, delta?: JsonObject): JsonObject[] => [
  { type: 'content_block_start', index, content_block },
  ...(delta === undefined ? [] : [{ type: 'content_block_delta', index, delta }]),
  { type: 'content_block_stop', index },
];
const text = (index: number): JsonObject[] => block(index, { type: 'text', text: '' }, { type: 'text_delta', text: 'hi' });
const pays = (index: number, id: string, q: number): JsonObject[] => block(index, { type: 'tool_use', id, name: 'pay', input: {} }, { type: 'input_json_delta', partial_json: JSON.stringify({ q }) });
const ending = (stop_reason: string): JsonObject[] => [{ type: 'message_delta', delta: { stop_reason }, usage: { output_tokens: 4 } }, { type: 'message_stop' }];

/** One event as an app reads it: its type and what it says. */
function told(event: StreamEvent): unknown[] {
  if (event instanceof ToolCallEvent) return ['tool_call', event.toolCall.id, event.toolCall.parsedArguments()];
  const { type, code, delta, text: words, finish_reason: reason } = event.toObject();

  return [type, ...[code, delta, words, reason].filter((said) => said !== undefined)];
}

async function stream(content: JsonValue, events: readonly JsonObject[]): Promise<unknown[][]> {
  const all = [opened(content), ...events];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const got: unknown[][] = [];
  for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withMessages([new UserMessage('q')]).asStream()) got.push(told(event));

  return got;
}

const START = ['stream_start'];
const HI = [['text_start'], ['text_delta', 'hi'], ['text_complete', 'hi']];
const FAILS = [['error', 'stream_decode_error'], ['stream_end', 'error']];
const CUT_SHORT = [['error', 'incomplete_stream'], ['stream_end', 'error']];

describe('anthropic, stream: a tool call that stands in message_start and does not arrive in block events', () => {
  it.each<[string, string, JsonObject[]]>([
    ['alone', 'tool_use', [call('toolu_1', 1)]],
    ['alone', 'end_turn', [call('toolu_1', 1)]],
    ['after a text', 'tool_use', [TEXT, call('toolu_1', 1)]],
    ['after a text', 'end_turn', [TEXT, call('toolu_1', 1)]],
  ])('%s, stop reason %s: the stream fails, and gives no call', async (_place, reason, content) => {
    expect(await stream(content, [...text(0), ...ending(reason)])).toEqual([START, ...HI, ...FAILS]);
  });

  it.each(NAMELESS)('with %s: the stream fails', async (_label, own) => {
    expect(await stream([nameless(own, 1)], ending('tool_use'))).toEqual([START, ...FAILS]);
  });

  it('beside one that does arrive: the stream fails, and gives neither', async () => {
    for (const id of ['toolu_1', 'toolu_2']) {
      expect(await stream([call('toolu_1', 1), call('toolu_2', 2)], [...pays(0, id, 1), ...ending('tool_use')])).toEqual([START, ...FAILS]);
    }
  });

  it('beside one with the same id that does arrive: the stream fails, and gives neither', async () => {
    expect(await stream([call('toolu_1', 1), call('toolu_1', 2)], [...pays(0, 'toolu_1', 1), ...ending('tool_use')])).toEqual([START, ...FAILS]);
  });

  it('beside one that does arrive, both without a usable id: the stream fails, and gives neither', async () => {
    expect(await stream([nameless({}, 1), nameless({ id: '' }, 2)], [...block(0, nameless({}, 1)), ...ending('tool_use')])).toEqual([START, ...FAILS]);
  });

  it('without an id, beside a call that arrives with one: nothing says that they are the same, and the stream fails', async () => {
    expect(await stream([nameless({}, 1)], [...pays(0, 'toolu_1', 1), ...ending('tool_use')])).toEqual([START, ...FAILS]);
  });

  it('and a text that is still open at the end: the stream fails', async () => {
    const open = text(0).slice(0, 2);
    expect(await stream([call('toolu_1', 1)], [...open, ...ending('end_turn')])).toEqual([START, ['text_start'], ['text_delta', 'hi'], FAILS[0], ['text_complete', 'hi'], FAILS[1]]);
  });
});

describe('anthropic, stream: a tool call that stands in message_start and arrives in block events too', () => {
  it('is given once', async () => {
    expect(await stream([call('toolu_1', 1)], [...pays(0, 'toolu_1', 1), ...ending('tool_use')])).toEqual([START, ['tool_call', 'toolu_1', { q: 1 }], ['stream_end', 'tool-calls']]);
  });

  it('is given once, when message_start is sent twice', async () => {
    expect(await stream([call('toolu_1', 1)], [opened([call('toolu_1', 1)]), ...pays(0, 'toolu_1', 1), ...ending('tool_use')])).toEqual([START, START, ['tool_call', 'toolu_1', { q: 1 }], ['stream_end', 'tool-calls']]);
  });

  it.each(NAMELESS)('with %s: it is given once, with an id made here', async (_label, own) => {
    expect(await stream([nameless(own, 1)], [...block(0, nameless(own, 1)), ...ending('tool_use')])).toEqual([START, ['tool_call', MADE, { q: 1 }], ['stream_end', 'tool-calls']]);
  });

  it('and so does a second one, both without a usable id: each is given once', async () => {
    expect(await stream([nameless({}, 1), nameless({ id: '\u200b' }, 2)], [...block(0, nameless({ id: '' }, 1)), ...block(1, nameless({}, 2)), ...ending('tool_use')])).toEqual([START, ['tool_call', MADE, { q: 1 }], ['tool_call', MADE, { q: 2 }], ['stream_end', 'tool-calls']]);
  });

  it('and so does a second one: each is given once', async () => {
    expect(await stream([TEXT, call('toolu_1', 1), call('toolu_2', 2)], [...text(0), ...pays(1, 'toolu_1', 1), ...pays(2, 'toolu_2', 2), ...ending('tool_use')]))
      .toEqual([START, ...HI, ['tool_call', 'toolu_1', { q: 1 }], ['tool_call', 'toolu_2', { q: 2 }], ['stream_end', 'tool-calls']]);
  });

  it('and so does a second one with the same id: the error stays duplicate_tool_call_id', async () => {
    expect(await stream([call('toolu_1', 1), call('toolu_1', 2)], [...pays(0, 'toolu_1', 1), ...pays(1, 'toolu_1', 2), ...ending('tool_use')])).toEqual([START, ['error', 'duplicate_tool_call_id'], ['stream_end', 'error']]);
  });

  it('with other arguments: the arguments of its events count', async () => {
    expect(await stream([call('toolu_1', 1)], [...pays(0, 'toolu_1', 2), ...ending('tool_use')])).toEqual([START, ['tool_call', 'toolu_1', { q: 2 }], ['stream_end', 'tool-calls']]);
  });

  it('before a fallback block: it was declined, and is not given', async () => {
    expect(await stream([call('toolu_1', 1)], [...pays(0, 'toolu_1', 1), ...block(1, { type: 'fallback' }), ...text(2), ...ending('end_turn')])).toEqual([START, ...HI, ['stream_end', 'stop']]);
  });

  it.each<[string, JsonObject[]]>([
    ['is still open at the end', [...pays(0, 'toolu_1', 1).slice(0, 2), ...ending('tool_use')]],
    ['is in a stream that breaks off', pays(0, 'toolu_1', 1)],
  ])('and %s: the error stays incomplete_stream', async (_label, events) => {
    expect(await stream([call('toolu_1', 1)], events)).toEqual([START, ...CUT_SHORT]);
  });
});

describe('anthropic, stream: a message_start that holds no tool call', () => {
  it.each<[string, JsonValue]>([
    ['an empty list', []], ['null', null], ['an empty text', ''], ['a text', 'ok'], ['a text block', [TEXT]],
  ])('control, its content is %s: the call after it is given, as before', async (_label, content) => {
    expect(await stream(content, [...pays(0, 'toolu_1', 1), ...ending('tool_use')])).toEqual([START, ['tool_call', 'toolu_1', { q: 1 }], ['stream_end', 'tool-calls']]);
  });
});
