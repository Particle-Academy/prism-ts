import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, TextDeltaEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// Some servers finish a reply that holds tool calls with `stop`. The app gets
// those calls all the same, streamed or not, after the same checks as with
// `tool_calls`; only the finish reason differs, and it is the one the server
// sent. A chat stream with any other finish reason gives no call.
//
// Assertions read only what an app gets: the text, each call with its
// arguments as they can be read, the error's code and the finish reason.

type Lane = 'chat' | 'mistral';
const LANES: Lane[] = ['chat', 'mistral'];
const [A, B] = ['call1abcd', 'call2abcd'];

interface Got { text: string; calls: string[]; error: string | null; end: string | null }

/** One call as it arrives: its id, its name and the pieces of its arguments. */
type Arrived = [id: string, name: string, pieces: string[]];

const chunk = (delta: JsonObject, finish: string | null = null, over: JsonObject = {}): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }], ...over });
const pieces = (calls: readonly Arrived[]): JsonObject[] => calls.flatMap(([id, name, parts], index) => parts.map((part, at) => chunk({
  tool_calls: [{ index, ...(at === 0 ? { id, type: 'function' } : {}), function: { ...(at === 0 ? { name } : {}), arguments: part } }],
})));

const using = (lane: Lane, options: Record<string, unknown>): [string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', ...options }]
  : ['mistral', { apiKey: 'k', ...options }]);

function read(call: ToolCall): string {
  try {
    return `${call.id} ${call.name} ${JSON.stringify(call.parsedArguments())}`;
  } catch (error) {
    return `${call.id} ${call.name} ${error instanceof PrismError ? error.code : String(error)}`;
  }
}

/** The events as an app reads them, in order. */
async function events(lane: Lane, chunks: readonly JsonObject[]): Promise<StreamEvent[]> {
  const body = `${chunks.map((item) => `data: ${JSON.stringify(item)}\n\n`).join('')}data: [DONE]\n\n`;
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const [provider, options] = using(lane, { streamTransport });
  const all: StreamEvent[] = [];
  for await (const event of Prism.text().using(provider, 'm', options).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) all.push(event);
  return all;
}

async function streamed(lane: Lane, chunks: readonly JsonObject[]): Promise<Got> {
  const got: Got = { text: '', calls: [], error: null, end: null };
  for (const event of await events(lane, chunks)) {
    if (event instanceof TextDeltaEvent) got.text += event.delta;
    if (event instanceof ToolCallEvent) got.calls.push(read(event.toolCall));
    if (event instanceof ErrorEvent) got.error = event.code;
    if (event instanceof StreamEndEvent) got.end = event.finishReason;
  }
  return got;
}

async function whole(lane: Lane, text: string, calls: readonly Arrived[]): Promise<Got> {
  const message = { role: 'assistant', content: text, tool_calls: calls.map(([id, name, parts]) => ({ id, type: 'function', function: { name, arguments: parts.join('') } })) };
  const body: JsonObject = { id: 'c', model: 'm', choices: [{ index: 0, message, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, options] = using(lane, { transport });
  try {
    const reply = await Prism.text().using(provider, 'm', options).withPrompt('q').asText();
    return { text: reply.text, calls: reply.toolCalls.map(read), error: null, end: reply.finishReason };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { text: '', calls: [], error: error.code, end: null };
  }
}

const given = (...calls: string[]): Omit<Got, 'end'> => ({ text: '', calls, error: null });
const refused = (error: string): Omit<Got, 'end'> => ({ text: '', calls: [], error });

const REPLIES: [string, Arrived[], Omit<Got, 'end'>][] = [
  ['one call', [[A, 'mail', ['{"to"', ':"Ann"}']]], given(`${A} mail {"to":"Ann"}`)],
  ['two calls: both, in their order', [[A, 'mail', ['{"to":"Ann"}']], [B, 'pay', ['{"sum"', ':5}']]], given(`${A} mail {"to":"Ann"}`, `${B} pay {"sum":5}`)],
  ['a call without arguments: it takes none', [[A, 'mail', ['']]], given(`${A} mail {}`)],
  ['a call whose arguments are cut off: they cannot be read', [[A, 'mail', ['{"to":']]], given(`${A} mail malformed_tool_call_arguments`)],
  ['a whole call, then one cut off: only the first can be read', [[A, 'mail', ['{"to":"Ann"}']], [B, 'mail', ['{"to":']]], given(`${A} mail {"to":"Ann"}`, `${B} mail malformed_tool_call_arguments`)],
  ['two calls with one id: refused, and no call', [[A, 'mail', ['{"to":"Ann"}']], [A, 'mail', ['{"to":"Bob"}']]], refused('duplicate_tool_call_id')],
  ['a call that names no tool: refused, and no call', [[A, 'mail', ['{"to":"Ann"}']], [B, '', ['{"to":"Bob"}']]], refused('invalid_tool_call_id')],
  ['a number that cannot be held exactly: refused, and no call', [[A, 'pay', ['{"sum":9007199254740993}']]], refused('unsafe_integer')],
];

describe.each(LANES)('%s: a reply that holds calls and finishes with stop', (lane) => {
  it.each(REPLIES)('%s', async (_label, calls, expected) => {
    expect(await streamed(lane, [...pieces(calls), chunk({}, 'stop')])).toEqual({ ...expected, end: expected.error === null ? 'stop' : null });
  });

  it.each(REPLIES)('as with tool_calls: %s', async (_label, calls, expected) => {
    expect(await streamed(lane, [...pieces(calls), chunk({}, 'tool_calls')])).toEqual({ ...expected, end: expected.error === null ? 'tool-calls' : null });
  });

  it.each(REPLIES)('as without streaming: %s', async (_label, calls, expected) => {
    expect(await whole(lane, '', calls)).toEqual({ ...expected, end: expected.error === null ? 'stop' : null });
  });

  it('text on the way and on the finishing chunk, with the last piece of the call: the whole text, then the call, then the end', async () => {
    const last = { content: ' there', tool_calls: [{ index: 0, function: { arguments: ':"Ann"}' } }] };
    const all = await events(lane, [chunk({ content: 'Hi' }), ...pieces([[A, 'mail', ['{"to"']]]), chunk(last, 'stop')]);
    expect(all.map((event) => event.type())).toEqual(['stream_start', 'text_start', 'text_delta', 'text_delta', 'text_complete', 'tool_call', 'stream_end']);
    expect(await streamed(lane, [chunk({ content: 'Hi' }), ...pieces([[A, 'mail', ['{"to"']]]), chunk(last, 'stop')])).toEqual({ text: 'Hi there', calls: [`${A} mail {"to":"Ann"}`], error: null, end: 'stop' });
  });

  it('finished twice, with another call after the first finish: the first call once, and one end', async () => {
    const all = [...pieces([[A, 'mail', ['{"to":"Ann"}']]]), chunk({}, 'stop'), chunk({ tool_calls: [{ index: 1, id: B, type: 'function', function: { name: 'pay', arguments: '{}' } }] }, 'stop')];
    expect((await events(lane, all)).map((event) => event.type())).toEqual(['stream_start', 'tool_call', 'stream_end']);
    expect(await streamed(lane, all)).toEqual({ ...given(`${A} mail {"to":"Ann"}`), end: 'stop' });
  });

  it('counts sent after the finish reason are in the end event', async () => {
    const all = await events(lane, [...pieces([[A, 'mail', ['{"to":"Ann"}']]]), chunk({}, 'stop'), { id: 'c', model: 'm', choices: [], usage: { prompt_tokens: 3, completion_tokens: 4 } }]);
    expect((all.at(-1) as StreamEndEvent).usage).toMatchObject({ promptTokens: 3, completionTokens: 4 });
  });

  it('without a call: the text and the end, as before', async () => {
    expect(await streamed(lane, [chunk({ content: 'Hi' }), chunk({}, 'stop')])).toEqual({ text: 'Hi', calls: [], error: null, end: 'stop' });
  });
});

it.each([['length', 'length'], ['content_filter', 'content-filter'], ['error', 'other'], ['a_new_reason', 'other']])('chat: a stream that finishes with %s gives no call, whole or cut off', async (finish, end) => {
  for (const args of ['{"to":"Ann"}', '{"to":']) {
    expect(await streamed('chat', [chunk({ content: 'Hi' }), ...pieces([[A, 'mail', [args]]]), chunk({}, finish)])).toEqual({ text: 'Hi', calls: [], error: null, end });
  }
});
