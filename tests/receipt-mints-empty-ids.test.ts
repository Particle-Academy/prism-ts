import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// On a Chat Completions format (OpenAI Chat Completions and every compatible
// server, Mistral), a tool call the provider sends with an empty id, or one
// made only of invisible codepoints, is given an id when it is RECEIVED,
// stream and non-stream: on Mistral 9 letters and digits (the only form it
// accepts back), elsewhere "call_" and 32 lowercase hex digits, from a secure
// random source, distinct within the response and from every id in the
// request's history. The call is then stored and answered under that id. Any
// other id is kept exactly as sent, U+180E included.
//
// Replay never mints: an empty or invisible id in the history the caller sends
// goes out as it is, on the call and on its result.
//
// The invisible codepoints are listed here literally, not read from the code
// under test. Assertions read only what a response or stream yields and the
// bytes a follow-up request sends.

const INVISIBLE = [
  0x0000, 0x0009, 0x000a, 0x000b, 0x000c, 0x000d, 0x0020, 0x0085, 0x00a0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
  0x200b, 0x200c, 0x200d, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff,
];
const hex = (codepoint: number): string => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`;
const FORMS: Record<'chat' | 'mistral', RegExp> = { chat: /^call_[0-9a-f]{32}$/, mistral: /^[A-Za-z0-9]{9}$/ };

type Lane = 'chat' | 'mistral';
const LANES: Lane[] = ['chat', 'mistral'];

function using(lane: Lane, options: { transport?: HttpTransport; streamTransport?: HttpStreamTransport }): [string, Record<string, unknown>] {
  return lane === 'chat'
    ? ['openai', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : ['mistral', { apiKey: 'k', ...options }];
}

const call = (id: string | undefined, name = 'lookup'): JsonObject => ({ ...(id === undefined ? {} : { id }), type: 'function', function: { name, arguments: '{}' } });
// A reply finishing on text after its calls: one finishing on tool calls is
// refused whatever they hold, so this is the reply whose calls are returned.
const reply = (calls: JsonObject[]): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'x', tool_calls: calls }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } });
const TEXT = reply([]);

async function received(lane: Lane, calls: JsonObject[], history: Message[] = []): Promise<{ ids: string[]; messages: readonly Message[] }> {
  const body = reply(calls);
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, options] = using(lane, { transport });
  const pending = Prism.text().using(provider, 'm', options);
  const response = await (history.length === 0 ? pending.withPrompt('q') : pending.withMessages(history)).asText();
  return { ids: response.toolCalls.map((toolCall) => toolCall.id), messages: response.messages };
}

async function streamedIds(lane: Lane, ids: (string | undefined)[], history: Message[] = []): Promise<string[]> {
  const chunk = (delta: JsonObject, finish: string | null = null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  const frames = [
    ...ids.map((id, index) => chunk({ role: 'assistant', tool_calls: [{ index, ...(id === undefined ? {} : { id }), type: 'function', function: { name: 'lookup', arguments: '{' } }] })),
    ...ids.map((_id, index) => chunk({ tool_calls: [{ index, function: { arguments: '}' } }] })),
    { ...chunk({}, 'tool_calls'), usage: { prompt_tokens: 1, completion_tokens: 1 } },
  ];
  const text = frames.map((frame) => `data: ${JSON.stringify(frame)}\n\n`).join('') + 'data: [DONE]\n\n';
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() });
  const [provider, options] = using(lane, { streamTransport });
  const seen: string[] = [];
  const pending = Prism.text().using(provider, 'm', options);
  for await (const event of (history.length === 0 ? pending.withPrompt('q') : pending.withMessages(history)).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) seen.push(event.toolCall.id);
  }
  return seen;
}

async function sent(lane: Lane, messages: Message[]): Promise<{ code: string | null; requests: number; body: JsonObject | null }> {
  let requests = 0;
  let body: JsonObject | null = null;
  const transport: HttpTransport = (request: HttpRequest) => { requests += 1; body = JSON.parse(String(request.body)) as JsonObject; return Promise.resolve({ status: 200, headers: {}, body: TEXT, rawBody: JSON.stringify(TEXT) }); };
  const [provider, options] = using(lane, { transport });
  try {
    await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
    return { code: null, requests, body };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests, body: null };
  }
}

describe.each(LANES)('%s: a received call with an empty or invisible id is given one', (lane) => {
  it('non-stream: two calls with empty ids get distinct minted ids', async () => {
    const { ids } = await received(lane, [call(''), call('')]);
    expect(ids).toHaveLength(2);
    for (const id of ids) expect(id).toMatch(FORMS[lane]);
    expect(new Set(ids).size).toBe(2);
  });

  it.each(INVISIBLE)('non-stream: an id made only of %s is minted', async (codepoint) => {
    const { ids } = await received(lane, [call(String.fromCodePoint(codepoint))]);
    expect(ids[0]).toMatch(FORMS[lane]);
  });

  it('non-stream: an absent id is minted', async () => {
    expect((await received(lane, [call(undefined)])).ids[0]).toMatch(FORMS[lane]);
  });

  it(`control, non-stream: a visible id, a padded one and one of U+180E are kept exactly as sent (${hex(0x180e)})`, async () => {
    expect((await received(lane, [call('callabcd1'), call(' callabcd2​'), call('᠎')])).ids).toEqual(['callabcd1', ' callabcd2​', '᠎']);
  });

  it('stream: two calls with empty ids get distinct minted ids', async () => {
    const ids = await streamedIds(lane, ['', '']);
    expect(ids).toHaveLength(2);
    for (const id of ids) expect(id).toMatch(FORMS[lane]);
    expect(new Set(ids).size).toBe(2);
  });

  it.each(INVISIBLE)('stream: an id made only of %s is minted', async (codepoint) => {
    expect((await streamedIds(lane, [String.fromCodePoint(codepoint)]))[0]).toMatch(FORMS[lane]);
  });

  it('control, stream: a visible id, a padded one and one of U+180E are kept exactly as sent', async () => {
    expect(await streamedIds(lane, ['callabcd1', '\u0020callabcd2\u200b', '\u180e'])).toEqual(['callabcd1', '\u0020callabcd2\u200b', '\u180e']);
  });

  it('stream: an invisible id and an absent one are minted; a visible one is kept', async () => {
    const ids = await streamedIds(lane, ['​ ', undefined, 'callabcd1']);
    expect(ids).toHaveLength(3);
    expect(ids[0]).toMatch(FORMS[lane]);
    expect(ids[1]).toMatch(FORMS[lane]);
    expect(ids[2]).toBe('callabcd1');
    expect(ids[0]).not.toBe(ids[1]);
  });

  it('a minted id is none of the ids already in the request\'s history, stream and non-stream', async () => {
    const history: Message[] = [new UserMessage('q'), new AssistantMessage('', [new ToolCall('abcDEF123', 'lookup', {}), new ToolCall('call_0123456789abcdef0123456789abcdef', 'lookup', {})]), new ToolResultMessage([new ToolResult('abcDEF123', 'lookup', {}, 'r'), new ToolResult('call_0123456789abcdef0123456789abcdef', 'lookup', {}, 'r')]), new UserMessage('again')];
    const ids = [...(await received(lane, [call(''), call('')], history)).ids, ...await streamedIds(lane, ['', ''], history)];
    for (const id of ids) expect(['abcDEF123', 'call_0123456789abcdef0123456789abcdef']).not.toContain(id);
  });

  it('a minted call is stored and answered under its minted id', async () => {
    const { ids, messages } = await received(lane, [call(''), call('')]);
    const outcome = await sent(lane, [new UserMessage('q'), ...messages, new ToolResultMessage(ids.map((id) => new ToolResult(id, 'lookup', {}, `r ${id}`))), new UserMessage('next')]);
    expect(outcome.code).toBeNull();
    const wire = outcome.body!.messages as JsonObject[];
    expect(wire.flatMap((message) => (message.tool_calls ?? []) as JsonObject[]).map((entry) => entry.id)).toEqual(ids);
    expect(wire.filter((message) => message.role === 'tool').map((message) => message.tool_call_id)).toEqual(ids);
  });

  /** The ids the calls and the results of a sent body carry. */
  const idsSent = (body: JsonObject | null): { calls: unknown[]; results: unknown[] } => {
    const wire = (body?.messages ?? []) as JsonObject[];
    return { calls: wire.flatMap((message) => (message.tool_calls ?? []) as JsonObject[]).map((entry) => entry.id), results: wire.filter((message) => message.role === 'tool').map((message) => message.tool_call_id) };
  };

  it.each(['', '\u200b', '\u0020\ufeff'])('replay never mints: a STORED call read back from its record with the id %j is sent under it, with its result', async (id) => {
    const stored = ToolCall.fromObject({ id, name: 'lookup', arguments: '{}', result_id: null, reasoning_id: null, reasoning_summary: null });
    const outcome = await sent(lane, [new UserMessage('q'), new AssistantMessage('', [stored]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r')]), new UserMessage('next')]);
    expect({ code: outcome.code, requests: outcome.requests, ...idsSent(outcome.body) }).toEqual({ code: null, requests: 1, calls: [id], results: [id] });
  });

  it.each(['', '\u200b', '\u0020\ufeff'])('replay never mints: a HOST-built call in history with the id %j is sent under it, with its result', async (id) => {
    const outcome = await sent(lane, [new UserMessage('q'), new AssistantMessage('', [new ToolCall(id, 'lookup', {})]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r')]), new UserMessage('next')]);
    expect({ code: outcome.code, requests: outcome.requests, ...idsSent(outcome.body) }).toEqual({ code: null, requests: 1, calls: [id], results: [id] });
  });
});
