import { describe, expect, it } from 'vitest';
import { AssistantMessage, configureProviders, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent } from '../src/index.js';

// Some chat-completions servers number the tool calls of each reply afresh, so
// a later call has an earlier one's id. On Chat Completions and Mistral an id
// may be used again once its earlier calls are finished: each of them can be
// given a result of its own from the results after it. Otherwise the reply is
// refused when it arrives, and no call is received. A stored conversation is
// sent as it is, whatever its ids. What is checked is the calls received and the
// bytes sent.

const WAYS = ['text', 'structured', 'stream'] as const;
const LANES = ['compatible', 'chat', 'mistral'] as const;
type Way = (typeof WAYS)[number];
type Lane = (typeof LANES)[number];
type Outcome = { code: string | null; requests: number; body: JsonObject | null; calls: ToolCall[] };
const X = 'abcDEF123';
const Y = 'xyzXYZ789';
const URL = 'https://llm.example.test/v1';
configureProviders({ 'used-again': { driver: 'openai-compatible', url: URL } });

/** Sends `messages`; the server answers with a call per id, each with arguments of its own, or in text when there are none. */
async function send(lane: Lane, way: Way, messages: Message[], ids: string[] = []): Promise<Outcome> {
  const sent: HttpRequest[] = [];
  const calls = ids.map((id, n) => ({ id, type: 'function', function: { name: 'lookup', arguments: `{"q":"new ${n}"}` } }));
  const usage = { prompt_tokens: 1, completion_tokens: 1 };
  const reply = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '{"v":"x"}', ...(calls.length > 0 ? { tool_calls: calls } : {}) }, finish_reason: 'stop' }], usage } as unknown as JsonObject;
  const chunks = [
    { id: 'c', model: 'm', choices: [{ index: 0, delta: calls.length > 0 ? { role: 'assistant', tool_calls: calls.map((call, index) => ({ index, ...call })) } : { content: 'ok' } }] },
    { id: 'c', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: calls.length > 0 ? 'tool_calls' : 'stop' }], usage },
  ].map((chunk) => `data: ${JSON.stringify(chunk)}\n\n`).join('') + 'data: [DONE]\n\n';
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const streamTransport: HttpStreamTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield chunks; })() }); };
  const provider = lane === 'compatible' ? 'used-again' : lane === 'chat' ? 'openai' : 'mistral';
  const options = { ...(lane === 'compatible' ? {} : { apiKey: 'k' }), ...(lane === 'chat' ? { url: URL, apiFormat: 'chat_completions' } : {}), transport, streamTransport };
  let code: string | null = null;
  let received: ToolCall[] = [];
  try {
    if (way === 'text') received = [...(await Prism.text().using(provider, 'm', options).withMessages(messages).asText()).toolCalls];
    else if (way === 'structured') received = [...(await Prism.structured().using(provider, 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).asStructured()).toolCalls];
    else {
      for await (const event of Prism.text().using(provider, 'm', options).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) {
        if (event instanceof ToolCallEvent) received.push(event.toolCall);
        if (event instanceof ErrorEvent) code = String(event.toObject().code);
      }
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { code, requests: sent.length, body: sent[0] === undefined ? null : JSON.parse(String(sent[0].body)) as JsonObject, calls: received };
}

/** The calls and results of a sent body, in order. */
const wire = (body: JsonObject | null): string[] => ((body?.messages ?? []) as JsonObject[]).flatMap((message) => {
  if (message.role === 'tool') return [`result ${String(message.tool_call_id)} ${String(message.content)}`];
  return Array.isArray(message.tool_calls) ? (message.tool_calls as JsonObject[]).map((call) => `call ${String(call.id)} ${String((call.function as JsonObject).arguments)}`) : [];
});

const U = (text = 'q'): Message => new UserMessage(text);
/** A turn's calls: an id with the arguments it carries. */
const C = (...calls: [string, JsonValue][]): Message => new AssistantMessage('', calls.map(([id, args]) => new ToolCall(id, 'lookup', args as JsonObject)));
const R = (...results: [string, string][]): Message => new ToolResultMessage(results.map(([id, text]) => new ToolResult(id, 'lookup', {}, text)));

/** The calls and results of a conversation, in order, as wire() reads them. */
const stored = (messages: Message[]): string[] => messages.flatMap((message) => {
  if (message.type === 'tool_result') return message.toolResults.map((one) => `result ${one.toolCallId} ${String(one.result)}`);
  return message.type === 'assistant' ? message.toolCalls.map((call) => `call ${call.id} ${JSON.stringify(call.arguments)}`) : [];
});

const FINISHED: [string, Message[], string[]][] = [
  ['two uses, a message between them', [U(), C([X, { q: 'a' }]), R([X, 'ra']), U(), C([X, { q: 'b' }]), R([X, 'rb'])], [`call ${X} {"q":"a"}`, `result ${X} ra`, `call ${X} {"q":"b"}`, `result ${X} rb`]],
  ['two uses, nothing between them', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, { q: 'b' }]), R([X, 'rb'])], [`call ${X} {"q":"a"}`, `result ${X} ra`, `call ${X} {"q":"b"}`, `result ${X} rb`]],
  ['a use beside another call, its result in a second results message', [U(), C([X, { q: 'a' }], [Y, { q: 'y' }]), R([Y, 'ry']), R([X, 'ra']), U(), C([X, { q: 'b' }]), R([X, 'rb'])], [`call ${X} {"q":"a"}`, `call ${Y} {"q":"y"}`, `result ${Y} ry`, `result ${X} ra`, `call ${X} {"q":"b"}`, `result ${X} rb`]],
  ['a use whose result comes after a user message', [U(), C([X, { q: 'a' }]), U(), R([X, 'ra'])], [`call ${X} {"q":"a"}`, `result ${X} ra`]],
  ['a use whose result comes after an assistant message', [U(), C([X, { q: 'a' }]), new AssistantMessage('t'), R([X, 'ra'])], [`call ${X} {"q":"a"}`, `result ${X} ra`]],
  ['a use whose arguments could not be read', [U(), C([X, '{"q":']), R([X, 'ra']), U(), C([X, { q: 'b' }]), R([X, 'rb'])], [`call ${X} {}`, `result ${X} ra`, `call ${X} {"q":"b"}`, `result ${X} rb`]],
];
const OPEN: [string, Message[]][] = [
  ['has no result', [U(), C([X, { q: 'a' }]), U()]],
  ['is finished, and used a second time without a result', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, { q: 'b' }]), U()]],
];

describe.each(LANES.flatMap((lane) => WAYS.map((way) => ({ lane, way }))))('$lane, $way: a tool call id used again', ({ lane, way }) => {
  it.each(FINISHED)('stored, %s: sent, each result beside its own call', async (_label, messages, expected) => {
    const outcome = await send(lane, way, [...messages, U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(wire(outcome.body)).toEqual(expected);
  });

  it.each(FINISHED)('a new reply after %s: received under its id, and sent back beside its own result', async (_label, messages, expected) => {
    const { code, calls } = await send(lane, way, [...messages, U('e')], [X]);
    expect({ code, calls: calls.map((call) => [call.id, call.parsedArguments()]) }).toEqual({ code: null, calls: [[X, { q: 'new 0' }]] });
    const next = await send(lane, way, [...messages, U('e'), new AssistantMessage('', calls), R([X, 'rnew']), U('f')]);
    expect(next).toMatchObject({ code: null, requests: 1 });
    expect(wire(next.body)).toEqual([...expected, `call ${X} {"q":"new 0"}`, `result ${X} rnew`]);
  });

  it.each(OPEN)('a new reply while the earlier use %s: refused, and no call is received', async (_label, messages) => {
    // Control: the conversation itself is sent, and a new id is received.
    expect(await send(lane, way, messages, [Y])).toMatchObject({ code: null, requests: 1, calls: [{ id: Y }] });
    expect(await send(lane, way, messages, [X])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
    expect(await send(lane, way, messages, [Y, X])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it('two calls of one new reply under one finished id: refused, and no call is received', async () => {
    expect(await send(lane, way, [...FINISHED[0]![1], U('e')], [X, X])).toMatchObject({ code: 'duplicate_tool_call_id', calls: [] });
  });

  it.each([
    ['the first use has no result', [U(), C([X, { q: 'a' }]), U(), C([X, { q: 'b' }]), R([X, 'rb'])]],
    ['the first use has its result after a user message', [U(), C([X, { q: 'a' }]), U(), R([X, 'ra']), C([X, { q: 'b' }]), R([X, 'rb'])]],
    ['the first use has two results', [U(), C([X, { q: 'a' }]), R([X, 'ra'], [X, 'again']), C([X, { q: 'b' }]), R([X, 'rb'])]],
    ['the first use has two results in two messages', [U(), C([X, { q: 'a' }]), R([X, 'ra']), R([X, 'again']), C([X, { q: 'b' }]), R([X, 'rb'])]],
    ['the last use has two results', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, { q: 'b' }]), R([X, 'rb'], [X, 'again'])]],
    ['two calls of the second turn hold the id', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, { q: 'b' }], [X, { q: 'c' }]), R([X, 'rb'])]],
    ['a result comes a step late', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, { q: 'b' }]), R([X, 'rb']), C([Y, { q: 'y' }]), R([Y, 'ry'], [X, 'late'])]],
    ['two calls of one turn hold the id, both answered', [U(), C([X, { q: 'a' }], [X, { q: 'b' }]), R([X, 'ra'], [X, 'rb'])]],
    ['a result names no call', [U(), C([X, { q: 'a' }]), R([X, 'ra'], [Y, 'ry'])]],
    ['a result comes before its call', [U(), R([X, 'ra']), C([X, { q: 'a' }])]],
  ] as [string, Message[]][])('stored, %s: sent as it is, every call and result in its place', async (_label, messages) => {
    const outcome = await send(lane, way, [...messages, U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(wire(outcome.body)).toEqual(stored(messages));
  });

  it.each([
    // The first use's result does not answer the second.
    ['the second use has unreadable arguments and no result', [U(), C([X, { q: 'a' }]), R([X, 'ra']), C([X, '{"q":'])]],
    // Nothing says which of the two the result answers.
    ['a call with unreadable arguments shares the id with another of its turn', [U(), C([X, '{"q":'], [X, { q: 'b' }]), R([X, 'ra'])]],
  ] as [string, Message[]][])('stored, %s: refused, sending nothing', async (_label, messages) => {
    expect(await send(lane, way, [...messages, U('e')])).toMatchObject({ code: 'malformed_tool_call_arguments', requests: 0 });
  });

  it('control: an id used once, with a message before its result, is sent', async () => {
    const outcome = await send(lane, way, [U(), C([X, { q: 'a' }]), U(), R([X, 'ra']), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(wire(outcome.body)).toEqual([`call ${X} {"q":"a"}`, `result ${X} ra`]);
  });

  it('a call with no id is given one that no earlier call holds, finished or not', async () => {
    const { code, calls } = await send(lane, way, [...FINISHED[0]![1], U('e')], ['', X]);
    expect(code).toBeNull();
    expect(calls[1]!.id).toBe(X);
    expect([X, Y, '']).not.toContain(calls[0]!.id);
  });
});

// Whole numbers in the arguments of two calls under one id. 9007199254740993 is
// read as 9007199254740992, so a result of either call carries the same number.
const N = (...numbers: string[]): Message => C(...numbers.map((number): [string, string] => [X, `{"n":${number}}`]));
const RN = (...numbers: string[]): Message => new ToolResultMessage(numbers.map((number) => new ToolResult(X, 'lookup', JSON.parse(`{"n":${number}}`) as JsonObject, 'r')));

describe.each(LANES.flatMap((lane) => WAYS.map((way) => ({ lane, way }))))('$lane, $way: two calls under one id whose arguments differ in a whole number', ({ lane, way }) => {
  it.each([
    ['one has two results, the other none', [U(), N('9007199254740992', '9007199254740993'), RN('9007199254740992', '9007199254740992')]],
    // Nothing in the results says which call each is for.
    ['each has a result', [U(), N('9007199254740992', '9007199254740993'), RN('9007199254740992', '9007199254740993')]],
    ['one has two results, the other none, the calls in the other order', [U(), N('9007199254740993', '9007199254740992'), RN('9007199254740992', '9007199254740992')]],
  ] as [string, Message[]][])('%s: the id is not free, and a new reply under it is refused', async (_label, messages) => {
    expect(await send(lane, way, [...messages, U('e')], [Y])).toMatchObject({ code: null, requests: 1, calls: [{ id: Y }] });
    expect(await send(lane, way, [...messages, U('e')], [X])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it.each([
    ['numbers read as written, each call with its result', [U(), N('9007199254740990', '9007199254740991'), RN('9007199254740990', '9007199254740991')]],
    // 2 ** 54 with and without a point is one number in JavaScript: the two calls
    // have the same arguments, so a result of either fits both.
    ['one number written in two ways, two results', [U(), N('18014398509481984', '18014398509481984.0'), RN('18014398509481984', '18014398509481984.0')]],
    ['one call alone with a number that is read as another, and its result', [U(), N('9007199254740993'), RN('9007199254740993')]],
  ] as [string, Message[]][])('control, %s: the id is free', async (_label, messages) => {
    expect(await send(lane, way, [...messages, U('e')], [X])).toMatchObject({ code: null, requests: 1, calls: [{ id: X }] });
  });
});
