import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, StreamEndEvent, TextDeltaEvent, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent, ToolCall } from '../src/index.js';

// A reply cut off before its last call's arguments arrive leaves them empty,
// like those of a call that takes none. A complete reply says the call takes
// none, and so does one that ends without giving any reason: from any other,
// the call reaches the app with arguments it cannot read, never with input the
// model did not give.
//
// Assertions read only the calls a reply gives, their arguments as read or as
// stored, the refusal codes, the request count and the bytes sent.

type Lane = 'anthropic' | 'mistral' | 'chat';
type Way = 'whole' | 'stream';
interface Form { lane: Lane; way: Way }
/** A Chat Completions stream that is cut off gives no call. */
const FORMS: Form[] = [{ lane: 'anthropic', way: 'whole' }, { lane: 'anthropic', way: 'stream' }, { lane: 'mistral', way: 'whole' }, { lane: 'mistral', way: 'stream' }, { lane: 'chat', way: 'whole' }];
const LIMIT: Record<Lane, string> = { anthropic: 'max_tokens', mistral: 'length', chat: 'length' };
/** A finish that says the reply is complete, and that this form gives calls for. */
const complete = ({ lane, way }: Form): string => (lane === 'anthropic' ? (way === 'stream' ? 'tool_use' : 'end_turn') : way === 'stream' ? 'tool_calls' : 'stop');

/** One call of the reply: its id and the argument text that arrived, null when none did. */
type Arrived = [id: string, text: string | null];
const [A, B] = ['call1abcd', 'call2abcd'];

const using = (lane: Lane, options: Record<string, unknown>): [string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
  : [lane, { apiKey: 'k', ...options }]);
const sse = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');

function wholeBody(lane: Lane, arrived: Arrived[], finish: string | null | undefined, before: JsonObject[] = []): JsonObject {
  if (lane === 'anthropic') return { id: 'msg', model: 'm', content: [...before, ...arrived.map(([id, text]) => ({ type: 'tool_use', id, name: 'lookup', input: text === null ? {} : JSON.parse(text) as JsonObject }))], ...(finish === undefined ? {} : { stop_reason: finish }), usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '', tool_calls: arrived.map(([id, text]) => ({ id, type: 'function', function: { name: 'lookup', arguments: text ?? '' } })) }, finish_reason: finish ?? null }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

function streamBody(lane: Lane, arrived: Arrived[], finish: string | null | undefined): string {
  if (lane === 'anthropic') {
    return sse([
      { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
      ...arrived.flatMap(([id, text], index): JsonObject[] => [
        { type: 'content_block_start', index, content_block: { type: 'tool_use', id, name: 'lookup', input: {} } },
        ...(text === null ? [] : [{ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json: text } }]),
        { type: 'content_block_stop', index },
      ]),
      { type: 'message_delta', delta: { ...(finish === undefined ? {} : { stop_reason: finish }) }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ]);
  }
  const chunk = (delta: JsonObject, reason: string | null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: reason }] });
  return `${sse([...arrived.map(([id, text], index) => chunk({ tool_calls: [{ index, id, type: 'function', function: { name: 'lookup', arguments: text ?? '' } }] }, null)), chunk({}, finish ?? null)])}data: [DONE]\n\n`;
}

/** The conversation with the reply added. */
async function receive({ lane, way }: Form, arrived: Arrived[], finish: string | null | undefined, before: JsonObject[] = []): Promise<Message[]> {
  if (way === 'whole') {
    const body = wholeBody(lane, arrived, finish, before);
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
    const [provider, options] = using(lane, { transport });
    return [...(await Prism.text().using(provider, 'm', options).withPrompt('q').asText()).messages];
  }
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield streamBody(lane, arrived, finish); })() });
  const [provider, options] = using(lane, { streamTransport });
  const calls: ToolCall[] = [];
  for await (const event of Prism.text().using(provider, 'm', options).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) if (event instanceof ToolCallEvent) calls.push(event.toolCall);
  return [new UserMessage('q'), new AssistantMessage('', calls)];
}

const callsOf = (messages: readonly Message[]): ToolCall[] => messages.flatMap((message) => (message instanceof AssistantMessage ? [...message.toolCalls] : []));
/** What an app reads as each call's input: the arguments, or the code they are refused with. */
const read = (messages: readonly Message[]): string[] => callsOf(messages).map((call) => {
  try {
    return `${call.id} ${JSON.stringify(call.parsedArguments())}`;
  } catch (error) {
    return `${call.id} ${error instanceof PrismError ? error.code : `raw:${String(error)}`}`;
  }
});

/** The next request, each call answered with `answer`: its refusal code, the count of requests, and each call's arguments and results as sent. */
async function continued(lane: Lane, messages: readonly Message[], answer: string): Promise<{ code: string | null; requests: number; args: string[]; results: string[] }> {
  const sent: JsonObject[] = [];
  const reply = lane === 'anthropic' ? { id: 'x', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } } : { id: 'x', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
  const transport: HttpTransport = (request) => { sent.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const [provider, options] = using(lane, { transport });
  // Stored and read back, as an app that keeps the conversation does.
  const kept = messages.map((message) => (message instanceof AssistantMessage ? AssistantMessage.fromObject(JSON.parse(JSON.stringify(message.toObject())) as JsonObject) : message));
  let code: string | null = null;
  try {
    await Prism.text().using(provider, 'm', options).withMessages([...kept, new ToolResultMessage(callsOf(messages).map((call) => new ToolResult(call.id, call.name, {}, answer))), new UserMessage('next')]).asText();
  } catch (error) {
    code = error instanceof PrismError ? error.code : `raw:${String(error)}`;
  }
  const items = sent.flatMap((body) => body.messages as JsonObject[]);
  const blocks = lane === 'anthropic' ? items.flatMap((item) => item.content as JsonObject[]) : [];
  return {
    code,
    requests: sent.length,
    args: lane === 'anthropic' ? blocks.filter((block) => block.type === 'tool_use').map((block) => JSON.stringify(block.input)) : items.flatMap((item) => (item.tool_calls ?? []) as JsonObject[]).map((call) => String((call.function as JsonObject).arguments)),
    results: lane === 'anthropic' ? blocks.filter((block) => block.type === 'tool_result').map((block) => String(block.content)) : items.filter((item) => item.role === 'tool').map((item) => String(item.content)),
  };
}

const UNREADABLE = 'malformed_tool_call_arguments';
const PUBLISHED = 'Tool call arguments for tool lookup are not valid JSON';
const name = ({ lane, way }: Form): string => `${lane}, ${way}`;

describe.each(FORMS.map((form) => ({ form, label: name(form) })))('$label: the last call, with no arguments', ({ form }) => {
  it('in a reply cut off by the limit: they cannot be read, and are stored as unusable', async () => {
    const messages = await receive(form, [[A, null]], LIMIT[form.lane]);
    expect(read(messages)).toEqual([`${A} ${UNREADABLE}`]);
    expect(callsOf(messages)[0]!.toObject().arguments_malformed).toBe(true);
  });

  it('in a complete reply: it takes none', async () => {
    expect(read(await receive(form, [[A, null]], complete(form)))).toEqual([`${A} {}`]);
  });

  it('cut off, and answered: sent back with {} beside its answer, a text of Prism or any other', async () => {
    const messages = await receive(form, [[A, null]], LIMIT[form.lane]);
    expect(await continued(form.lane, messages, PUBLISHED)).toEqual({ code: null, requests: 1, args: ['{}'], results: [PUBLISHED] });
    expect(await continued(form.lane, messages, 'found it')).toEqual({ code: null, requests: 1, args: ['{}'], results: ['found it'] });
  });
});

it.each(FORMS.map((form) => ({ form, label: name(form) })))('$label: a call with no arguments before the last one takes none, in a reply cut off by the limit', async ({ form }) => {
  expect(read(await receive(form, [[A, null], [B, '{"q":"b"}']], LIMIT[form.lane]))).toEqual([`${A} {}`, `${B} {"q":"b"}`]);
});

it.each(FORMS.filter((form) => form.lane !== 'chat').map((form) => ({ form, label: name(form) })))('$label: a finish reason not known here does not say the reply is complete', async ({ form }) => {
  expect(read(await receive(form, [[A, null]], 'a_new_reason'))).toEqual([`${A} ${UNREADABLE}`]);
});

it.each(FORMS.filter((form) => form.lane !== 'anthropic' || form.way === 'stream').map((form) => ({ form, label: name(form) })))('$label: {} the model wrote as text takes none, in a reply cut off by the limit', async ({ form }) => {
  expect(read(await receive(form, [[A, '{}']], LIMIT[form.lane]))).toEqual([`${A} {}`]);
});

it.each((['whole', 'stream'] as const).flatMap((way) => ['pause_turn', 'refusal'].map((finish) => ({ way, finish }))))('anthropic, $way: a message that stops with $finish does not say it is complete', async ({ way, finish }) => {
  expect(read(await receive({ lane: 'anthropic', way }, [[A, null]], finish))).toEqual([`${A} ${UNREADABLE}`]);
});

it.each((['whole', 'stream'] as const).flatMap((way) => [{ way, label: 'null', finish: null }, { way, label: 'absent', finish: undefined }]))('anthropic, $way: with a stop reason that is $label, the last call, with no arguments, takes none', async ({ way, finish }) => {
  expect(read(await receive({ lane: 'anthropic', way }, [[A, null]], finish))).toEqual([`${A} {}`]);
});

it.each(['anthropic', 'mistral', 'chat'] as const)('%s, whole: arguments that are a list nested too deep to encode cannot be read', async (lane) => {
  let deep: JsonValue = [1];
  for (let level = 0; level < 200_000; level += 1) deep = [deep];
  const body = lane === 'anthropic'
    ? { id: 'msg', model: 'm', content: [{ type: 'tool_use', id: A, name: 'lookup', input: deep }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } }
    : { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '', tool_calls: [{ id: A, type: 'function', function: { name: 'lookup', arguments: deep } }] }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: '' });
  const [provider, options] = using(lane, { transport });
  expect(read((await Prism.text().using(provider, 'm', options).withPrompt('q').asText()).messages)).toEqual([`${A} ${UNREADABLE}`]);
});

it('anthropic, whole: a call stored in content_blocks too is sent back once, with {}, beside its answer', async () => {
  const messages = await receive({ lane: 'anthropic', way: 'whole' }, [[A, null]], 'max_tokens', [{ type: 'fallback' }]);
  expect(JSON.stringify(messages.map((message) => (message instanceof AssistantMessage ? message.additionalContent.content_blocks : null)))).toContain(`"id":"${A}"`);
  expect(await continued('anthropic', messages, PUBLISHED)).toEqual({ code: null, requests: 1, args: ['{}'], results: [PUBLISHED] });
  expect(await continued('anthropic', messages, 'found it')).toEqual({ code: null, requests: 1, args: ['{}'], results: ['found it'] });
});

describe('anthropic stream: a block event is matched to one block, or fails the stream', () => {
  const start: JsonObject = { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
  const stop: JsonObject[] = [{ type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' }];
  const at = (index: number | null): JsonObject => (index === null ? {} : { index });
  const opens = (index: number | null, block: JsonObject): JsonObject => ({ type: 'content_block_start', ...at(index), content_block: block });
  const tool = (id: string): JsonObject => ({ type: 'tool_use', id, name: 'lookup', input: {} });
  const input = (index: number | null, text: string): JsonObject => ({ type: 'content_block_delta', ...at(index), delta: { type: 'input_json_delta', partial_json: text } });
  const says = (index: number | null, text: string): JsonObject => ({ type: 'content_block_delta', ...at(index), delta: { type: 'text_delta', text } });
  const closes = (index: number | null): JsonObject => ({ type: 'content_block_stop', ...at(index) });
  const TEXT: JsonObject = { type: 'text', text: '' };

  async function events(body: JsonObject[], closing = stop): Promise<string[]> {
    const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield sse([start, ...body, ...closing]); })() });
    const out: string[] = [];
    for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof TextDeltaEvent) out.push(`text:${event.delta}`);
      if (event instanceof ToolCallEvent) out.push(`call:${read([new AssistantMessage('', [event.toolCall])])[0]!.replace(' ', ':')}`);
      if (event instanceof ErrorEvent) out.push(`error:${event.code}`);
      if (event instanceof StreamEndEvent) out.push(`end:${String(event.toObject().finish_reason)}`);
    }
    return out;
  }
  const FAILED = ['error:stream_decode_error', 'end:error'];

  it.each([
    ['blocks with no index, one after another', [opens(null, TEXT), says(null, 'hi'), closes(null), opens(null, tool(A)), input(null, '{"q":'), input(null, '"a"}'), closes(null)], ['text:hi', `call:${A}:{"q":"a"}`, 'end:tool-calls']],
    ['a block with an index whose other events have none', [opens(0, tool(A)), input(null, '{"q":"a"}'), closes(null)], [`call:${A}:{"q":"a"}`, 'end:tool-calls']],
    ['a block with no index while another is open', [opens(0, tool(A)), opens(null, tool(B)), input(0, '{"q":"a"}'), closes(0)], FAILED],
    ['input with no index while two blocks are open', [opens(0, tool(A)), opens(1, tool(B)), input(null, '{"q":"a"}'), closes(0), closes(1)], FAILED],
    ['input for an index no block has', [opens(0, tool(A)), input(3, '{"q":"a"}'), closes(0)], FAILED],
    ['input for a block already closed', [opens(0, tool(A)), closes(0), input(0, '{"q":"a"}')], FAILED],
    ['input with a null index, while its block is open', [opens(0, tool(A)), { ...input(null, '{"q":"a"}'), index: null }, closes(0)], FAILED],
    ['input with no index and no block open', [opens(0, tool(A)), closes(0), input(null, '{"q":"a"}')], FAILED],
    ['text for an index no block has, which is left out', [says(7, 'lost'), opens(0, tool(A)), input(0, '{"q":"a"}'), closes(0)], [`call:${A}:{"q":"a"}`, 'end:tool-calls']],
  ] as [string, JsonObject[], string[]][])('%s', async (_label, body, expected) => {
    expect(await events(body)).toEqual(expected);
  });

  it.each([
    ['absent', {}, 'end:stop'],
    ['null', { stop_reason: null }, 'end:unknown'],
  ] as [string, JsonObject, string][])('a stop reason that is %s: the finish reason stays as it was, and the last call, with no input, takes none', async (_label, delta, end) => {
    expect(await events([opens(0, tool(A)), closes(0)], [{ type: 'message_delta', delta, usage: { output_tokens: 1 } }, stop[1]!])).toEqual([`call:${A}:{}`, end]);
  });

  const INCOMPLETE = ['error:incomplete_stream', 'end:error'];
  const called = [opens(0, tool(A)), input(0, '{"q":"a"}'), closes(0)];
  it.each([
    ['text, after a finished call', [...called, opens(1, TEXT)], INCOMPLETE],
    ['another call, after a finished call', [...called, opens(1, tool(B)), input(1, '{"q":')], INCOMPLETE],
    ['the only call, its input whole', [opens(0, tool(A)), input(0, '{"q":"a"}')], INCOMPLETE],
    ['the only call, its input without an index', [opens(0, tool(A)), input(null, '{"q":"a"}')], INCOMPLETE],
    ['a fallback, with a finished call after it', [opens(0, { type: 'fallback' }), opens(1, tool(A)), input(1, '{"q":"a"}'), closes(1)], INCOMPLETE],
    ['text, in a message with no call', [opens(0, TEXT), says(0, 'hi')], ['text:hi', 'end:tool-calls']],
    ['text, where the only call came before a fallback', [...called, opens(1, { type: 'fallback' }), closes(1), opens(2, TEXT), says(2, 'hi')], ['text:hi', 'end:tool-calls']],
  ] as [string, JsonObject[], string[]][])('still open when the message stops: %s', async (_label, body, expected) => {
    expect(await events(body)).toEqual(expected);
  });
});
