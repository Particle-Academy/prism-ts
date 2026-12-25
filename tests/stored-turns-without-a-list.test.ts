import { describe, expect, it } from 'vitest';
import { AssistantMessage, MistralStreamMapper, ObjectSchema, parseAnthropicTextResponse, parseTextResponse, Prism, PrismError, StreamEndEvent, StringSchema, TextDeltaEvent, ToolCallEvent, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// A stored turn may hold something other than a list of calls or results, such
// as the empty text of a database column. Where the request is sent, the app
// gets the reply, or the provider's own error. The expected values are those
// of v0.13.1. A test named a control passes without the repair too: the reader
// it goes through never failed on that value.

type Lane = 'anthropic' | 'chat' | 'mistral' | 'responses';
const ID = 'call0000a';
const USAGE = { prompt_tokens: 1, completion_tokens: 1 };
const CALL = { index: 0, id: ID, type: 'function', function: { name: 'weather', arguments: '{"city":"Chicago"}' } };
const REFUSAL: JsonObject = { error: { type: 'invalid_request_error', message: 'made up' } };
const RESPONSES: JsonObject = { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'hello' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const ANTHROPIC: JsonObject = { id: 'm', model: 'm', stop_reason: 'end_turn', content: [{ type: 'text', text: 'hello' }], usage: { input_tokens: 1, output_tokens: 1 } };
const chat = (text: string, call: boolean): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: text, ...(call ? { tool_calls: [CALL] } : {}) } }], usage: USAGE });
const chunk = (delta: JsonObject, reason: string | null = null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: reason }] });
const chunks = (call: boolean): JsonObject[] => [chunk({ role: 'assistant', content: 'hello' }), ...(call ? [chunk({ tool_calls: [CALL] })] : []), { ...chunk({}, call ? 'tool_calls' : 'stop'), usage: USAGE }];

/** A message whose field was set after it was made, as a rebuilt row is: a constructor would turn undefined into an empty list. */
const set = <T extends Message>(message: T, fields: Record<string, unknown>): T => Object.assign(message, fields);
const stored = (calls: unknown, more: Message[] = []): Message[] => [new UserMessage('q'), set(new AssistantMessage('earlier'), { toolCalls: calls }), ...more, new UserMessage('e')];

function lane(name: Lane, reply: JsonObject, { status = 200, call = false } = {}): { options: JsonObject; provider: string; requests: () => number } {
  let requests = 0;
  const transport: HttpTransport = () => { requests += 1; return Promise.resolve({ status, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const text = status === 200 ? `${chunks(call).map((one) => `data: ${JSON.stringify(one)}\n\n`).join('')}data: [DONE]\n\n` : JSON.stringify(reply);
  const streamTransport: HttpStreamTransport = () => { requests += 1; return Promise.resolve({ status, headers: {}, chunks: (async function* () { yield await Promise.resolve(text); })() }); };
  const options = { apiKey: 'k', transport, streamTransport, ...(name === 'chat' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {}) } as unknown as JsonObject;
  return { options, provider: name === 'chat' || name === 'responses' ? 'openai' : name, requests: () => requests };
}

function read(events: readonly StreamEvent[]): { text: string; calls: string[]; ended: boolean } {
  return {
    text: events.map((event) => (event instanceof TextDeltaEvent ? event.delta : '')).join(''),
    calls: events.flatMap((event) => (event instanceof ToolCallEvent ? [event.toolCall.id] : [])),
    ended: events.some((event) => event instanceof StreamEndEvent),
  };
}

async function collect(stream: AsyncIterable<StreamEvent>): Promise<StreamEvent[]> {
  const events: StreamEvent[] = [];
  for await (const event of stream) events.push(event);
  return events;
}

describe.each(['chat', 'mistral'] as const)('%s: a stored turn whose calls are an empty text', (name) => {
  it.each([[false, []], [true, [ID]]] as [boolean, string[]][])('text, a call in the reply: %s', async (call, ids) => {
    const { options, provider, requests } = lane(name, chat('hello', call));
    const reply = await Prism.text().using(provider, 'm', options).withMessages(stored('')).asText();
    expect({ text: reply.text, calls: reply.toolCalls.map(({ id }) => id), requests: requests() }).toEqual({ text: 'hello', calls: ids, requests: 1 });
  });

  it('structured', async () => {
    const { options, provider, requests } = lane(name, chat('{"v":"x"}', false));
    const reply = await Prism.structured().using(provider, 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(stored('')).asStructured();
    expect({ text: reply.text, requests: requests() }).toEqual({ text: '{"v":"x"}', requests: 1 });
  });

  it.each([[name === 'chat' ? 'without a call (control)' : 'without a call', false, []], ['with a call', true, [ID]]] as [string, boolean, string[]][])('stream, a reply %s', async (_label, call, ids) => {
    const { options, provider, requests } = lane(name, {}, { call });
    const events = await collect(Prism.text().using(provider, 'm', options).withMessages(stored('')).asStream());
    expect({ ...read(events), requests: requests() }).toEqual({ text: 'hello', calls: ids, ended: true, requests: 1 });
  });
});

describe.each(['chat', 'mistral', 'responses'] as const)('%s: a stored turn whose calls are an empty text', (name) => {
  it.each(['text', 'stream'])('%s, the provider answers 400: its own error', async (way) => {
    const { options, provider, requests } = lane(name, REFUSAL, { status: 400 });
    const request = Prism.text().using(provider, 'm', options).withMessages(stored(''));
    const caught: unknown = await (way === 'text' ? request.asText() : collect(request.asStream())).then(() => null, (error: unknown) => error);
    expect(caught).toBeInstanceOf(PrismError);
    expect({ code: (caught as PrismError).code, says: (caught as PrismError).message.includes('made up'), requests: requests() }).toEqual({ code: 'provider_response_error', says: true, requests: 1 });
  });

  it('a stored approval is no reason to refuse it', async () => {
    const { options, provider, requests } = lane(name, name === 'responses' ? RESPONSES : chat('hello', false));
    const messages = stored('', [new ToolResultMessage([], [{ approval_id: 'ap1', approved: true }])]);
    const reply = await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
    expect({ text: reply.text, requests: requests() }).toEqual({ text: 'hello', requests: 1 });
  });
});

it('responses: with a stored approval and previous_response_id, a 400 is the provider\'s own error', async () => {
  const { options, provider } = lane('responses', REFUSAL, { status: 400 });
  const messages = stored('', [new ToolResultMessage([], [{ approval_id: 'ap1', approved: true }])]);
  const request = Prism.text().using(provider, 'm', options).withMessages(messages).withProviderOptions({ previous_response_id: 'resp_1' });
  const caught: unknown = await request.asText().then(() => null, (error: unknown) => error);
  expect(caught).toBeInstanceOf(PrismError);
  expect({ code: (caught as PrismError).code, says: (caught as PrismError).message.includes('made up') }).toEqual({ code: 'provider_response_error', says: true });
});

it.each([['without stored blocks', {}], ['with stored blocks', { content_blocks: [{ type: 'text', text: 'earlier' }] }]] as [string, JsonObject][])('anthropic: a stored turn whose calls are an empty Set is sent, %s', async (_label, content) => {
  const { options, provider, requests } = lane('anthropic', ANTHROPIC);
  const messages = [new UserMessage('q'), set(new AssistantMessage('earlier', [], content), { toolCalls: new Set() }), new UserMessage('e')];
  const reply = await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
  expect({ text: reply.text, requests: requests() }).toEqual({ text: 'hello', requests: 1 });
});

describe.each([['parseTextResponse', 'openai', parseTextResponse, RESPONSES], ['parseAnthropicTextResponse', 'anthropic', parseAnthropicTextResponse, ANTHROPIC]] as const)('%s reads a recorded reply', (_name, provider, parse, payload) => {
  const openai = provider === 'openai';
  const control = (is: boolean): string => (is ? ' (control)' : '');
  const text = (messages: Message[]): string => parse(Prism.text().using(provider, 'm', { apiKey: 'k' }).withMessages(messages).toRequest(), payload).text;

  const VALUES = [['null', null], ['undefined', undefined], ['{}', {}], ['a number', 7], [`an empty text${control(openai)}`, ''], ['a null entry', [null]]] as [string, unknown][];
  it.each(VALUES)('calls that are %s', (_label, value) => {
    expect(text(stored(value))).toBe('hello');
  });

  it.each(VALUES)('results that are %s', (_label, value) => {
    expect(text(stored([], [set(new ToolResultMessage([]), { toolResults: value })]))).toBe('hello');
  });

  it.each([['null', null], ['undefined', undefined], ['a text (control)', 'x']] as [string, unknown][])('a message that is %s', (_label, value) => {
    expect(text(stored([], [value as Message]))).toBe('hello');
  });

  it(`additional content that is null${control(!openai)}`, () => {
    expect(text([new UserMessage('q'), set(new AssistantMessage('earlier'), { additionalContent: null }), new UserMessage('e')])).toBe('hello');
  });
});

describe('MistralStreamMapper reads a recorded stream', () => {
  const mapped = (messages: Message[]): ReturnType<typeof read> => {
    const mapper = new MistralStreamMapper(messages);
    return read(chunks(true).flatMap((one) => mapper.map(one)));
  };

  it.each([['an empty text', ''], ['null', null]] as [string, unknown][])('stored calls that are %s', (_label, value) => {
    expect(mapped(stored(value))).toMatchObject({ text: 'hello', calls: [ID] });
  });

  it.each([['null', null], ['undefined', undefined], ['a text (control)', 'x']] as [string, unknown][])('a message that is %s', (_label, value) => {
    expect(mapped(stored([], [value as Message]))).toMatchObject({ text: 'hello', calls: [ID] });
  });
});
