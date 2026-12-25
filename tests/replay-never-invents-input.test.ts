import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// Replay invents no input for a call nothing has answered. A stored tool call
// whose arguments are not a JSON object is refused with
// malformed_tool_call_arguments while no result answers it, and nothing is
// sent. Once one result answers it, it is sent with {}, which is what stands
// for arguments nobody can read, beside that result as stored. The empty forms
// ('', the texts 0 and null, an empty list, '[]', '{}', {}) are no arguments, and
// are sent as an empty object, answered or not.
//
// A tool the provider ran, stored as a server_tool_use block, is sent as
// stored when its input is an object; one whose input is not an object is
// refused the same way, unless it is an empty list or an empty text (see
// provider-run-input.test.ts).
//
// Assertions read only the refusal code, the request count and the bytes sent.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];

const MALFORMED: [string, string | JsonValue][] = [
  ['unparseable text', '{bad'],
  ['the text 5', '5'],
  ['the text null in quotes', '"null"'],
  ['the text true', 'true'],
  ['a JSON string', '"x"'],
  ['a non-empty list as text', '[1]'],
  ['the number 0', 0],
  ['the number 5', 5],
  ['true', true],
  ['a non-empty list', [1]],
];
const EMPTY: [string, string | JsonValue][] = [
  ['the empty text', ''],
  ['the text 0', '0'],
  ['the text null', 'null'],
  ['an empty list', []],
  ['an empty list as text', '[]'],
  ['an empty object as text', '{}'],
  ['an empty object', {}],
];

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; body: JsonObject | null }> {
  let requests = 0;
  let body: JsonObject | null = null;
  const transport: HttpTransport = (request: HttpRequest) => {
    requests += 1;
    body = JSON.parse(String(request.body)) as JsonObject;
    const sent = reply(route);
    return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) });
  };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  try {
    await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
    return { code: null, requests, body };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests, body: null };
  }
}

/** The arguments the request sends for its one call, as the wire carries them. */
function sentArguments(route: Route, body: JsonObject): JsonValue[] {
  const messages = (body.messages ?? []) as JsonObject[];
  if (route === 'anthropic') return messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])).filter((block) => block.type === 'tool_use').map((block) => block.input!);
  if (route === 'responses') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call').map((item) => item.arguments!);
  return messages.flatMap((message) => (message.tool_calls ?? []) as JsonObject[]).map((call) => (call.function as JsonObject).arguments!);
}

/** The answers the request sends, as the wire carries them. */
function sentAnswers(route: Route, body: JsonObject): JsonValue[] {
  const messages = (body.messages ?? []) as JsonObject[];
  if (route === 'anthropic') return messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])).filter((block) => block.type === 'tool_result').map((block) => block.content!);
  if (route === 'responses') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call_output').map((item) => item.output!);
  return messages.filter((message) => message.role === 'tool').map((message) => message.content!);
}

const ID = 'call1abcd';
const history = (route: Route, args: string | JsonValue, answered: boolean): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [new ToolCall(ID, 'lookup', args as never, route === 'responses' ? 'call_1' : null)]),
  ...(answered ? [new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r', route === 'responses' ? 'call_1' : null)])] : []),
  new UserMessage('next'),
];

describe.each(ROUTES)('%s: a stored tool call whose arguments are not a JSON object', (route) => {
  it.each(MALFORMED)('%s, answered, is sent with {} and its answer', async (_label, args) => {
    const outcome = await send(route, history(route, args, true));
    expect({ code: outcome.code, requests: outcome.requests }).toEqual({ code: null, requests: 1 });
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
    expect(sentAnswers(route, outcome.body!)).toEqual(['r']);
  });

  it.each(MALFORMED)('%s, unanswered, is refused and nothing is sent', async (_label, args) => {
    expect(await send(route, history(route, args, false))).toEqual({ code: 'malformed_tool_call_arguments', requests: 0, body: null });
  });

  it.each(EMPTY)('control: %s, answered, is sent as an empty object', async (_label, args) => {
    const outcome = await send(route, history(route, args, true));
    expect(outcome.code).toBeNull();
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
  });

  it.each(EMPTY)('control: %s, unanswered, is sent as an empty object', async (_label, args) => {
    const outcome = await send(route, history(route, args, false));
    expect({ code: outcome.code, requests: outcome.requests }).toEqual({ code: null, requests: 1 });
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
  });
});

// Arguments that are an object but cannot be sent as JSON are treated the
// same way: sent with {} once answered; arguments that are an object holding NUL, control characters or
// any valid Unicode are sent exactly as given. A big integer is never rounded:
// it is sent with every digit, or refused.
const deep = (): JsonObject => {
  let value: JsonObject = { leaf: true };
  for (let level = 0; level < 20_000; level += 1) value = { nested: [value] };
  return value;
};
const cyclic = (): JsonObject => {
  const value: Record<string, unknown> = { a: 1 };
  value.self = value;
  return value as JsonObject;
};
const UNENCODABLE: [string, () => string | JsonValue][] = [
  ['an object holding a lone surrogate', () => ({ q: 'x\uD800' })],
  ['text holding a lone surrogate', () => '{"q":"x\\ud800"}'],
  ['an object nested past any depth', deep],
  ['an object holding NaN', () => ({ n: Number.NaN })],
  ['an object holding Infinity', () => ({ n: Number.POSITIVE_INFINITY })],
  ['an object that holds itself', cyclic],
];
const KEPT: [string, string | JsonValue, string][] = [
  ['NUL inside a key', { 'a\u0000b': 1 }, '"a\\u0000b"'],
  ['NUL inside a string, as text', '{"q":"a\\u0000b"}', '"a\\u0000b"'],
  ['control characters inside a string', { q: 'a\u0001b\nc' }, '"a\\u0001b\\nc"'],
  ['any valid Unicode', { q: '\u{1F600}\u180e' }, '"\u{1F600}\u180e"'],
];

describe.each(ROUTES)('%s: stored arguments that are an object', (route) => {
  it.each(UNENCODABLE)('%s, answered, is sent with {} and its answer', async (_label, args) => {
    const outcome = await send(route, history(route, args(), true));
    expect({ code: outcome.code, requests: outcome.requests }).toEqual({ code: null, requests: 1 });
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
    expect(sentAnswers(route, outcome.body!)).toEqual(['r']);
  });

  it.each(UNENCODABLE)('%s, unanswered, is refused and nothing is sent', async (_label, args) => {
    expect(await send(route, history(route, args(), false))).toEqual({ code: 'malformed_tool_call_arguments', requests: 0, body: null });
  });

  it.each(KEPT)('control: %s, answered, is sent exactly as given', async (_label, args, wire) => {
    let raw = '';
    const transport: HttpTransport = (request: HttpRequest) => { raw = String(request.body); const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
    const [provider, options] = route === 'chat'
      ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
      : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
    await Prism.text().using(provider, 'm', options).withMessages(history(route, args, true)).asText();
    // On a route that carries arguments as JSON text, that text is itself encoded.
    expect(raw).toContain(route === 'anthropic' ? wire : JSON.stringify(wire).slice(1, -1));
  });

  it('a big integer, answered, is sent with every digit or refused, never rounded', async () => {
    let raw = '';
    let requests = 0;
    const transport: HttpTransport = (request: HttpRequest) => { requests += 1; raw = String(request.body); const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
    const [provider, options] = route === 'chat'
      ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
      : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
    let code: string | null = null;
    try {
      await Prism.text().using(provider, 'm', options).withMessages(history(route, '{"n":12345678901234567890}', true)).asText();
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      code = error.code;
    }
    if (code === null) expect(raw).toContain('12345678901234567890');
    else expect({ code, requests }).toEqual({ code: 'unsafe_integer', requests: 0 });
  });
});

describe('anthropic: stored content_blocks whose tool_use input is not an object', () => {
  const blocks = [{ type: 'text', text: 'again' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: '{bad' }];
  it.each([
    ['no call holds it, unanswered', [new UserMessage('q'), new AssistantMessage('again', [], { content_blocks: blocks }), new UserMessage('next')]],
    ['no call holds it, answered', [new UserMessage('q'), new AssistantMessage('again', [], { content_blocks: blocks }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'r')]), new UserMessage('next')]],
    ['its call has object arguments, unanswered', [new UserMessage('q'), new AssistantMessage('again', [new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: blocks }), new UserMessage('next')]],
    ['its call has object arguments, answered', [new UserMessage('q'), new AssistantMessage('again', [new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: blocks }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'r')]), new UserMessage('next')]],
    ['its call has the same arguments, unanswered', [new UserMessage('q'), new AssistantMessage('again', [new ToolCall('toolu_1', 'lookup', '{bad')], { content_blocks: blocks }), new UserMessage('next')]],
  ] as [string, Message[]][])('%s: nothing is sent', async (_label, messages) => {
    const outcome = await send('anthropic', messages);
    expect(outcome.requests).toBe(0);
    expect(['malformed_tool_call_arguments', 'unreplayable_stored_content']).toContain(outcome.code);
  });

  it('its call has the same arguments, answered: it is sent once, with {} and its answer', async () => {
    const outcome = await send('anthropic', [new UserMessage('q'), new AssistantMessage('again', [new ToolCall('toolu_1', 'lookup', '{bad')], { content_blocks: blocks }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'r')]), new UserMessage('next')]);
    expect({ code: outcome.code, requests: outcome.requests }).toEqual({ code: null, requests: 1 });
    expect(sentArguments('anthropic', outcome.body!)).toEqual([{}]);
    expect(sentAnswers('anthropic', outcome.body!)).toEqual(['r']);
  });
});

describe('anthropic: a stored block of a tool the provider ran', () => {
  const stored = (input: JsonValue): Message[] => [
    new UserMessage('q'),
    new AssistantMessage('done', [], { content_blocks: [
      { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input },
      { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
      { type: 'text', text: 'done' },
    ] }),
    new UserMessage('next'),
  ];

  it.each([['unparseable text', '{bad'], ['the text 0', '0'], ['the number 5', 5], ['a non-empty list', [1]], ['true', true]] as [string, JsonValue][])('whose input is %s is refused and nothing is sent', async (_label, input) => {
    expect(await send('anthropic', stored(input))).toEqual({ code: 'malformed_tool_call_arguments', requests: 0, body: null });
  });

  it('control: whose input is an object is sent as stored', async () => {
    const outcome = await send('anthropic', stored({ query: 'q' }));
    expect(outcome.code).toBeNull();
    const assistant = (outcome.body!.messages as JsonObject[]).find((message) => message.role === 'assistant')!;
    expect((assistant.content as JsonObject[]).find((block) => block.type === 'server_tool_use')).toEqual({ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'q' } });
  });
});
