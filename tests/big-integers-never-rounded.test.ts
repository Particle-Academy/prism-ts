import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

// A stored tool call's arguments are never sent rounded. A whole number the
// stored text spells that JavaScript cannot hold and write back exactly is sent
// with every digit where the request carries arguments as text, and refused with
// unsafe_integer, sending nothing, where the request would encode it again and
// change its digits. A call that holds only the value read earlier is sent.
//
// Assertions read only the refusal code, the request count and the bytes sent.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];
/** The routes that carry a call's arguments as text. */
const VERBATIM: Route[] = ['responses', 'chat', 'mistral'];

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; raw: string }> {
  let requests = 0;
  let raw = '';
  const transport: HttpTransport = (request: HttpRequest) => { requests += 1; raw = String(request.body); const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  try {
    await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
    return { code: null, requests, raw };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests, raw: '' };
  }
}

const ID = 'call1abcd';
const history = (route: Route, args: string, answered: boolean): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [new ToolCall(ID, 'lookup', args, route === 'responses' ? 'call_1' : null)]),
  ...(answered ? [new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r', route === 'responses' ? 'call_1' : null)])] : []),
  new UserMessage('next'),
];

const INEXACT: [string, string, string][] = [
  ['a positive integer past 2^53', '{"n":12345678901234567890}', '12345678901234567890'],
  ['a negative integer past 2^53', '{"n":-12345678901234567891}', '-12345678901234567891'],
  ['one nested in a list', '{"a":[1,{"n":9007199254740993}]}', '9007199254740993'],
  ['one written with a point', '{"n":9007199254740993.0}', '9007199254740993.0'],
  ['2^63, which is written back with other digits', '{"n":9223372036854775808}', '9223372036854775808'],
  ['one written with an exponent', '{"n":1e300}', '1e300'],
  ['1e23, which is written back as itself but held as another number', '{"n":1e23}', '1e23'],
];

describe.each(ROUTES)('%s: a stored integer no number holds exactly', (route) => {
  for (const answered of [true, false]) {
    it.each(INEXACT)(`%s, ${answered ? 'answered' : 'unanswered'}, is never sent rounded`, async (_label, args, digits) => {
      const outcome = await send(route, history(route, args, answered));
      if (VERBATIM.includes(route)) {
        expect(outcome.code).toBeNull();
        expect(outcome.raw).toContain(digits);
      } else {
        expect(outcome).toEqual({ code: 'unsafe_integer', requests: 0, raw: '' });
      }
    });
  }

  it.each([
    ['the largest safe integer', '{"n":9007199254740991}', '9007199254740991'],
    ['an integer past 2^53 that a number holds exactly', '{"n":9007199254740992}', '9007199254740992'],
    ['a string of digits', '{"n":"12345678901234567890"}', '12345678901234567890'],
  ])('control: %s is sent with its digits', async (_label, args, digits) => {
    const outcome = await send(route, history(route, args, true));
    expect(outcome.code).toBeNull();
    expect(outcome.raw).toContain(digits);
  });

  it('control: 1e21, which a number holds exactly, is sent as that number', async () => {
    const outcome = await send(route, history(route, '{"n":1e21}', true));
    expect(outcome.code).toBeNull();
    expect(outcome.raw).toMatch(/:1e\+?21\}/);
  });

  it('control: a call that holds only the value read earlier is sent with it', async () => {
    const messages = history(route, '{}', true);
    messages[1] = new AssistantMessage('', [new ToolCall(ID, 'lookup', { n: 9007199254740992 }, route === 'responses' ? 'call_1' : null)]);
    const outcome = await send(route, messages);
    expect(outcome.code).toBeNull();
    expect(outcome.raw).toContain('9007199254740992');
  });
});

// Text with a raw line break in a string is valid only once that is escaped,
// so a request encodes it again.
describe('stored text that needs repair', () => {
  const text = (digits: string): string => `{"id":${digits},"t":"a\nb"}`;
  const FORMS: [string, Route, (digits: string) => Message[]][] = [
    ['mistral: a call held as text', 'mistral', (digits) => history('mistral', text(digits), true)],
    ['responses: a stored function_call of a call held as an object', 'responses', (digits) => [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall(ID, 'lookup', { id: Number(digits), t: 'a\nb' }, 'call_1')], { output_items: [{ type: 'function_call', id: ID, call_id: 'call_1', name: 'lookup', arguments: text(digits) }] }),
      new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r', 'call_1')]),
      new UserMessage('next'),
    ]],
  ];

  it.each(FORMS)('%s: an integer no number holds exactly is refused, and the same text with one a number holds is sent', async (_label, route, messages) => {
    expect(await send(route, messages('12345678901234567890'))).toEqual({ code: 'unsafe_integer', requests: 0, raw: '' });
    const control = await send(route, messages('5'));
    expect(control).toMatchObject({ code: null, requests: 1 });
    expect(control.raw).toContain(JSON.stringify('{"id":5,"t":"a\\nb"}'));
  });
});

describe.each(ROUTES.filter((route) => route !== 'mistral'))('%s: an integer too large for any number, under a key the text names again', (route) => {
  it('is refused with a code, and the same text with a small one is sent', async () => {
    expect(await send(route, history(route, `{"a":${'9'.repeat(400)},"a":1}`, true))).toEqual({ code: 'unsafe_integer', requests: 0, raw: '' });
    expect(await send(route, history(route, '{"a":9,"a":1}', true))).toMatchObject({ code: null, requests: 1 });
  });
});

describe.each(ROUTES)('%s: an integer no number holds exactly, in text that names its key twice', (route) => {
  it.each([
    ['in the first place', '{"n":9007199254740993,"n":1}'],
    ['in the last place', '{"n":1,"n":9007199254740993}'],
  ])('%s: is sent as its text on Mistral and refused elsewhere, and the same text with a number held exactly is sent', async (_label, args) => {
    const outcome = await send(route, history(route, args, true));
    if (route === 'mistral') expect(outcome.raw).toContain(JSON.stringify(args));
    else expect(outcome).toEqual({ code: 'unsafe_integer', requests: 0, raw: '' });
    expect(await send(route, history(route, args.replace('9007199254740993', '9007199254740992'), true))).toMatchObject({ code: null, requests: 1 });
  });
});

describe('stored content is compared with its call in time that grows with its size', () => {
  const LIMIT_MS = 1500;
  const timed = async (route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; inTime: boolean }> => {
    const start = performance.now();
    const { code, requests } = await send(route, messages);
    return { code, requests, inTime: performance.now() - start < LIMIT_MS };
  };

  it('responses: a number written with 60,000 zeros before its last digit', async () => {
    const args = `{"x":1.${'0'.repeat(60_000)}1}`;
    const messages = [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall(ID, 'lookup', args, 'call_1')], { output_items: [{ type: 'function_call', id: ID, call_id: 'call_1', name: 'lookup', arguments: args }] }),
      new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r', 'call_1')]),
      new UserMessage('next'),
    ];
    expect(await timed('responses', messages)).toEqual({ code: null, requests: 1, inTime: true });
  }, 60_000);

  it('anthropic: a value of 2 MB, 480 levels deep', async () => {
    let args: JsonObject = { v: 'x'.repeat(2_000_000) };
    for (let level = 0; level < 480; level += 1) args = { a: args };
    const messages = [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall(ID, 'lookup', args)], { content_blocks: [{ type: 'tool_use', id: ID, name: 'lookup', input: args }] }),
      new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r')]),
      new UserMessage('next'),
    ];
    expect(await timed('anthropic', messages)).toEqual({ code: null, requests: 1, inTime: true });
  }, 60_000);
});
