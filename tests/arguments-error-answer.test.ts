import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// A stored tool call whose arguments are not a JSON object is sent with {} in
// their place once one result answers it. The answer is sent as it was
// stored, whether it is one of the texts Prism packages write for such a call
// or the app's own. No answer is refused with malformed_tool_call_arguments,
// and nothing is sent. Two answers are refused with duplicate_tool_call_id on
// Anthropic and OpenAI Responses; Chat Completions and Mistral send both.
//
// Assertions read only the refusal code, the request count and the bytes sent.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];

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


const TEXTS = [
  (name: string): string => `Tool call arguments for tool ${name} are not valid JSON`,
  (name: string): string => `Tool call arguments for tool ${name} are not a JSON object`,
  (name: string): string => `Not run: the arguments for ${name} are not a JSON object.`,
];
const MALFORMED: [string, string | JsonValue][] = [
  ['unparseable text', '{bad'],
  ['the text 5', '5'],
  ['the number 5', 5],
  ['a non-empty list', [1]],
];

const ID = 'call1abcd';
const answeredWith = (route: Route, name: string, args: string | JsonValue, answer: JsonValue): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [new ToolCall(ID, name, args as never, route === 'responses' ? 'call_1' : null)]),
  new ToolResultMessage([new ToolResult(ID, name, {}, answer as never, route === 'responses' ? 'call_1' : null)]),
  new UserMessage('next'),
];

/** The answer content the request sends for its one result, as the wire carries it. */
function sentAnswers(route: Route, body: JsonObject): JsonValue[] {
  const messages = (body.messages ?? []) as JsonObject[];
  if (route === 'anthropic') return messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])).filter((block) => block.type === 'tool_result').map((block) => block.content!);
  if (route === 'responses') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call_output').map((item) => item.output!);
  return messages.filter((message) => message.role === 'tool').map((message) => message.content!);
}

describe.each(ROUTES)('%s: a call whose arguments are not a JSON object, answered', (route) => {
  const cases = MALFORMED.flatMap(([label, args]) => TEXTS.map((text, index): [string, number, string | JsonValue, (name: string) => string] => [label, index + 1, args, text]));

  it.each(cases)('%s, answered with text %i of Prism, is sent with {} and its answer as given', async (_label, _index, args, text) => {
    const outcome = await send(route, answeredWith(route, 'lookup', args, text('lookup')));
    expect(outcome.code).toBeNull();
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
    expect(sentAnswers(route, outcome.body!)).toEqual([text('lookup')]);
  });

  it('the name binds as written: a name holding $& and $1 is matched literally', async () => {
    const name = 'a$&b$1';
    const outcome = await send(route, answeredWith(route, name, '{bad', TEXTS[0]!(name)));
    expect(outcome.code).toBeNull();
    expect(sentAnswers(route, outcome.body!)).toEqual([TEXTS[0]!(name)]);
  });

  const OTHERS: [string, JsonValue][] = [
    ['another tool\'s name', TEXTS[0]!('other')],
    ['the name left as {name}', TEXTS[1]!('{name}')],
    ['a bare Not run', 'Not run'],
    ['the text with a trailing space', `${TEXTS[2]!('lookup')} `],
    ['the text with a trailing newline', `${TEXTS[2]!('lookup')}\n`],
    ['the text with a leading space', ` ${TEXTS[0]!('lookup')}`],
    ['the text without its final period', TEXTS[2]!('lookup').slice(0, -1)],
    ['the text with a final period added', `${TEXTS[2]!('lookup')}.`],
    ['the text in another case', TEXTS[1]!('lookup').toLowerCase()],
    ['the text as a list of one', [TEXTS[0]!('lookup')]],
    ['the text inside an object', { text: TEXTS[0]!('lookup') }],
    ['an ordinary answer', 'r'],
    ['an empty answer', ''],
  ];
  it.each(OTHERS)('answered with %s, is sent with {} and its answer as given', async (_label, answer) => {
    const outcome = await send(route, answeredWith(route, 'lookup', '{bad', answer));
    expect({ code: outcome.code, requests: outcome.requests }).toEqual({ code: null, requests: 1 });
    expect(sentArguments(route, outcome.body!)).toEqual([route === 'anthropic' ? {} : '{}']);
    // Chat Completions and Mistral carry a list or an object as it is; the other two carry its JSON text.
    expect(sentAnswers(route, outcome.body!)).toEqual([typeof answer === 'string' || route === 'chat' || route === 'mistral' ? answer : JSON.stringify(answer)]);
  });

  it.each([['its own words', 'r'], ['a text of Prism', TEXTS[0]!('lookup')]])('answered twice, with %s: refused on Anthropic and OpenAI Responses, sent with {} and both answers on Chat Completions and Mistral', async (_label, answer) => {
    const [question, call, result, next] = answeredWith(route, 'lookup', '{bad', answer) as [Message, Message, ToolResultMessage, Message];
    for (const answers of [[result, result], [new ToolResultMessage([...result.toolResults, ...result.toolResults])]]) {
      const outcome = await send(route, [question, call, ...answers, next]);
      if (route === 'anthropic' || route === 'responses') { expect(outcome).toEqual({ code: 'duplicate_tool_call_id', requests: 0, body: null }); continue; }
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      expect(sentArguments(route, outcome.body!)).toEqual(['{}']);
      expect(sentAnswers(route, outcome.body!)).toEqual([answer, answer]);
    }
  });

  it('answered by nothing, though a person said yes: nothing is sent', async () => {
    const [question, call, , next] = answeredWith(route, 'lookup', '{bad', 'r') as [Message, AssistantMessage, Message, Message];
    const asked = new AssistantMessage('', call.toolCalls, {}, [{ approval_id: 'apr_1', tool_call_id: ID }]);
    expect(await send(route, [question, asked, new ToolResultMessage([], [{ approval_id: 'apr_1', approved: true }]), next])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0, body: null });
  });
});
