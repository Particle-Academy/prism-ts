import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, Tool, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpTransport, JsonObject, Message } from '../src/index.js';

// A tool is given a copy of a call's arguments: whatever it does to them, the
// next request and the stored record hold what the model sent.
//
// Assertions read only the bytes sent, or the bytes a call is stored as.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];

const text = (route: Route): JsonObject => {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
};

/** Sends the conversation; the bytes sent, and the conversation with the reply. */
async function send(route: Route, messages: readonly Message[], reply: JsonObject = text(route)): Promise<{ raw: string; messages: readonly Message[] }> {
  let raw = '';
  // Parsed from text, as the default transport hands a reply over.
  const transport: HttpTransport = (request) => { raw = String(request.body); return Promise.resolve({ status: 200, headers: {}, body: JSON.parse(JSON.stringify(reply)) as JsonObject, rawBody: JSON.stringify(reply) }); };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  const response = await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
  return { raw, messages: response.messages };
}

/** The arguments of each call in a request body, as the bytes they were sent as. */
function sentArguments(route: Route, raw: string): string[] {
  const body = JSON.parse(raw) as JsonObject;
  const items = (route === 'responses' ? body.input : body.messages) as JsonObject[];
  if (route === 'responses') return items.filter((item) => item.type === 'function_call').map((item) => String(item.arguments));
  if (route === 'anthropic') return items.flatMap((item) => item.content as JsonObject[]).filter((block) => block.type === 'tool_use').map((block) => JSON.stringify(block.input));
  return items.flatMap((item) => (item.tool_calls ?? []) as JsonObject[]).map((call) => String((call.function as JsonObject).arguments));
}

const ID = 'call1abcd';
const GIVEN = '{"q":"a","at":{"x":1,"l":[1,2]}}';
/** A stored turn whose call holds its arguments as an object, read back from its JSON. */
const stored = (args: string): AssistantMessage => AssistantMessage.fromObject(JSON.parse(`{"type":"assistant","content":"","tool_calls":[{"id":"${ID}","name":"lookup","arguments":${args},"result_id":"${ID}"}],"additional_content":{}}`) as JsonObject);
const CALLING: JsonObject = { id: 'msg', model: 'm', content: [{ type: 'tool_use', id: ID, name: 'lookup', input: JSON.parse(GIVEN) as JsonObject }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

const callOf = (messages: readonly Message[]): ToolCall => messages.filter((message) => message instanceof AssistantMessage).flatMap((message) => message.toolCalls)[0]!;

/** Runs the conversation's call with a tool, and adds its result. */
async function run(messages: readonly Message[], handler: (args: JsonObject) => void): Promise<Message[]> {
  const call = callOf(messages);
  const tool = new Tool().as('lookup').for('Looks up').using((args) => { handler(args); return 'r'; });
  return [...messages, new ToolResultMessage([new ToolResult(call.id, call.name, {}, await tool.handle(call.parsedArguments()), call.resultId)]), new UserMessage('next')];
}

const changeBoth = (args: JsonObject): void => { args.q = 'changed'; (args.at as JsonObject).x = 2; ((args.at as JsonObject).l as number[]).push(3); };
/** A value that answers differently each time it is read. */
const changing = (): JsonObject => {
  let reads = 0;
  return new Proxy({ v: 'first' } as JsonObject, { get: (target, key, receiver) => (key === 'v' ? `read ${String((reads += 1))}` : Reflect.get(target, key, receiver) as unknown) });
};

describe('anthropic: a call of the reply, run by a tool that changes its arguments', () => {
  it.each([
    ['changes a value', (args: JsonObject) => { args.q = 'changed'; }],
    ['changes a nested value', (args: JsonObject) => { (args.at as JsonObject).x = 2; }],
    ['removes a value', (args: JsonObject) => { delete args.q; }],
    ['adds a value with a hidden toJSON', (args: JsonObject) => { args.at = Object.defineProperty({}, 'toJSON', { value: () => 'other' }) as JsonObject; }],
  ])('%s: the next request holds what the model sent', async (_label, handler) => {
    const first = await send('anthropic', [new UserMessage('q')], CALLING);
    const next = await send('anthropic', await run(first.messages, handler));
    expect(sentArguments('anthropic', next.raw)).toEqual([GIVEN]);
  });
});

describe.each(ROUTES)('%s: a stored call whose arguments are an object', (route) => {
  it('a tool that changes top-level and nested values: the next request holds what the model sent', async () => {
    const next = await send(route, await run([new UserMessage('q'), stored(GIVEN)], changeBoth));
    expect(sentArguments(route, next.raw)).toEqual([GIVEN]);
  });

  it('a tool that puts in a value reading differently each time: the next request holds what the model sent', async () => {
    const next = await send(route, await run([new UserMessage('q'), stored(GIVEN)], (args) => { args.q = changing(); }));
    expect(sentArguments(route, next.raw)).toEqual([GIVEN]);
  });

  it('a large number, small and negative numbers and the order of keys are sent as they were in v0.13.0', async () => {
    const args = '{"zeta":12345678901234567000,"alpha":-9007199254740992,"mid":{"b":1e+21,"a":[0.1,-1.5e-7,null,true,""]}}';
    const next = await send(route, await run([new UserMessage('q'), stored(args)], () => undefined));
    expect(sentArguments(route, next.raw)).toEqual([args]);
  });
});

describe.each(['anthropic', 'chat'] as const)('%s: a tool that keeps the object it was given', (route) => {
  it('and changes it after the request was sent: the request after that holds what the model sent', async () => {
    let kept: JsonObject = {};
    const second = await send(route, await run([new UserMessage('q'), stored(GIVEN)], (args) => { kept = args; }));
    changeBoth(kept);
    const third = await send(route, [...second.messages, new UserMessage('more')]);
    expect(sentArguments(route, third.raw)).toEqual([GIVEN]);
  });
});

describe('a call after a tool changed the arguments it was given', () => {
  it.each([
    ['anthropic: a call of the reply', async () => (await send('anthropic', [new UserMessage('q')], CALLING)).messages],
    ['a stored call', () => Promise.resolve([new UserMessage('q'), stored(GIVEN)] as readonly Message[])],
  ])('%s is stored as the model sent it', async (_label, conversation) => {
    const messages = await conversation();
    await run(messages, changeBoth);
    expect(JSON.stringify(callOf(messages).toObject().arguments)).toBe(GIVEN);
  });
});

it('mistral: arguments held as text are sent as written, a large integer with every digit', async () => {
  const args = '{ "zeta": 12345678901234567890, "alpha": 1.0 }';
  const next = await send('mistral', [new UserMessage('q'), new AssistantMessage('', [new ToolCall(ID, 'lookup', args)]), new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r')]), new UserMessage('next')]);
  expect(sentArguments('mistral', next.raw)).toEqual([args]);
});

it.each(['anthropic', 'chat'] as const)('%s: a date an app put in the arguments is sent as its text, as in v0.13.0', async (route) => {
  const args = { at: new Date(0) } as unknown as JsonObject;
  const next = await send(route, [new UserMessage('q'), new AssistantMessage('', [new ToolCall(ID, 'lookup', args)]), new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r')]), new UserMessage('next')]);
  expect(sentArguments(route, next.raw)).toEqual(['{"at":"1970-01-01T00:00:00.000Z"}']);
});

it('two reads of one call share nothing', () => {
  const call = callOf([stored(GIVEN)]);
  changeBoth(call.parsedArguments());
  expect(JSON.stringify(call.parsedArguments())).toBe(GIVEN);
});
