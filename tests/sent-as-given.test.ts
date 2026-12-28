import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, StreamEventType, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpTransport, JsonObject, Message } from '../src/index.js';

// What an app stores is what is sent: a tool's text byte for byte with nothing
// added beside it, an assistant turn without text, and messages that stay the
// app's own. Assertions read the bytes sent, the refusal, or the messages the
// app gets back.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];
const ID = 'call1abcd';

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

async function send(route: Route, messages: readonly Message[]): Promise<{ code: string | null; requests: number; turns: JsonObject[]; messages: readonly Message[] }> {
  let requests = 0;
  let turns: JsonObject[] = [];
  const transport: HttpTransport = (request) => {
    requests += 1;
    const body = JSON.parse(String(request.body)) as JsonObject;
    turns = (route === 'responses' ? body.input : body.messages) as JsonObject[];
    return Promise.resolve({ status: 200, headers: {}, body: reply(route), rawBody: JSON.stringify(reply(route)) });
  };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  try {
    const response = await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
    return { code: null, requests, turns, messages: response.messages };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests, turns, messages: [] };
  }
}

const history = (route: Route, output: string, args: string | JsonObject = { q: 'a' }): Message[] => {
  const callId = route === 'responses' ? 'call_1' : null;
  return [new UserMessage('q'), new AssistantMessage('', [new ToolCall(ID, 'lookup', args, callId)]), new ToolResultMessage([new ToolResult(ID, 'lookup', {}, output, callId)]), new UserMessage('next')];
};

/** The one result a request carries, as it was sent. */
function resultSent(route: Route, turns: JsonObject[]): JsonObject {
  if (route === 'responses') return turns.find((item) => item.type === 'function_call_output')!;
  if (route === 'anthropic') return turns.flatMap((turn) => (Array.isArray(turn.content) ? turn.content as JsonObject[] : [])).find((block) => block.type === 'tool_result')!;
  return turns.find((turn) => turn.role === 'tool')!;
}

describe.each(ROUTES)('%s: a tool result that is text', (route) => {
  it.each([
    ['JSON with spaces, a repeated key and a long number', ' {"a": 1.0, "a": 12345678901234567890}\n'],
    ['line breaks, a tab, a NUL and a joined emoji', 'x\r\n\ty\u0000\u{1F469}\u200d\u{1F4BB} '],
  ])('%s: is sent as it is', async (_label, output) => {
    const result = resultSent(route, (await send(route, history(route, output))).turns);
    expect(route === 'responses' ? result.output : result.content).toBe(output);
  });

  it('holds no status', async () => {
    const result = resultSent(route, (await send(route, history(route, 'done'))).turns);
    expect(Object.keys(result)).not.toContain('status');
    expect(Object.keys(result)).not.toContain('is_error');
  });
});

it('mistral: an assistant turn without text is sent with content ""', async () => {
  expect((await send('mistral', history('mistral', 'done'))).turns[1]).toMatchObject({ role: 'assistant', content: '', tool_calls: [{ id: ID }] });
});

describe.each(ROUTES)('%s: the messages an app gets back', (route) => {
  it('are the ones it gave, also when a call was sent with other arguments', async () => {
    const given = history(route, 'Tool call arguments for tool lookup are not valid JSON', '{"q":');
    const outcome = await send(route, given);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(JSON.stringify(outcome.turns)).not.toContain('{\\"q\\":');
    given.forEach((message, at) => { expect(outcome.messages[at]).toBe(message); });
  });
});

describe('stored content and its call, one with true and one with 1', () => {
  const turns = (route: 'anthropic' | 'responses', stored: boolean | number): Message[] => {
    const responses = route === 'responses';
    const content: JsonObject = responses
      ? { output_items: [{ type: 'function_call', id: ID, call_id: 'call_1', name: 'lookup', arguments: JSON.stringify({ on: stored }) }] }
      : { content_blocks: [{ type: 'tool_use', id: ID, name: 'lookup', input: { on: stored } }] };
    return [new UserMessage('q'), new AssistantMessage('', [new ToolCall(ID, 'lookup', { on: 1 }, responses ? 'call_1' : null)], content), new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r', responses ? 'call_1' : null)]), new UserMessage('next')];
  };

  it.each(['anthropic', 'responses'] as const)('%s: differ, and are refused; both with 1 are sent', async (route) => {
    expect(await send(route, turns(route, true))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await send(route, turns(route, 1))).toMatchObject({ code: null, requests: 1 });
  });
});

it('responses: a result with an empty id of its own is refused for a call that has one, and sent for a call that has none', async () => {
  const turns = (callId: string): Message[] => [new UserMessage('q'), new AssistantMessage('', [new ToolCall(callId, 'lookup', {}, 'call_1')]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r', 'call_1')]), new UserMessage('next')];
  expect(await send('responses', turns(ID))).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  expect(await send('responses', turns(''))).toMatchObject({ code: null, requests: 1 });
});

it('a stream has the event types it had in v0.13.0', () => {
  expect(Object.values(StreamEventType)).toEqual(['stream_start', 'text_start', 'text_delta', 'text_complete', 'tool_call', 'error', 'stream_end']);
});
