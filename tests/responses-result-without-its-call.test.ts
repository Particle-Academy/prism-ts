import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, Tool, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// OpenAI Responses, a request that continues a stored response
// (`previous_response_id`): it may hold a result whose call only the server
// has. The app knows that call by its id, and may have approved it, so a reply
// whose call comes under that id is refused, as one under the id of a call in
// the request is. Any other call is given to the app.

type Way = 'text' | 'structured' | 'stream';
const WAYS: Way[] = ['text', 'structured', 'stream'];
const APP = 'resp_app';
const REPLY = 'resp_new';
const TOOL = new Tool().as('lookup').for('Look it up').withStringParameter('city', 'City').using(() => Promise.resolve('ran'));
const SCHEMA = new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] });
const usage: JsonObject = { input_tokens: 1, output_tokens: 1 };
const callItem = (callId: string, id = 'fc_new'): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'lookup', arguments: '{"city":"Oslo"}', status: 'completed' });
const sse = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');

interface Outcome { code: string | null; requests: number; calls: ToolCall[]; text: string; items: string[] }

/** Sends the messages; the reply holds these function_calls, and is text without any. */
async function send(way: Way, messages: Message[], previous: string | null, items: JsonObject[] = []): Promise<Outcome> {
  const got: Outcome = { code: null, requests: 0, calls: [], text: '', items: [] };
  const body: JsonObject = { id: REPLY, model: 'm', status: 'completed', output: [...items, { type: 'message', status: 'completed', role: 'assistant', content: [{ type: 'output_text', text: '{"v":"ok"}' }] }], usage };
  const seen = (request: HttpRequest): void => {
    got.requests += 1;
    for (const item of (JSON.parse(String(request.body)) as { input: JsonObject[] }).input) {
      if (item.type === 'function_call') got.items.push(`call ${String(item.call_id)}`);
      if (item.type === 'function_call_output') got.items.push(`output ${String(item.call_id)} ${String(item.output)}`);
    }
  };
  const transport: HttpTransport = (request) => { seen(request); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const text = sse([...items.map((item, n) => ({ type: 'response.output_item.done', output_index: n, item })), { type: 'response.completed', response: { id: REPLY, status: 'completed', usage } }]);
  const streamTransport: HttpStreamTransport = (request) => { seen(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() }); };
  const options = previous === null ? {} : { previous_response_id: previous };
  try {
    if (way === 'structured') {
      const response = await Prism.structured().using('openai', 'm', { apiKey: 'k', transport }).withSchema(SCHEMA).withTools([TOOL]).withMessages(messages).withProviderOptions(options).asStructured();
      got.calls.push(...response.toolCalls);
      got.text = response.text;
      return got;
    }
    const pending = Prism.text().using('openai', 'm', { apiKey: 'k', transport, streamTransport }).withTools([TOOL]).withMessages(messages).withProviderOptions(options);
    if (way === 'text') {
      const response = await pending.asText();
      got.calls.push(...response.toolCalls);
      got.text = response.text;
    } else {
      for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) {
        if (event instanceof ToolCallEvent) got.calls.push(event.toolCall);
        if (event instanceof ErrorEvent) got.code = String(event.toObject().code);
      }
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    got.code = error.code;
  }
  return got;
}

const result = (id: string, callId: string, text: string): ToolResultMessage => new ToolResultMessage([new ToolResult(id, 'lookup', {}, text, callId)]);
/** A stored result whose call is not in the chat, then the user's next message. */
const OLD: [string, () => Message[]][] = [
  ['the same call_id', () => [result('fc_old', 'call_1', 'old'), new UserMessage('go on')]],
  ['the same call_id and the same id', () => [result('fc_new', 'call_1', 'old'), new UserMessage('go on')]],
  ['its call_id as its id too', () => [result('call_1', 'call_1', 'old'), new UserMessage('go on')]],
];
/** The new call as an app has it: a streamed one under its call_id. */
const received = (way: Way): ToolCall => (way === 'stream' ? new ToolCall('call_1', 'lookup', '{"city":"Oslo"}') : new ToolCall('fc_new', 'lookup', '{"city":"Oslo"}', 'call_1'));
const answer = (call: ToolCall): ToolResultMessage => new ToolResultMessage([new ToolResult(call.id, call.name, {}, 'new', call.resultId ?? call.id)]);

describe.each(WAYS)('%s, continuing a stored response: a reply whose call has the call_id of a result without its call', (way) => {
  it.each(OLD)('the result has %s: refused, and the app gets no call', async (_name, chat) => {
    expect(await send(way, chat(), APP, [callItem('call_1')])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it('the result was just sent, and nothing after it: refused, and the app gets no call', async () => {
    for (const sent of [result('fc_old', 'call_1', 'old'), answer(received(way))]) expect(await send(way, [sent], APP, [callItem('call_1')])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it('its item id is the id of the result: refused where the app gets the call under it', async () => {
    const got = await send(way, [result('fc_new', 'call_0', 'old')], APP, [callItem('call_1')]);
    expect({ code: got.code, calls: got.calls.map((call) => call.id) }).toEqual(way === 'stream' ? { code: null, calls: ['call_1'] } : { code: 'duplicate_tool_call_id', calls: [] });
  });

  it('control: a call under ids of its own is given once', async () => {
    const got = await send(way, [result('fc_old', 'call_0', 'old')], APP, [callItem('call_1')]);
    expect({ code: got.code, requests: got.requests, calls: got.calls.map((call) => [call.resultId ?? call.id, call.arguments]) }).toEqual({ code: null, requests: 1, calls: [['call_1', '{"city":"Oslo"}']] });
  });

  it.each([APP, REPLY])('the new call and its result, or its result alone, go out as given (previous_response_id %s)', async (previous) => {
    const call = received(way);
    expect(await send(way, [new AssistantMessage('', [call]), answer(call)], previous)).toMatchObject({ code: null, requests: 1, items: ['call call_1', 'output call_1 new'] });
    expect(await send(way, [answer(call)], previous)).toMatchObject({ code: null, requests: 1, items: ['output call_1 new'] });
  });

  it.each(OLD)('the whole chat with the new call, the old result having %s: refused, sending nothing, with the new result and without it', async (_name, chat) => {
    const call = received(way);
    const turn = new AssistantMessage('', [call]);
    for (const previous of [APP, REPLY]) {
      expect(await send(way, [...chat(), turn, answer(call)], previous)).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
      expect(await send(way, [...chat(), turn], previous)).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
    }
  });

  it('the old and the new result, both without the call: refused, sending nothing', async () => {
    expect(await send(way, [...OLD[0]![1](), answer(received(way))], REPLY)).toMatchObject({ code: 'duplicate_tool_call_id', requests: 0 });
  });
});

/** Chats that hold the call itself. */
const HELD: [string, () => Message[]][] = [
  ['a call with its result', () => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('fc_h', 'lookup', {}, 'call_1')]), result('fc_h', 'call_1', 'old'), new UserMessage('go on')]],
  ['a call without a result', () => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('fc_h', 'lookup', {}, 'call_1')]), new UserMessage('go on')]],
  ['a streamed call with its result', () => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), result('call_1', 'call_1', 'old'), new UserMessage('go on')]],
  ['a call with its result, after another result without its call', () => [result('fc_o', 'call_o', 'older'), new AssistantMessage('', [new ToolCall('fc_h', 'lookup', {}, 'call_1')]), result('fc_h', 'call_1', 'old'), new UserMessage('go on')]],
];

describe.each(WAYS)('%s, continuing a stored response: what stays refused', (way) => {
  it.each(HELD)('the call_id of %s in the request: refused with duplicate_tool_call_id, and the app gets no call', async (_name, chat) => {
    expect(await send(way, chat(), APP, [callItem('call_1')])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it('two calls of the reply with one call_id, which an old result has too: refused, and the app gets no call', async () => {
    expect(await send(way, OLD[0]![1](), APP, [callItem('call_1', 'fc_1'), callItem('call_1', 'fc_2')])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 1, calls: [] });
  });

  it.each([[null], ['']])('a result without its call where nothing is continued (previous_response_id %j): refused, sending nothing', async (previous) => {
    expect(await send(way, OLD[0]![1](), previous, [callItem('call_1')])).toMatchObject({ code: 'unresolved_tool_result', requests: 0, calls: [] });
  });
});
