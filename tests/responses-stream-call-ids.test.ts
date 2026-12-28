import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { ToolCall, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// OpenAI Responses: an output is sent under its call's call_id. A streamed
// call carries that call_id as its id and has no result id. What
// is checked is the request that answers a call that really arrived.

const DONE: JsonObject = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } };
const item = (id: string, callId: string): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'lookup', arguments: '{}', status: 'completed' });
const sse = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');

async function stream(items: JsonObject[]): Promise<ToolCall[]> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield sse([...items.map((one, n) => ({ type: 'response.output_item.done', output_index: n, item: one })), DONE]); })() });
  const calls: ToolCall[] = [];
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) if (event instanceof ToolCallEvent) calls.push(event.toolCall);
  return calls;
}

/** The call of a reply that was not streamed: its item id is the id, its call_id the result id. */
async function whole(one: JsonObject): Promise<ToolCall> {
  const body: JsonObject = { id: 'r1', model: 'm', status: 'completed', output: [one, { type: 'message', status: 'completed', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  return (await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').asText()).toolCalls[0]!;
}

async function sendNext(way: 'text' | 'stream', messages: Message[], previous: boolean): Promise<{ code: string | null; requests: number; items: string[] }> {
  const sent: JsonObject[] = [];
  const body: JsonObject = { id: 'r2', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', role: 'assistant', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  const transport: HttpTransport = (request) => { sent.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = (request) => { sent.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield sse([DONE]); })() }); };
  let pending = Prism.text().using('openai', 'm', { apiKey: 'k', transport, streamTransport }).withMessages(messages);
  if (previous) pending = pending.withProviderOptions({ previous_response_id: 'resp_1' });
  let code: string | null = null;
  try {
    if (way === 'text') await pending.asText();
    else for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) void event;
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  const items = sent.flatMap((request) => request.input as JsonObject[]).flatMap((one) => (one.type === 'function_call' ? [`call ${String(one.id ?? 'no item id')} ${String(one.call_id)}`] : one.type === 'function_call_output' ? [`output ${String(one.call_id)}`] : []));
  return { code, requests: sent.length, items };
}

describe.each(['text', 'stream'] as const)('the answer to a streamed call, sent as %s', (way) => {
  const result = (call: ToolCall, resultId: string | null): ToolResultMessage => new ToolResultMessage([new ToolResult(call.id, 'lookup', {}, 'r', resultId)]);

  it('continuing by previous_response_id, a result given the call\'s id as its result id too goes out under the call_id', async () => {
    const [call] = await stream([item('fc_1', 'call_1')]);
    expect(await sendNext(way, [result(call!, call!.id)], true)).toEqual({ code: null, requests: 1, items: ['output call_1'] });
  });

  it('continuing by previous_response_id, a result given the call\'s id and its result id, which is null, is refused, sending nothing', async () => {
    const [call] = await stream([item('fc_1', 'call_1')]);
    expect(call!.resultId).toBeNull();
    expect(await sendNext(way, [result(call!, call!.resultId)], true)).toEqual({ code: 'unresolved_tool_result', requests: 0, items: [] });
  });

  it('continuing by previous_response_id, a result given the call\'s id alone names no call_id, and is refused, sending nothing', async () => {
    const [call] = await stream([item('fc_1', 'call_1')]);
    expect(await sendNext(way, [result(call!, null)], true)).toEqual({ code: 'unresolved_tool_result', requests: 0, items: [] });
  });

  it('with the call in the request, each of the three goes out under the call_id, and the call with no item id', async () => {
    const [call] = await stream([item('fc_1', 'call_1')]);
    for (const resultId of [null, call!.resultId, call!.id]) {
      expect(await sendNext(way, [new UserMessage('q'), new AssistantMessage('', [call!]), result(call!, resultId)], false)).toEqual({ code: null, requests: 1, items: ['call no item id call_1', 'output call_1'] });
    }
  });
});

// The answer the notes print, for a call of either kind.
describe.each(['text', 'stream'] as const)('a result built with toolCall.resultId ?? toolCall.id, sent as %s', (way) => {
  const [args, result] = [{}, 'r'];

  it.each([['streamed', 'call no item id call_1'], ['not streamed', 'call fc_1 call_1']] as const)('a call that was %s: it goes out under the call_id, with the call in the request and continuing by previous_response_id', async (kind, sent) => {
    const toolCall = kind === 'streamed' ? (await stream([item('fc_1', 'call_1')]))[0]! : await whole(item('fc_1', 'call_1'));
    const answer = new ToolResultMessage([new ToolResult(toolCall.id, toolCall.name, args, result, toolCall.resultId ?? toolCall.id)]);
    expect(await sendNext(way, [answer], true)).toEqual({ code: null, requests: 1, items: ['output call_1'] });
    expect(await sendNext(way, [new UserMessage('q'), new AssistantMessage('', [toolCall]), answer], false)).toEqual({ code: null, requests: 1, items: [sent, 'output call_1'] });
  });
});

it('a stored call with its call_id as both its id and its result id, answered with both, is sent under the call_id with no item id', async () => {
  const both = AssistantMessage.fromObject({ type: 'assistant', content: '', tool_calls: [{ id: 'call_1', name: 'lookup', arguments: '{}', result_id: 'call_1', reasoning_id: null, reasoning_summary: [] }], additional_content: {}, tool_approval_requests: [] });
  expect(await sendNext('text', [new UserMessage('q'), both, new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, 'r', 'call_1')])], false)).toEqual({ code: null, requests: 1, items: ['call no item id call_1', 'output call_1'] });
});
