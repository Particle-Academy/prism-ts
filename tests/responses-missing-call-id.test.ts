import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// OpenAI Responses: a call that arrives with its call_id missing or null has
// no call_id of its own. It is sent back under its item id, and that id then
// counts as a call_id: a call_id equal to it is a repeated id.

const FORMS = ['whole', 'stream'] as const;
const DONE: JsonObject = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } };
const sse = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');
/** `callId` undefined leaves the key out. */
const item = (id: string, callId: string | null | undefined): JsonObject => ({ type: 'function_call', id, ...(callId === undefined ? {} : { call_id: callId }), name: 'lookup', arguments: '{}', status: 'completed' });
const reply = (items: JsonObject[]): JsonObject => ({ id: 'r', model: 'm', status: 'completed', output: [...items, { type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } });

async function exchange(form: (typeof FORMS)[number], messages: Message[], items: JsonObject[]): Promise<{ code: string | null; bodies: JsonObject[]; calls: ToolCall[] }> {
  const bodies: JsonObject[] = [];
  const keep = (request: HttpRequest): void => { bodies.push(JSON.parse(String(request.body)) as JsonObject); };
  const body = reply(items);
  const transport: HttpTransport = (request) => { keep(request); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = (request) => { keep(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield sse([...items.map((one, n) => ({ type: 'response.output_item.done', output_index: n, item: one })), DONE]); })() }); };
  const pending = Prism.text().using('openai', 'm', { apiKey: 'k', transport, streamTransport }).withMessages(messages);
  let code: string | null = null;
  let calls: ToolCall[] = [];
  try {
    if (form === 'whole') calls = [...(await pending.asText()).toolCalls];
    else for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) calls.push(event.toolCall);
      if (event instanceof ErrorEvent) code = String(event.toObject().code);
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { code, bodies, calls };
}

const answers = (calls: readonly ToolCall[]): ToolResultMessage => new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, `for ${call.id}`, call.resultId)));
/** Every call and output of a request, as the call_id it goes under. */
const sentIds = (body: JsonObject | undefined): string[] => ((body?.input ?? []) as JsonObject[]).flatMap((one) => (one.type === 'function_call' ? [`call ${String(one.call_id)}`] : one.type === 'function_call_output' ? [`output ${String(one.call_id)}: ${String(one.output)}`] : []));

describe.each(FORMS)('responses, %s: a call whose call_id is missing or null', (form) => {
  it.each([['missing', undefined], ['null', null]] as const)('%s: the call and its output go out under the item id, and the call beside it under its own call_id', async (_label, callId) => {
    const { calls } = await exchange(form, [new UserMessage('q')], [item('fc_1', callId), item('fc_2', 'call_2')]);
    const stored = calls.map((call) => ToolCall.fromObject(JSON.parse(JSON.stringify(call.toObject())) as JsonObject));
    const { code, bodies } = await exchange(form, [new UserMessage('q'), new AssistantMessage('', stored), answers(stored)], []);
    expect(code).toBeNull();
    expect(bodies).toHaveLength(1);
    expect(sentIds(bodies[0])).toEqual(['call fc_1', 'call call_2', 'output fc_1: for fc_1', `output call_2: for ${stored[1]!.id}`]);
  });

  it.each([['missing', undefined], ['null', null]] as const)('%s: a call beside it whose call_id is that item id is a repeated id, and no call is received', async (_label, callId) => {
    const { code, calls } = await exchange(form, [new UserMessage('q')], [item('fc_1', callId), item('fc_2', 'fc_1')]);
    expect({ code, calls: calls.length }).toEqual({ code: 'duplicate_tool_call_id', calls: 0 });
  });

  const step = (call: ToolCall): Message[] => [new AssistantMessage('', [call]), answers([call])];

  it('received under an item id the history holds as a call_id: a repeated id, and no call is received', async () => {
    const { code, calls } = await exchange(form, [new UserMessage('q'), ...step(new ToolCall('fc_0', 'lookup', {}, 'fc_1'))], [item('fc_1', undefined)]);
    expect({ code, calls: calls.length }).toEqual({ code: 'duplicate_tool_call_id', calls: 0 });
  });

  it('held by the history, and a call received with a call_id that is its item id: a repeated id, and no call is received', async () => {
    const { code, calls } = await exchange(form, [new UserMessage('q'), ...step(new ToolCall('fc_1', 'lookup', {}, null))], [item('fc_2', 'fc_1')]);
    expect({ code, calls: calls.length }).toEqual({ code: 'duplicate_tool_call_id', calls: 0 });
  });

  it('in a history beside a call whose call_id is that item id, in one step: refused, sending nothing', async () => {
    const pair = [new ToolCall('fc_1', 'lookup', {}, null), new ToolCall('fc_2', 'lookup', {}, 'fc_1')];
    const { code, bodies } = await exchange(form, [new UserMessage('q'), new AssistantMessage('', pair), answers(pair)], []);
    expect({ code, requests: bodies.length }).toEqual({ code: 'duplicate_tool_call_id', requests: 0 });
  });

  it('in a history where a later step\'s call has that item id as its call_id: refused, sending nothing', async () => {
    const { code, bodies } = await exchange(form, [new UserMessage('q'), ...step(new ToolCall('fc_1', 'lookup', {}, null)), ...step(new ToolCall('fc_2', 'lookup', {}, 'fc_1'))], []);
    expect({ code, requests: bodies.length }).toEqual({ code: 'duplicate_tool_call_id', requests: 0 });
  });
});
