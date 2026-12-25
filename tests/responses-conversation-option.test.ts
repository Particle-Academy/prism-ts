import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent } from '../src/index.js';

// OpenAI Responses can continue a stored conversation by a `conversation` key.
// This package does not send that key, so a request that names one still has
// to carry the call each result answers.

const WAYS = ['text', 'structured', 'stream'] as const;

async function send(way: (typeof WAYS)[number], messages: Message[], conversation: JsonValue): Promise<{ code: string | null; bodies: JsonObject[] }> {
  const bodies: JsonObject[] = [];
  const keep = (request: HttpRequest): void => { bodies.push(JSON.parse(String(request.body)) as JsonObject); };
  const body: JsonObject = { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', role: 'assistant', content: [{ type: 'output_text', text: '{"v":"x"}' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  const done: JsonObject = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } };
  const transport: HttpTransport = (request) => { keep(request); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = (request) => { keep(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield `event: response.completed\ndata: ${JSON.stringify(done)}\n\n`; })() }); };
  const config = { apiKey: 'k', transport, streamTransport };
  let code: string | null = null;
  try {
    if (way === 'text') await Prism.text().using('openai', 'm', config).withMessages(messages).withProviderOptions({ conversation }).asText();
    else if (way === 'structured') await Prism.structured().using('openai', 'm', config).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).withProviderOptions({ conversation }).asStructured();
    else for await (const event of Prism.text().using('openai', 'm', config).withMessages(messages).withProviderOptions({ conversation }).asStream() as AsyncIterable<StreamEvent>) if (event instanceof ErrorEvent) code = String(event.toObject().code);
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { code, bodies };
}

const result = new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'r', 'call_1')]);
const conversation = [new UserMessage('q'), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', {}, 'call_1')]), result];

describe.each(WAYS)('responses, %s: the provider option `conversation`', (way) => {
  it.each(['conv_1', { id: 'conv_1' }] as JsonValue[])('%j is not sent: the request carries the whole conversation, and a result alone is refused', async (value) => {
    const whole = await send(way, conversation, value);
    expect(whole.code).toBeNull();
    expect(whole.bodies).toHaveLength(1);
    expect(whole.bodies[0]).not.toHaveProperty('conversation');
    expect((whole.bodies[0]!.input as JsonObject[]).map((item) => item.type ?? item.role)).toEqual(['user', 'function_call', 'function_call_output']);
    expect(await send(way, [result], value)).toEqual({ code: 'unresolved_tool_result', bodies: [] });
  });
});
