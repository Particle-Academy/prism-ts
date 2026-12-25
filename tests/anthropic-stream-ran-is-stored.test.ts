import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// On an Anthropic stream, a call's input arrives by its block's index only.
// Whatever input that gives a call, the app that runs the call and keeps the
// conversation sends back, for every call that ran, exactly the input that
// ran: the stored record of a call is what ran. Assertions read only what the
// handlers received and the bytes of the next request.

const sse = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
const PAY = { id: 'toolu_pay1', name: 'pay' };
const MAIL = { id: 'toolu_mail1', name: 'mail' };

/** Two tool_use blocks at indexes 0 (pay) and 1 (mail), open together; `inputs[n]` is the input text sent at index n. */
function body(inputs: [string, string]): string {
  return sse([
    { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', ...PAY, input: {} } },
    { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', ...MAIL, input: {} } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: inputs[0] } },
    { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: inputs[1] } },
    { type: 'content_block_stop', index: 0 },
    { type: 'content_block_stop', index: 1 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ]);
}

/** Runs every call the stream gives, keeps the conversation as JSON, and sends it on: what ran, and each tool_use as sent. */
async function runAndSend(inputs: [string, string]): Promise<{ ran: string[]; sent: string[] }> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body(inputs); })() });
  const calls: ToolCall[] = [];
  for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
  }

  const ran: string[] = [];
  const tool = (name: string): Tool => new Tool().as(name).for(name).withStringParameter('to', 'to').using((args) => { ran.push(`${name} ${JSON.stringify(args)}`); return 'ok'; });
  const tools = [tool(PAY.name), tool(MAIL.name)];
  const results: ToolResult[] = [];
  for (const call of calls) {
    const args = call.parsedArguments();
    results.push(new ToolResult(call.id, call.name, args, await tools.find((one) => one.name() === call.name)!.handle(call.parsedArguments()) as string));
  }

  const requests: JsonObject[] = [];
  const reply = { id: 'x', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  const transport: HttpTransport = (request) => { requests.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  // Stored as JSON and read back, as an app that keeps the conversation does.
  const kept = AssistantMessage.fromObject(JSON.parse(JSON.stringify(new AssistantMessage('', calls).toObject())) as JsonObject);
  await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withTools(tools).withMessages([new UserMessage('q'), kept, new ToolResultMessage(results)]).asText();
  const blocks = requests.flatMap((request) => (request.messages as JsonObject[]).flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])));
  const answered = new Set(blocks.filter((block) => block.type === 'tool_result').map((block) => String(block.tool_use_id)));
  const sent = blocks.filter((block) => block.type === 'tool_use' && answered.has(String(block.id))).map((block) => `${String(block.name)} ${JSON.stringify(block.input)}`);

  return { ran, sent };
}

describe('anthropic stream: the input a call ran with is the input stored and sent for it', () => {
  it('each call\'s input sent at the other call\'s index: both calls ran, and each is sent with the input it ran with', async () => {
    const { ran, sent } = await runAndSend(['{"to":"Bob"}', '{"to":"Ann"}']);
    expect(ran).toEqual(['pay {"to":"Bob"}', 'mail {"to":"Ann"}']);
    expect(sent).toEqual(ran);
  });

  it('control: each call\'s input at its own index: both calls ran, and each is sent with the input it ran with', async () => {
    const { ran, sent } = await runAndSend(['{"to":"Ann"}', '{"to":"Bob"}']);
    expect(ran).toEqual(['pay {"to":"Ann"}', 'mail {"to":"Bob"}']);
    expect(sent).toEqual(ran);
  });
});
