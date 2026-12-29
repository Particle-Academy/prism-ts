import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, StreamEndEvent, TextDeltaEvent, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, ToolCall } from '../src/index.js';

// A block of the model's thinking is not a tool call. A streamed reply that
// holds one is read, every call it reports is answered and stored, and one
// more question is asked. Assertions read the calls the stream reported and
// the body of the request that followed.

interface Sent { messages: { role: string; content: JsonObject[] }[] }

const BLOCKS: Record<string, { start: JsonObject; deltas: JsonObject[] }> = {
  thinking: {
    start: { type: 'thinking', thinking: '', signature: '' },
    deltas: [{ type: 'thinking_delta', thinking: 'The user asks about the weather.' }, { type: 'signature_delta', signature: 'sig_1' }],
  },
  redacted_thinking: { start: { type: 'redacted_thinking', data: 'data_1' }, deltas: [] },
};

const CALL = {
  start: { type: 'tool_use', id: 'toolu_1', name: 'weather', input: {} },
  deltas: [{ type: 'input_json_delta', partial_json: '{"city":' }, { type: 'input_json_delta', partial_json: '"Chicago"}' }],
};

const TEXT = { start: { type: 'text', text: '' }, deltas: [{ type: 'text_delta', text: 'Done.' }] };

/** A streamed reply with these content blocks, as Anthropic sends it. */
function reply(blocks: { start: JsonObject; deltas: JsonObject[] }[], stopReason: string): string {
  const events: JsonObject[] = [
    { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 1 } } },
    ...blocks.flatMap(({ start, deltas }, index) => [
      { type: 'content_block_start', index, content_block: start },
      ...deltas.map((delta) => ({ type: 'content_block_delta', index, delta })),
      { type: 'content_block_stop', index },
    ]),
    { type: 'message_delta', delta: { stop_reason: stopReason }, usage: { output_tokens: 5 } },
    { type: 'message_stop' },
  ];

  return events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');
}

/** Reads the reply, answers every call it reports, and asks one more question. */
async function converse(kind: string, withCall: boolean): Promise<{ calls: ToolCall[]; sent: Sent }> {
  const block = BLOCKS[kind]!;
  const replies = [reply(withCall ? [block, CALL] : [block], withCall ? 'tool_use' : 'end_turn'), reply([TEXT], 'end_turn')];
  const bodies: string[] = [];
  const streamTransport: HttpStreamTransport = (request) => {
    bodies.push(String(request.body));
    const body = replies[bodies.length - 1]!;

    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  };
  const weather = new Tool().as('weather').for('The weather in a city').withStringParameter('city', 'The city').using(() => 'sunny');
  const ask = (messages: (UserMessage | AssistantMessage | ToolResultMessage)[]) =>
    Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withTools([weather]).withMessages(messages).asStream();

  const calls: ToolCall[] = [];
  let ended = 0;
  for await (const event of ask([new UserMessage('First question')])) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof StreamEndEvent) ended += 1;
  }
  expect(ended).toBe(1);

  let text = '';
  const results = calls.map((call) => new ToolResult(call.id, call.name, call.parsedArguments(), 'sunny'));
  for await (const event of ask([
    new UserMessage('First question'),
    new AssistantMessage('Let me see.', calls),
    ...(results.length > 0 ? [new ToolResultMessage(results)] : []),
    new UserMessage('Second question'),
  ])) {
    if (event instanceof TextDeltaEvent) text += event.delta;
  }
  expect(text).toBe('Done.');
  expect(bodies).toHaveLength(2);

  return { calls, sent: JSON.parse(bodies[1]!) as Sent };
}

const blocksOf = (sent: Sent, type: string): JsonObject[] => sent.messages.flatMap((message) => message.content).filter((block) => block.type === type);
const plain = (call: ToolCall): JsonObject => ({ id: call.id, name: call.name, arguments: call.parsedArguments() });

const REAL_CALL = { id: 'toolu_1', name: 'weather', arguments: { city: 'Chicago' } };

describe.each(Object.keys(BLOCKS))('a streamed Anthropic reply with a %s block', (kind) => {
  it('alone: the stream reports no tool call', async () => {
    const { calls } = await converse(kind, false);

    expect(calls.map(plain)).toEqual([]);
  });

  it('alone: the next request holds no tool call and no tool result', async () => {
    const { sent } = await converse(kind, false);

    expect([...blocksOf(sent, 'tool_use'), ...blocksOf(sent, 'tool_result')]).toEqual([]);
  });

  it('beside a tool call: the stream reports that call only', async () => {
    const { calls } = await converse(kind, true);

    expect(calls.map(plain)).toEqual([REAL_CALL]);
  });

  it('beside a tool call: the next request holds that call and its result only', async () => {
    const { sent } = await converse(kind, true);

    expect(blocksOf(sent, 'tool_use')).toEqual([{ type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Chicago' } }]);
    expect(blocksOf(sent, 'tool_result').map((block) => block.tool_use_id)).toEqual(['toolu_1']);
  });

  it('beside a tool call: the id, name and arguments of that call are as sent', async () => {
    const { calls, sent } = await converse(kind, true);

    expect(calls.filter((call) => call.name === 'weather').map(plain)).toEqual([REAL_CALL]);
    expect(blocksOf(sent, 'tool_use').filter((block) => block.name === 'weather')).toEqual([{ type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Chicago' } }]);
  });
});
