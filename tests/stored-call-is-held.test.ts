import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// A stored Anthropic tool_use is sent only when the message's own tool calls
// hold it. An answer does not make it one: the app never got that call, so
// nothing says who made it or approved it. Only the code, the request count and
// the bytes sent are read here.
const body: JsonObject = { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
const events = [
  { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 1 } } },
  { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } },
  { type: 'message_stop' },
].map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');

async function send(messages: Message[], streamed: boolean): Promise<{ code: string | null; sent: JsonObject[] }> {
  const sent: JsonObject[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(JSON.parse(String(request.body)) as JsonObject);
    return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  };
  const streamTransport = async (request: { body: string }) => {
    sent.push(JSON.parse(request.body) as JsonObject);
    return { status: 200, headers: {}, chunks: (async function* () { yield events; })() };
  };
  const pending = Prism.text().using('anthropic', 'm', { apiKey: 'k', transport, streamTransport }).withMessages(messages);
  try {
    if (streamed) for await (const _event of pending.asStream()) { /* read to the end */ }
    else await pending.asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : String(error), sent };
  }
  return { code: null, sent };
}

const use = (id: string, name: string, input: JsonValue): JsonObject => ({ type: 'tool_use', id, name, input });
const turn = (calls: ToolCall[], blocks: JsonObject[], ...results: ToolResult[]): Message[] => [
  new UserMessage('q'), new AssistantMessage('', calls, { content_blocks: blocks }), new ToolResultMessage(results), new UserMessage('next'),
];
const call = new ToolCall('toolu_1', 'lookup', { q: 'a' });
const ok = (id: string, name = 'lookup'): ToolResult => new ToolResult(id, name, {}, 'done');

describe.each([['whole', false], ['streamed', true]] as const)('anthropic, %s', (_label, streamed) => {
  it.each([
    ['a stored call the message does not hold, answered by the next turn', turn([], [use('toolu_x', 'lookup', { q: 'a' })], ok('toolu_x'))],
    ['the same with empty input', turn([], [use('toolu_x', 'lookup', {})], ok('toolu_x'))],
    ['the same with an empty list as input', turn([], [use('toolu_x', 'lookup', [])], ok('toolu_x'))],
    ['the same, its result naming another tool', turn([], [use('toolu_x', 'lookup', {})], ok('toolu_x', 'other'))],
    ['one beside a call the message holds, both answered', turn([call], [use('toolu_1', 'lookup', { q: 'a' }), use('toolu_x', 'other', {})], ok('toolu_1'), ok('toolu_x', 'other'))],
    ['one after a model switch, answered', turn([], [{ type: 'fallback' }, use('toolu_x', 'lookup', { q: 'a' })], ok('toolu_x'))],
    ['one under the id of a held call, with other input', turn([call], [use('toolu_1', 'lookup', { q: 'b' })], ok('toolu_1'))],
  ])('%s is refused, and nothing is sent', async (_row, messages) => {
    expect(await send(messages, streamed)).toEqual({ code: 'unreplayable_stored_content', sent: [] });
  });

  it('control: a stored call the message holds is sent as stored', async () => {
    const outcome = await send(turn([call], [use('toolu_1', 'lookup', { q: 'a' })], ok('toolu_1')), streamed);
    expect(outcome.code).toBeNull();
    expect((outcome.sent[0]?.messages as JsonObject[])[1]).toEqual({ role: 'assistant', content: [use('toolu_1', 'lookup', { q: 'a' })] });
  });

  it('the refused conversation is sent once the message is rebuilt with its call, as the changelog says', async () => {
    const rebuilt = turn([new ToolCall('toolu_x', 'lookup', { q: 'a' })], [use('toolu_x', 'lookup', { q: 'a' })], ok('toolu_x'));
    const outcome = await send(rebuilt, streamed);
    expect(outcome.code).toBeNull();
    expect(outcome.sent).toHaveLength(1);
  });
});
