import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, Tool, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// The core runs no tool: not a call from stored history, replayed, and not a
// call in the new response, whatever the step limit. A tool's handler is
// counted; the assertions read that count, the request count and the error's code.

// A turn that switched models. The declined model's call stands before the
// switch and is not one of the turn's own; the serving model's stands after it.
const PLACED: Message[] = [
  new UserMessage('q'),
  new AssistantMessage('again', [new ToolCall('toolu_2', 'lookup', { q: 'b' })], {
    content_blocks: [{ type: 'thinking', thinking: 'a', signature: 's1' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } }, { type: 'fallback' }, { type: 'text', text: 'again' }, { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: { q: 'b' } }],
  }),
];
const PLACED_ANSWERED: Message[] = [...PLACED, new ToolResultMessage([new ToolResult('toolu_2', 'lookup', {}, 'r2')])];
// The same turn stored another way: both calls are the turn's own and no
// block says which side of the switch either stands on. It is refused.
const DECLINED_STORED: Message[] = [
  new UserMessage('q'),
  new AssistantMessage('again', [new ToolCall('toolu_1', 'lookup', { q: 'a' }), new ToolCall('toolu_2', 'lookup', { q: 'b' })], {
    content_blocks: [{ type: 'thinking', thinking: 'a', signature: 's1' }, { type: 'fallback' }, { type: 'text', text: 'again' }],
  }),
];
const ANSWERED: Message[] = [...DECLINED_STORED, new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'r1'), new ToolResult('toolu_2', 'lookup', {}, 'r2')])];
const REFUSED = 'unreplayable_stored_content';
const TEXT = { id: 'msg_2', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
const NEW_CALL = { id: 'msg_3', model: 'm', content: [{ type: 'tool_use', id: 'toolu_9', name: 'lookup', input: { q: 'z' } }], stop_reason: 'tool_use', usage: { input_tokens: 1, output_tokens: 1 } };
const STREAMED_CALL: JsonObject[] = [
  { type: 'message_start', message: { id: 'msg_4', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
  { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_9', name: 'lookup', input: {} } },
  { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"q":"z"}' } },
  { type: 'content_block_stop', index: 0 },
  { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
  { type: 'message_stop' },
];

async function run(history: Message[], body: JsonObject | null): Promise<{ runs: number; requests: number; code: string | null }> {
  let runs = 0;
  let requests = 0;
  let code: string | null = null;
  const tool = new Tool().as('lookup').for('Look it up').withStringParameter('q', 'Query').using(() => { runs += 1; return Promise.resolve('ran'); });
  const transport: HttpTransport = () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = () => {
    requests += 1;
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield STREAMED_CALL.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })() });
  };
  const pending = Prism.text().using('anthropic', 'm', { apiKey: 'k', transport, streamTransport }).withMessages([...history, new UserMessage('e')]).withTools([tool]).withMaxSteps(5);
  try {
    if (body === null) { for await (const _event of pending.asStream()) { /* drain */ } } else await pending.asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { runs, requests, code };
}

describe('the core runs no tool', () => {
  it.each([
    ['a stored turn whose calls cannot be placed after the switch, unanswered, and a text reply: refused', DECLINED_STORED, TEXT, 0, REFUSED],
    ['a stored turn whose calls cannot be placed after the switch, answered, and a text reply: refused', ANSWERED, TEXT, 0, REFUSED],
    ['a stored turn whose calls cannot be placed after the switch, and a reply finishing on a new call: refused', DECLINED_STORED, NEW_CALL, 0, REFUSED],
    ['a stored turn whose calls cannot be placed after the switch, and a streamed reply with a new call: refused', DECLINED_STORED, null, 0, REFUSED],
    ['a stored history holding a declined call, unanswered, and a text reply', PLACED, TEXT, 1, null],
    ['a stored history holding a declined call, answered, and a text reply', PLACED_ANSWERED, TEXT, 1, null],
    ['a stored history holding a declined call, and a reply finishing on a new call', PLACED, NEW_CALL, 1, 'tool_loop_not_supported'],
    ['a stored history holding a declined call, and a streamed reply with a new call', PLACED, null, 1, null],
    ['no history, and a reply finishing on a new call', [new UserMessage('q')], NEW_CALL, 1, 'tool_loop_not_supported'],
    ['no history, and a streamed reply with a new call', [new UserMessage('q')], null, 1, null],
  ] as const)('%s', async (_label, history, body, requests, code) => {
    expect(await run([...history], body)).toEqual({ runs: 0, requests, code });
  });
});
