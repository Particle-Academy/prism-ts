import { describe, expect, it, vi } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// The id Anthropic calls are given when they come without one is never an id
// the conversation, or the reply itself, already holds: here the random source
// first gives the bytes of an id that is taken.

const draws = vi.hoisted(() => ({ bytes: [] as number[] }));
vi.mock('node:crypto', async (original) => ({ ...await original<object>(), randomBytes: (size: number) => Buffer.alloc(size, draws.bytes.shift() ?? 0xee) }));

const id = (byte: string): string => `call_${byte.repeat(16)}`;
const HISTORY: Message[] = [new UserMessage('q'), new AssistantMessage('', [new ToolCall(id('aa'), 'lookup', {})]), new ToolResultMessage([new ToolResult(id('aa'), 'lookup', {}, 'r')]), new UserMessage('again')];

/** The ids the app is given, and the code of a refusal. */
async function received(way: string, ids: (string | null)[]): Promise<{ code: string | null; ids: string[] }> {
  const blocks = ids.map((one) => ({ type: 'tool_use', ...(one === null ? {} : { id: one }), name: 'lookup', input: {} }));
  const usage = { input_tokens: 1, output_tokens: 1 };
  const reply: JsonObject = { id: 'msg', model: 'm', content: [...blocks, { type: 'text', text: 'done' }], stop_reason: 'end_turn', usage };
  const events: JsonObject[] = [{ type: 'message_start', message: { id: 'msg', model: 'm', usage } }, ...blocks.flatMap((content_block, index) => [{ type: 'content_block_start', index, content_block }, { type: 'content_block_stop', index }]), { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage }, { type: 'message_stop' }];
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const pending = Prism.text().using('anthropic', 'm', { apiKey: 'k', transport, streamTransport }).withMessages(HISTORY);
  const seen: { code: string | null; ids: string[] } = { code: null, ids: [] };
  try {
    if (way === 'whole') return { code: null, ids: (await pending.asText()).toolCalls.map((call) => call.id) };
    for await (const event of pending.asStream()) {
      if (event instanceof ToolCallEvent) seen.ids.push(event.toolCall.id);
      if (event instanceof ErrorEvent) seen.code = event.code;
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    seen.code = error.code;
  }
  return seen;
}

describe.each(['whole', 'streamed'])('anthropic, %s', (way) => {
  it('is not an id of an earlier turn', async () => {
    draws.bytes = [0xaa, 0xbb];
    expect(await received(way, [null])).toEqual({ code: null, ids: [id('bb')] });
  });

  it('is not the id of another call of the reply, sent or given', async () => {
    draws.bytes = [0xcc, 0xbb, 0xbb, 0xdd];
    expect(await received(way, [null, id('cc'), null])).toEqual({ code: null, ids: [id('bb'), id('cc'), id('dd')] });
  });
});
