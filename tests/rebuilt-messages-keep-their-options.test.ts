import { describe, expect, it } from 'vitest';
import { AssistantMessage, CacheStability, Prism, PrismError, SystemMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// Before a request is built, some stored messages are replaced by a copy: a
// result moves beside its call, a call that says nothing is left out, an
// approved call gets a result. The copy keeps the cache options of the message
// it replaces. A system message in the list stops a result from moving, and a
// message given as a plain object asks for no mark.
//
// Assertions read only what is sent, or that nothing was.

const MODEL = 'claude-opus-5-5'; // takes a system message in the message list
const WAYS = ['text', 'stream'] as const;
type Way = (typeof WAYS)[number];
const MARK = { type: 'ephemeral' };
const MARKED = { cacheType: 'ephemeral' };
const NO_RESULT = 'Tool call has no stored result, it may have run';

interface Sent { code: string | null; requests: number; turns: { role: string; content: JsonObject[] }[] }

async function send(way: Way, messages: Message[]): Promise<Sent> {
  const sent: HttpRequest[] = [];
  const reply = { id: 'm', type: 'message', role: 'assistant', model: 'm', stop_reason: 'end_turn', content: [{ type: 'text', text: 'ok' }], usage: { input_tokens: 1, output_tokens: 1 } };
  const events = [
    { type: 'message_start', message: { id: 'm', model: 'm', usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const streamTransport: HttpStreamTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events; })() }); };
  const pending = Prism.text().using('anthropic', MODEL, { apiKey: 'k', transport, streamTransport }).withMessages(messages);
  let code: string | null = null;
  try {
    if (way === 'text') await pending.asText();
    else for await (const event of pending.asStream()) if (event.toObject().code !== undefined) code = String(event.toObject().code);
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  const body = sent[0] === undefined ? null : JSON.parse(String(sent[0].body)) as { messages: Sent['turns'] };
  return { code, requests: sent.length, turns: body?.messages ?? [] };
}

/** Each block sent, in order: what it is, and whether it carries the mark. */
const blocks = ({ turns }: Sent): string[] => turns.flatMap(({ role, content }) => content.map((block) => {
  const what = block.type === 'tool_use' ? `call ${String(block.id)}` : block.type === 'tool_result' ? `result ${String(block.tool_use_id)}: ${String(block.content)}` : `${role}: ${String(block.text)}`;
  if (block.cache_control === undefined) return what;
  expect(block.cache_control).toEqual(MARK);
  return `${what} [mark]`;
}));

/** What every message can carry beside its content. */
interface Options { withProviderOptions(options: JsonObject): unknown; withCacheHint(stability: CacheStability): unknown }

const U = (text: string): UserMessage => new UserMessage(text);
const calls = (...ids: string[]): AssistantMessage => new AssistantMessage('', ids.map((id) => new ToolCall(id, 'lookup', { q: id })));
const results = (...ids: string[]): ToolResultMessage => new ToolResultMessage(ids.map((id) => new ToolResult(id, 'lookup', {}, `found ${id}`)));

describe.each(WAYS)('anthropic, %s: a message that is replaced before it is sent', (way) => {
  // The cache option and the cache hint are two values a copy has to keep.
  describe.each([
    ['its cache option', (message: Options): void => { message.withProviderOptions(MARKED); }],
    ['its cache hint', (message: Options): void => { message.withCacheHint(CacheStability.Stable); }],
  ] as [string, (message: Options) => void][])('keeps %s', (_label, ask) => {
    const mark = <T extends Options>(message: T): T => { ask(message); return message; };

    it('a result that moves beside its call', async () => {
      const sent = await send(way, [U('q'), calls('a'), U('later').withCacheHint(CacheStability.Volatile), mark(results('a'))]);
      expect({ code: sent.code, requests: sent.requests }).toEqual({ code: null, requests: 1 });
      expect(blocks(sent)).toEqual(['user: q', 'call a', 'result a: found a [mark]', 'user: later']);
    });

    it('a turn whose call says nothing', async () => {
      const turn = mark(new AssistantMessage('said', [new ToolCall('empty', '', '')]));
      const sent = await send(way, [U('q'), turn, U('later').withCacheHint(CacheStability.Volatile)]);
      expect({ code: sent.code, requests: sent.requests }).toEqual({ code: null, requests: 1 });
      expect(blocks(sent)).toEqual(['user: q', 'assistant: said [mark]', 'user: later']);
    });

    it('a result message that an approved call without a result is added to', async () => {
      const turn = new AssistantMessage('', [new ToolCall('a', 'lookup', {}), new ToolCall('b', 'lookup', {})], {}, [{ approval_id: 'for a', tool_call_id: 'a' }]);
      const answered = mark(new ToolResultMessage([new ToolResult('b', 'lookup', {}, 'found b')], [{ approval_id: 'for a', approved: true }]));
      const sent = await send(way, [U('q'), turn, answered, U('later').withCacheHint(CacheStability.Volatile)]);
      expect({ code: sent.code, requests: sent.requests }).toEqual({ code: null, requests: 1 });
      expect(blocks(sent)).toEqual(['user: q', 'call a', 'call b', 'result b: found b', `result a: ${NO_RESULT} [mark]`, 'user: later']);
    });
  });

  it('control: without an option or a hint nothing is marked', async () => {
    expect(blocks(await send(way, [U('q'), calls('a'), U('later'), results('a')]))).toEqual(['user: q', 'call a', 'result a: found a', 'user: later']);
  });
});

describe.each(WAYS)('anthropic, %s: a result and a system message in the list', (way) => {
  it('a result after the system message does not move across it: refused, sending nothing', async () => {
    expect(await send(way, [U('q'), calls('a'), U('later'), new SystemMessage('context'), results('a')])).toEqual({ code: 'misplaced_system_message', requests: 0, turns: [] });
  });

  it('control: a result ahead of the system message moves beside its call', async () => {
    const sent = await send(way, [U('q'), calls('a'), U('later'), results('a'), new SystemMessage('context')]);
    expect({ code: sent.code, requests: sent.requests }).toEqual({ code: null, requests: 1 });
    expect(blocks(sent)).toEqual(['user: q', 'call a', 'result a: found a', 'user: later', 'system: context']);
  });
});

describe.each(WAYS)('anthropic, %s: messages given as plain objects', (way) => {
  it('are sent, without a mark, beside a message that asks for one', async () => {
    const plain = [
      { type: 'assistant', content: 'said', toolCalls: [new ToolCall('a', 'lookup', {})], additionalContent: {}, toolApprovalRequests: [] },
      { type: 'tool_result', toolResults: [new ToolResult('a', 'lookup', {}, 'found a')], toolApprovalResponses: [] },
    ] as unknown as Message[];
    const sent = await send(way, [U('q'), ...plain, U('next').withProviderOptions(MARKED)]);
    expect({ code: sent.code, requests: sent.requests }).toEqual({ code: null, requests: 1 });
    expect(blocks(sent)).toEqual(['user: q', 'assistant: said', 'call a', 'result a: found a', 'user: next [mark]']);
  });
});

describe.each(WAYS)('anthropic, %s: a marked result message of which only one result can move', (way) => {
  it('is refused, sending nothing', async () => {
    // "b" answers a call of an earlier step, so it cannot stand beside the call of "a".
    const messages = [U('q'), calls('b'), U('one'), calls('a'), U('two'), results('a', 'b').withProviderOptions(MARKED)];
    expect(await send(way, messages)).toEqual({ code: 'unresolved_tool_result', requests: 0, turns: [] });
  });
});
