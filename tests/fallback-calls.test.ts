import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent } from '../src/index.js';

// On Anthropic, a server-side fallback hands a turn from a model that declined
// to the model that serves it. Only the serving model's calls are the turn's:
// the tool_use blocks after the last `fallback` block. A call made before it is
// never reported as a tool call, and never sent back. Assertions read only the
// tool calls a response reports, the events a stream emits, the refusal code,
// the request count and the bytes sent.

const t1 = { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } };
const t2 = { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: { q: 'b' } };
const DECLINED: JsonObject[] = [{ type: 'thinking', thinking: 'a', signature: 's1' }, t1, { type: 'fallback' }, { type: 'text', text: 'again' }, t2];
const OK = { id: 'msg_2', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

function reply(content: JsonValue[]): HttpTransport {
  const body = { id: 'msg_1', model: 'm', content, stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  return () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
}

async function parsed(content: JsonValue[]): Promise<AssistantMessage> {
  const response = await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport: reply(content) }).withMessages([new UserMessage('q')]).asText();
  return response.messages.at(-1) as AssistantMessage;
}

async function send(messages: Message[]): Promise<{ code: string | null; requests: number; raw: string }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) }); };
  try {
    await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    if (sent.length === 0) return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: 0, raw: '' };
  }
  return { code: null, requests: sent.length, raw: String(sent[0]?.body) };
}

const answered = (head: Message[], message: AssistantMessage): Message[] => [
  ...head, message,
  ...(message.toolCalls.length > 0 ? [new ToolResultMessage(message.toolCalls.map((call) => new ToolResult(call.id, call.name, {}, `r ${call.id}`)))] : []),
  new UserMessage('e'),
];

const assistantTurn = (raw: string): JsonValue => (JSON.parse(raw) as { messages: JsonObject[] }).messages.find((message) => message.role === 'assistant')?.content ?? null;

describe('anthropic: a response with a server-side fallback', () => {
  it('reports only the calls after the last fallback block as its tool calls', async () => {
    const response = await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport: reply(DECLINED) }).withMessages([new UserMessage('q')]).asText();
    expect(response.toolCalls.map((call) => call.id)).toEqual(['toolu_2']);
    expect((response.messages.at(-1) as AssistantMessage).toolCalls.map((call) => call.id)).toEqual(['toolu_2']);
  });

  it('parsed, stored and answered, sends only the serving model\'s call back', async () => {
    const outcome = await send(answered([new UserMessage('q')], await parsed(DECLINED)));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(assistantTurn(outcome.raw)).toEqual([{ type: 'fallback' }, { type: 'text', text: 'again' }, t2]);
  });

  it('stored as received, with only the serving model\'s call, sends that call and drops the declined one', async () => {
    const message = await parsed(DECLINED);
    const outcome = await send(answered([new UserMessage('q')], new AssistantMessage(message.content, message.toolCalls, { ...message.additionalContent, content_blocks: DECLINED })));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(assistantTurn(outcome.raw)).toEqual([{ type: 'fallback' }, { type: 'text', text: 'again' }, t2]);
  });

  it('stored as received, with a call whose tool_use sits before the last fallback, is refused, sending nothing', async () => {
    const message = await parsed(DECLINED);
    const calls = [new ToolCall('toolu_1', 'lookup', { q: 'a' }), ...message.toolCalls];
    expect(await send(answered([new UserMessage('q')], new AssistantMessage(message.content, calls, { ...message.additionalContent, content_blocks: DECLINED })))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  describe('a result for the declined call, in a stored turn whose blocks hold no tool_use, is refused and never sent', () => {
    // The blocks without their tool_use, the calls held beside them. The
    // declined call is not among the calls, and only its result is there.
    const STORED: JsonObject[] = [{ type: 'thinking', thinking: 'a', signature: 's1' }, { type: 'fallback' }, { type: 'text', text: 'again' }];
    const call2 = new ToolCall('toolu_2', 'lookup', { q: 'b' });
    const result = (id: string): ToolResult => new ToolResult(id, 'lookup', {}, `r ${id}`);
    const history = (calls: ToolCall[], results: string[]): Message[] => [
      new UserMessage('q'), new AssistantMessage('again', calls, { content_blocks: STORED }),
      new ToolResultMessage(results.map(result)), new UserMessage('e'),
    ];
    // With a call kept beside the blocks, nothing places it after the
    // fallback block, so the stored turn itself is refused first.
    it.each([
      ['beside the serving call\'s result', [call2], ['toolu_1', 'toolu_2'], 'unreplayable_stored_content'],
      ['on its own, the serving call kept', [call2], ['toolu_1'], 'unreplayable_stored_content'],
      ['on its own, no call kept', [], ['toolu_1'], 'unresolved_tool_result'],
    ] as const)('%s', async (_label, calls, results, code) => {
      expect(await send(history([...calls], [...results]))).toMatchObject({ code, requests: 0 });
    });
  });

  describe('a fallback turn with no call before the fallback is sent byte for byte as recorded', () => {
    const recorded = JSON.parse(readFileSync(new URL('./fixtures/fallback-replay-v0130.json', import.meta.url), 'utf8')) as Record<string, { calls: string[]; body: string }>;
    const shapes: Record<string, JsonObject[]> = {
      N1: [{ type: 'thinking', thinking: 'a', signature: 's1' }, { type: 'fallback' }, { type: 'text', text: 'again' }, t2],
      N2: [{ type: 'fallback' }, { type: 'text', text: 'again' }],
      N3: [{ type: 'text', text: 'hi' }, t2],
      N4: [{ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'x' } }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }, { type: 'fallback' }, { type: 'thinking', thinking: 'b', signature: 's2' }, { type: 'text', text: 'again' }, t2],
      N5: [{ type: 'text', text: 'partial ' }, { type: 'fallback' }, { type: 'text', text: 'again' }, t2],
    };
    it.each(Object.keys(shapes))('%s', async (key) => {
      const message = await parsed(shapes[key]!);
      expect(message.toolCalls.map((call) => call.id)).toEqual(recorded[key]!.calls);
      const outcome = await send(answered([new UserMessage('q')], message));
      expect(outcome.raw).toBe(recorded[key]!.body);
    });
  });
});

describe('anthropic: a streamed response reports as tool calls only the serving model\'s client calls, once the message is complete', () => {
  const frames = (events: JsonObject[]): HttpStreamTransport => () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () { yield events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join(''); })(),
  });
  const block = (index: number, contentBlock: JsonObject, deltas: JsonObject[] = []): JsonObject[] => [
    { type: 'content_block_start', index, content_block: contentBlock },
    ...deltas.map((delta) => ({ type: 'content_block_delta', index, delta })),
    { type: 'content_block_stop', index },
  ];
  const message = (blocks: JsonObject[][], stop: string): JsonObject[] => [
    { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    ...blocks.flat(),
    { type: 'message_delta', delta: { stop_reason: stop }, usage: { output_tokens: 5 } },
    { type: 'message_stop' },
  ];
  const tool = (index: number, id: string, json: string): JsonObject[] => block(index, { type: 'tool_use', id, name: 'lookup', input: {} }, [{ type: 'input_json_delta', partial_json: json }]);
  const text = (index: number, value: string): JsonObject[] => block(index, { type: 'text', text: '' }, [{ type: 'text_delta', text: value }]);

  async function events(frames_: HttpStreamTransport): Promise<string[]> {
    const seen: string[] = [];
    for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport: frames_ }).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
      seen.push(event instanceof ToolCallEvent ? `call:${event.toolCall.id}:${event.toolCall.name}` : event.constructor.name);
    }
    return seen;
  }

  it('a call before the fallback, thinking and the fallback block are not tool calls; the serving call comes once the message is complete', async () => {
    const seen = await events(frames(message([
      block(0, { type: 'thinking', thinking: '', signature: '' }, [{ type: 'thinking_delta', thinking: 'a' }, { type: 'signature_delta', signature: 's1' }]),
      tool(1, 'toolu_1', '{"q":"a"}'),
      block(2, { type: 'fallback' }),
      text(3, 'again'),
      tool(4, 'toolu_2', '{"q":"b"}'),
    ], 'tool_use')));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual(['call:toolu_2:lookup']);
    expect(seen.indexOf('call:toolu_2:lookup')).toBe(seen.indexOf('StreamEndEvent') - 1);
  });

  it('a tool the provider runs, its result and redacted thinking are not tool calls', async () => {
    const seen = await events(frames(message([
      block(0, { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, [{ type: 'input_json_delta', partial_json: '{"query":"x"}' }]),
      block(1, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }),
      block(2, { type: 'redacted_thinking', data: 'd' }),
      block(3, { type: 'server_tool_use', id: 'srvtoolu_2', name: 'code_execution', input: {} }, [{ type: 'input_json_delta', partial_json: '{"code":"1"}' }]),
      block(4, { type: 'code_execution_tool_result', tool_use_id: 'srvtoolu_2', content: {} }),
      block(5, { type: 'mcp_tool_use', id: 'mcptoolu_1', name: 'search', server_name: 's', input: {} }, [{ type: 'input_json_delta', partial_json: '{"q":"x"}' }]),
      block(6, { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', content: [] }),
      block(7, { type: 'thinking', thinking: '', signature: '' }, [{ type: 'thinking_delta', thinking: 't' }]),
      block(8, { type: 'fallback' }),
      text(9, 'done'),
    ], 'end_turn')));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual([]);
  });

  // Each block type alone, beside a client call: the block is no call event,
  // and the stream is not refused for it; only the client call is reported.
  it.each([
    ['thinking', { type: 'thinking', thinking: '', signature: '' }, [{ type: 'thinking_delta', thinking: 't' }, { type: 'signature_delta', signature: 's' }]],
    ['redacted_thinking', { type: 'redacted_thinking', data: 'd' }, []],
    ['server_tool_use', { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, [{ type: 'input_json_delta', partial_json: '{"query":"x"}' }]],
    ['mcp_tool_use', { type: 'mcp_tool_use', id: 'mcptoolu_1', name: 'search', server_name: 's', input: {} }, [{ type: 'input_json_delta', partial_json: '{"q":"x"}' }]],
    ['web_search_tool_result', { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }, []],
    ['web_fetch_tool_result', { type: 'web_fetch_tool_result', tool_use_id: 'srvtoolu_1', content: {} }, []],
    ['code_execution_tool_result', { type: 'code_execution_tool_result', tool_use_id: 'srvtoolu_1', content: {} }, []],
    ['bash_code_execution_tool_result', { type: 'bash_code_execution_tool_result', tool_use_id: 'srvtoolu_1', content: {} }, []],
    ['text_editor_code_execution_tool_result', { type: 'text_editor_code_execution_tool_result', tool_use_id: 'srvtoolu_1', content: {} }, []],
    ['tool_search_tool_result', { type: 'tool_search_tool_result', tool_use_id: 'srvtoolu_1', content: {} }, []],
    ['mcp_tool_result', { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', content: [] }, []],
    ['container_upload', { type: 'container_upload', file_id: 'f' }, []],
    ['fallback', { type: 'fallback' }, []],
  ] as [string, JsonObject, JsonObject[]][])('a %s block alone is no call event, and the stream is not refused for it', async (_type, contentBlock, deltas) => {
    const seen = await events(frames(message([block(0, contentBlock, deltas), tool(1, 'toolu_9', '{"q":"z"}')], 'tool_use')));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual(['call:toolu_9:lookup']);
    expect(seen).not.toContain('ErrorEvent');
    expect(seen.at(-1)).toBe('StreamEndEvent');
  });

  it('control: calls with no fallback are each reported once, in order', async () => {
    const seen = await events(frames(message([text(0, 'hi'), tool(1, 'toolu_a', '{"q":1}'), tool(2, 'toolu_b', '{"q":2}')], 'tool_use')));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual(['call:toolu_a:lookup', 'call:toolu_b:lookup']);
  });

  it('a stream that reports an error before the message is complete reports no tool call', async () => {
    const all = message([tool(0, 'toolu_a', '{"q":1}')], 'tool_use');
    const seen = await events(frames([...all.slice(0, -2), { type: 'error', error: { type: 'overloaded_error', message: 'x' } }]));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual([]);
  });

  it('a stream that ends before the message is complete reports no tool call', async () => {
    const all = message([tool(0, 'toolu_a', '{"q":1}')], 'tool_use');
    const seen = await events(frames(all.slice(0, -2)));
    expect(seen.filter((name) => name.startsWith('call:'))).toEqual([]);
  });
});
