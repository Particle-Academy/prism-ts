import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, StreamEvent } from '../src/index.js';

// A tool the provider ran itself is stored as a server_tool_use or
// mcp_tool_use block and sent back with the conversation. Its input is an
// object. An empty list, which a language with no distinct empty map writes for
// an empty object, and an empty text are no input and are sent as {}. Any other
// input that is not an object is refused before a request is made. The app's
// stored messages are never changed. What is checked is the refusal code, the
// request count and the bytes sent.

const WAYS = ['text', 'structured', 'stream'] as const;
type Way = (typeof WAYS)[number];
type Outcome = { code: string | null; requests: number; raw: string };

const message = (content: JsonObject[]): JsonObject => ({ id: 'm', model: 'm', type: 'message', role: 'assistant', stop_reason: 'end_turn', content, usage: { input_tokens: 1, output_tokens: 1 } });

async function send(way: Way, messages: Message[]): Promise<Outcome> {
  const requests: HttpRequest[] = [];
  const reply = message([{ type: 'text', text: '{"v":"x"}' }]);
  const events = [
    { type: 'message_start', message: { id: 'm', model: 'm', usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const transport: HttpTransport = (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const streamTransport: HttpStreamTransport = (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events; })() }); };
  const options = { apiKey: 'k', transport, streamTransport };
  let code: string | null = null;
  try {
    if (way === 'text') await Prism.text().using('anthropic', 'm', options).withMessages(messages).asText();
    else if (way === 'structured') await Prism.structured().using('anthropic', 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).asStructured();
    else for await (const event of Prism.text().using('anthropic', 'm', options).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) if (event instanceof ErrorEvent) code = String(event.toObject().code);
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { code, requests: requests.length, raw: String(requests[0]?.body ?? '') };
}

/** The blocks of the assistant turns sent, in order. */
const sentBlocks = (raw: string): JsonObject[] => (raw === '' ? [] : (JSON.parse(raw) as { messages: { role: string; content: JsonObject[] }[] }).messages.filter(({ role }) => role === 'assistant').flatMap(({ content }) => content));
const written = (messages: Message[]): string => JSON.stringify(messages.map((one) => one.toObject()));

const TYPES = ['server_tool_use', 'mcp_tool_use'] as const;
type Type = (typeof TYPES)[number];
const run = (type: Type, input: JsonValue): JsonObject => (type === 'server_tool_use' ? { type, id: 'srvtoolu_1', name: 'web_search', input } : { type, id: 'mcptoolu_1', name: 'search', server_name: 's', input });
const result = (type: Type): JsonObject => (type === 'server_tool_use' ? { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] } : { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', is_error: false, content: [] });
const DONE: JsonObject = { type: 'text', text: 'done' };
const stored = (...blocks: JsonObject[]): Message[] => [new UserMessage('q'), new AssistantMessage('done', [], { content_blocks: blocks }), new UserMessage('next')];

const EMPTY: [string, JsonValue][] = [['an empty list', []], ['an empty text', '']];
const REFUSED: [string, JsonValue][] = [
  ['null', null], ['a space', ' '], ['the number 0', 0], ['false', false], ['a list with an entry', [1]], ['a list that holds an empty list', [[]]],
  ['an empty list as text', '[]'], ['an empty object as text', '{}'],
];
/** One entry, never assigned. */
const holed = (): JsonValue[] => { const list: JsonValue[] = []; list.length = 1; return list; };

// What another language's Prism writes for a conversation: an empty input is [].
const ROWS = `[
  {"type":"user","content":"Any news?","additional_content":[{"text":"Any news?"}],"additional_attributes":{}},
  {"type":"assistant","content":"I looked.","tool_calls":[{"id":"toolu_1","name":"lookup","arguments":{"q":"a"},"result_id":null,"reasoning_id":null,"reasoning_summary":null}],
   "additional_content":{"content_blocks":[
     {"type":"server_tool_use","id":"srvtoolu_1","name":"code_list","input":[]},
     {"type":"web_search_tool_result","tool_use_id":"srvtoolu_1","content":[]},
     {"type":"mcp_tool_use","id":"mcptoolu_1","name":"latest","server_name":"news","input":[]},
     {"type":"mcp_tool_result","tool_use_id":"mcptoolu_1","is_error":false,"content":[]},
     {"type":"text","text":"I looked."}]},"tool_approval_requests":[]},
  {"type":"tool_result","tool_results":[{"tool_call_id":"toolu_1","tool_name":"lookup","args":{"q":"a"},"result":"found","tool_call_result_id":null,"artifacts":[]}],"tool_approval_responses":[]},
  {"type":"user","content":"And now?","additional_content":[{"text":"And now?"}],"additional_attributes":{}}
]`;
const loaded = (): Message[] => (JSON.parse(ROWS) as JsonObject[]).map((row) => (row.type === 'user' ? UserMessage.fromObject(row) : row.type === 'assistant' ? AssistantMessage.fromObject(row) : ToolResultMessage.fromObject(row)));

describe.each(WAYS)('anthropic, %s: the stored input of a tool the provider ran', (way) => {
  describe.each(TYPES)('in a %s block', (type) => {
    it.each(EMPTY)('that is %s is sent as {}, and the stored messages are unchanged', async (_label, input) => {
      const messages = stored(run(type, input), result(type), DONE);
      const before = written(messages);
      const { code, requests, raw } = await send(way, messages);
      expect({ code, requests, blocks: sentBlocks(raw) }).toEqual({ code: null, requests: 1, blocks: [run(type, {}), result(type), DONE] });
      expect(raw).toContain(JSON.stringify(run(type, {})));
      expect(written(messages)).toBe(before);
    });

    it.each(REFUSED)('that is %s is refused, and nothing is sent', async (_label, input) => {
      expect(await send(way, stored(run(type, input), result(type), DONE))).toEqual({ code: 'malformed_tool_call_arguments', requests: 0, raw: '' });
    });

    // A list with a hole is not plain data: it is refused when the stored
    // blocks are read, before any check of a block.
    it('that is a list with a hole is refused, and nothing is sent', async () => {
      expect(await send(way, stored(run(type, holed()), result(type), DONE))).toEqual({ code: 'unreplayable_stored_content', requests: 0, raw: '' });
    });

    it('control: that is an object is sent as stored', async () => {
      const { code, requests, raw } = await send(way, stored(run(type, { q: 'a', of: [] }), result(type), DONE));
      expect({ code, requests, blocks: sentBlocks(raw) }).toEqual({ code: null, requests: 1, blocks: [run(type, { q: 'a', of: [] }), result(type), DONE] });
    });
  });

  it('before a fallback, with its result: an empty list is sent as {}', async () => {
    const { code, requests, raw } = await send(way, stored(run('server_tool_use', []), result('server_tool_use'), { type: 'fallback' }, DONE));
    expect({ code, requests, blocks: sentBlocks(raw) }).toEqual({ code: null, requests: 1, blocks: [run('server_tool_use', {}), result('server_tool_use'), { type: 'fallback' }, DONE] });
  });

  it('a conversation another language stored, with [] for no input, is sent with {}, and stays as it was', async () => {
    const messages = loaded();
    const before = written(messages);
    const { code, requests, raw } = await send(way, messages);
    expect({ code, requests, blocks: sentBlocks(raw) }).toEqual({ code: null, requests: 1, blocks: [
      { type: 'server_tool_use', id: 'srvtoolu_1', name: 'code_list', input: {} },
      { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
      { type: 'mcp_tool_use', id: 'mcptoolu_1', name: 'latest', server_name: 'news', input: {} },
      { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', is_error: false, content: [] },
      { type: 'text', text: 'I looked.' },
      { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } },
    ] });
    expect(written(messages)).toBe(before);
  });
});

// A reply is checked by the same function that maps a stored turn, so one that
// can be sent back is given, and what it stores is sent with {}.
describe.each(TYPES)('anthropic: a reply with a %s block beside a tool call', (type) => {
  it.each(EMPTY)('whose input is %s: the call is given, and the reply is sent back with {}', async (_label, input) => {
    const reply = message([run(type, input), result(type), DONE, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } }]);
    const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
    const received = await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withPrompt('q').asText().catch((error: unknown) => (error instanceof PrismError ? error.code : String(error)));
    expect(typeof received === 'string' ? received : null).toBeNull();
    if (typeof received === 'string') throw new Error(received);
    expect(received.toolCalls.map((call) => [call.id, call.name, call.parsedArguments()])).toEqual([['toolu_1', 'lookup', { q: 'a' }]]);

    const back = new AssistantMessage(received.text, received.toolCalls, received.steps[0]!.additionalContent);
    const { code, requests, raw } = await send('text', [new UserMessage('q'), back, new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'found')])]);
    expect({ code, requests, blocks: sentBlocks(raw) }).toEqual({ code: null, requests: 1, blocks: [run(type, {}), result(type), DONE, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } }] });
  });
});
