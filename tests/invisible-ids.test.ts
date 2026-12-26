import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

// A stored id made only of invisible codepoints is sent exactly as given, like
// any other stored id, and what is refused under it is what is refused under any
// id. (A new reply's call with such an id is given one when it arrives:
// receipt-mints-empty-ids.) The codepoints, one vector each. Assertions read
// only the refusal code, the request count and the bytes sent.

const INVISIBLE = [
  0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
  0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
];
// Just outside the set: visible to no one either, but not in it.
const OUTSIDE = [0x00AD, 0x180E, 0x200E, 0x200F, 0x2060, 0x2061];

const label = (codepoint: number): string => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`;
const chr = (codepoint: number): string => String.fromCodePoint(codepoint);

type Route = 'anthropic' | 'responses' | 'chat_completions' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat_completions', 'mistral'];
const OK = { id: 'x', model: 'm', content: [{ type: 'text', text: 'ok' }], output: [], choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

async function send(route: Route, messages: Message[], options: JsonObject = {}): Promise<{ code: string | null; requests: number; raw: string }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) }); };
  const provider = route === 'responses' || route === 'chat_completions' ? 'openai' : route;
  const config = { apiKey: 'k', transport, ...(route === 'chat_completions' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {}) };
  try {
    await Prism.text().using(provider, 'm', config).withMessages(messages).withProviderOptions(options).asText();
  } catch (error) {
    if (sent.length === 0) return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: 0, raw: '' };
  }
  return { code: null, requests: sent.length, raw: String(sent[0]?.body) };
}

const SENT = { code: null, requests: 1 };
const UNRESOLVED = { code: 'unresolved_tool_result', requests: 0 };
const UNHELD = { code: 'unreplayable_stored_content', requests: 0 };

/** The items or messages of a sent body. */
const itemsOf = (raw: string): JsonObject[] => { const body = JSON.parse(raw) as { messages?: JsonObject[]; input?: JsonObject[] }; return body.messages ?? body.input ?? []; };
/** The content blocks of the assistant turn sent to Anthropic. */
const blocksOf = (raw: string): JsonObject[] => itemsOf(raw).filter((item) => item.role === 'assistant').flatMap((item) => item.content as JsonObject[]);
/** The ids the calls and the results are sent under, in order. */
function idsSent(route: Route, raw: string): { calls: unknown[]; results: unknown[] } {
  const items = itemsOf(raw);
  if (route === 'responses') return { calls: items.filter((item) => item.type === 'function_call').map((item) => item.call_id), results: items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id) };
  if (route === 'anthropic') { const blocks = items.flatMap((item) => item.content as JsonObject[]); return { calls: blocks.filter((block) => block.type === 'tool_use').map((block) => block.id), results: blocks.filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id) }; }
  return { calls: items.flatMap((item) => (item.tool_calls ?? []) as JsonObject[]).map((made) => made.id), results: items.filter((item) => item.role === 'tool').map((item) => item.tool_call_id) };
}
const U = (text = 'q'): UserMessage => new UserMessage(text);
const answered = (id: string): Message[] => [U(), new AssistantMessage('', [new ToolCall(id, 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r')]), U('e')];

describe.each(INVISIBLE.map((codepoint) => ({ codepoint, name: label(codepoint) })))('$name alone, as a stored id', ({ codepoint }) => {
  const id = chr(codepoint);

  it.each(ROUTES)('%s: a call and its result under it are sent under it', async (route) => {
    const outcome = await send(route, answered(id));
    expect(outcome).toMatchObject(SENT);
    expect(idsSent(route, outcome.raw)).toEqual({ calls: [id], results: [id] });
  });

  it.each(ROUTES)('%s: a result under it that no call has is refused on Anthropic and OpenAI Responses, and sent as given on Chat Completions and Mistral', async (route) => {
    const outcome = await send(route, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', {})]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r'), new ToolResult(id, 'lookup', {}, 'r')]), U('e')]);
    if (route === 'anthropic' || route === 'responses') { expect(outcome).toMatchObject(UNRESOLVED); return; }
    expect(outcome).toMatchObject(SENT);
    expect(idsSent(route, outcome.raw)).toEqual({ calls: ['c1'], results: ['c1', id] });
  });

  it('responses: a call and its result with it as their result id are sent under it; a result with it beside the call_id call_1 is refused', async () => {
    const outcome = await send('responses', [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', {}, id)]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r', id)]), U('e')]);
    expect(outcome).toMatchObject(SENT);
    expect(idsSent('responses', outcome.raw)).toEqual({ calls: [id], results: [id] });
    expect(await send('responses', [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', {}, 'call_1')]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r', id)]), U('e')])).toMatchObject(UNRESOLVED);
  });

  it('anthropic: a stored tool_use under it that is no call of its turn is refused', async () => {
    expect(await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id, name: 'lookup', input: {} }] }), U('e')])).toMatchObject(UNHELD);
  });

  it('anthropic: a stored server_tool_use under it, or its result naming it, is sent as stored', async () => {
    for (const content_blocks of [
      [{ type: 'server_tool_use', id, name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }, { type: 'text', text: 'x' }],
      [{ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: id, content: [] }, { type: 'text', text: 'x' }],
    ] as JsonObject[][]) {
      const outcome = await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks }), U('e')]);
      expect(outcome).toMatchObject(SENT);
      expect(blocksOf(outcome.raw)).toEqual(content_blocks);
    }
  });

  it('responses: a stored function_call under it that is no call of its turn is refused', async () => {
    expect(await send('responses', [U(), new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: id, name: 'lookup', arguments: '{}' }] }), U('e')])).toMatchObject(UNHELD);
  });

  it('responses: a stored function_call with it as its item id is sent with it, under its call_id', async () => {
    const c1 = new ToolCall('c1', 'lookup', { q: 'a' });
    const outcome = await send('responses', [U(), new AssistantMessage('', [c1], { output_items: [{ type: 'function_call', id, call_id: 'c1', name: 'lookup', arguments: '{"q":"a"}' }] }), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r')]), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    const call = (JSON.parse(outcome.raw) as { input: JsonObject[] }).input.find((item) => item.type === 'function_call');
    expect(call).toEqual({ type: 'function_call', id, call_id: 'c1', name: 'lookup', arguments: '{"q":"a"}' });
  });

  it('responses: a previous_response_id made of it continues no stored response', async () => {
    // A result naming no call of the request passes only when it continues a stored response.
    expect(await send('responses', [new ToolResultMessage([new ToolResult('held', 'lookup', {}, 'r', 'call_held')])], { previous_response_id: id })).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  });
});

describe('anthropic: a stored provider-run tool use, or its result, with an empty id is sent as stored', () => {
  const X: JsonObject = { type: 'text', text: 'x' };
  it.each([
    ['server_tool_use id', [{ type: 'server_tool_use', id: '', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }]],
    ['its result\'s tool_use_id', [{ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: '', content: [] }]],
    ['both', [{ type: 'server_tool_use', id: '', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: '', content: [] }]],
    ['mcp_tool_use id', [{ type: 'mcp_tool_use', id: '', name: 'search', server_name: 's', input: {} }, { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', content: [] }]],
  ] as [string, JsonObject[]][])('%s', async (_label, blocks) => {
    const outcome = await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: [...blocks, X] }), U('e')]);
    expect(outcome).toMatchObject(SENT);
    expect(blocksOf(outcome.raw)).toEqual([...blocks, X]);
  });

  it('one without a result ahead of a fallback block is left out, as under any id', async () => {
    const outcome = await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: [{ type: 'server_tool_use', id: '', name: 'web_search', input: {} }, { type: 'fallback' }, { type: 'text', text: 'again' }, X] }), U('e')]);
    expect(outcome).toMatchObject(SENT);
    expect(blocksOf(outcome.raw)).toEqual([{ type: 'fallback' }, { type: 'text', text: 'again' }, X]);
  });
});

describe('a stored id made of several invisible codepoints', () => {
  const id = INVISIBLE.map(chr).join('');
  it.each(ROUTES)('%s: a call and its result under it are sent under it', async (route) => {
    const outcome = await send(route, answered(id));
    expect(outcome).toMatchObject(SENT);
    expect(idsSent(route, outcome.raw)).toEqual({ calls: [id], results: [id] });
  });
  it('responses: a previous_response_id made of them continues no stored response', async () => {
    expect(await send('responses', [new ToolResultMessage([new ToolResult('held', 'lookup', {}, 'r', 'call_held')])], { previous_response_id: id })).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  });
});

describe('any other id is compared exactly as given', () => {
  it.each(OUTSIDE.map((codepoint) => ({ codepoint, name: label(codepoint) })))('$name alone is an id: sent as given', async ({ codepoint }) => {
    for (const route of ROUTES) {
      const outcome = await send(route, answered(chr(codepoint)));
      expect(outcome, route).toMatchObject({ code: null, requests: 1 });
      expect(outcome.raw, route).toContain(JSON.stringify(chr(codepoint)).slice(1, -1));
    }
  });

  it.each(ROUTES)('%s: an id with invisible codepoints around a visible one is sent as given, not trimmed', async (route) => {
    const id = `${chr(0x0020)}c1${chr(0xFEFF)}`;
    const outcome = await send(route, answered(id));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).toContain(JSON.stringify(id).slice(1, -1));
  });

  it.each(ROUTES)('%s: " id " is sent unchanged and paired only with " id ": a result for another id is refused on Anthropic and OpenAI Responses, and sent under that id on Chat Completions and Mistral', async (route) => {
    const outcome = await send(route, answered(' id '));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).toContain('" id "');
    // No id is sent renamed: every id value in the bytes is " id ".
    expect(outcome.raw).not.toMatch(/:"(id| id|id )"/);
    for (const other of ['id', ' id', 'id ']) {
      const crossed = await send(route, [U(), new AssistantMessage('', [new ToolCall(' id ', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult(other, 'lookup', {}, 'r')]), U('e')]);
      if (route === 'anthropic' || route === 'responses') { expect(crossed, JSON.stringify(other)).toMatchObject({ code: 'unresolved_tool_result', requests: 0 }); continue; }
      expect(crossed, JSON.stringify(other)).toMatchObject({ code: null, requests: 1 });
      expect(crossed.raw).toContain(`"tool_call_id":"${other}"`);
      expect(crossed.raw).toContain('"id":" id "');
    }
  });

  it('responses: a previous_response_id with a visible codepoint continues the stored response', async () => {
    expect(await send('responses', [new ToolResultMessage([new ToolResult('held', 'lookup', {}, 'r', 'call_held')])], { previous_response_id: `${chr(0x0020)}r` })).toMatchObject({ code: null, requests: 1 });
  });

  it('anthropic control: a stored server_tool_use and its result with a visible id are sent', async () => {
    const outcome = await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: [{ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }, { type: 'text', text: 'x' }] }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).toContain('srvtoolu_1');
  });
});
