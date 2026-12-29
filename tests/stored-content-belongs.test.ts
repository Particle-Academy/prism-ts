import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// Stored provider content replayed with an assistant message is sent in place
// of that turn's own text and tool calls. It is sent only when it belongs to
// the turn: every tool call it holds is one of the turn's calls (id, name and
// arguments), at most once; it holds no client tool result; and every entry is
// an object of a type the provider writes there. Anything else is refused with
// `unreplayable_stored_content` before a request is made. Every assertion here
// reads only what reached the transport: the code, the request count and the
// bytes sent.

type Route = 'openai' | 'anthropic';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

interface Outcome { code: string | null; requests: number; raw: string | null }

async function send(route: Route, messages: Message[]): Promise<Outcome> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: sent.length, raw: null };
  }
  return { code: null, requests: sent.length, raw: sent[0] === undefined ? null : String(sent[0].body) };
}

/** The conversation part of the bytes sent: Anthropic `messages`, Responses `input`. */
function conversation(route: Route, raw: string | null): JsonValue {
  const body = JSON.parse(String(raw)) as JsonObject;
  return route === 'openai' ? body.input! : body.messages!;
}

const refused = { code: 'unreplayable_stored_content', requests: 0 };
const U = (text = 'q'): UserMessage => new UserMessage(text);
const R = (...results: ToolResult[]): ToolResultMessage => new ToolResultMessage(results);
const A = (calls: ToolCall[], stored: JsonObject, text = ''): AssistantMessage => new AssistantMessage(text, calls, stored);

const use = (id: string, name: string, input: JsonValue): JsonObject => ({ type: 'tool_use', id, name, input });
const fc = (id: string | null, callId: string, name: string, args: string): JsonObject => ({ type: 'function_call', ...(id === null ? {} : { id }), call_id: callId, name, arguments: args });

describe('anthropic: stored content blocks that do not belong to their turn are refused', () => {
  it.each([
    ['a tool_use no call of the turn makes, answered only after a user message', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true })] }), U('n'), R(new ToolResult('toolu_x', 'other', {}, 'done')), U()]],
    ['a tool_use no call of the turn makes, answered only in a later step', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true })] }), A([new ToolCall('toolu_2', 'lookup', { q: 'b' })], {}), R(new ToolResult('toolu_2', 'lookup', {}, 'ok')), A([new ToolCall('toolu_3', 'lookup', { q: 'c' })], {}), R(new ToolResult('toolu_3', 'lookup', {}, 'ok'), new ToolResult('toolu_x', 'other', {}, 'done')), U()]],
    ['a tool_use no call of the turn makes, unanswered', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true })] }), U()]],
    ['a tool_use no call makes, beside one that a call makes, unanswered', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'lookup', { q: 'a' }), use('toolu_x', 'other', { all: true })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]],
    ['a tool_use with a call\'s id and another name', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'other', { q: 'a' })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]],
    ['a tool_use with a call\'s id and name and other input', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'lookup', { q: 'b' })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]],
    ['two tool_use blocks for one call', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'lookup', { q: 'a' }), use('toolu_1', 'lookup', { q: 'a' })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]],
    ['a client tool_result block in the assistant turn', [U(), A([], { content_blocks: [{ type: 'tool_result', tool_use_id: 'toolu_z', content: 'x' }] }), U()]],
    ['a client tool_result block beside text', [U(), A([], { content_blocks: [{ type: 'text', text: 'hi' }, { type: 'tool_result', tool_use_id: 'toolu_z', content: 'x' }] }, 'hi'), U()]],
    ['a block that is a string', [U(), A([], { content_blocks: ['just text'] }), U()]],
    ['a block that is a number', [U(), A([], { content_blocks: [7] }), U()]],
    ['a block that is null', [U(), A([], { content_blocks: [null] }), U()]],
    ['a block that is a list', [U(), A([], { content_blocks: [[{ type: 'text', text: 'x' }]] }), U()]],
    ['a non-object block beside text', [U(), A([], { content_blocks: [{ type: 'text', text: 'hi' }, 'just text'] }, 'hi'), U()]],
    ['a block with no type', [U(), A([], { content_blocks: [{ text: 'x' }] }), U()]],
    ['a block whose type is a number', [U(), A([], { content_blocks: [{ type: 7, text: 'x' }] }), U()]],
    ['a block of an undocumented type shaped as a call', [U(), A([], { content_blocks: [{ type: 'mystery_block', id: 'x', name: 'n' }] }), U()]],
    ['a block of an undocumented type naming a tool result, beside text', [U(), A([], { content_blocks: [{ type: 'text', text: 'hi' }, { type: 'mystery_block', tool_use_id: 'x', data: 'x' }] }, 'hi'), U()]],
  ] as const)('%s', async (_label, messages) => {
    expect(await send('anthropic', [...messages])).toMatchObject(refused);
  });
});

describe('a stored tool_use on a turn that makes no call', () => {
  it('anthropic: is sent as stored when a result answers it in the turn right after it, its own step (the reference replay)', async () => {
    const blocks = [{ type: 'thinking', thinking: 'Owned thought', signature: 'synthetic-owned-opaque-\u03b1+/=' }, use('call_owned_replay', 'lookup', {})];
    const outcome = await send('anthropic', [
      U('Owned replay fixture'),
      A([], { content_blocks: blocks }, 'Legacy fallback must not duplicate replay'),
      R(new ToolResult('call_owned_replay', 'lookup', {}, 'owned result')),
    ]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('anthropic', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'Owned replay fixture' }] },
      { role: 'assistant', content: blocks },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_owned_replay', content: 'owned result' }] },
    ]);
  });

  it('anthropic: is sent as stored beside the turn\'s own call when both are answered in the turn right after it', async () => {
    const blocks = [use('toolu_1', 'lookup', { q: 'a' }), use('toolu_x', 'other', { all: true })];
    const outcome = await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: blocks }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok'), new ToolResult('toolu_x', 'other', {}, 'done')), U()]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect((conversation('anthropic', outcome.raw) as JsonObject[])[1]).toEqual({ role: 'assistant', content: blocks });
  });

  it('anthropic: control, one reusing the id of a call of the request is refused as a repeated id, and nothing is sent', async () => {
    expect(await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'lookup', { q: 'a' })] }), A([], { content_blocks: [use('toolu_1', 'other', { all: true })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 0 });
  });

  it('anthropic: control, one nothing answers is refused, and nothing is sent', async () => {
    expect(await send('anthropic', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true })] }), U()])).toMatchObject(refused);
  });

  it('anthropic: the toolset and caller fields of a stored tool_use are not compared, and are sent as stored', async () => {
    const blocks = [{ ...use('toolu_1', 'lookup', { q: 'a' }), toolset_name: 'another', caller: { type: 'direct' } }];
    const outcome = await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: blocks }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect((conversation('anthropic', outcome.raw) as JsonObject[])[1]).toEqual({ role: 'assistant', content: blocks });
  });

  it('openai: the namespace and caller fields of a stored function_call are not compared, and are sent as stored', async () => {
    const items = [{ ...fc('fc_1', 'call_1', 'lookup', '{"q":"a"}'), namespace: 'another', caller: { type: 'direct' } }];
    const outcome = await send('openai', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: items }), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U()]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect((conversation('openai', outcome.raw) as JsonObject[])[1]).toEqual(items[0]);
  });

  it('anthropic: the same turn making that call is sent, the block as stored', async () => {
    const blocks = [{ type: 'thinking', thinking: 'Owned thought', signature: 'synthetic-owned-opaque-\u03b1+/=' }, use('call_owned_replay', 'lookup', {})];
    const outcome = await send('anthropic', [
      U('Owned replay fixture'),
      A([new ToolCall('call_owned_replay', 'lookup', {})], { content_blocks: blocks }, 'Legacy fallback must not duplicate replay'),
      R(new ToolResult('call_owned_replay', 'lookup', {}, 'owned result')),
    ]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('anthropic', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'Owned replay fixture' }] },
      { role: 'assistant', content: blocks },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'call_owned_replay', content: 'owned result' }] },
    ]);
  });
});

describe('openai: stored output items that do not belong to their turn are refused', () => {
  it.each([
    ['a function_call no call makes, answered under its call_id', [U(), A([], { output_items: [fc('fc_x', 'call_x', 'other', '{"all":true}')] }), R(new ToolResult('fc_x', 'other', {}, 'done', 'call_x')), U()]],
    ['a function_call no call makes, answered by call id', [U(), A([], { output_items: [fc('fc_x', 'call_x', 'other', '{"all":true}')] }), R(new ToolResult('call_x', 'other', {}, 'done')), U()]],
    ['a function_call no call makes, unanswered', [U(), A([], { output_items: [fc('fc_x', 'call_x', 'other', '{"all":true}')] }), U()]],
    ['a function_call no call makes, beside one a call makes', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [fc('fc_1', 'call_1', 'lookup', '{"q":"a"}'), fc('fc_x', 'call_x', 'other', '{"all":true}')] }), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1'), new ToolResult('fc_x', 'other', {}, 'done', 'call_x')), U()]],
    ['a function_call with a call\'s call_id and another name', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [fc('fc_1', 'call_1', 'other', '{"q":"a"}')] }), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U()]],
    ['a function_call with a call\'s call_id and name and other arguments', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [fc('fc_1', 'call_1', 'lookup', '{"q":"b"}')] }), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U()]],
    ['two function_call items for one call', [U(), A([new ToolCall('call_1', 'lookup', { q: 'a' })], { output_items: [fc(null, 'call_1', 'lookup', '{"q":"a"}'), fc('fc_9', 'call_9', 'lookup', '{"q":"a"}')] }), R(new ToolResult('call_1', 'lookup', {}, 'ok')), U()]],
    ['a client function_call_output item', [U(), A([], { output_items: [{ type: 'function_call_output', call_id: 'call_z', output: 'x' }] }), U()]],
    ['a custom_tool_call item', [U(), A([], { output_items: [{ type: 'custom_tool_call', id: 'ctc_1', call_id: 'call_c', name: 'other', input: 'x' }] }), U()]],
    ['an item that is a string', [U(), A([], { output_items: ['just text'] }), U()]],
    ['an item that is a number', [U(), A([], { output_items: [7] }), U()]],
    ['an item that is null', [U(), A([], { output_items: [null] }), U()]],
    ['an item with no type', [U(), A([], { output_items: [{ role: 'assistant', content: [{ type: 'output_text', text: 'x' }] }] }), U()]],
    ['an item whose type is a number', [U(), A([], { output_items: [{ type: 7 }] }), U()]],
    ['an item of a type this package does not replay', [U(), A([], { output_items: [{ type: 'mystery_item', data: 'x' }] }), U()]],
    ['a non-object item beside a message', [U(), A([], { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'hi' }] }, 'just text'] }, 'hi'), U()]],
  ] as const)('%s', async (_label, messages) => {
    expect(await send('openai', [...messages])).toMatchObject(refused);
  });
});

describe('every stored tool_use is judged, wherever it sits', () => {
  it('anthropic: a tool_use no call makes, after the last fallback block and answered in the turn right after it, is sent', async () => {
    expect(await send('anthropic', [U(), A([], { content_blocks: [{ type: 'fallback' }, use('toolu_x', 'other', { all: true })] }), R(new ToolResult('toolu_x', 'other', {}, 'done')), U()])).toMatchObject({ code: null, requests: 1 });
  });

  it.each([
    ['a tool_use no call makes, after a fallback block, unanswered', [U(), A([], { content_blocks: [{ type: 'fallback' }, use('toolu_x', 'other', { all: true })] }), U()]],
    ['a call\'s tool_use ahead of a fallback and again after it', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [use('toolu_1', 'lookup', { q: 'a' }), { type: 'fallback' }, use('toolu_1', 'lookup', { q: 'a' })] }), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()]],
  ] as const)('anthropic: %s', async (_label, messages) => {
    expect(await send('anthropic', [...messages])).toMatchObject(refused);
  });
});

describe('anthropic: a block the fallback echo rules drop is the declining model\'s', () => {
  it('a tool_use no call makes, ahead of the last fallback block, is never sent, and the turn is', async () => {
    const outcome = await send('anthropic', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true }), { type: 'fallback' }, { type: 'text', text: 'hi' }] }, 'hi'), U()]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).not.toContain('toolu_x');
  });

  it('a tool_use no call makes, ahead of the last fallback block, is never sent even when answered: its result answers nothing, and is refused', async () => {
    expect(await send('anthropic', [U(), A([], { content_blocks: [use('toolu_x', 'other', { all: true }), { type: 'fallback' }, { type: 'text', text: 'hi' }] }, 'hi'), R(new ToolResult('toolu_x', 'other', {}, 'done')), U()])).toMatchObject({ code: 'unresolved_tool_result', requests: 0 });
  });
});

describe('a step whose calls share the key their results pair by is refused', () => {
  const duplicate = { code: 'duplicate_tool_call_id', requests: 0 };
  it('openai: two calls of one step with one call_id', async () => {
    expect(await send('openai', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_1')], {}), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U()])).toMatchObject(duplicate);
  });
  it('openai: a call whose call_id is another call\'s id in the same step', async () => {
    expect(await send('openai', [U(), A([new ToolCall('call_1', 'lookup', { q: 'a' }), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_1')], {}), R(new ToolResult('call_1', 'lookup', {}, 'ok')), U()])).toMatchObject(duplicate);
  });
  it('openai: two calls of one step with one call_id, with stored items', async () => {
    expect(await send('openai', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_1')], { output_items: [{ type: 'reasoning', id: 'rs_1', summary: [] }] }), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U()])).toMatchObject(duplicate);
  });
  it('anthropic: two calls of one step with one id', async () => {
    expect(await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' }), new ToolCall('toolu_1', 'lookup', { q: 'b' })], {}), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U()])).toMatchObject(duplicate);
  });
});

describe('stored content that belongs to its turn is sent as it was', () => {
  it('anthropic: thinking, text and the turn\'s own tool_use go out as stored', async () => {
    const blocks = [
      { type: 'thinking', thinking: 't', signature: 's' },
      { type: 'text', text: 'looking' },
      use('toolu_1', 'lookup', { q: 'a' }),
    ];
    const outcome = await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: blocks }, 'looking'), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('anthropic', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
      { role: 'assistant', content: blocks },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'ok' }] },
      { role: 'user', content: [{ type: 'text', text: 'e' }] },
    ]);
  });

  it('anthropic: a provider-run search and its result go out as stored', async () => {
    const blocks = [
      { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'q' } },
      { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] },
      { type: 'text', text: 'found' },
    ];
    const outcome = await send('anthropic', [U(), A([], { content_blocks: blocks }, 'found'), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('anthropic', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
      { role: 'assistant', content: blocks },
      { role: 'user', content: [{ type: 'text', text: 'e' }] },
    ]);
  });

  it('anthropic: a turn with no stored tool_use still sends its calls after the stored blocks', async () => {
    const outcome = await send('anthropic', [U(), A([new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [{ type: 'text', text: 'looking' }] }, 'looking'), R(new ToolResult('toolu_1', 'lookup', {}, 'ok')), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('anthropic', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
      { role: 'assistant', content: [{ type: 'text', text: 'looking' }, use('toolu_1', 'lookup', { q: 'a' })] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'ok' }] },
      { role: 'user', content: [{ type: 'text', text: 'e' }] },
    ]);
  });

  it('openai: reasoning, a message and the turn\'s own function_call go out as stored', async () => {
    const items = [
      { type: 'reasoning', id: 'rs_1', summary: [] },
      { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'looking' }] },
      fc('fc_1', 'call_1', 'lookup', '{"q":"a"}'),
    ];
    const outcome = await send('openai', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: items }, 'looking'), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('openai', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'q' }] },
      ...items,
      { type: 'function_call_output', call_id: 'call_1', output: 'ok' },
      { role: 'user', content: [{ type: 'input_text', text: 'e' }] },
    ]);
  });

  it('openai: a stream-shaped call held by its stored function_call goes out once', async () => {
    const outcome = await send('openai', [U(), A([new ToolCall('call_1', 'lookup', { q: 'a' })], { output_items: [fc(null, 'call_1', 'lookup', '{"q":"a"}')] }), R(new ToolResult('call_1', 'lookup', {}, 'ok')), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('openai', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'q' }] },
      fc(null, 'call_1', 'lookup', '{"q":"a"}'),
      { type: 'function_call_output', call_id: 'call_1', output: 'ok' },
      { role: 'user', content: [{ type: 'input_text', text: 'e' }] },
    ]);
  });

  it('openai: a provider-run call the provider already ran is not sent back', async () => {
    const items = [
      { type: 'web_search_call', id: 'ws_1', status: 'completed' },
      { type: 'mcp_call', id: 'mcp_1', server_label: 's', name: 'probe', arguments: '{}', output: 'done' },
      { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'found' }] },
    ];
    const outcome = await send('openai', [U(), A([], { output_items: items }, 'found'), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('openai', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'q' }] },
      items[2],
      { role: 'user', content: [{ type: 'input_text', text: 'e' }] },
    ]);
  });

  it('openai: stored reasoning and message with the calls appended after them', async () => {
    const items = [{ type: 'reasoning', id: 'rs_1', summary: [] }, { type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'looking' }] }];
    const outcome = await send('openai', [U(), A([new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: items }, 'looking'), R(new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(conversation('openai', outcome.raw)).toEqual([
      { role: 'user', content: [{ type: 'input_text', text: 'q' }] },
      ...items,
      { id: 'fc_1', call_id: 'call_1', type: 'function_call', name: 'lookup', arguments: '{"q":"a"}' },
      { type: 'function_call_output', call_id: 'call_1', output: 'ok' },
      { role: 'user', content: [{ type: 'input_text', text: 'e' }] },
    ]);
  });
});
