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
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';
import { refuseAmbiguousKeys } from '../src/value-objects/messages/message-attributes.js';

// The 30e9d74 audit (W1, W2): stored provider content is replayed with all its
// keys, while the checks here read only the exact `id` / `call_id` / `type`.
// A decoder matching keys without regard to case (Go's encoding/json, where
// the last match wins) reads `{"id":"x","ID":"y"}` as y. Replayed stored
// blocks and items whose keys could be read so are refused with
// `unreplayable_stored_content`, as are Anthropic thinking_blocks holding
// anything but thinking blocks. Legitimate replays go out unchanged.

type Route = 'openai' | 'anthropic';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};
const BAD = '{bad';

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; body: JsonObject }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : String(error), requests: sent.length, body: {} };
  }
  return { code: null, requests: sent.length, body: JSON.parse(String(sent[0]?.body)) as JsonObject };
}

const refused = { code: 'unreplayable_stored_content', requests: 0 };
const U = (text = 'q'): UserMessage => new UserMessage(text);
const R = (...results: ToolResult[]): ToolResultMessage => new ToolResultMessage(results);
const T = (id: string, content: string, resultId: string | null = null): ToolResult => new ToolResult(id, 'f', {}, content, resultId);

describe('stored content whose keys a case-insensitive decoder reads differently is refused', () => {
  it.each([
    ['M1: stored items holding calls, call_id and CALL_ID swapped', [U(), new AssistantMessage('', [new ToolCall('fc_x', 'badA', BAD, 'x'), new ToolCall('fc_y', 'T_B', { q: 1 }, 'y')], { output_items: [
      { type: 'function_call', id: 'fc_x', call_id: 'x', name: 'badA', arguments: BAD, CALL_ID: 'y' },
      { type: 'function_call', id: 'fc_y', call_id: 'y', name: 'T_B', arguments: '{"q":1}', CALL_ID: 'x' },
    ] }), R(T('fc_x', 'a', 'x'), T('fc_y', 'b', 'y')), U()]],
    ['M1b: stream-shaped calls held by stored items, Call_Id shadows', [U(), new AssistantMessage('', [new ToolCall('x', 'badA', BAD), new ToolCall('y', 'T_B', { q: 1 })], { output_items: [
      { type: 'function_call', call_id: 'x', name: 'badA', arguments: BAD, Call_Id: 'y' },
      { type: 'function_call', call_id: 'y', name: 'T_B', arguments: '{"q":1}', Call_Id: 'x' },
    ] }), R(T('x', 'a'), T('y', 'b')), U()]],
    ['a stored item whose Type shadows its type', [U(), new AssistantMessage('t', [], { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 't' }], Type: 'function_call' }] }), U()]],
    ['a stored item with an Arguments key beside arguments', [U(), new AssistantMessage('', [new ToolCall('x', 'f', { q: 1 })], { output_items: [{ type: 'function_call', call_id: 'x', name: 'f', arguments: '{"q":1}', Arguments: '{}' }] }), R(T('x', 'a')), U()]],
    ['two non-structural keys that fold alike', [U(), new AssistantMessage('t', [], { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 't' }], status: 'completed', STATUS: 'x' }] }), U()]],
  ] as const)('openai: %s', async (_label, messages) => {
    expect(await send('openai', [...messages])).toMatchObject(refused);
  });

  it.each([
    ['M2: stored blocks holding calls, id and ID swapped', [U(), new AssistantMessage('', [new ToolCall('x', 'badA', BAD), new ToolCall('y', 'T_B', { q: 1 })], { content_blocks: [
      { type: 'tool_use', id: 'x', name: 'badA', input: BAD, ID: 'y' },
      { type: 'tool_use', id: 'y', name: 'T_B', input: { q: 1 }, ID: 'x' },
    ] }), R(T('x', 'a'), T('y', 'b')), U()]],
    ['K1b: a stored malformed tool_use with an Id shadow naming an unanswered id', [U(), new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'x', name: 'badA', input: BAD, Id: 'never_answered' }] }), R(T('x', 'a')), U()]],
    ['M5: a later stored tool_use whose ID shadows a stand-in id', [U(), new AssistantMessage('', [new ToolCall('a', 'bad1', BAD)]), new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'b', ID: 'a', name: 'T2', input: {} }] }), R(T('a', 'x')), U()]],
    ['a stored text block shadowing TYPE, Id and Input', [U(), new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 'hi', TYPE: 'tool_use', Id: 'z', Name: 'INJ', Input: {} }] }), U()]],
    ['M4: thinking_blocks holding a tool_use with an ID shadow', [U(), new AssistantMessage('', [new ToolCall('a', 'bad1', BAD)]), new AssistantMessage('x', [], { thinking_blocks: [{ type: 'tool_use', id: 'b', ID: 'a', name: 'T2', input: {} }] }), R(T('a', 'x')), U()]],
    ['M3: thinking_blocks holding a tool_use whose id is a lone surrogate, contesting a stand-in under U+FFFD', [U(), new AssistantMessage('', [new ToolCall('\uFFFD', 'bad1', BAD)]), new AssistantMessage('x', [], { thinking_blocks: [{ type: 'tool_use', id: '\ud800', name: 'T2', input: {} }] }), R(T('\uFFFD', 'x')), U()]],
    ['K19: thinking_blocks holding a tool_use whose id is a lone surrogate', [U(), new AssistantMessage('hi', [], { thinking_blocks: [{ type: 'tool_use', id: '\ud800', name: 'T1', input: {} }] }), R(T('\uFFFD', 'none')), U()]],
    ['thinking_blocks holding a tool_result', [U(), new AssistantMessage('hi', [], { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's' }, { type: 'tool_result', tool_use_id: 'a', content: 'x' }] }), U()]],
    ['thinking_blocks holding a value that is not a block', [U(), new AssistantMessage('hi', [], { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's' }, 'text'] }), U()]],
    ['a thinking block with a Signature shadow', [U(), new AssistantMessage('hi', [], { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's', SIGNATURE: 'x' }] }), U()]],
  ] as const)('anthropic: %s', async (_label, messages) => {
    expect(await send('anthropic', [...messages])).toMatchObject(refused);
  });
});

describe('legitimate stored replays still go out unchanged', () => {
  it('anthropic: thinking_blocks with a signature, beside text and a tool call', async () => {
    const thinking = [{ type: 'thinking', thinking: 'Let me think.', signature: 'sig==' }, { type: 'redacted_thinking', data: 'opaque' }];
    const { code, body } = await send('anthropic', [
      U(), new AssistantMessage('Checking.', [new ToolCall('toolu_1', 'weather', { city: 'Paris' })], { thinking_blocks: thinking }),
      R(T('toolu_1', 'sunny')), U('thanks'),
    ]);

    expect(code).toBeNull();
    expect(body.messages).toEqual([
      { role: 'user', content: [{ type: 'text', text: 'q' }] },
      { role: 'assistant', content: [...thinking, { type: 'text', text: 'Checking.' }, { type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Paris' } }] },
      { role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'sunny' }] },
      { role: 'user', content: [{ type: 'text', text: 'thanks' }] },
    ]);
  });

  it('anthropic: stored content blocks with a cache_control on the tool_use', async () => {
    const blocks = [{ type: 'thinking', thinking: 't', signature: 's' }, { type: 'text', text: 'Checking.' }, { type: 'tool_use', id: 'toolu_1', name: 'weather', input: { city: 'Paris' }, cache_control: { type: 'ephemeral' } }];
    const { code, body } = await send('anthropic', [
      U(), new AssistantMessage('Checking.', [new ToolCall('toolu_1', 'weather', { city: 'Paris' })], { content_blocks: blocks }),
      R(T('toolu_1', 'sunny')), U('thanks'),
    ]);

    expect(code).toBeNull();
    expect((body.messages as JsonObject[])[1]).toEqual({ role: 'assistant', content: blocks });
  });

  it('openai: stored output items with status and item ids', async () => {
    const items = [
      { type: 'reasoning', id: 'rs_1', summary: [] },
      { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'weather', arguments: '{"city":"Paris"}', status: 'completed' },
    ];
    const { code, body } = await send('openai', [
      U(), new AssistantMessage('', [new ToolCall('fc_1', 'weather', { city: 'Paris' }, 'call_1')], { output_items: items }),
      R(T('fc_1', 'sunny', 'call_1')), U('thanks'),
    ]);

    expect(code).toBeNull();
    expect((body.input as JsonObject[]).slice(1, 4)).toEqual([...items, { type: 'function_call_output', call_id: 'call_1', output: 'sunny' }]);
  });
});

describe('refuseAmbiguousKeys', () => {
  const code = (object: JsonObject): string | null => {
    try {
      refuseAmbiguousKeys([object]);
    } catch (error) {
      return error instanceof PrismError ? error.code : String(error);
    }
    return null;
  };

  it.each([
    [{ id: 'x', ID: 'y' }], [{ Id: 'x' }], [{ call_id: 'x', CALL_ID: 'y' }], [{ '\uff49d': 'x' }],
    [{ 'tool_u\u017fe_id': 'x' }], [{ '\u{1D42D}ype': 'tool_use' }], [{ a: 1, A: 2 }], [{ Role: 'assistant' }], [{ Output: 'x' }],
    [{ Type: 'x' }], [{ Input: {} }], [{ Arguments: '{}' }], [{ Name: 'x' }], [{ Content: [] }], [{ Tool_Use_Id: 'x' }], [{ CALL_ID: 'x' }], [{ ID: 'x' }],
  ])('refuses %o', (object) => {
    expect(code(object as JsonObject)).toBe('unreplayable_stored_content');
  });

  it.each([[{ id: 'x', type: 'tool_use', name: 'f', input: {}, cache_control: {} }], [{ type: 'thinking', thinking: 't', signature: 's' }], [{ Status: 'x' }], [{ 'call_\u0131d': 'x' }], [{ 'call_\u0130d': 'x' }]])(
    'accepts %o',
    (object) => {
      expect(code(object as JsonObject)).toBeNull();
    },
  );
});
