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

// Every content type a provider documents for an assistant turn, replayed from
// stored content: a stored real response must never leave a conversation that
// cannot be continued. Anthropic blocks are sent as stored. Responses items are
// sent when this package replays them (message, reasoning, the turn's own
// function_call), accepted and not sent when the provider ran them itself, and
// refused only when the CLIENT runs or answers them, which this package does
// not hold. Assertions read only the refusal code, the request count and the
// bytes sent.
//
// Sources, read 2026-12-19:
//   https://platform.claude.com/docs/en/api/messages and /api/beta/messages
//   (@anthropic-ai/sdk 1.23.0 `ContentBlock` | `BetaContentBlock`)
//   https://developers.openai.com/api/reference/resources/responses
//   (openai 7.79.0 `ResponseOutputItem`)

type Route = 'openai' | 'anthropic';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; wire: JsonValue[] }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: sent.length, wire: [] };
  }
  const body = JSON.parse(String(sent[0]?.body)) as JsonObject;
  return { code: null, requests: sent.length, wire: (route === 'openai' ? body.input : body.messages) as JsonValue[] };
}

const U = (text = 'q'): UserMessage => new UserMessage(text);

// The documented Anthropic assistant content block types, each with what a
// real response holds beside it (a provider-run call with its result).
const ANTHROPIC: Record<string, JsonObject[]> = {
  text: [{ type: 'text', text: 'hi' }],
  thinking: [{ type: 'thinking', thinking: 't', signature: 's' }, { type: 'text', text: 'hi' }],
  redacted_thinking: [{ type: 'redacted_thinking', data: 'opaque' }, { type: 'text', text: 'hi' }],
  server_tool_use: [{ type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'q' } }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [] }],
  web_search_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_2', name: 'web_search', input: { query: 'q' } }, { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_2', content: [] }],
  web_fetch_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_3', name: 'web_fetch', input: { url: 'https://example.com' } }, { type: 'web_fetch_tool_result', tool_use_id: 'srvtoolu_3', content: { type: 'web_fetch_result', url: 'https://example.com', content: {} } }],
  advisor_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_4', name: 'advisor', input: {} }, { type: 'advisor_tool_result', tool_use_id: 'srvtoolu_4', content: {} }],
  code_execution_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_5', name: 'code_execution', input: { code: '1' } }, { type: 'code_execution_tool_result', tool_use_id: 'srvtoolu_5', content: {} }],
  bash_code_execution_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_6', name: 'bash_code_execution', input: { command: 'ls' } }, { type: 'bash_code_execution_tool_result', tool_use_id: 'srvtoolu_6', content: {} }],
  text_editor_code_execution_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_7', name: 'text_editor_code_execution', input: {} }, { type: 'text_editor_code_execution_tool_result', tool_use_id: 'srvtoolu_7', content: {} }],
  tool_search_tool_result: [{ type: 'server_tool_use', id: 'srvtoolu_8', name: 'tool_search_tool_regex', input: { query: 'q' } }, { type: 'tool_search_tool_result', tool_use_id: 'srvtoolu_8', content: {} }],
  mcp_tool_use: [{ type: 'mcp_tool_use', id: 'mcptoolu_1', name: 'probe', server_name: 's', input: {} }, { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_1', is_error: false, content: [] }],
  mcp_tool_result: [{ type: 'mcp_tool_use', id: 'mcptoolu_2', name: 'probe', server_name: 's', input: {} }, { type: 'mcp_tool_result', tool_use_id: 'mcptoolu_2', is_error: false, content: [] }],
  mcp_tool_listing: [{ type: 'mcp_tool_listing', server_name: 's', tools: [] }, { type: 'text', text: 'hi' }],
  container_upload: [{ type: 'container_upload', file_id: 'file_1' }, { type: 'text', text: 'hi' }],
  compaction: [{ type: 'compaction', content: 'summary' }, { type: 'text', text: 'hi' }],
  fallback: [{ type: 'fallback' }, { type: 'text', text: 'hi' }],
  connector_text: [{ type: 'connector_text', text: 'hi' }],
};

describe('anthropic: every documented assistant block type, replayed from stored content, is sent as stored', () => {
  it.each(Object.keys(ANTHROPIC))('%s', async (type) => {
    const blocks = ANTHROPIC[type]!;
    const outcome = await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: blocks }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ role: 'assistant', content: blocks });
  });

  it('tool_use, the turn\'s own call', async () => {
    const block = { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } };
    const outcome = await send('anthropic', [U(), new AssistantMessage('', [new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [block] }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'ok')]), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ role: 'assistant', content: [block] });
  });

  it.each([
    ['tool_result', { type: 'tool_result', tool_use_id: 'toolu_z', content: 'x' }],
    ['image', { type: 'image', source: { type: 'url', url: 'https://example.com/a.png' } }],
    ['document', { type: 'document', source: { type: 'text', media_type: 'text/plain', data: 'x' } }],
    ['search_result', { type: 'search_result', source: 's', title: 't', content: [] }],
  ] as [string, JsonObject][])('a block only a user turn carries (%s) is refused', async (_type, block) => {
    expect(await send('anthropic', [U(), new AssistantMessage('', [], { content_blocks: [block] }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

// The documented Responses output item types (openai 7.79.0 `ResponseOutputItem`), each classified.
const DOCUMENTED_ITEM_TYPES = [
  'message', 'file_search_call', 'function_call', 'function_call_output', 'web_search_call', 'computer_call', 'computer_call_output',
  'reasoning', 'reasoning_deadline', 'current_time_reminder', 'clock_call', 'clock_call_output', 'program', 'program_output',
  'tool_search_call', 'tool_search_output', 'additional_tools', 'compaction', 'image_generation_call', 'code_interpreter_call',
  'local_shell_call', 'local_shell_call_output', 'shell_call', 'shell_call_output', 'apply_patch_call', 'apply_patch_call_output',
  'mcp_call', 'mcp_list_tools', 'mcp_approval_request', 'mcp_approval_response', 'custom_tool_call', 'custom_tool_call_output',
  'video_metadata_call', 'video_metadata_call_output', 'video_read_call', 'video_read_call_output',
];
const PROVIDER_RUN = ['file_search_call', 'web_search_call', 'reasoning_deadline', 'current_time_reminder', 'clock_call', 'clock_call_output', 'program', 'program_output', 'additional_tools', 'compaction', 'image_generation_call', 'code_interpreter_call', 'mcp_call', 'mcp_list_tools', 'mcp_approval_request'];
const EITHER = ['tool_search_call', 'tool_search_output', 'video_metadata_call', 'video_metadata_call_output', 'video_read_call', 'video_read_call_output'];
const CLIENT_RUN = ['function_call_output', 'computer_call', 'computer_call_output', 'local_shell_call', 'local_shell_call_output', 'apply_patch_call', 'apply_patch_call_output', 'mcp_approval_response', 'custom_tool_call', 'custom_tool_call_output'];
// Run by the provider when the call's environment is a container reference
// (openai 7.79.0 resources/responses/responses.d.mts:4878), by the client otherwise.
const BY_ENVIRONMENT = ['shell_call', 'shell_call_output'];
const REPLAYED = ['message', 'reasoning', 'function_call'];

describe('openai: every documented output item type, replayed from stored content', () => {
  it('every documented type is classified exactly once', () => {
    const classified = [...REPLAYED, ...PROVIDER_RUN, ...EITHER, ...CLIENT_RUN, ...BY_ENVIRONMENT];
    expect([...classified].sort()).toEqual([...DOCUMENTED_ITEM_TYPES].sort());
  });

  const message = { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'hi' }] };

  it('message, reasoning and the turn\'s own function_call are sent as stored', async () => {
    const items = [{ type: 'reasoning', id: 'rs_1', summary: [] }, message, { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' }];
    const outcome = await send('openai', [U(), new AssistantMessage('hi', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: items }), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire.slice(1, 4)).toEqual(items);
  });

  it.each([...PROVIDER_RUN.map((type) => [type, {}] as const), ...EITHER.map((type) => [type, { execution: 'server' }] as const)])('%s, run by the provider, is accepted and not sent back', async (type, extra) => {
    const item = { type, id: `${type}_1`, ...extra };
    const outcome = await send('openai', [U(), new AssistantMessage('hi', [], { output_items: [item, message] }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire).toEqual([{ role: 'user', content: [{ type: 'input_text', text: 'q' }] }, message, { role: 'user', content: [{ type: 'input_text', text: 'e' }] }]);
  });

  it('shell_call in a hosted container, and its output, are run by the provider: accepted and not sent back', async () => {
    const call = { type: 'shell_call', id: 'sh_1', call_id: 'call_sh', status: 'completed', action: { commands: ['ls'], max_output_length: null, timeout_ms: null }, environment: { type: 'container_reference', container_id: 'cntr_1' } };
    const output = { type: 'shell_call_output', id: 'sho_1', call_id: 'call_sh', status: 'completed', max_output_length: null, output: [] };
    const outcome = await send('openai', [U(), new AssistantMessage('hi', [], { output_items: [call, output, message] }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire).toEqual([{ role: 'user', content: [{ type: 'input_text', text: 'q' }] }, message, { role: 'user', content: [{ type: 'input_text', text: 'e' }] }]);
  });

  it.each([...CLIENT_RUN.map((type) => [type, {}] as const), ...BY_ENVIRONMENT.map((type) => [`${type} in a local environment`, { environment: { type: 'local' } }] as const), ...EITHER.map((type) => [type, { execution: 'client' }] as const), ...EITHER.map((type) => [`${type} with no execution`, {}] as const)])('%s, run or answered by the client, is refused', async (label, extra) => {
    const item = { type: label.split(' ')[0]!, id: 'x_1', call_id: 'call_x', ...extra };
    expect(await send('openai', [U(), new AssistantMessage('hi', [], { output_items: [item, message] }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});
