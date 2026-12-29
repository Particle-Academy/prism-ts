import { describe, expect, it } from 'vitest';
import { AssistantMessage, ObjectSchema, Prism, StringSchema, TOOL_RESULT_PAIRING, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, ToolResultPairing } from '../src/index.js';

// A caller can ask which key a request's provider pairs a tool result by: its
// tool name, its tool call id, or (OpenAI Responses) its call_id. The answer is
// checked against what the provider actually sends, never against a table.

type Lane = 'anthropic' | 'openai-responses' | 'openai-chat' | 'mistral';
const LANES: Lane[] = ['anthropic', 'openai-responses', 'openai-chat', 'mistral'];

function config(lane: Lane, transport: HttpTransport, streamTransport: HttpStreamTransport): { provider: string; options: Record<string, unknown> } {
  const provider = lane.startsWith('openai') ? 'openai' : lane;
  const options: Record<string, unknown> = { apiKey: 'k', transport, streamTransport };
  if (lane === 'openai-chat') Object.assign(options, { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' });
  if (lane === 'openai-responses') options.apiFormat = 'responses';
  return { provider, options };
}

class Stop extends Error {}

/** Whether a request carrying the turn was sent. */
async function sends(lane: Lane, call: ToolCall, result: ToolResult): Promise<boolean> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.reject(new Stop()); };
  const { provider, options } = config(lane, transport, (request) => { sent.push(request); return Promise.reject(new Stop()); });
  try {
    await Prism.text().using(provider, 'm', options).withMessages([new UserMessage('go'), new AssistantMessage('', [call]), new ToolResultMessage([result]), new UserMessage('next')]).asText();
  } catch { /* refused or stopped */ }
  return sent.length > 0;
}

function measured(byName: boolean, byCallId: boolean, byId: boolean): ToolResultPairing | 'unclear' {
  if (byName && byCallId && byId) return TOOL_RESULT_PAIRING.BY_NAME;
  if (!byName && byCallId && !byId) return TOOL_RESULT_PAIRING.BY_CALL_ID;
  if (!byName && !byCallId && byId) return TOOL_RESULT_PAIRING.BY_ID;
  return 'unclear';
}

/** The key a sent tool message carries, on the formats that pair by `tool_call_id`: the call's id, its call_id or the tool's name, which all differ here. */
async function sentKey(lane: Lane, call: ToolCall, result: ToolResult): Promise<ToolResultPairing | 'unclear'> {
  const sent: HttpRequest[] = [];
  const { provider, options } = config(lane, (request) => { sent.push(request); return Promise.reject(new Stop()); }, () => Promise.reject(new Stop()));
  await expect(Prism.text().using(provider, 'm', options).withMessages([new UserMessage('go'), new AssistantMessage('', [call]), new ToolResultMessage([result]), new UserMessage('next')]).asText()).rejects.toThrow();
  expect(sent).toHaveLength(1);
  const { messages } = JSON.parse(String(sent[0]!.body)) as { messages: { role: string; tool_call_id?: string; tool_calls?: { id: string }[] }[] };
  const key = messages.find((message) => message.role === 'tool')?.tool_call_id;
  expect(messages.find((message) => message.tool_calls !== undefined)?.tool_calls?.[0]?.id).toBe(key);
  return key === call.id ? TOOL_RESULT_PAIRING.BY_ID : key === call.resultId ? TOOL_RESULT_PAIRING.BY_CALL_ID : key === call.name ? TOOL_RESULT_PAIRING.BY_NAME : 'unclear';
}

describe.each(LANES)('%s', (lane) => {
  it('says which key the provider pairs a tool result by, as its sends bear out, on the pending and the built request', async () => {
    const never: HttpTransport = () => Promise.reject(new Stop());
    const { provider, options } = config(lane, never, () => Promise.reject(new Stop()));
    const text = Prism.text().using(provider, 'm', options).withPrompt('go');
    const structured = Prism.structured().using(provider, 'm', options).withSchema(new ObjectSchema('o', 'd', [new StringSchema('a', 'b')], { requiredFields: ['a'] })).withPrompt('go');

    const call = new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1');
    // Chat Completions and Mistral send a result whatever id it names, so there the key is read from the request.
    const want = lane === 'openai-chat' || lane === 'mistral' ? await sentKey(lane, call, new ToolResult('fc_1', 'lookup', { q: 'a' }, 'found', 'call_1')) : measured(
      await sends(lane, call, new ToolResult('zz', 'lookup', { q: 'a' }, 'found', 'call_zz')),
      // Its call_id: a result with the call's id is sent with the call's
      // call_id and refused with another, which happens only where results
      // pair by call_id.
      (await sends(lane, call, new ToolResult('fc_1', 'lookup', { q: 'a' }, 'found', 'call_1'))) && !(await sends(lane, call, new ToolResult('fc_1', 'lookup', { q: 'a' }, 'found', 'call_zz'))),
      await sends(lane, call, new ToolResult('fc_1', 'lookup', { q: 'a' }, 'found', 'call_zz')),
    );

    expect(want).not.toBe('unclear');
    expect([text.toolResultPairing(), text.toRequest().toolResultPairing(), structured.toolResultPairing(), structured.toRequest().toolResultPairing()]).toEqual([want, want, want, want]);
  });
});

it('the values are the three the reference names', () => {
  expect(TOOL_RESULT_PAIRING).toEqual({ BY_NAME: 'name', BY_ID: 'id', BY_CALL_ID: 'call_id' });
});
