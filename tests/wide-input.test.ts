import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpBinaryResponse, HttpBinaryTransport, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject } from '../src/index.js';

// Input a provider or a replayed conversation chooses the width of must not be spread into one call's arguments. Node throws a RangeError
// ("Maximum call stack size exceeded") on `push(...items)` past ~150k items,
// so each case below enters at the public seam that feeds one such site with
// 200k items and asserts the request (or the read) completes.

const WIDE = 200_000;

const OPENAI_OK = { id: 'resp_1', model: 'gpt-test', status: 'completed', output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

function recording(reply: JsonObject): { transport: HttpTransport; sent: HttpRequest[] } {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  return { transport, sent };
}

const sentBody = (sent: HttpRequest[]): JsonObject => JSON.parse(String(sent[0]?.body)) as JsonObject;

describe('wide input is never spread into one call', () => {
  it('replays 200k tool results of one Chat Completions turn', async () => {
    const ids = Array.from({ length: WIDE }, (_unused, index) => `call_${index}`);
    const { transport, sent } = recording({ id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } });
    await Prism.text().using('openai', 'm', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' })
      .withMessages([new UserMessage('q'), new AssistantMessage('', ids.map((id) => new ToolCall(id, 'f', {}))), new ToolResultMessage(ids.map((id) => new ToolResult(id, 'f', {}, 'r'))), new UserMessage('n')])
      .asText();
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).messages as JsonObject[]).length).toBe(WIDE + 3);
  }, 60_000);

  it('replays 200k tool calls of one OpenAI Responses turn, each with its result', async () => {
    const ids = Array.from({ length: WIDE }, (_unused, index) => `call_${index}`);
    const { transport, sent } = recording(OPENAI_OK);
    await Prism.text().using('openai', 'gpt-test', { apiKey: 'k', transport })
      .withMessages([
        new UserMessage('q'), new AssistantMessage('', ids.map((id) => new ToolCall(id, 'f', {}, id))),
        new ToolResultMessage(ids.map((id) => new ToolResult(id, 'f', {}, 'r', id))), new UserMessage('n'),
      ])
      .asText();
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).input as JsonObject[]).length).toBe(2 * WIDE + 2);
  }, 60_000);

  it('replays 200k stored OpenAI Responses output items', async () => {
    const items = Array.from({ length: WIDE }, (_unused, index) => ({ id: `msg_${index}`, type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'x' }] }));
    const { transport, sent } = recording(OPENAI_OK);
    await Prism.text().using('openai', 'gpt-test', { apiKey: 'k', transport })
      .withMessages([new UserMessage('q'), new AssistantMessage('x', [], { output_items: items }), new UserMessage('n')])
      .asText();
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).input as JsonObject[]).length).toBe(WIDE + 2);
  }, 60_000);

  it('replays 200k stored Anthropic thinking blocks', async () => {
    const blocks = Array.from({ length: WIDE }, () => ({ type: 'thinking', thinking: 't', signature: 's' }));
    const { transport, sent } = recording(ANTHROPIC_OK);
    await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
      .withMessages([new UserMessage('q'), new AssistantMessage('a', [], { thinking_blocks: blocks }), new UserMessage('n')])
      .asText();
    expect(sent).toHaveLength(1);
    expect(((sentBody(sent).messages as JsonObject[])[1]!.content as JsonObject[]).length).toBe(WIDE + 1);
  });

  it('reads a batch results file of 200k lines', async () => {
    const line = JSON.stringify({ custom_id: 'r', response: { body: { id: 'resp_1', model: 'gpt-test', output: [{ type: 'message', content: [{ type: 'output_text', text: 'hi' }] }] } } });
    const file = new Uint8Array(Buffer.from(Array.from({ length: WIDE }, () => line).join('\n')));
    const job = new Uint8Array(Buffer.from(JSON.stringify({ id: 'batch_1', object: 'batch', status: 'completed', output_file_id: 'file-out', error_file_id: null, created_at: 1, endpoint: '/v1/responses' })));
    let calls = 0;
    const binaryTransport: HttpBinaryTransport = () => {
      calls += 1;
      return Promise.resolve({ status: 200, headers: {}, bytes: calls === 1 ? job : file } as HttpBinaryResponse);
    };
    const results = await Prism.batch().using('openai', { apiKey: 'k', binaryTransport }).getResults('batch_1');
    expect(results).toHaveLength(WIDE);
  });

  it('embeds 200k inputs given as an array', async () => {
    const { transport, sent } = recording({ data: [], model: 'm', usage: { prompt_tokens: 1, total_tokens: 1 } });
    try {
      await Prism.embeddings().using('openai', 'text-embedding-3-small', { apiKey: 'k', transport }).fromArray(Array.from({ length: WIDE }, () => 'x')).asEmbeddings();
    } catch (error) {
      if (sent.length === 0) throw error;
    }
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).input as string[]).length).toBe(WIDE);
  });

  it('moderates as many inputs as one call can be given', async () => {
    // The caller spreads the inputs itself, so the width is one that a single
    // call's arguments hold, and that twice over they do not.
    const width = 80_000;
    const { transport, sent } = recording({ id: 'modr_1', model: 'm', results: [{ flagged: false, categories: {}, category_scores: {} }] });
    await Prism.moderation().using('openai', 'omni-moderation-latest', { apiKey: 'k', transport }).withInput(...Array.from({ length: width }, () => 'x')).asModeration();
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).input as string[]).length).toBe(width);
  });

  it('reports 200k tool calls of one Anthropic stream', async () => {
    const line = (event: JsonObject): string => `data: ${JSON.stringify(event)}\n\n`;
    const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () {
      yield line({ type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } });
      for (let index = 0; index < WIDE; index += 1) {
        yield line({ type: 'content_block_start', index, content_block: { type: 'tool_use', id: `call_${index}`, name: 'f', input: {} } }) + line({ type: 'content_block_stop', index });
      }
      yield line({ type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }) + line({ type: 'message_stop' });
    })() });
    let calls = 0;
    const errors: string[] = [];
    for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream()) {
      if (event instanceof ToolCallEvent) calls += 1;
      if (event instanceof ErrorEvent) errors.push(event.code);
    }
    expect({ calls, errors }).toEqual({ calls: WIDE, errors: [] });
  }, 60_000);
});
