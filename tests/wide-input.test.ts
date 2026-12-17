import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, UserMessage } from '../src/index.js';
import type { HttpBinaryResponse, HttpBinaryTransport, HttpRequest, HttpTransport, JsonObject } from '../src/index.js';

// G-391.2: input a provider or a replayed conversation chooses the width of
// must not be spread into one call's arguments. Node throws a RangeError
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
  it('replays 200k stored OpenAI Responses output items', async () => {
    const items = Array.from({ length: WIDE }, (_unused, index) => ({ id: `msg_${index}`, type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'x' }] }));
    const { transport, sent } = recording(OPENAI_OK);
    await Prism.text().using('openai', 'gpt-test', { apiKey: 'k', transport })
      .withMessages([new UserMessage('q'), new AssistantMessage('x', [], { output_items: items }), new UserMessage('n')])
      .asText();
    expect(sent).toHaveLength(1);
    expect((sentBody(sent).input as JsonObject[]).length).toBe(WIDE + 2);
  });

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
});
