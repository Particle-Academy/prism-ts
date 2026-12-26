import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport } from '../src/index.js';

// On a Chat Completions format stream (OpenAI Chat Completions and every
// compatible server, Mistral), the pieces at one index belong to one call
// only while they carry no id or the call's own id. A piece at that index
// with any other id fails the stream, also when the call opened without an
// id. Assertions read only the events a stream yields.

type Lane = 'chat' | 'mistral';
const LANES: Lane[] = ['chat', 'mistral'];

interface Piece { index?: number; id?: string; name?: string; arguments: string }

async function streamed(lane: Lane, chunks: Piece[][]): Promise<{ calls: { id: string; name: string; arguments: string }[]; errors: string[] }> {
  const data = (delta: object, finish: string | null): string => `data: ${JSON.stringify({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const body = chunks.map((pieces) => data({ tool_calls: pieces.map(({ name, arguments: args, ...marks }) => ({ ...marks, type: 'function', function: { ...(name === undefined ? {} : { name }), arguments: args } })) }, null)).join('')
    + `data: ${JSON.stringify({ id: 'c', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }], usage: { prompt_tokens: 1, completion_tokens: 1 } })}\n\ndata: [DONE]\n\n`;
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const pending = lane === 'mistral'
    ? Prism.text().using('mistral', 'm', { apiKey: 'k', streamTransport })
    : Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' });
  const calls: { id: string; name: string; arguments: string }[] = [];
  const errors: string[] = [];
  for await (const event of pending.withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) calls.push({ id: event.toolCall.id, name: event.toolCall.name, arguments: event.toolCall.arguments as string });
    if (event instanceof ErrorEvent) errors.push(event.code);
  }

  return { calls, errors };
}

describe.each(LANES)('%s: one index, one id', (lane) => {
  it('a call at index 0 with an id and no arguments, then another id with arguments at index 0: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '' }],
      [{ index: 0, id: 'call_b', arguments: '{"to":"Bob"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });

  it('the same two pieces in one chunk: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '' }, { index: 0, id: 'call_b', arguments: '{"to":"Bob"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });

  it('a call at index 0 without an id and no arguments, then an id with arguments at index 0: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, name: 'pay', arguments: '' }],
      [{ index: 0, id: 'call_b', arguments: '{"to":"Bob"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });

  it('a call at index 0 with an invisible id, then a visible id with arguments at index 0: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: '​', name: 'pay', arguments: '' }],
      [{ index: 0, id: 'call_b', arguments: '{"to":"Bob"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });

  it('control: a call at index 0 with an id, then arguments with an invisible id at index 0: one call, under the first id', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '' }],
      [{ index: 0, id: '​', arguments: '{"to":"Ann"}' }],
    ])).toEqual({ calls: [{ id: 'call_a', name: 'pay', arguments: '{"to":"Ann"}' }], errors: [] });
  });

  it('control: a call at index 0 with an id, then the same id with arguments at index 0: one call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '' }],
      [{ index: 0, id: 'call_a', arguments: '{"to":"Ann"}' }],
    ])).toEqual({ calls: [{ id: 'call_a', name: 'pay', arguments: '{"to":"Ann"}' }], errors: [] });
  });

  it('control: a call at index 0 with an id, then arguments without an id at index 0: one call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '' }],
      [{ index: 0, arguments: '{"to":"Ann"}' }],
    ])).toEqual({ calls: [{ id: 'call_a', name: 'pay', arguments: '{"to":"Ann"}' }], errors: [] });
  });

  it('control: two calls at indexes 0 and 1 with their own ids: two calls', async () => {
    expect(await streamed(lane, [
      [{ index: 0, id: 'call_a', name: 'pay', arguments: '{"to":"Ann"}' }],
      [{ index: 1, id: 'call_b', name: 'mail', arguments: '{"to":"Bob"}' }],
    ])).toEqual({ calls: [{ id: 'call_a', name: 'pay', arguments: '{"to":"Ann"}' }, { id: 'call_b', name: 'mail', arguments: '{"to":"Bob"}' }], errors: [] });
  });
});
