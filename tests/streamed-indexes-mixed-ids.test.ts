import { describe, expect, it } from 'vitest';
import { BatchRequestItem, ErrorEvent, Prism, PrismError, TextRequest, Tool, ToolCallEvent, UserMessage } from '../src/index.js';
import type { HttpBinaryTransport, HttpStreamTransport, HttpTransport, JsonObject } from '../src/index.js';

// On a Chat Completions format stream (OpenAI Chat Completions and every
// compatible server, Mistral), two pieces with different indexes are two
// calls, whether or not each has an id. Where neither piece has an index, a
// new call that differs from an open one in having an id, with the same name,
// still fails the stream, and so does one that differs in having an index.
// Assertions read only the events a stream yields and how many requests went
// out.

type Lane = 'chat' | 'mistral';
const LANES: Lane[] = ['chat', 'mistral'];
const MINTED: Record<Lane, RegExp> = { chat: /^call_[0-9a-f]{32}$/, mistral: /^[A-Za-z0-9]{9}$/ };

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

describe.each(LANES)('%s: pieces with different indexes are different calls, with an id or without', (lane) => {
  it('three calls at indexes 0, 1 and 2, with an invisible id, no id and a visible id: three calls, the first two given ids', async () => {
    const { calls, errors } = await streamed(lane, [
      [{ index: 0, id: '​ ', name: 'lookup', arguments: '{"q":"a"}' }],
      [{ index: 1, name: 'lookup', arguments: '{"q":"b"}' }],
      [{ index: 2, id: 'callabcd1', name: 'lookup', arguments: '{"q":"c"}' }],
    ]);
    expect(errors).toEqual([]);
    expect(calls.map((call) => [call.name, call.arguments])).toEqual([['lookup', '{"q":"a"}'], ['lookup', '{"q":"b"}'], ['lookup', '{"q":"c"}']]);
    expect(calls[0]!.id).toMatch(MINTED[lane]);
    expect(calls[1]!.id).toMatch(MINTED[lane]);
    expect(calls[2]!.id).toBe('callabcd1');
    expect(calls[0]!.id).not.toBe(calls[1]!.id);
  });

  it('a call at index 0 with an id, then a call at index 1 without one, the same name: two calls', async () => {
    const { calls, errors } = await streamed(lane, [
      [{ index: 0, id: 'call0000a', name: 'f', arguments: '{"q":"a"}' }],
      [{ index: 1, name: 'f', arguments: '{"q":"b"}' }],
    ]);
    expect(errors).toEqual([]);
    expect(calls.map((call) => [call.name, call.arguments])).toEqual([['f', '{"q":"a"}'], ['f', '{"q":"b"}']]);
    expect(calls[0]!.id).toBe('call0000a');
    expect(calls[1]!.id).toMatch(MINTED[lane]);
  });

  it('control: a call at index 0 with an id, then a call at index 1 without one, another name: two calls', async () => {
    const { calls, errors } = await streamed(lane, [
      [{ index: 0, id: 'call0000a', name: 'f', arguments: '{"q":"a"}' }],
      [{ index: 1, name: 'g', arguments: '{"q":"b"}' }],
    ]);
    expect(errors).toEqual([]);
    expect(calls.map((call) => [call.name, call.arguments])).toEqual([['f', '{"q":"a"}'], ['g', '{"q":"b"}']]);
    expect(calls[0]!.id).toBe('call0000a');
    expect(calls[1]!.id).toMatch(MINTED[lane]);
  });

  it('control: a call at index 0 without an id, then a piece with an id and no index, the same name: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ index: 0, name: 'f', arguments: '{"q":"a"}' }],
      [{ id: 'call0000b', name: 'f', arguments: '{"q":"b"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });

  it('control: no index on either, a call with an id and one without, the same name, in one chunk: the stream fails, with no call', async () => {
    expect(await streamed(lane, [
      [{ id: 'call0000a', name: 'f', arguments: '{"q":"a"}' }, { name: 'f', arguments: '{"q":"b"}' }],
    ])).toEqual({ calls: [], errors: ['stream_decode_error'] });
  });
});

// Batch is OpenAI's alone. On Anthropic and Mistral a batch is refused before
// anything is sent. On the OpenAI provider set to Chat Completions, a batch is
// still OpenAI's, and a tool that names no tool is refused before anything is
// sent.
describe('batch on a provider without one sends nothing', () => {
  const run = async (provider: string, extra: JsonObject): Promise<{ code: string | null; requests: number }> => {
    let requests = 0;
    const transport: HttpTransport = () => { requests += 1; return Promise.reject(new Error('sent')); };
    const streamTransport: HttpStreamTransport = () => { requests += 1; return Promise.reject(new Error('sent')); };
    const binaryTransport: HttpBinaryTransport = () => { requests += 1; return Promise.reject(new Error('sent')); };
    const item = new BatchRequestItem('a', new TextRequest({ model: 'm', messages: [new UserMessage('q')], tools: [new Tool().for('Look it up')] }));
    try {
      await Prism.batch().using(provider, { apiKey: 'k', transport, streamTransport, binaryTransport, ...extra }).create([item]);
      return { code: null, requests };
    } catch (error) {
      if (!(error instanceof PrismError)) return { code: `raw:${String(error)}`, requests };
      return { code: error.code, requests };
    }
  };

  it.each(['anthropic', 'mistral'])('%s: refused with unsupported_provider_action', async (provider) => {
    expect(await run(provider, {})).toEqual({ code: 'unsupported_provider_action', requests: 0 });
  });

  it('openai set to chat_completions: an item whose tool names no tool is refused with invalid_tool_name', async () => {
    expect(await run('openai', { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' })).toEqual({ code: 'invalid_tool_name', requests: 0 });
  });
});
