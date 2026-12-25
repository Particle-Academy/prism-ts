import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, TextDeltaEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, JsonValue, StreamEvent } from '../src/index.js';

// A chat-format stream is finished by a finish reason that is a string and not
// empty; some servers send an empty one on every chunk until the last. It ends
// at `[DONE]`, whether or not the connection is then closed.
//
// Assertions read only the events a stream yields, whether it ended, and
// whether the connection was given up.

type Lane = 'chat' | 'mistral';
const LANES: Lane[] = ['chat', 'mistral'];
const ID = 'call1abcd';
const chunk = (delta: JsonObject, finish: JsonValue): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
const data = (chunks: readonly JsonObject[]): string => chunks.map((item) => `data: ${JSON.stringify(item)}\n\n`).join('');
const DONE = 'data: [DONE]\n\n';

async function run(lane: Lane, body: string, held = false): Promise<{ events: string[]; ended: boolean; closed: boolean }> {
  const events: string[] = [];
  let closed = false;
  const streamTransport: HttpStreamTransport = () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () {
      try {
        yield body;
        if (held) await new Promise<never>(() => { /* the connection stays open */ });
      } finally {
        closed = true;
      }
    })(),
  });
  const pending = lane === 'chat'
    ? Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' })
    : Prism.text().using('mistral', 'm', { apiKey: 'k', streamTransport });
  const drain = (async () => {
    try {
      for await (const event of pending.withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
        if (event instanceof TextDeltaEvent) events.push(`text:${event.delta}`);
        if (event instanceof ToolCallEvent) events.push(`call:${event.toolCall.id}:${JSON.stringify(event.toolCall.toObject().arguments)}`);
        if (event instanceof ErrorEvent) events.push('error');
        if (event instanceof StreamEndEvent) events.push(`end:${String(event.toObject().finish_reason)}`);
      }
    } catch (error) {
      events.push(`threw:${error instanceof PrismError ? `${error.code}:${error.message}` : String(error)}`);
    }
    return true;
  })();
  const ended = await Promise.race([drain, new Promise<boolean>((resolve) => { setTimeout(() => { resolve(false); }, 500); })]);
  return { events: [...events], ended, closed };
}

describe.each(LANES)('%s: a finish reason that names nothing does not finish the reply', (lane) => {
  const NOTHING: [string, JsonValue][] = [['an empty string', ''], ['false', false], ['zero', 0], ['an empty object', {}]];

  it.each(NOTHING)('%s on every chunk of a text reply: the whole text, then the end', async (_label, finish) => {
    const body = data([chunk({ role: 'assistant', content: 'Hello' }, finish), chunk({ content: ' world' }, finish), chunk({}, 'stop')]) + DONE;
    expect(await run(lane, body)).toEqual({ events: ['text:Hello', 'text: world', 'end:stop'], ended: true, closed: true });
  });

  it.each(NOTHING)('%s on every chunk of a tool call: the whole call, then the end', async (_label, finish) => {
    const fragment = (fn: JsonObject, id?: string): JsonObject => ({ tool_calls: [{ index: 0, ...(id === undefined ? {} : { id }), type: 'function', function: fn }] });
    const body = data([chunk({ role: 'assistant', content: '' }, finish), chunk(fragment({ name: 'f', arguments: '{"a"' }, ID), finish), chunk(fragment({ arguments: ':1}' }), finish), chunk({}, 'tool_calls')]) + DONE;
    expect(await run(lane, body)).toEqual({ events: [`call:${ID}:"{\\"a\\":1}"`, 'end:tool-calls'], ended: true, closed: true });
  });
});

describe.each(LANES)('%s: what comes on or after the finishing chunk', (lane) => {
  const call = chunk({ tool_calls: [{ index: 0, id: ID, type: 'function', function: { name: 'f', arguments: '{"a":1}' } }] }, null);

  it('an error on the chunk that finishes the reply: the error, and no call', async () => {
    const body = data([call, { ...chunk({}, 'tool_calls'), error: { type: 'server_error', message: 'x' } }]) + DONE;
    expect(await run(lane, body)).toEqual({ events: ['error'], ended: true, closed: true });
  });

  it('the finishing chunk sent twice: the call once, and one end', async () => {
    const body = data([call, chunk({}, 'tool_calls'), chunk({}, 'tool_calls')]) + DONE;
    expect(await run(lane, body)).toEqual({ events: [`call:${ID}:"{\\"a\\":1}"`, 'end:tool-calls'], ended: true, closed: true });
  });
});

it('chat: a refusal whose chunks have an empty finish reason is reported whole', async () => {
  const body = data([chunk({ refusal: 'I can' }, ''), chunk({ refusal: 'not do that' }, ''), chunk({}, 'stop')]) + DONE;
  expect((await run('chat', body)).events).toEqual([expect.stringMatching(/^threw:provider_response_error:.*I cannot do that$/)]);
});

describe.each(LANES)('%s: [DONE] with the connection held open', (lane) => {
  it('ends a text reply, and gives up the connection', async () => {
    expect(await run(lane, data([chunk({ content: 'hi' }, null), chunk({}, 'stop')]) + DONE, true)).toEqual({ events: ['text:hi', 'end:stop'], ended: true, closed: true });
  });

  it('ends a reply with a tool call, and gives up the connection', async () => {
    const call = { tool_calls: [{ index: 0, id: ID, type: 'function', function: { name: 'f', arguments: '{"a":1}' } }] };
    expect(await run(lane, data([chunk(call, null), chunk({}, 'tool_calls')]) + DONE, true)).toEqual({ events: [`call:${ID}:"{\\"a\\":1}"`, 'end:tool-calls'], ended: true, closed: true });
  });
});
