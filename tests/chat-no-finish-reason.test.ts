import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, TextDeltaEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, StreamEvent } from '../src/index.js';

// Chat Completions and Mistral, a stream whose server sends no finish reason.
// With [DONE] and no tool call it is a finished reply. A stream that holds a
// tool call, or that stops without [DONE], is incomplete: one error, no call
// and no end. Assertions read only the events a stream yields and whether it
// ended.

type Lane = 'chat' | 'mistral';

const chunk = (delta: JsonObject): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: null }] });
const call = (args: string): JsonObject => chunk({ tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'lookup', arguments: args } }] });
const data = (...chunks: readonly JsonObject[]): string => chunks.map((one) => `data: ${JSON.stringify(one)}\n\n`).join('');
const DONE = 'data: [DONE]\n\n';
const TEXT = chunk({ role: 'assistant', content: 'hi' });
const USAGE: JsonObject = { id: 'c', model: 'm', choices: [], usage: { prompt_tokens: 3, completion_tokens: 4 } };
const WHOLE = call('{"q":"a"}');
const CUT = call('{"q":');
const INCOMPLETE = 'error:incomplete_stream';
const UNKNOWN = 'end:stop:null:usage_missing';

function render(event: StreamEvent): string | null {
  if (event instanceof TextDeltaEvent) return `text:${event.delta}`;
  if (event instanceof ToolCallEvent) return `call:${event.toolCall.id}`;
  if (event instanceof ErrorEvent) return `error:${event.code}`;
  if (event instanceof StreamEndEvent) {
    const wire = event.toObject();
    const usage = wire.usage as JsonObject | null;
    return `end:${String(wire.finish_reason)}:${usage === null ? 'null' : `${String(usage.prompt_tokens)}/${String(usage.completion_tokens)}`}${wire.usage_missing === true ? ':usage_missing' : ''}`;
  }
  return null;
}

async function run(lane: Lane, body: string, held = false): Promise<{ events: string[]; ended: boolean }> {
  const events: string[] = [];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({
    status: 200,
    headers: {},
    chunks: (async function* () {
      yield body;
      if (held) await new Promise<never>(() => { /* held open */ });
    })(),
  });
  const builder = lane === 'chat'
    ? Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' as const })
    : Prism.text().using('mistral', 'm', { apiKey: 'k', streamTransport });
  const drain = (async () => {
    for await (const event of builder.withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
      const shown = render(event);
      if (shown !== null) events.push(shown);
    }
    return true;
  })();
  const ended = await Promise.race([drain, new Promise<false>((resolve) => { setTimeout(() => resolve(false), 1500); })]);
  return { events: [...events], ended };
}

describe.each(['chat', 'mistral'] as const)('%s: a stream without a finish reason', (lane) => {
  it.each<[string, string, string[]]>([
    ['text, then [DONE]: a normal end', data(TEXT) + DONE, ['text:hi', UNKNOWN]],
    ['text and usage, then [DONE]: a normal end with that usage', data(TEXT, USAGE) + DONE, ['text:hi', 'end:stop:3/4']],
    ['nothing but [DONE]: a normal end', DONE, [UNKNOWN]],
    ['a whole tool call, then [DONE]: incomplete, and no call', data(WHOLE) + DONE, [INCOMPLETE]],
    ['a tool call cut off in its arguments, then [DONE]: incomplete, and no call', data(CUT) + DONE, [INCOMPLETE]],
    ['text and a whole tool call, then [DONE]: incomplete, and no call', data(TEXT, WHOLE) + DONE, ['text:hi', INCOMPLETE]],
    ['text, then the body ends: incomplete', data(TEXT), ['text:hi', INCOMPLETE]],
    ['a whole tool call, then the body ends: incomplete, and no call', data(WHOLE), [INCOMPLETE]],
    ['a tool call cut off in its arguments, then the body ends: incomplete, and no call', data(CUT), [INCOMPLETE]],
    ['an empty body: incomplete', '', [INCOMPLETE]],
  ])('%s', async (_label, body, events) => {
    expect(await run(lane, body)).toEqual({ events, ended: true });
  });

  it('text, then [DONE] on a connection held open: a normal end, and the stream ends', async () => {
    expect(await run(lane, data(TEXT) + DONE, true)).toEqual({ events: ['text:hi', UNKNOWN], ended: true });
  });
});
