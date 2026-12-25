import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, Tool, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent } from '../src/index.js';

// A tool call the provider sends must name its tool. A call whose name is
// absent, empty, or made only of invisible codepoints is refused when it is
// received, on every route, stream and non-stream: the response is refused
// with invalid_tool_call_id, and a stream yields that error and no call (on
// Anthropic one end with finish reason error follows it, last).
//
// The invisible codepoints are listed here literally, not read from the code
// under test. U+180E is visible. A name padded with invisible codepoints
// around a visible one is kept exactly as sent.
//
// A non-stream reply that finishes on its tool calls is refused whatever
// they hold, so the non-stream rows use a reply that finishes on text after
// the call: the call is then returned, and its name is what decides.
//
// Assertions read only what a response or a stream yields.

const INVISIBLE = [
  0x0000, 0x0009, 0x000a, 0x000b, 0x000c, 0x000d, 0x0020, 0x0085, 0x00a0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
  0x200b, 0x200c, 0x200d, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff,
];
const hex = (codepoint: number): string => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`;

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const ABSENT = Symbol('absent');
type Name = string | typeof ABSENT;

const REFUSED: [string, Name][] = [
  ['absent', ABSENT],
  ['empty', ''],
  ...INVISIBLE.map((codepoint): [string, Name] => [`only ${hex(codepoint)}`, String.fromCodePoint(codepoint)]),
  ['several invisible codepoints', ' ​﻿'],
];
const KEPT: [string, string][] = [
  ['a visible name padded with invisible codepoints', ' lookup​'],
  ['a name made only of U+180E', '᠎'],
  ['a plain name', 'lookup'],
];

const TOOL = new Tool().as('lookup').for('Look it up').using(() => Promise.resolve('ran'));
const named = (name: Name): JsonObject => (name === ABSENT ? {} : { name });

function reply(lane: Lane, name: Name): JsonObject {
  switch (lane) {
    case 'anthropic':
      return { id: 'msg_1', model: 'm', content: [{ type: 'tool_use', id: 'toolu_1', ...named(name), input: {} }, { type: 'text', text: 'done' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
    case 'responses':
      return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', ...named(name), arguments: '{}', status: 'completed' }, { type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'done' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
    default:
      return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: null, tool_calls: [{ id: 'call_1', type: 'function', function: { ...named(name), arguments: '{}' } }] }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
  }
}

function streamed(lane: Lane, name: Name): string {
  const data = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
  const typed = (events: readonly JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  switch (lane) {
    case 'anthropic':
      return typed([
        { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
        { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_1', ...named(name), input: {} } },
        { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{}' } },
        { type: 'content_block_stop', index: 0 },
        { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
        { type: 'message_stop' },
      ]);
    case 'responses':
      return typed([
        { type: 'response.created', response: { model: 'm' } },
        { type: 'response.output_item.done', output_index: 0, item_id: 'fc_1', item: { type: 'function_call', id: 'fc_1', call_id: 'call_1', ...named(name), arguments: '{}' } },
        { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } },
      ]);
    default: {
      const chunk = (delta: JsonObject, finish: string | null = null, usage?: JsonObject): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }], ...(usage === undefined ? {} : { usage }) });
      return data([
        chunk({ role: 'assistant', tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { ...named(name), arguments: '{' } }] }),
        chunk({ tool_calls: [{ index: 0, function: { arguments: '}' } }] }),
        chunk({}, 'tool_calls', { prompt_tokens: 1, completion_tokens: 1 }),
      ]) + 'data: [DONE]\n\n';
    }
  }
}

function using(lane: Lane, options: { transport?: HttpTransport; streamTransport?: HttpStreamTransport }): [string, string, Record<string, unknown>] {
  if (lane === 'chat') return ['openai', 'm', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }];
  return [lane === 'responses' ? 'openai' : lane, 'm', { apiKey: 'k', ...options }];
}

async function received(lane: Lane, name: Name): Promise<{ code: string | null; names: string[] }> {
  const body = reply(lane, name);
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  const [provider, model, options] = using(lane, { transport });
  try {
    const response = await Prism.text().using(provider, model, options).withPrompt('p').withTools([TOOL]).withMaxSteps(5).asText();
    return { code: null, names: response.toolCalls.map((call) => call.name) };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, names: [] };
  }
}

async function streamedEvents(lane: Lane, name: Name): Promise<string[]> {
  const body = streamed(lane, name);
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const [provider, model, options] = using(lane, { streamTransport });
  const events: string[] = [];
  try {
    for await (const event of Prism.text().using(provider, model, options).withPrompt('p').withTools([TOOL]).withMaxSteps(5).asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) events.push(`call:${JSON.stringify(event.toolCall.name)}`);
      if (event instanceof ErrorEvent) events.push(`error:${String(event.toObject().code)}`);
      if (event instanceof StreamEndEvent) events.push(`end:${String(event.toObject().finish_reason)}`);
    }
  } catch (error) {
    events.push(error instanceof PrismError ? `threw:${error.code}` : 'threw');
  }
  return events;
}

describe.each(LANES)('%s: a received tool call must name its tool', (lane) => {
  it.each(REFUSED)('non-stream: a call whose name is %s is refused', async (_label, name) => {
    expect(await received(lane, name)).toEqual({ code: 'invalid_tool_call_id', names: [] });
  });

  it.each(REFUSED)('stream: a call whose name is %s yields the error and no call', async (_label, name) => {
    expect(await streamedEvents(lane, name)).toEqual(lane === 'anthropic' ? ['error:invalid_tool_call_id', 'end:error'] : ['error:invalid_tool_call_id']);
  });

  it.each(KEPT)('control, non-stream: %s is kept exactly as sent', async (_label, name) => {
    expect(await received(lane, name)).toEqual({ code: null, names: [name] });
  });

  it.each(KEPT)('control, stream: %s is kept exactly as sent', async (_label, name) => {
    const events = await streamedEvents(lane, name);
    expect(events.filter((event) => event.startsWith('call:'))).toEqual([`call:${JSON.stringify(name)}`]);
    expect(events.some((event) => event.startsWith('error:') || event.startsWith('threw'))).toBe(false);
  });
});
