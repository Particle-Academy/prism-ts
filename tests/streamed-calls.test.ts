import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// How the pieces of streamed tool calls are put together, and when a cut-off
// call's arguments cannot be read. The cases, with the exact bytes of each
// reply, are shared with the other languages.
//
// Assertions read only the calls a reply gives, their arguments as read, and
// the error code.

type Format = 'chat_completions' | 'mistral' | 'anthropic' | 'anthropic_whole';
interface Expected { error?: string; calls?: ({ id: string | null; name: string } & ({ arguments: JsonObject } | { unusable: true }))[] }
const { cases } = JSON.parse(readFileSync(new URL('./fixtures/streamed-calls.json', import.meta.url), 'utf8')) as { cases: { name: string; formats: Format[]; body: string; expected: Expected }[] };

async function given(format: Format, body: string): Promise<Expected> {
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: JSON.parse(body) as JsonObject, rawBody: body });
  const [provider, options] = format === 'chat_completions'
    ? ['openai', { apiKey: 'k', streamTransport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [format === 'mistral' ? 'mistral' : 'anthropic', { apiKey: 'k', streamTransport, transport }];
  const pending = Prism.text().using(provider, 'm', options).withPrompt('q');
  if (format === 'anthropic_whole') calls.push(...(await pending.asText()).toolCalls);
  else {
    for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) calls.push(event.toolCall);
      if (event instanceof ErrorEvent) errors.push(event.code);
    }
  }
  if (errors.length > 0) return { error: errors.join(' '), ...(calls.length > 0 ? { calls: calls.map(read) } : {}) };
  return { calls: calls.map(read) };
}

const read = (call: ToolCall): NonNullable<Expected['calls']>[number] => {
  try {
    return { id: call.id, name: call.name, arguments: call.parsedArguments() };
  } catch (error) {
    if (!(error instanceof PrismError) || error.code !== 'malformed_tool_call_arguments') throw error;
    return { id: call.id, name: call.name, unusable: true };
  }
};

describe.each(['chat_completions', 'mistral', 'anthropic', 'anthropic_whole'] as const)('%s', (format) => {
  it.each(cases.filter((one) => one.formats.includes(format)).map((one) => [one.name, one] as const))('%s', async (_name, { body, expected }) => {
    const got = await given(format, body);
    // An id Prism makes is not foretold: it is not empty, and no other call has it.
    const ids = got.calls?.map((call) => call.id) ?? [];
    expect(new Set(ids).size).toBe(ids.length);
    const calls = got.calls?.map((call, at) => (expected.calls?.[at]?.id === null && call.id !== '' ? { ...call, id: null } : call));
    expect(calls === undefined ? got : { ...got, calls }).toEqual(expected);
  });
});
