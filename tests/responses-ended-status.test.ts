import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject } from '../src/index.js';

// A Responses stream that response.incomplete closes with a response that
// failed or was cancelled ends with one error, no call and no end: a failed
// response's own error, and incomplete_stream for a cancelled one. The streams
// are a list shared by every core. Only its failed and cancelled rows are read
// here. The control closes each stream that holds a call as completed instead:
// the call is then given, so the row had one to hold back.

interface Row { name: string; ways: string[]; events: JsonObject[]; expected: { fails?: string } }
const LIST = JSON.parse(readFileSync(new URL('./fixtures/responses-incomplete-ends.json', import.meta.url), 'utf8')) as { rows: Row[] };
const TOOLS: Record<string, string> = { runs: 'mail', asks: 'pay' };
const closing = (row: Row): JsonObject => row.events.at(-1)!.response as JsonObject;
const CASES = LIST.rows.filter((row) => ['failed', 'cancelled'].includes(String(closing(row).status)))
  .flatMap((row) => row.ways.map((way) => [`${row.name} | ${way}`, JSON.parse(JSON.stringify(row).replaceAll('{tool}', TOOLS[way]!)) as Row] as const));

async function read(events: readonly JsonObject[]): Promise<{ calls: string[]; errors: string[]; ends: string[] }> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const seen: { calls: string[]; errors: string[]; ends: string[] } = { calls: [], errors: [], ends: [] };
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) seen.calls.push(event.toolCall.name);
    if (event instanceof ErrorEvent) seen.errors.push(event.code);
    if (event instanceof StreamEndEvent) seen.ends.push(event.finishReason);
  }
  return seen;
}

describe('a stream closed by response.incomplete', () => {
  it.each(CASES)('%s: one error, no call and no end', async (_title, row) => {
    expect(await read(row.events)).toEqual({ calls: [], errors: [row.expected.fails], ends: [] });
  });

  it.each(CASES.filter(([, row]) => (closing(row).output as JsonObject[]).some((item) => item.type === 'function_call')))('control, closed as completed: %s: its call is given', async (title, row) => {
    const { error: _error, incomplete_details: _details, ...response } = closing(row);
    const seen = await read([...row.events.slice(0, -1), { type: 'response.completed', response: { ...response, status: 'completed' } }]);
    expect(seen).toMatchObject({ calls: [title.endsWith('asks') ? 'pay' : 'mail'], errors: [] });
    expect(seen.ends).toHaveLength(1);
  });
});
