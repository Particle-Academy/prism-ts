import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, Tool, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject } from '../src/index.js';

// A Responses item announced twice at one place in the output, with identical
// content, is one call. Another place, or other content, is not the same announcement.

const ARGS = '{"to":"Ann"}';
const item = (over: JsonObject = {}): JsonObject => ({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'mail', status: 'in_progress', arguments: '', ...over });
const opened = (output_index: number, sequence_number: number, over: JsonObject = {}): JsonObject => ({ type: 'response.output_item.added', output_index, sequence_number, item: item(over) });
const pieces: JsonObject[] = ['{"to":', '"Ann"}'].map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: 0, item_id: 'fc_1', delta }));
const closed: JsonObject[] = [
  { type: 'response.function_call_arguments.done', output_index: 0, item_id: 'fc_1', arguments: ARGS },
  { type: 'response.output_item.done', output_index: 0, item: item({ status: 'completed', arguments: ARGS }) },
];

async function read(events: readonly JsonObject[], output: readonly JsonObject[] = [item({ status: 'completed', arguments: ARGS })]): Promise<JsonObject> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', status: 'completed', output: [...output], usage: { input_tokens: 1, output_tokens: 1 } } }];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const seen = { calls: [] as string[][], errors: [] as string[], ended: false };
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withTools([new Tool().as('mail').for('d').withStringParameter('to', 'p').using(() => '')]).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) seen.calls.push([event.toolCall.id, event.toolCall.name, String(event.toolCall.arguments)]);
    if (event instanceof ErrorEvent) seen.errors.push(event.code);
    if (event instanceof StreamEndEvent) seen.ended = true;
  }
  return seen;
}

const ONE = { calls: [['call_1', 'mail', ARGS]], errors: [], ended: true };
const failed = (code: string): JsonObject => ({ calls: [], errors: [code], ended: false });

describe('a Responses item announced twice', () => {
  it.each<[string, JsonObject[]]>([
    ['once', [opened(0, 1), ...pieces, ...closed]],
    ['twice before its pieces', [opened(0, 1), opened(0, 2), ...pieces, ...closed]],
    ['again after its pieces', [opened(0, 1), ...pieces, opened(0, 4), ...closed]],
    ['again after it finished', [opened(0, 1), ...pieces, ...closed, opened(0, 6)]],
    ['twice with all its arguments', [opened(0, 1, { arguments: ARGS }), opened(0, 2, { arguments: ARGS }), ...closed]],
    ['three times', [opened(0, 1), opened(0, 2), opened(0, 3), ...pieces, ...closed]],
    ['twice, and finished only in the completed response', [opened(0, 1), opened(0, 2), ...pieces]],
  ])('is one call: %s', async (_name, events) => {
    expect(await read(events)).toEqual(ONE);
  });

  it.each<[string, JsonObject[], string]>([
    ['at another place', [opened(0, 1), opened(1, 2), ...pieces, ...closed], 'duplicate_tool_call_id'],
    ['with another name', [opened(0, 1), opened(0, 2, { name: 'pay' }), ...pieces, ...closed], 'stream_decode_error'],
    ['with other arguments', [opened(0, 1, { arguments: ARGS }), opened(0, 2, { arguments: '{"to":"Bob"}' }), ...closed], 'stream_decode_error'],
    ['first without its arguments, then with them', [opened(0, 1), opened(0, 2, { arguments: ARGS }), ...pieces, ...closed], 'stream_decode_error'],
    ['under its call_id with another item id', [opened(0, 1), opened(0, 2, { id: 'fc_2' }), ...pieces, ...closed], 'stream_decode_error'],
  ])('fails the stream: %s', async (_name, events, code) => {
    expect(await read(events)).toEqual(failed(code));
  });

  it('fails the stream when it is announced twice and never finished', async () => {
    expect(await read([opened(0, 1), opened(0, 2), ...pieces], [])).toEqual(failed('stream_decode_error'));
  });
});
