import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, Tool, ToolCall, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent } from '../src/index.js';

// A tool never receives a number other than the one the model wrote. A call
// whose arguments hold a whole number JavaScript cannot hold and write back
// exactly, however it is spelled and wherever it sits, is refused with
// unsafe_integer when it is received, whole and streamed, and the app is given
// no call. Every other call is given, and its tool receives the number as
// written. Numbers are compared by value: 1e20 and its digits are one number.
//
// The replies are written as text, since a number built in JavaScript would
// already be the rounded one. The test plays the app: it runs each call it is
// given. Assertions read only the refusal and what the tool received.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const WAYS = ['whole', 'streamed'] as const;
const TOOL = new Tool().as('lookup').for('Look it up').using(() => Promise.resolve('ran'));
const ID: Record<Lane, string> = { anthropic: 'toolu_1', responses: 'call_1', chat: 'call_1', mistral: 'abcDEF123' };

/** The body with these arguments: as an object, or as a JSON string. */
const fill = (body: JsonObject, args: string): string => JSON.stringify(body).replaceAll('"@object"', args).replaceAll('"@text"', JSON.stringify(args));

function whole(lane: Lane, args: string): string {
  const id = ID[lane];
  if (lane === 'anthropic') return fill({ id: 'msg_1', model: 'm', content: [{ type: 'tool_use', id, name: 'lookup', input: '@object' }, { type: 'text', text: 'done' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } }, args);
  if (lane === 'responses') return fill({ id: 'r', model: 'm', status: 'completed', output: [{ type: 'function_call', id: 'fc_1', call_id: id, name: 'lookup', arguments: '@text', status: 'completed' }, { type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'done' }] }], usage: { input_tokens: 1, output_tokens: 1 } }, args);
  return fill({ id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: null, tool_calls: [{ id, type: 'function', function: { name: 'lookup', arguments: '@text' } }] }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } }, args);
}

function streamed(lane: Lane, args: string): string {
  const id = ID[lane];
  const typed = (events: JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${fill(event, args)}\n\n`).join('');
  if (lane === 'anthropic') return typed([{ type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id, name: 'lookup', input: {} } }, { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '@text' } }, { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' }]);
  if (lane === 'responses') return typed([{ type: 'response.created', response: { model: 'm' } },
    { type: 'response.output_item.done', output_index: 0, item: { type: 'function_call', id: 'fc_1', call_id: id, name: 'lookup', arguments: '@text' } },
    { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } }]);
  const chunk = (delta: JsonObject, finish: string | null = null): string => `data: ${fill({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] }, args)}\n\n`;
  return `${chunk({ role: 'assistant', tool_calls: [{ index: 0, id, type: 'function', function: { name: 'lookup', arguments: '@text' } }] })}${chunk({}, 'tool_calls')}data: [DONE]\n\n`;
}

/** What the app sees: the refusal's code, and what the tool received for each call given. */
async function outcome(lane: Lane, way: typeof WAYS[number], args: string, rawBody?: string): Promise<{ code: string | null; received: string[] }> {
  const body = whole(lane, args);
  const transport: HttpTransport = () => Promise.resolve({ status: 200, headers: {}, body: JSON.parse(body) as JsonObject, rawBody: rawBody ?? body });
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield streamed(lane, args); })() });
  const options = { apiKey: 'k', transport, streamTransport };
  const pending = (lane === 'chat'
    ? Prism.text().using('openai', 'm', { ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' })
    : Prism.text().using(lane === 'responses' ? 'openai' : lane, 'm', options)).withTools([TOOL]).withPrompt('q');
  const received: string[] = [];
  const run = (call: ToolCall): void => { received.push(decimal(call.parsedArguments())); };
  if (way === 'streamed') {
    let code: string | null = null;
    const calls: ToolCall[] = [];
    for await (const event of pending.asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ToolCallEvent) calls.push(event.toolCall);
      if (event instanceof ErrorEvent) code = event.code;
    }
    calls.forEach(run);
    return { code, received };
  }
  try {
    (await pending.asText()).toolCalls.forEach(run);
    return { code: null, received };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, received };
  }
}

interface Row { name: string; arguments: string; refused?: boolean; value?: string }
const ROWS = (JSON.parse(readFileSync(new URL('./fixtures/exact-numbers.json', import.meta.url), 'utf8')) as { rows: Row[] }).rows;
const NOT_EXACT = ROWS.filter((row) => row.refused === true).map((row): [string, string] => [row.name, row.arguments]);
const EXACT = ROWS.filter((row) => row.refused !== true).map((row): [string, string, string] => [row.name, row.arguments, row.value!]);
/** The number a tool received, as an exact decimal. */
const decimal = (args: JsonObject): string => (Number.isInteger(args.n) ? BigInt(args.n as number).toString() : JSON.stringify(args.n));

describe.each(LANES.flatMap((lane) => WAYS.map((way) => [lane, way] as const)))('%s, %s: whole numbers in a received call', (lane, way) => {
  it.each(NOT_EXACT)('%s: refused, and no tool receives anything', async (_label, args) => {
    expect(await outcome(lane, way, args)).toEqual({ code: 'unsafe_integer', received: [] });
  });

  it.each(EXACT)('%s: the tool receives it as written', async (_label, args, expected) => {
    expect(await outcome(lane, way, args)).toEqual({ code: null, received: [expected] });
  });
});

// A custom transport that hands over the body without its text: the numbers as
// written are gone, so one that may have been another number is refused.
it.each([
  ['2^53', '{"n":9007199254740992}', { code: 'unsafe_integer', received: [] }],
  ['2^53 - 1', '{"n":9007199254740991}', { code: null, received: ['9007199254740991'] }],
])('anthropic, whole, no text of the reply: %s', async (_label, args, expected) => {
  expect(await outcome('anthropic', 'whole', args, '')).toEqual(expected);
});

describe('a stored call', () => {
  const stored = (args: unknown): ToolCall => ToolCall.fromObject({ id: 'call_1', name: 'lookup', arguments: args } as JsonObject);
  const read = (args: unknown): string => {
    try {
      return decimal(stored(args).parsedArguments());
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      return error.code;
    }
  };

  it.each(NOT_EXACT)('%s: its arguments are refused, and stay stored as written', (_label, args) => {
    expect(read(args)).toBe('unsafe_integer');
    expect(stored(args).toObject().arguments).toBe(args);
  });

  it.each(EXACT)('%s: its arguments are read as written', (_label, args, expected) => {
    expect(read(args)).toBe(expected);
  });

  it('one that holds only the value read earlier is given as it is', () => {
    expect(read({ n: 9007199254740992 })).toBe('9007199254740992');
  });
});
