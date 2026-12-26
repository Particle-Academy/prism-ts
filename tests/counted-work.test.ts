import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';
import { countSteps, watched, type Counted } from './support/count-steps.js';

// The work a long stream and a long stored conversation cost, counted in steps
// and not in seconds: twice the length costs about twice the steps. Work that
// compares every call or turn with every other one costs four times as many.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const LENGTH = 200;
const MOST = 2.5;
const USAGE = { input_tokens: 1, output_tokens: 1 };
const CHAT_USAGE = { prompt_tokens: 1, completion_tokens: 1 };
const many = <T>(n: number, make: (i: number) => T): T[] => Array.from({ length: n }, (_, i) => make(i));

const using = (lane: Lane, options: Record<string, unknown>): [string, Record<string, unknown>] => (lane === 'chat'
  ? ['openai', { apiKey: 'k', ...options, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
  : [lane === 'responses' ? 'openai' : lane, { apiKey: 'k', ...options }]);

/** The steps a stream costs, and the calls it gives. */
async function stream(lane: Lane, events: JsonObject[]): Promise<Counted & { calls: number }> {
  const text = events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + (lane === 'chat' || lane === 'mistral' ? 'data: [DONE]\n\n' : '');
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield text; })() });
  const [provider, options] = using(lane, { streamTransport });
  let calls = 0;
  const counted = await countSteps(async () => {
    for await (const event of Prism.text().using(provider, 'm', options).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) if (event instanceof ToolCallEvent) calls += 1;
  });
  return { ...counted, calls };
}

/** The steps it costs to send a conversation, and the results that were sent. */
async function send(lane: Lane, messages: Message[], prepare: (all: Message[]) => Message[] = (all) => all): Promise<Counted & { results: number }> {
  const body: JsonObject = lane === 'anthropic' ? { id: 'm', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: USAGE }
    : lane === 'responses' ? { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: USAGE }
      : { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: CHAT_USAGE };
  let sent = '';
  const transport: HttpTransport = (request) => { sent = String(request.body); return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const [provider, options] = using(lane, { transport });
  const ready = prepare(messages.map(watched));
  const counted = await countSteps(async () => { await Prism.text().using(provider, 'm', options).withMessages(ready).asText(); });
  return { ...counted, results: sent.split('no stored result').length - 1 + sent.split('"done"').length - 1 };
}

const item = (i: number): JsonObject => ({ type: 'function_call', id: `fc_${i}`, call_id: `call_${i}`, name: 'pay', arguments: '{}', status: 'completed' });
const chunk = (tool_calls: JsonObject[]): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta: { tool_calls }, finish_reason: null }] });
const piece = (i: number): JsonObject => ({ index: i, id: `call_${i}`, type: 'function', function: { name: 'pay', arguments: '{}' } });
const chatEnd: JsonObject = { id: 'c', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }], usage: CHAT_USAGE };
const pieces = (n: number): string[] => ['{"a":"', ...many(n, () => 'xxxx'), '"}'];
const claude = (events: JsonObject[]): JsonObject[] => [{ type: 'message_start', message: { id: 'm', model: 'm', usage: USAGE } }, ...events, { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } }, { type: 'message_stop' }];
const block = (index: number, inputs: string[]): JsonObject[] => [
  { type: 'content_block_start', index, content_block: { type: 'tool_use', id: `toolu_${index}`, name: 'pay', input: {} } },
  ...inputs.map((partial_json) => ({ type: 'content_block_delta', index, delta: { type: 'input_json_delta', partial_json } })),
  { type: 'content_block_stop', index },
];

const STREAMS: [string, Lane, (n: number) => JsonObject[], (n: number) => number][] = [
  ['many calls', 'anthropic', (n) => claude(many(n, (i) => block(i, ['{}'])).flat()), (n) => n],
  ['many pieces of one call', 'anthropic', (n) => claude(block(0, pieces(n))), () => 1],
  ['many calls, opened, finished and told again at the end', 'responses', (n) => [
    ...many(n, (i) => ({ type: 'response.output_item.added', output_index: i, item: { ...item(i), arguments: '', status: 'in_progress' } })),
    ...many(n, (i) => ({ type: 'response.output_item.done', output_index: i, item: item(i) })),
    { type: 'response.completed', response: { status: 'completed', output: many(n, item), usage: USAGE } },
  ], (n) => n],
  ['many calls at one place in the output', 'responses', (n) => [...many(n, (i) => ({ type: 'response.output_item.done', output_index: 0, item: item(i) })), { type: 'response.completed', response: { status: 'completed', usage: USAGE } }], (n) => n],
  ...([['equal calls', () => '{}'], ['calls, each with its own arguments', (i: number) => JSON.stringify({ to: i })]] as [string, (i: number) => string][]).map(([label, args]): [string, Lane, (n: number) => JsonObject[], (n: number) => number] => [
    `many ${label}, listed under other ids at the end`, 'responses', (n) => [
      ...many(n, (i) => ({ type: 'response.output_item.done', output_index: i, item: { ...item(i), arguments: args(i) } })),
      { type: 'response.completed', response: { status: 'completed', output: many(n, (i) => ({ ...item(i), id: `other_${i}`, call_id: `another_${i}`, arguments: args(i) })), usage: USAGE } },
    ], (n) => n]),
  ['many equal calls, each opened under one pair of ids and finished under another', 'responses', (n) => [
    ...many(n, (i) => ({ type: 'response.output_item.added', output_index: i, item: { ...item(i), arguments: '', status: 'in_progress' } })),
    ...many(n, (i) => ({ type: 'response.function_call_arguments.done', output_index: i, item_id: `fc_${i}`, arguments: '{}' })),
    ...many(n, (i) => ({ type: 'response.output_item.done', output_index: i, item: { ...item(i), id: `other_${i}`, call_id: `another_${i}` } })),
    { type: 'response.completed', response: { status: 'completed', usage: USAGE } },
  ], (n) => n],
  ...(['chat', 'mistral'] as const).flatMap((lane): [string, Lane, (n: number) => JsonObject[], (n: number) => number][] => [
    ['many calls, a chunk for each', lane, (n) => [...many(n, (i) => chunk([piece(i)])), chatEnd], (n) => n],
    ['many pieces of one call', lane, (n) => [chunk([{ ...piece(0), function: { name: 'pay', arguments: '' } }]), ...pieces(n).map((text) => chunk([{ index: 0, function: { arguments: text } }])), chatEnd], () => 1],
  ]),
];

describe('twice as long a stream costs about twice the steps', () => {
  it.each(STREAMS)('%s, %s', async (_label, lane, made, calls) => {
    const [once, twice] = [await stream(lane, made(LENGTH)), await stream(lane, made(2 * LENGTH))];
    expect([once.calls, twice.calls]).toEqual([calls(LENGTH), calls(2 * LENGTH)]);
    expect(once.steps).toBeGreaterThan(LENGTH);
    expect(twice.steps / once.steps).toBeLessThanOrEqual(MOST);
    expect(twice.characters / once.characters).toBeLessThanOrEqual(MOST);
  });
});

describe('twice as long a conversation costs about twice the steps', () => {
  const steps = (n: number): Message[] => [new UserMessage('q'), ...many(n, (i): Message[] => [
    new AssistantMessage('', [new ToolCall(`call${i}`, 'pay', {})], {}, [{ approval_id: `a${i}`, tool_call_id: `call${i}` }]),
    new ToolResultMessage([], [{ approval_id: `a${i}`, approved: true }]),
    new UserMessage('go on'),
  ]).flat()];
  const turns = (n: number): Message[] => [new UserMessage('q'), ...many(n, (i) => new AssistantMessage('', [new ToolCall(`call${i}`, 'pay', {})])), new ToolResultMessage(many(n, (i) => new ToolResult(`call${i}`, 'pay', {}, 'done'))), new UserMessage('go on')];
  // Every other call has no name and no arguments, and is left out with its result.
  const mixed = (n: number): Message[] => [new UserMessage('q'), new AssistantMessage('said', many(n, (i) => [new ToolCall(`call${i}`, 'pay', {}), new ToolCall(`none${i}`, '', '')]).flat()), new ToolResultMessage(many(n, (i) => [new ToolResult(`call${i}`, 'pay', {}, 'done'), new ToolResult(`none${i}`, '', {}, 'no such tool')]).flat()), new UserMessage('go on')];

  it.each([...LANES.map((lane) => ['many steps, one approved call in each', lane, steps] as const), ...LANES.map((lane) => ['many calls in one step, as many left out', lane, mixed] as const), ['many assistant turns in a row, then all results', 'anthropic', turns] as const])('%s, %s', async (_label, lane, made) => {
    const [once, twice] = [await send(lane, made(LENGTH)), await send(lane, made(2 * LENGTH))];
    expect([once.results, twice.results]).toEqual([LENGTH, 2 * LENGTH]);
    expect(once.steps).toBeGreaterThan(LENGTH);
    expect(twice.steps / once.steps).toBeLessThanOrEqual(MOST);
    expect(twice.characters / once.characters).toBeLessThanOrEqual(MOST);
  });

  // The fault: the first look at a turn's calls walks the whole conversation once.
  const slowed = (all: Message[]): Message[] => {
    for (const message of all) {
      if (message.type !== 'assistant') continue;
      const own = message.toolCalls;
      let looked = false;
      Object.defineProperty(message, 'toolCalls', { enumerable: true, configurable: true, get() { if (!looked) { looked = true; all.find(() => false); } return own; } });
    }
    return all;
  };

  it.each(LANES)('control, %s: the same send with one walk over the conversation for each turn is over the limit, in its steps alone', async (lane) => {
    const [once, twice] = [await send(lane, steps(LENGTH), slowed), await send(lane, steps(2 * LENGTH), slowed)];
    expect([once.results, twice.results]).toEqual([LENGTH, 2 * LENGTH]);
    expect(twice.steps / once.steps).toBeGreaterThan(MOST);
    expect(twice.characters / once.characters).toBeLessThanOrEqual(MOST);
  });
});

describe('the counter sees work that grows with the square', () => {
  const list = (n: number): Message[] => many(n, () => watched(new AssistantMessage('')));

  it.each<[string, (all: Message[]) => void]>([
    ['the rest of the list copied and searched for each entry', (all) => { for (const index of all.keys()) all.slice(index + 1).find((message) => message.type !== 'assistant'); }],
    ['a walk over the rest of the list from each entry', (all) => { for (const index of all.keys()) for (let next = index + 1; next < all.length && all[next]!.type === 'assistant'; next += 1); }],
  ])('%s', async (_label, walk) => {
    const [once, twice] = [await countSteps(() => { walk(list(LENGTH)); }), await countSteps(() => { walk(list(2 * LENGTH)); })];
    expect(twice.steps / once.steps).toBeGreaterThan(3.5);
  });
});
