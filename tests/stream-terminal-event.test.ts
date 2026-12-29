import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, PrismError, StreamEndEvent, TextDeltaEvent, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, StreamEvent } from '../src/index.js';

// A stream ends at its format's terminal event: message_stop on Anthropic,
// response.completed on OpenAI Responses, the finish reason on Chat Completions
// and Mistral. Calls are released there and never fewer; nothing after it
// changes them. A stream that fails before it, or never reaches it, releases
// no call and reports one error. On Anthropic exactly one end follows it, last
// (finish reason error, usage null, marked usage_missing); on OpenAI
// Responses, Chat Completions and Mistral no end follows it.
//
// On Chat Completions and Mistral the end, with usage, comes when the stream
// closes ([DONE] or the end of the body): a usage chunk may follow the finish
// reason. A failure after the finish reason is not an error: the end comes
// with the calls, usage unknown (null) and marked usage_missing.
//
// Assertions read only the events a stream yields, the end event as
// serialised, and whether the stream ended.

type Tail = { then?: 'hang' | Error; raw?: string };

const transport = (body: string, tail: Tail = {}): HttpStreamTransport => () => Promise.resolve({
  status: 200,
  headers: {},
  chunks: (async function* () {
    yield body + (tail.raw ?? '');
    if (tail.then === 'hang') await new Promise<never>(() => { /* held open */ });
    if (tail.then instanceof Error) throw tail.then;
  })(),
});

const data = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
const named = (events: readonly JsonObject[]): string => events.map((event) => `event: ${String(event.type)}\ndata: ${JSON.stringify(event)}\n\n`).join('');

function render(event: StreamEvent): string | null {
  if (event instanceof ToolCallEvent) return `call:${event.toolCall.id}`;
  if (event instanceof ErrorEvent) return 'error';
  if (event instanceof TextDeltaEvent) return `delta:${event.delta}`;
  if (event instanceof StreamEndEvent) {
    const wire = event.toObject();
    const usage = wire.usage as JsonObject | null;
    if ('usage_missing' in wire && wire.usage_missing !== true) return 'end:bad-marker';
    return `end:${wire.finish_reason === 'error' ? 'error:' : ''}${usage === null ? 'null' : `${String(usage.prompt_tokens)}/${String(usage.completion_tokens)}`}${wire.usage_missing === true ? ':usage_missing' : ''}`;
  }
  return null;
}

// A transport failure is rethrown, as before, after an error event when usage
// up to it is known: either way the consumer learns of the failure.
const FAILED_THEN_END = { events: ['error', 'end:error:null:usage_missing'], ended: true };
const FAILED = { events: ['error'], ended: true };
const FAILED_IN_TRANSPORT = { ended: true, events: expect.toSatisfy((events: string[]) => events.at(-1) === 'threw' && events.every((name) => name === 'error' || name === 'threw') && events.filter((name) => name === 'error').length <= 1) };

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';

/** The rendered events, and whether the stream ended within a bounded wait. */
async function run(lane: Lane, t: HttpStreamTransport, waitMs = 1500): Promise<{ events: string[]; ended: boolean }> {
  const events: string[] = [];
  const provider = lane === 'responses' || lane === 'chat' ? 'openai' : lane;
  const options = lane === 'chat'
    ? { apiKey: 'k', streamTransport: t, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' as const }
    : { apiKey: 'k', streamTransport: t };
  const drain = (async () => {
    try {
      for await (const event of Prism.text().using(provider, 'm', options).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
        const shown = render(event);
        if (shown !== null) events.push(shown);
      }
    } catch {
      events.push('threw');
    }
    return true;
  })();
  const ended = await Promise.race([drain, new Promise<false>((resolve) => { setTimeout(() => resolve(false), waitMs); })]);
  return { events: [...events], ended };
}

describe('anthropic: the stream ends at message_stop', () => {
  const start: JsonObject = { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } };
  const toolUse: JsonObject[] = [
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'toolu_a', name: 'lookup', input: {} } },
    { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } },
    { type: 'content_block_stop', index: 0 },
  ];
  const delta: JsonObject = { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } };
  const stop: JsonObject = { type: 'message_stop' };
  const complete = named([start, ...toolUse, delta, stop]);
  const released = ['call:toolu_a', 'end:1/5'];

  it('control: the calls and the end are released at message_stop', async () => {
    expect(await run('anthropic', transport(complete))).toEqual({ events: released, ended: true });
  });

  it('a connection held open after message_stop still delivers the calls and the end, and the stream ends', async () => {
    expect(await run('anthropic', transport(complete, { then: 'hang' }))).toEqual({ events: released, ended: true });
  });

  it('an error event after message_stop is not read', async () => {
    expect(await run('anthropic', transport(complete, { raw: named([{ type: 'error', error: { type: 'overloaded_error', message: 'x' } }]) }))).toEqual({ events: released, ended: true });
  });

  it('a transport failure after message_stop is not read', async () => {
    expect(await run('anthropic', transport(complete, { then: new Error('reset') }))).toEqual({ events: released, ended: true });
  });

  it('invalid JSON after message_stop is not read', async () => {
    expect(await run('anthropic', transport(complete, { raw: 'event: x\ndata: {not json\n\n' }))).toEqual({ events: released, ended: true });
  });

  it('a stream that ends without message_stop is truncated: one error, then one end, no call', async () => {
    expect(await run('anthropic', transport(named([start, ...toolUse, delta])))).toEqual(FAILED_THEN_END);
  });

  it('an error before message_stop: one error, then one end, no call', async () => {
    expect(await run('anthropic', transport(named([start, ...toolUse, { type: 'error', error: { type: 'overloaded_error', message: 'x' } }, delta, stop])))).toEqual(FAILED_THEN_END);
  });

  it('invalid JSON before message_stop: one error, then one end, no call', async () => {
    expect(await run('anthropic', transport(named([start, ...toolUse]), { raw: 'event: x\ndata: {not json\n\n' + named([delta, stop]) }))).toEqual(FAILED_THEN_END);
  });

  it('a transport failure before message_stop: the failure is reported (rethrown as before), with no call', async () => {
    expect(await run('anthropic', transport(named([start, ...toolUse]), { then: new Error('reset') }))).toMatchObject(FAILED_IN_TRANSPORT);
  });

  it('a stream with no event lines and no ping still delivers its calls', async () => {
    expect(await run('anthropic', transport(data([start, ...toolUse, delta, stop])))).toEqual({ events: released, ended: true });
  });
});

describe('openai responses: the stream ends at response.completed', () => {
  const created: JsonObject = { type: 'response.created', response: { model: 'm' } };
  const call: JsonObject = { type: 'response.output_item.done', output_index: 0, item_id: 'fc_1', item: { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' } };
  const completed: JsonObject = { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } };
  const complete = data([created, call, completed]);
  const released = ['call:call_1', 'end:1/1'];

  it('control: the calls and the end are released at response.completed', async () => {
    expect(await run('responses', transport(complete))).toEqual({ events: released, ended: true });
  });

  it('a connection held open after response.completed still delivers the calls and the end, and the stream ends', async () => {
    expect(await run('responses', transport(complete, { then: 'hang' }))).toEqual({ events: released, ended: true });
  });

  it('an error event after response.completed is not read', async () => {
    expect(await run('responses', transport(complete, { raw: data([{ type: 'error', error: { code: 'server_error', message: 'x' } }]) }))).toEqual({ events: released, ended: true });
  });

  it('a transport failure after response.completed is not read', async () => {
    expect(await run('responses', transport(complete, { then: new Error('reset') }))).toEqual({ events: released, ended: true });
  });

  it('invalid JSON after response.completed is not read', async () => {
    expect(await run('responses', transport(complete, { raw: 'data: {not json\n\n' }))).toEqual({ events: released, ended: true });
  });

  it('a stream that ends without response.completed is truncated: one error, no call, no end', async () => {
    expect(await run('responses', transport(data([created, call])))).toEqual(FAILED);
  });

  it('an error before response.completed: one error, no call, no end', async () => {
    expect(await run('responses', transport(data([created, call, { type: 'error', error: { code: 'server_error', message: 'x' } }, completed])))).toEqual(FAILED);
  });

  it('invalid JSON before response.completed: one error, no call, no end', async () => {
    expect(await run('responses', transport(data([created, call]), { raw: 'data: {not json\n\n' + data([completed]) }))).toEqual(FAILED);
  });

  it('a transport failure before response.completed: the failure is reported (rethrown as before), with no call', async () => {
    expect(await run('responses', transport(data([created, call]), { then: new Error('reset') }))).toMatchObject(FAILED_IN_TRANSPORT);
  });

  it('a stream with no response.created and no [DONE] still delivers its calls', async () => {
    expect(await run('responses', transport(data([call, completed])))).toEqual({ events: released, ended: true });
  });
});

describe.each(['chat', 'mistral'] as const)('%s: calls are released at the finish reason; the end, with usage, at close', (lane) => {
  const chunk = (delta: JsonObject, finish: string | null = null, usage?: JsonObject): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }], ...(usage === undefined ? {} : { usage }) });
  const fragments = [
    chunk({ role: 'assistant', tool_calls: [{ index: 0, id: 'call_1', type: 'function', function: { name: 'lookup', arguments: '{"q":' } }] }),
    chunk({ tool_calls: [{ index: 0, function: { arguments: '"a"}' } }] }),
  ];
  const finished = data([...fragments, chunk({}, 'tool_calls')]);
  const usageChunk = data([{ id: 'c', model: 'm', choices: [], usage: { prompt_tokens: 3, completion_tokens: 4 } }]);
  const unknown = ['call:call_1', 'end:null:usage_missing'];

  it('a usage chunk after the finish reason: the calls, then the end with that usage and no marker', async () => {
    expect(await run(lane, transport(finished + usageChunk + 'data: [DONE]\n\n'))).toEqual({ events: ['call:call_1', 'end:3/4'], ended: true });
  });

  it('a second usage chunk after the finish reason: the last one counts, and one end', async () => {
    const second = data([{ id: 'c', model: 'm', choices: [], usage: { prompt_tokens: 5, completion_tokens: 6 } }]);
    expect(await run(lane, transport(finished + usageChunk + second + 'data: [DONE]\n\n'))).toEqual({ events: ['call:call_1', 'end:5/6'], ended: true });
  });

  it('usage on the finishing chunk: the calls, then the end with that usage and no marker', async () => {
    expect(await run(lane, transport(data([...fragments, chunk({}, 'tool_calls', { prompt_tokens: 3, completion_tokens: 4 })]) + 'data: [DONE]\n\n'))).toEqual({ events: ['call:call_1', 'end:3/4'], ended: true });
  });

  it('[DONE] with no usage chunk: the calls, then the end, usage unknown and marked', async () => {
    expect(await run(lane, transport(finished + 'data: [DONE]\n\n'))).toEqual({ events: unknown, ended: true });
  });

  it('a clean close with no [DONE] and no usage chunk: the calls, then the end, usage unknown and marked', async () => {
    expect(await run(lane, transport(finished))).toEqual({ events: unknown, ended: true });
  });

  it('an error chunk after the finish reason is not an error: the calls, then the end, usage unknown and marked', async () => {
    expect(await run(lane, transport(finished + data([{ error: { type: 'server_error', message: 'x' } }])))).toEqual({ events: unknown, ended: true });
  });

  it('a transport failure after the finish reason is not an error: the calls, then the end, usage unknown and marked', async () => {
    expect(await run(lane, transport(finished, { then: new Error('reset') }))).toEqual({ events: unknown, ended: true });
  });

  it('invalid JSON after the finish reason is not an error: the calls, then the end, usage unknown and marked', async () => {
    expect(await run(lane, transport(finished, { raw: 'data: {not json\n\n' }))).toEqual({ events: unknown, ended: true });
  });

  it('content after the finish reason is ignored', async () => {
    expect(await run(lane, transport(finished + data([chunk({ content: 'late', tool_calls: [{ index: 1, id: 'call_2', type: 'function', function: { name: 'lookup', arguments: '{}' } }] }, 'stop')]) + 'data: [DONE]\n\n'))).toEqual({ events: unknown, ended: true });
  });

  it('a connection held open after the finish reason has already delivered the calls; the end waits for the close', async () => {
    expect(await run(lane, transport(finished, { then: 'hang' }), 800)).toEqual({ events: ['call:call_1'], ended: false });
  });

  it('a stream cut before the finish reason is truncated: one error, no call, no end', async () => {
    expect(await run(lane, transport(data(fragments)))).toEqual(FAILED);
  });

  it('an error chunk before the finish reason: one error, no call, no end', async () => {
    expect(await run(lane, transport(data([fragments[0]!, { error: { type: 'server_error', message: 'x' } }, fragments[1]!, chunk({}, 'tool_calls')]) + 'data: [DONE]\n\n'))).toEqual(FAILED);
  });

  it('invalid JSON before the finish reason: one error, no call, no end', async () => {
    expect(await run(lane, transport(data(fragments), { raw: 'data: {not json\n\n' + data([chunk({}, 'tool_calls')]) + 'data: [DONE]\n\n' }))).toEqual(FAILED);
  });

  it('a transport failure before the finish reason: the failure is reported (rethrown as before), with no call', async () => {
    expect(await run(lane, transport(data(fragments), { then: new Error('reset') }))).toMatchObject(FAILED_IN_TRANSPORT);
  });
});

// A server that sends a whole call, and then the whole call again: the text of
// the arguments is one, as for any later piece, and no copy is chosen.
describe.each(['chat', 'mistral'] as const)('%s: a whole call sent twice, in two later chunks', (lane) => {
  const chunk = (delta: JsonObject, finish: string | null = null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  const copy = (args: string): JsonObject => chunk({ tool_calls: [{ index: 0, id: 'call1abcd', type: 'function', function: { name: 'pay', arguments: args } }] });
  const received = async (first: string, second: string): Promise<string[]> => {
    const said: string[] = [];
    const stream = transport(data([chunk({ role: 'assistant' }), copy(first), copy(second), chunk({}, 'tool_calls')]) + 'data: [DONE]\n\n');
    const options = lane === 'chat' ? { apiKey: 'k', streamTransport: stream, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' as const } : { apiKey: 'k', streamTransport: stream };
    for await (const event of Prism.text().using(lane === 'chat' ? 'openai' : 'mistral', 'm', options).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) {
      if (event instanceof ErrorEvent) said.push('error');
      if (event instanceof StreamEndEvent) said.push('end');
      if (!(event instanceof ToolCallEvent)) continue;
      let read: string;
      try {
        read = JSON.stringify(event.toolCall.parsedArguments());
      } catch (error) {
        read = error instanceof PrismError ? error.code : String(error);
      }
      said.push(`${event.toolCall.id} ${event.toolCall.name} ${read}`);
    }
    return said;
  };

  it.each([
    ['equal copies: one call, whose arguments cannot be read', '{"to":"Ann"}', '{"to":"Ann"}', 'malformed_tool_call_arguments'],
    ['other arguments in the second copy: one call, whose arguments cannot be read', '{"to":"Ann"}', '{"to":"Bob"}', 'malformed_tool_call_arguments'],
    ['a first copy with empty arguments: one call, with those of the second', '', '{"to":"Bob"}', '{"to":"Bob"}'],
    ['a second copy with empty arguments: one call, with those of the first', '{"to":"Ann"}', '', '{"to":"Ann"}'],
  ])('%s', async (_label, first, second, read) => {
    expect(await received(first, second)).toEqual([`call1abcd pay ${read}`, 'end']);
  });
});
