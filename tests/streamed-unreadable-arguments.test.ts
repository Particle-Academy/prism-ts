import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// A streamed call whose arguments are not valid JSON reaches the app with the
// text as it came, and cannot be read, so the app runs no tool. The call is
// sent back, with {}, beside the app's answer to it, whatever that says. An
// answer to another call is no answer to it.
//
// The test plays the app: core runs no tool and sends no request of its own.
// Assertions read only the handler's count, the call the stream gave, its
// stored record, whether the call read back from it can be read, the refusal
// code and the bytes of the next request.

type Route = 'chat' | 'mistral' | 'responses' | 'anthropic';
const ROUTES: Route[] = ['chat', 'mistral', 'responses', 'anthropic'];
const PUBLISHED = 'Tool call arguments for tool mail are not valid JSON';

const sse = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');

/** The readable call that follows call_a where a stream has two. */
const OTHER = '{"to":"b"}';

/** One call, call_a of the tool mail, its arguments in pieces, then the finish; `two` adds call_b of the same tool, which can be read. */
function streamOf(route: Route, pieces: readonly string[], two: boolean): string {
  if (route === 'anthropic') {
    return sse([
      { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'call_a', name: 'mail', input: {} } },
      ...pieces.map((part) => ({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: part } })),
      { type: 'content_block_stop', index: 0 },
      ...(two ? [
        { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'call_b', name: 'mail', input: {} } },
        { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: OTHER } },
        { type: 'content_block_stop', index: 1 },
      ] : []),
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ]);
  }
  if (route === 'responses') {
    const item: JsonObject = { type: 'function_call', id: 'fc_a', call_id: 'call_a', name: 'mail' };
    return sse([
      { type: 'response.created', response: { id: 'r', model: 'm' } },
      { type: 'response.output_item.added', output_index: 0, item: { ...item, arguments: '' } },
      ...pieces.map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: 0, item_id: 'fc_a', delta })),
      { type: 'response.output_item.done', output_index: 0, item_id: 'fc_a', item: { ...item, arguments: pieces.join('') } },
      ...(two ? [{ type: 'response.output_item.done', output_index: 1, item_id: 'fc_b', item: { type: 'function_call', id: 'fc_b', call_id: 'call_b', name: 'mail', arguments: OTHER } }] : []),
      { type: 'response.completed', response: { status: 'completed', usage: { input_tokens: 1, output_tokens: 1 } } },
    ]);
  }
  const chunk = (delta: JsonObject, finish: string | null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  return `${sse([
    ...pieces.map((part, at) => chunk({ tool_calls: [{ index: 0, ...(at === 0 ? { id: 'call_a', type: 'function' } : {}), function: { ...(at === 0 ? { name: 'mail' } : {}), arguments: part } }] }, null)),
    ...(two ? [chunk({ tool_calls: [{ index: 1, id: 'call_b', type: 'function', function: { name: 'mail', arguments: OTHER } }] }, null)] : []),
    chunk({}, 'tool_calls'),
  ])}data: [DONE]\n\n`;
}

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

const using = (route: Route, options: Record<string, unknown>): [string, Record<string, unknown>] => (route === 'chat'
  ? ['openai', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', ...options }]
  : [route === 'responses' ? 'openai' : route, { apiKey: 'k', ...options }]);

/** The calls (id, name, arguments) and results (id, content) a request carries. */
function carried(route: Route, body: JsonObject): { calls: unknown[]; results: unknown[] } {
  if (route === 'responses') {
    const items = body.input as JsonObject[];
    return {
      calls: items.filter((item) => item.type === 'function_call').map((item) => [item.call_id, item.name, item.arguments]),
      results: items.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output]),
    };
  }
  const messages = body.messages as JsonObject[];
  if (route === 'anthropic') {
    const blocks = messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : []));
    return {
      calls: blocks.filter((block) => block.type === 'tool_use').map((block) => [block.id, block.name, JSON.stringify(block.input)]),
      results: blocks.filter((block) => block.type === 'tool_result').map((block) => [block.tool_use_id, block.content]),
    };
  }
  return {
    calls: messages.flatMap((message) => (message.tool_calls ?? []) as JsonObject[]).map((call) => [call.id, (call.function as JsonObject).name, (call.function as JsonObject).arguments]),
    results: messages.filter((message) => message.role === 'tool').map((message) => [message.tool_call_id, message.content]),
  };
}

/**
 * The app: takes the stream's calls, runs what it can read, answers the rest
 * with `answer`, stores the turn, and sends the conversation on. With `only`,
 * the stream has call_b too, and the app runs nothing and answers that one
 * call, with `answer`.
 */
async function app(route: Route, pieces: readonly string[], answer: string, only?: string): Promise<{ runs: number; errors: string[]; inMemory: unknown[]; record: unknown[]; reloaded: boolean[]; code: string | null; sent: unknown[] }> {
  let runs = 0;
  const tool = new Tool().as('mail').for('d').withStringParameter('to', 'p').using(() => { runs += 1; return 'ran'; });
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield streamOf(route, pieces, only !== undefined); })() });
  const [provider, live] = using(route, { streamTransport });
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  for await (const event of Prism.text().using(provider, 'm', live).withPrompt('q').withTools([tool]).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) errors.push(event.code);
  }

  const results: ToolResult[] = [];
  for (const call of calls) {
    if (only !== undefined) {
      if (call.id === only) results.push(new ToolResult(call.id, call.name, {}, answer));
      continue;
    }
    let args: JsonObject | null = null;
    try { args = call.parsedArguments(); } catch (error) { if (!(error instanceof PrismError) || error.code !== 'malformed_tool_call_arguments') throw error; }
    results.push(new ToolResult(call.id, call.name, {}, args === null ? answer : await tool.handle(args)));
  }

  const stored = JSON.parse(JSON.stringify(new AssistantMessage('', calls).toObject())) as JsonObject;
  const kept = AssistantMessage.fromObject(stored);
  const bodies: JsonObject[] = [];
  const transport: HttpTransport = (request) => { bodies.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body: reply(route), rawBody: JSON.stringify(reply(route)) }); };
  let code: string | null = null;
  try {
    await Prism.text().using(provider, 'm', using(route, { transport })[1]).withTools([tool]).withMessages([new UserMessage('q'), kept, new ToolResultMessage(results), new UserMessage('next')]).asText();
  } catch (error) {
    code = error instanceof PrismError ? error.code : `raw:${String(error)}`;
  }

  return {
    runs,
    errors,
    inMemory: calls.map((call) => call.arguments),
    record: (stored.tool_calls as JsonObject[]).map((call) => [call.arguments, call.arguments_malformed ?? false]),
    reloaded: kept.toolCalls.map((call) => call.hasMalformedArguments()),
    code,
    sent: bodies.map((body) => carried(route, body)),
  };
}

describe.each(ROUTES)('%s: a streamed call whose arguments are not valid JSON', (route) => {
  it('answered with the published text: nothing runs, and it is sent back with {} beside that one answer', async () => {
    expect(await app(route, ['{"t', 'o":'], PUBLISHED)).toEqual({
      runs: 0, errors: [], inMemory: ['{"to":'], record: [[']', true]], reloaded: [true], code: null,
      sent: [{ calls: [['call_a', 'mail', '{}']], results: [['call_a', PUBLISHED]] }],
    });
  });

  it('answered with another text: nothing runs, and it is sent back with {} beside that one answer', async () => {
    expect(await app(route, ['{"t', 'o":'], 'sent')).toEqual({
      runs: 0, errors: [], inMemory: ['{"to":'], record: [[']', true]], reloaded: [true], code: null,
      sent: [{ calls: [['call_a', 'mail', '{}']], results: [['call_a', 'sent']] }],
    });
  });

  it('the published text answers another call of the same tool only: nothing is sent', async () => {
    expect(await app(route, ['{"t', 'o":'], PUBLISHED, 'call_b')).toEqual({
      runs: 0, errors: [], inMemory: ['{"to":', OTHER], record: [[']', true], [OTHER, false]], reloaded: [true, false], code: 'malformed_tool_call_arguments', sent: [],
    });
  });

  it('control: valid arguments in the same pieces: the tool runs once, and the call is sent back with them', async () => {
    expect(await app(route, ['{"t', 'o":"a"}'], PUBLISHED)).toEqual({
      runs: 1, errors: [], inMemory: ['{"to":"a"}'], record: [['{"to":"a"}', false]], reloaded: [false], code: null,
      sent: [{ calls: [['call_a', 'mail', '{"to":"a"}']], results: [['call_a', 'ran']] }],
    });
  });
});
