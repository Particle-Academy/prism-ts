import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent } from '../src/index.js';

// A tool call whose arguments cannot be read is sent back with {} beside its
// answer, and the answer goes as it is: one of the arguments-error texts Prism
// packages have written, or any other text.
//
// Each text answers a call that came on a stream just now (live), and one read
// back from its stored record (stored). Beside each text stand four that are
// not in the table. The texts are spelled here, not read from the code under
// test. Assertions read only whether the call can be read, the refusal code
// and the bytes of the next request.

type Route = 'chat' | 'mistral' | 'responses' | 'anthropic';
const ROUTES: Route[] = ['chat', 'mistral', 'responses', 'anthropic'];
const PIECES = ['{"t', 'o":'];

/** `more` and `less`: the text with one character added or taken away, chosen so that it is not another text of the table. */
interface Entry { before: string; after: string; more: string; less: 'first' | 'last' }
const ENTRIES: Record<number, Entry> = {
  1: { before: 'Tool call arguments for tool ', after: ' are not valid JSON', more: '!', less: 'last' },
  2: { before: 'Tool call arguments for tool ', after: ' are not a JSON object', more: '!', less: 'last' },
  3: { before: 'Not run: the arguments for ', after: ' are not a JSON object.', more: '.', less: 'last' },
  4: { before: 'Tool call arguments for tool ', after: ' are not valid JSON.', more: '.', less: 'first' },
  5: { before: 'Tool call arguments for tool ', after: ' are not a JSON object.', more: '.', less: 'first' },
  6: { before: 'The tool failed: Tool call arguments for tool ', after: ' are not valid JSON.', more: '.', less: 'last' },
  7: { before: 'The tool failed: Tool call arguments for tool ', after: ' are not a JSON object.', more: '.', less: 'last' },
};
const textOf = ({ before, after }: Entry, name = 'mail'): string => `${before}${name}${after}`;
const NOT_IN_TABLE: Record<string, (entry: Entry) => string> = {
  'another ending': ({ before }) => `${before}mail could not be read.`,
  'another tool\'s name': (entry) => textOf(entry, 'post'),
  'one character more': (entry) => `${textOf(entry)}${entry.more}`,
  'one character less': (entry) => (entry.less === 'first' ? textOf(entry).slice(1) : textOf(entry).slice(0, -1)),
};

const sse = (events: readonly JsonObject[]): string => events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');

function streamOf(route: Route): string {
  if (route === 'anthropic') {
    return sse([
      { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
      { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: 'call_a', name: 'mail', input: {} } },
      ...PIECES.map((part) => ({ type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: part } })),
      { type: 'content_block_stop', index: 0 },
      { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 1 } },
      { type: 'message_stop' },
    ]);
  }
  if (route === 'responses') {
    const item: JsonObject = { type: 'function_call', id: 'fc_a', call_id: 'call_a', name: 'mail' };
    const finished: JsonObject = { ...item, status: 'completed', arguments: PIECES.join('') };
    return sse([
      { type: 'response.created', response: { id: 'r', model: 'm' } },
      { type: 'response.output_item.added', output_index: 0, item: { ...item, arguments: '' } },
      ...PIECES.map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: 0, item_id: 'fc_a', delta })),
      { type: 'response.output_item.done', output_index: 0, item: finished },
      { type: 'response.completed', response: { id: 'r', status: 'completed', output: [finished], usage: { input_tokens: 1, output_tokens: 1 } } },
    ]);
  }
  const chunk = (delta: JsonObject, finish: string | null): JsonObject => ({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] });
  return `${sse([
    ...PIECES.map((part, at) => chunk({ tool_calls: [{ index: 0, ...(at === 0 ? { id: 'call_a', type: 'function' } : {}), function: { ...(at === 0 ? { name: 'mail' } : {}), arguments: part } }] }, null)),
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

/** The calls' arguments and the results' contents a request carries, as text. */
function carried(route: Route, body: JsonObject): [unknown[], unknown[]] {
  if (route === 'responses') {
    const items = body.input as JsonObject[];
    return [items.filter((item) => item.type === 'function_call').map((item) => item.arguments), items.filter((item) => item.type === 'function_call_output').map((item) => item.output)];
  }
  const messages = body.messages as JsonObject[];
  if (route === 'anthropic') {
    const blocks = messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : []));
    return [blocks.filter((block) => block.type === 'tool_use').map((block) => JSON.stringify(block.input)), blocks.filter((block) => block.type === 'tool_result').map((block) => block.content)];
  }
  return [messages.flatMap((message) => (message.tool_calls ?? []) as JsonObject[]).map((call) => (call.function as JsonObject).arguments), messages.filter((message) => message.role === 'tool').map((message) => message.content)];
}

/** The app: takes the stream's call, stores it when `stored`, answers it with `answer`, and sends the conversation on. */
async function app(route: Route, stored: boolean, answer: string): Promise<{ unreadable: boolean[]; code: string | null; sent: unknown[] }> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield streamOf(route); })() });
  const [provider, live] = using(route, { streamTransport });
  let calls: ToolCall[] = [];
  for await (const event of Prism.text().using(provider, 'm', live).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) throw new Error(`the stream failed: ${event.code}`);
  }
  if (stored) calls = calls.map((call) => ToolCall.fromObject(JSON.parse(JSON.stringify(call.toObject())) as JsonObject));

  const sent: unknown[] = [];
  const transport: HttpTransport = (request) => { sent.push(carried(route, JSON.parse(String(request.body)) as JsonObject)); return Promise.resolve({ status: 200, headers: {}, body: reply(route), rawBody: JSON.stringify(reply(route)) }); };
  let code: string | null = null;
  try {
    await Prism.text().using(provider, 'm', using(route, { transport })[1]).withMessages([
      new UserMessage('q'), new AssistantMessage('', calls),
      new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, answer, call.resultId))), new UserMessage('next'),
    ]).asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }

  return { unreadable: calls.map((call) => call.hasMalformedArguments()), code, sent };
}

describe.each(ROUTES)('%s: the answer to a call whose arguments cannot be read', (route) => {
  describe.each([['live', false], ['stored', true]] as const)('%s', (_way, stored) => {
    it.each(Object.entries(ENTRIES))('text %s: the call is sent with {} beside it', async (_number, entry) => {
      expect(await app(route, stored, textOf(entry))).toEqual({ unreadable: [true], code: null, sent: [[['{}'], [textOf(entry)]]] });
    });

    const others = Object.entries(ENTRIES).filter(([number]) => Number(number) > 3).flatMap(([number, entry]) => Object.entries(NOT_IN_TABLE).map(([label, change]): [string, string, string] => [number, label, change(entry)]));
    it.each(others)('text %s with %s: the call is sent with {} beside it', async (_number, _label, answer) => {
      expect(await app(route, stored, answer)).toEqual({ unreadable: [true], code: null, sent: [[['{}'], [answer]]] });
    });
  });
});
