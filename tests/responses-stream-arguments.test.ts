import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, StreamEndEvent, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// The Responses API sends a streamed call's arguments in pieces, and then whole:
// in arguments.done, in the finished item, and in the completed response.
//   - Once one non-empty piece came, the joined pieces are the arguments.
//   - A later whole form that is missing, null or '' says nothing.
//   - A later whole form that is the same value in another spelling changes
//     nothing: the app gets the joined pieces.
//   - A later whole form that differs fails the stream: no call is given.
//   - With no piece, the whole form is the arguments, and whole forms agree.
//
// The test plays the app, because core runs no tool: it runs the calls itself,
// or first shows a person the arguments. Assertions read only the stream's
// events, what the person saw, what the tool received, the stored record and
// the bytes of the next request.

const TEXT = '{"to":"Ann","n":1}';
const PIECES = ['{"to":', '"Ann","n":1}'];
const OTHER = '{"to":"Bob","n":1}';

type Form = string | null | undefined;
/** `done`: arguments.done, not sent when absent. `item`: the finished item's arguments, no such member when undefined. `completed`: the same item's in the completed response, as `item` when absent. */
interface Case { pieces: readonly string[]; done?: string; item: Form; completed?: string; given: boolean }

const CASES: Record<string, Case> = {
  'the finished item has no arguments': { pieces: PIECES, item: undefined, given: true },
  'the finished item has null': { pieces: PIECES, item: null, given: true },
  'the finished item has an empty text': { pieces: PIECES, item: '', given: true },
  'the finished item has the same bytes': { pieces: PIECES, item: TEXT, given: true },
  'the finished item has other spacing': { pieces: PIECES, item: '{ "to": "Ann", "n": 1 }', given: true },
  'the finished item has a different value': { pieces: PIECES, item: OTHER, given: false },
  'the finished item has an empty object': { pieces: PIECES, item: '{}', given: false },
  'the finished item has text that is not JSON': { pieces: PIECES, item: '{"to":', given: false },
  'no piece, only a whole form': { pieces: [], item: TEXT, given: true },
  'no piece, and two whole forms differ': { pieces: [], done: TEXT, item: OTHER, given: false },
  'only arguments.done differs': { pieces: PIECES, done: OTHER, item: TEXT, completed: TEXT, given: false },
  'only the finished item differs': { pieces: PIECES, done: TEXT, item: OTHER, completed: TEXT, given: false },
  'only the completed response differs': { pieces: PIECES, done: TEXT, item: TEXT, completed: OTHER, given: false },
};

function streamOf(spec: Case): string {
  const bare: JsonObject = { type: 'function_call', id: 'fc_a', call_id: 'call_a', name: 'mail' };
  const withForm = (form: Form): JsonObject => ({ ...bare, status: 'completed', ...(form === undefined ? {} : { arguments: form }) });
  const events: JsonObject[] = [
    { type: 'response.created', response: { id: 'r', model: 'm', status: 'in_progress', output: [] } },
    { type: 'response.output_item.added', output_index: 0, item: { ...bare, status: 'in_progress', arguments: '' } },
    ...spec.pieces.map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: 0, item_id: 'fc_a', delta })),
    ...(spec.done === undefined ? [] : [{ type: 'response.function_call_arguments.done', output_index: 0, item_id: 'fc_a', arguments: spec.done }]),
    { type: 'response.output_item.done', output_index: 0, item: withForm(spec.item) },
    { type: 'response.completed', response: { id: 'r', status: 'completed', output: [withForm(spec.completed ?? spec.item)], usage: { input_tokens: 1, output_tokens: 1 } } },
  ];
  return events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('');
}

const REPLY: JsonObject = { id: 'r2', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };

interface Outcome { errors: string[]; ended: boolean; given: unknown[]; shown: string[]; received: string[]; stored: unknown[]; sent: unknown[] }

/** The app: reads the stream, runs the calls it can read (`asks`: a person sees the arguments first), stores the turn, and sends the conversation on. A failed stream is not sent on. */
async function app(spec: Case, asks: boolean): Promise<Outcome> {
  const received: string[] = [];
  const tool = new Tool().as('mail').for('d').withStringParameter('to', 'p').withNumberParameter('n', 'p')
    .using((args) => { received.push(JSON.stringify(args)); return 'ran'; });
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield streamOf(spec); })() });
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  let ended = false;
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').withTools([tool]).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof StreamEndEvent) ended = true;
  }

  const shown: string[] = [];
  const results: ToolResult[] = [];
  for (const call of calls) {
    if (call.hasMalformedArguments()) { results.push(new ToolResult(call.id, call.name, {}, `Tool call arguments for tool ${call.name} are not valid JSON`)); continue; }
    const args = call.parsedArguments();
    if (asks) shown.push(JSON.stringify(args));
    results.push(new ToolResult(call.id, call.name, args, await tool.handle(args)));
  }

  const record = JSON.parse(JSON.stringify(new AssistantMessage('', calls).toObject())) as JsonObject;
  const sent: unknown[] = [];
  if (errors.length === 0) {
    const transport: HttpTransport = (request) => {
      const body = JSON.parse(String(request.body)) as JsonObject;
      sent.push((body.input as JsonObject[]).filter((item) => item.type === 'function_call').map((item) => [item.call_id, item.arguments]));
      return Promise.resolve({ status: 200, headers: {}, body: REPLY, rawBody: JSON.stringify(REPLY) });
    };
    await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withTools([tool])
      .withMessages([new UserMessage('q'), AssistantMessage.fromObject(record), new ToolResultMessage(results), new UserMessage('next')]).asText();
  }

  return { errors, ended, given: calls.map((call) => call.arguments), shown, received, stored: ((record.tool_calls ?? []) as JsonObject[]).map((call) => call.arguments), sent };
}

describe.each([['the app runs the call', false], ['a person is asked first', true]] as const)('Responses streams, the arguments of a call: %s', (_way, asks) => {
  it.each(Object.entries(CASES))('%s', async (_name, spec) => {
    expect(await app(spec, asks)).toEqual(spec.given
      ? { errors: [], ended: true, given: [TEXT], shown: asks ? [TEXT] : [], received: [TEXT], stored: [TEXT], sent: [[['call_a', TEXT]]] }
      : { errors: ['stream_decode_error'], ended: false, given: [], shown: [], received: [], stored: [], sent: [] });
  });
});
