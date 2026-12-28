import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, StreamEndEvent, Tool, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject } from '../src/index.js';

// A finished Responses item that arrives again at its place, with identical
// content, is one call: the app gets it once and runs it once. With other
// content the stream does not say what the call was, and gives no call.

const ARGS = '{"to":"Ann"}';
const item = (at: number, over: JsonObject = {}): JsonObject => ({ type: 'function_call', id: `fc_${at}`, call_id: `call_${at}`, name: 'mail', status: 'completed', arguments: ARGS, ...over });
const opened = (at: number): JsonObject => ({ type: 'response.output_item.added', output_index: at, item: item(at, { status: 'in_progress', arguments: '' }) });
const pieces = (at: number, ...parts: string[]): JsonObject[] => parts.map((delta) => ({ type: 'response.function_call_arguments.delta', output_index: at, item_id: `fc_${at}`, delta }));
const whole = (at: number): JsonObject => ({ type: 'response.function_call_arguments.done', output_index: at, item_id: `fc_${at}`, arguments: ARGS });
const finished = (at: number, over: JsonObject = {}, place = at): JsonObject => ({ type: 'response.output_item.done', output_index: place, item: item(at, over) });
const call = (at: number): JsonObject[] => [opened(at), ...pieces(at, '{"to":', '"Ann"}'), whole(at), finished(at)];

/** An app that runs each call it gets when the stream has ended. */
async function app(events: readonly JsonObject[], output: readonly JsonObject[] = [item(0)]): Promise<JsonObject> {
  const all = [...events, { type: 'response.completed', response: { id: 'r', status: 'completed', output: [...output], usage: { input_tokens: 1, output_tokens: 1 } } }].map((event, sequence_number) => ({ ...event, sequence_number }));
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield all.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const ran: string[] = [];
  const mail = new Tool().as('mail').for('d').withStringParameter('to', 'p').using((args) => { ran.push(JSON.stringify(args)); return 'sent'; });
  const calls: ToolCallEvent[] = [];
  const errors: string[] = [];
  let ended = false;
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withTools([mail]).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) calls.push(event);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof StreamEndEvent) ended = true;
  }
  if (ended) for (const { toolCall } of calls) await mail.handle(toolCall.parsedArguments());
  return { calls: calls.map(({ toolCall }) => [toolCall.id, toolCall.name]), ran, errors, ended };
}

const gives = (...ids: string[]): JsonObject => ({ calls: ids.map((id) => [id, 'mail']), ran: ids.map(() => ARGS), errors: [], ended: true });
const fails = (code: string): JsonObject => ({ calls: [], ran: [], errors: [code], ended: false });

describe('a finished Responses item that arrives twice', () => {
  it.each<[string, JsonObject[]]>([
    ['once', call(0)],
    ['twice', [...call(0), finished(0)]],
    ['three times', [...call(0), finished(0), finished(0)]],
    ['twice, with its whole arguments', [...call(0), whole(0), finished(0)]],
    ['with its opening and pieces, all twice', [...call(0), ...call(0)]],
  ])('is one call: %s', async (_name, events) => {
    expect(await app(events)).toEqual(gives('call_0'));
  });

  it('leaves the calls beside it as they are', async () => {
    expect(await app([...call(0), finished(0), ...call(1)], [item(0), item(1)])).toEqual(gives('call_0', 'call_1'));
  });

  it.each<[string, JsonObject[]]>([
    ['other arguments', [...call(0), finished(0, { arguments: '{"to":"Bob"}' })]],
    ['another name', [...call(0), finished(0, { name: 'pay' })]],
    ['another call_id', [...call(0), finished(0, { call_id: 'call_9' })]],
    ['other pieces, all else twice', [...call(0), opened(0), ...pieces(0, '{"to":"Bob"}'), whole(0), finished(0)]],
    ['pieces cut off, all else twice', [...call(0), opened(0), ...pieces(0, '{"to":'), whole(0), finished(0)]],
  ])('fails the stream when it has %s', async (_name, events) => {
    expect(await app(events)).toEqual(fails('stream_decode_error'));
  });

  it('fails the stream when it is at another place', async () => {
    expect(await app([...call(0), finished(0, {}, 1)])).toEqual(fails('duplicate_tool_call_id'));
  });
});
