import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, StreamEndEvent, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent, ToolCall } from '../src/index.js';

// The shared list of Responses and Anthropic stream cases, the same for every
// core: how a stream gives a call and its arguments, and what an app may run.
//
// The test plays the app, because core runs no tool. `mail` runs at once; for
// `pay` a person sees the arguments first. The app runs calls once the stream
// has ended, stores the turn, and sends the conversation on. Assertions read
// only the stream's events, what the person saw, what the tool received, the
// stored record and the bytes of the next request.

interface Expected { calls?: { call_id: string | null; name: string; text: string; value: unknown; unreadable?: true }[]; fails?: string }
interface Row { name: string; ways: string[]; events: JsonObject[]; expected: Expected }
const LIST = JSON.parse(readFileSync(new URL('./fixtures/responses-stream-cases.json', import.meta.url), 'utf8')) as { rows: Row[]; anthropic_rows: Row[] };

const TOOLS: Record<string, string> = { runs: 'mail', asks: 'pay' };
const CASES = [...LIST.rows.map((row) => ({ provider: 'openai', row })), ...LIST.anthropic_rows.map((row) => ({ provider: 'anthropic', row }))]
  .flatMap(({ provider, row }) => row.ways.map((way) => {
    const tool = TOOLS[way] ?? 'mail';
    const { events, expected } = JSON.parse(JSON.stringify(row).replaceAll('{tool}', tool).replaceAll('{other}', tool === 'mail' ? 'pay' : 'mail')) as Row;
    return { title: `${provider} | ${row.name} | ${way}`, provider, events, expected };
  }));

const REPLIES: Record<string, JsonObject> = {
  openai: { id: 'r2', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_2', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

/** The calls of a request as [name, input]. */
function callsSent(provider: string, body: JsonObject): unknown[] {
  if (provider === 'openai') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call').map((item) => [item.name, JSON.parse(String(item.arguments))]);
  return (body.messages as JsonObject[]).flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])).filter((block) => block.type === 'tool_use').map((block) => [block.name, block.input]);
}

async function app(provider: string, events: readonly JsonObject[], sendOn: boolean) {
  const shown: unknown[] = [];
  const received: unknown[] = [];
  const tools = ['mail', 'pay'].map((name) => new Tool().as(name).for('d').withStringParameter('to', 'p').using((args) => { received.push([name, args]); return 'ran'; }));
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  let ended = false;
  let finish: string | null = null;
  for await (const event of Prism.text().using(provider, 'm', { apiKey: 'k', streamTransport }).withPrompt('q').withTools(tools).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof StreamEndEvent) { ended = true; finish = event.finishReason; }
  }

  const results: ToolResult[] = [];
  for (const call of calls) {
    if (call.hasMalformedArguments()) { results.push(new ToolResult(call.id, call.name, {}, `Tool call arguments for tool ${call.name} are not valid JSON`, call.resultId)); continue; }
    if (call.name === 'pay') shown.push(call.parsedArguments());
    results.push(new ToolResult(call.id, call.name, call.parsedArguments(), await tools.find((tool) => tool.name() === call.name)!.handle(call.parsedArguments()), call.resultId));
  }

  const record = JSON.parse(JSON.stringify(new AssistantMessage('', calls).toObject())) as JsonObject;
  const sent: unknown[] = [];
  let refused: string | null = null;
  if (sendOn && calls.length > 0) {
    const transport: HttpTransport = (request) => {
      sent.push(callsSent(provider, JSON.parse(String(request.body)) as JsonObject));
      return Promise.resolve({ status: 200, headers: {}, body: REPLIES[provider]!, rawBody: JSON.stringify(REPLIES[provider]) });
    };
    try {
      await Prism.text().using(provider, 'm', { apiKey: 'k', transport }).withTools(tools)
        .withMessages([new UserMessage('q'), AssistantMessage.fromObject(record), new ToolResultMessage(results), new UserMessage('next')]).asText();
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      refused = error.code;
    }
  }
  return { errors, ended, finish, calls, shown, received, stored: AssistantMessage.fromObject(record).toolCalls, sent, refused };
}

// The shared list refuses two calls under one item id. Here both are received
// when the finished items hold each call's whole arguments: their call_ids tell
// them apart, and each is answered under its own.
const RECEIVED_HERE: Record<string, Expected> = {
  'openai | two-items-at-two-indexes-with-one-item-id | pay asks, mail runs': {
    calls: [
      { call_id: 'call_a', name: 'pay', text: '{"to":"Ann"}', value: { to: 'Ann' } },
      { call_id: 'call_b', name: 'mail', text: '{"to":"Bob"}', value: { to: 'Bob' } },
    ],
  },
};

describe('the shared stream cases', () => {
  it('every exception names a case of the list that refuses there', () => {
    for (const title of Object.keys(RECEIVED_HERE)) expect(CASES.filter((one) => one.title === title).map((one) => one.expected.fails)).toEqual(['duplicate_tool_call_id']);
  });

  it.each(CASES.map((one) => [one.title, one] as const))('%s', async (title, { provider, events, expected: shared }) => {
    // JavaScript cannot hold this whole number exactly, so here the call is refused when it is received.
    const inexact = (shared.calls ?? []).some((call) => call.text.includes('12345678901234567891'));
    const expected: Expected = inexact ? { fails: 'unsafe_integer' } : RECEIVED_HERE[title] ?? shared;
    const wanted = expected.calls ?? [];
    // An Anthropic call without an id is run, and cannot be sent back.
    const sendable = wanted.every((call) => call.call_id !== null);
    const seen = await app(provider, events, sendable && expected.fails === undefined);

    // The text as the stream gave it. A call with no arguments has none to compare.
    const texts = (calls: readonly ToolCall[]) => calls.map((call, at) => [call.name, ...(wanted[at]?.call_id === null ? [] : [call.resultId ?? call.id]), ...(wanted[at]?.text === '' || provider === 'anthropic' ? [] : [call.arguments])]);
    const named = wanted.map((call) => [call.name, ...(call.call_id === null ? [] : [call.call_id]), ...(call.text === '' || provider === 'anthropic' ? [] : [call.text])]);
    const run = wanted.filter((call) => call.unreadable !== true);
    expect(texts(seen.calls)).toEqual(named);
    expect(seen.received).toEqual(run.map((call) => [call.name, call.value]));
    expect(seen.shown).toEqual(run.filter((call) => call.name === 'pay').map((call) => call.value));
    // Arguments that cannot be read are stored marked as such, not as their text.
    if (wanted.some((call) => call.unreadable === true)) expect(seen.stored.map((call) => [call.id, call.hasMalformedArguments()])).toEqual(wanted.map((call) => [call.call_id, call.unreadable === true]));
    else expect(texts(seen.stored)).toEqual(named);
    // A failed Anthropic stream still ends, with the reason error; a failed Responses stream has no end.
    if (expected.fails !== undefined) expect({ errors: seen.errors, finish: seen.finish }).toEqual({ errors: [expected.fails], finish: provider === 'anthropic' ? 'error' : null });
    if (wanted.length > 0) expect({ errors: seen.errors, ended: seen.ended }).toEqual({ errors: [], ended: true });
    if (wanted.length > 0) expect(['stop', 'tool-calls']).toContain(seen.finish);
    expect(seen.refused).toBeNull();
    expect(seen.sent).toEqual(wanted.length > 0 && sendable ? [wanted.map((call) => [call.name, call.unreadable === true ? {} : call.value])] : []);
  });
});
