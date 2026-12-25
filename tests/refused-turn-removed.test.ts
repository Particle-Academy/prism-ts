import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, Tool, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// A stored conversation with a turn that cannot be sent goes on once that turn
// and its tool results are removed: the rest is sent, nothing of the removed
// turn is, and no tool runs. Checked with the turn last and with a later turn
// after it. The control is the same conversation with a turn that can be sent:
// what the row looks for is then in the bytes.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

let runs = 0;
const TOOL = new Tool().as('lookup').for('Looks up').using(() => { runs += 1; return 'ran'; });

async function send(route: Route, messages: readonly Message[]): Promise<{ code: string | null; requests: number; raw: string; runs: number }> {
  let requests = 0;
  let raw = '';
  const before = runs;
  const transport: HttpTransport = (request) => { requests += 1; raw = String(request.body); return Promise.resolve({ status: 200, headers: {}, body: reply(route), rawBody: JSON.stringify(reply(route)) }); };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  try {
    await Prism.text().using(provider, 'm', options).withTools([TOOL]).withMessages(messages).asText();
    return { code: null, requests, raw, runs: runs - before };
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests, raw, runs: runs - before };
  }
}

/** A stored turn that calls the tool, read back from its record, and its results. */
function turn(route: Route, id: string, output: string, args: string, entry?: JsonValue): Message[] {
  const callId = route === 'responses' ? `out${id}` : null;
  const input = { q: 'gone' };
  const content: JsonObject = entry === undefined ? {} : route === 'anthropic'
    ? { content_blocks: [{ type: 'tool_use', id, name: 'lookup', input }, entry] }
    : { output_items: [{ type: 'function_call', id, call_id: callId, name: 'lookup', arguments: JSON.stringify(input) }, entry] };
  const stored = new AssistantMessage('', [new ToolCall(id, 'lookup', entry === undefined ? args : input, callId)], content).toObject();
  return [AssistantMessage.fromObject(JSON.parse(JSON.stringify(stored)) as JsonObject), new ToolResultMessage([new ToolResult(id, 'lookup', {}, output, callId)])];
}

const LARGE = '{"q":"gone","n":9007199254740993}';
const REPAIR = '{"q":"gone\n","n":9007199254740993}';
const TWICE = '{"q":"gone","n":9007199254740993,"n":1}';
const TEXT = 'just text';
const CASES: [string, Route, string, JsonValue | undefined, string][] = [
  ['anthropic: a whole number no number holds exactly', 'anthropic', LARGE, undefined, 'unsafe_integer'],
  ['anthropic: such a number in text that needs repair', 'anthropic', REPAIR, undefined, 'unsafe_integer'],
  ['responses: such a number in text that needs repair', 'responses', REPAIR, undefined, 'unsafe_integer'],
  ['chat: such a number in text that needs repair', 'chat', REPAIR, undefined, 'unsafe_integer'],
  ['mistral: such a number in text that needs repair', 'mistral', REPAIR, undefined, 'unsafe_integer'],
  ['responses: such a number in text that names a key twice', 'responses', TWICE, undefined, 'unsafe_integer'],
  ['chat: such a number in text that names a key twice', 'chat', TWICE, undefined, 'unsafe_integer'],
  ['anthropic: a stored entry that is text', 'anthropic', '', TEXT, 'unreplayable_stored_content'],
  ['anthropic: a stored entry that is null', 'anthropic', '', null, 'unreplayable_stored_content'],
  ['responses: a stored entry that is text', 'responses', '', TEXT, 'unreplayable_stored_content'],
  ['responses: a stored entry that is null', 'responses', '', null, 'unreplayable_stored_content'],
];

describe.each([['as the last turn', false], ['with a later turn after it', true]] as const)('a turn that cannot be sent, %s', (_place, later) => {
  it.each(CASES)('%s: refused, and sent once the turn and its results are removed', async (_label, route, args, entry, code) => {
    const conversation = (removable: Message[]): Message[] => [new UserMessage('first question'), ...removable, ...(later ? [new UserMessage('second question'), ...turn(route, 'kept1abcd', 'kept output', '{"q":"kept"}')] : []), new UserMessage('last question')];
    const kept = ['first question', 'last question', ...(later ? ['second question', 'kept1abcd', 'kept output'] : [])];
    const removed = ['gone1abcd', 'gone output', 'gone'];

    expect(await send(route, conversation(turn(route, 'gone1abcd', 'gone output', args, entry)))).toEqual({ code, requests: 0, raw: '', runs: 0 });

    const after = await send(route, conversation([]));
    expect(after).toMatchObject({ code: null, requests: 1, runs: 0 });
    for (const text of kept) expect(after.raw).toContain(text);
    for (const text of removed) expect(after.raw).not.toContain(text);

    const control = await send(route, conversation(turn(route, 'gone1abcd', 'gone output', '{"q":"gone"}')));
    expect(control).toMatchObject({ code: null, requests: 1, runs: 0 });
    for (const text of [...kept, ...removed]) expect(control.raw).toContain(text);
  });
});

it('control: a run of the tool is counted', async () => {
  const before = runs;
  await TOOL.handle({});
  expect(runs - before).toBe(1);
});
