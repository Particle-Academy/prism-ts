import { describe, expect, it } from 'vitest';
import { AssistantMessage, messageFromObject, Prism, PrismError, Tool, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// A stored call with no name and no arguments is left out of the request with
// its result, on every wire format. One that shares an id with another call, or with a
// result that names a tool, stays. The assertions read the request's bytes and
// the code.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
const LANES: readonly Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const call = (id: string, name = '', args: JsonValue = ''): JsonObject => ({ id, name, arguments: args, result_id: null });
const result = (id: string, name = '', text = 'no such tool'): JsonObject => ({ tool_call_id: id, tool_name: name, args: {}, result: text, tool_call_result_id: null });
const REAL = call('toolu_1', 'weather', '{"city":"Chicago"}');
const RAN = result('toolu_1', 'weather', 'sunny');
const turn = (content: string, calls: JsonObject[], results: JsonObject[], additional: JsonObject = {}): JsonObject[] => [
  { type: 'user', content: 'q' }, { type: 'assistant', content, tool_calls: calls, additional_content: additional }, ...(results.length > 0 ? [{ type: 'tool_result', tool_results: results }] : []),
];

interface Sent { code: string | null; calls: [unknown, unknown][]; results: [unknown, unknown][]; turns: number }

/** The calls, the results and the number of assistant turns or texts in a request. */
function read(lane: Lane, body: string): Omit<Sent, 'code'> {
  const sent = JSON.parse(body) as { input?: JsonObject[]; messages?: JsonObject[] };
  const out: Omit<Sent, 'code'> = { calls: [], results: [], turns: 0 };
  for (const item of sent.input ?? sent.messages ?? []) {
    if (item.role === 'assistant') out.turns += 1;
    if (lane === 'responses') {
      if (item.type === 'function_call') out.calls.push([item.call_id, item.name]);
      if (item.type === 'function_call_output') out.results.push([item.call_id, item.output]);
    } else if (lane === 'anthropic') {
      for (const block of item.content as JsonObject[]) {
        if (block.type === 'tool_use') out.calls.push([block.id, block.name]);
        if (block.type === 'tool_result') out.results.push([block.tool_use_id, block.content]);
      }
    } else {
      for (const made of (item.tool_calls ?? []) as JsonObject[]) out.calls.push([made.id, (made.function as JsonObject).name]);
      if (item.role === 'tool') out.results.push([item.tool_call_id, item.content]);
    }
  }
  return out;
}

let requests = 0;
const send = (lane: Lane, stored: JsonObject[]): Promise<{ sent: Sent; body: string; kept: boolean }> => sendAll(lane, [...stored.map((message) => messageFromObject(message)), new UserMessage('e')]);

/** Sends the messages as they are given, a damaged one too. */
async function sendAll(lane: Lane, messages: Message[]): Promise<{ sent: Sent; body: string; kept: boolean }> {
  let body = '';
  const reply = lane === 'anthropic' ? { id: 'm', model: 'm', stop_reason: 'end_turn', content: [{ type: 'text', text: 'ok' }], usage: { input_tokens: 1, output_tokens: 1 } }
    : lane === 'responses' ? { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } }
      : { id: 'c', model: 'm', choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: 'ok' } }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
  const transport: HttpTransport = (request) => { requests += 1; body = String(request.body); return Promise.resolve({ status: 200, headers: {}, body: reply as JsonObject, rawBody: JSON.stringify(reply) }); };
  const before = JSON.stringify(messages);
  const tool = new Tool().as('weather').for('d').withStringParameter('city', 'City').using(() => Promise.resolve('sunny'));
  let code: string | null = null;
  try {
    await Prism.text().using(lane === 'chat' || lane === 'responses' ? 'openai' : lane, 'm', { apiKey: 'k', transport, ...(lane === 'chat' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {}) }).withTools([tool]).withMessages(messages).asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  return { sent: { code, ...(body === '' ? { calls: [], results: [], turns: 0 } : read(lane, body)) }, body, kept: JSON.stringify(messages) === before };
}

const NONE: Sent = { code: null, calls: [], results: [], turns: 1 };
const HELD: Sent = { code: null, calls: [['call_x', '']], results: [['call_x', 'no such tool']], turns: 1 };
const refused = (code: string): Sent => ({ code, calls: [], results: [], turns: 0 });

describe.each(LANES)('%s: a stored call with no name and no arguments', (lane) => {
  it.each([
    ['an empty id', '', ''], ['an id of its own', 'call_x', ''], ['arguments {} as text', 'call_x', '{}'], ['arguments that are an empty object', 'call_x', {}], ['arguments that are null', 'call_x', null],
  ] as [string, string, JsonValue][])('%s: left out with its result, the messages unchanged', async (_label, id, args) => {
    const { sent, kept } = await send(lane, turn('said', [call(id, '', args)], [result(id)]));
    expect({ ...sent, kept }).toEqual({ ...NONE, calls: [], results: [], kept: true });
  });

  it('two of them beside a real call: the real call and its result are sent', async () => {
    const { sent } = await send(lane, turn('', [call(''), call(''), REAL], [result(''), result(''), RAN]));
    expect({ calls: sent.calls, results: sent.results, code: sent.code }).toEqual({ calls: [['toolu_1', 'weather']], results: [['toolu_1', 'sunny']], code: null });
  });

  it.each([['no id', ''], ['an id of its own', 'call_x']])('%s, its result after a later turn with a call: both are left out', async (_label, id) => {
    const later = [{ type: 'assistant', content: 'then', tool_calls: [call('toolu_2', 'weather', '{"city":"Paris"}')], additional_content: {} }, { type: 'tool_result', tool_results: [result('toolu_2', 'weather', 'rain'), result(id)] }];
    const { sent } = await send(lane, [...turn('said', [call(id), REAL], [RAN]), ...later]);
    expect({ calls: sent.calls, results: sent.results, code: sent.code }).toEqual({ calls: [['toolu_1', 'weather'], ['toolu_2', 'weather']], results: [['toolu_1', 'sunny'], ['toolu_2', 'rain']], code: null });
  });

  it('a result that would be left without its call: nothing is left out', async () => {
    const { sent } = await send(lane, turn('said', [call('call_x'), call('call_z')], [{ ...result('call_x'), tool_call_result_id: 'call_y' }, result('call_z')]));
    expect({ calls: sent.calls, results: sent.results, code: sent.code }).toEqual(lane === 'responses' ? { calls: [], results: [], code: 'unresolved_tool_result' } : { calls: [['call_x', ''], ['call_z', '']], results: [['call_x', 'no such tool'], ['call_z', 'no such tool']], code: null });
  });

  it('alone in a turn without text: the turn is left out', async () => {
    expect((await send(lane, turn('', [call('')], [result('')]))).sent).toEqual({ ...NONE, turns: 0 });
  });

  it.each([
    ['arguments that are an empty list', [], result('call_x')], ['arguments that cannot be read', '{"city":"Chic', result('call_x')], ['arguments', '{"city":"Chicago"}', result('call_x')], ['a result that names a tool', '', result('call_x', 'weather')],
  ] as [string, JsonValue, JsonObject][])('%s: sent as before', async (_label, args, answer) => {
    const { sent } = await send(lane, turn('said', [call('call_x', '', args)], [answer]));
    expect({ calls: sent.calls, results: sent.results, code: sent.code }).toEqual({ calls: HELD.calls, results: HELD.results, code: null });
  });

  it.each([
    ['its id is that of a real call, and both have a result', [call('toolu_1'), REAL], [result('toolu_1'), RAN], 'duplicate_tool_call_id'],
    ['its id is that of a real call, and only its own result is there', [call('toolu_1'), REAL], [result('toolu_1')], 'duplicate_tool_call_id'],
    ['its id is that of a real call, and only the real call has a result', [call('toolu_1'), REAL], [RAN], 'duplicate_tool_call_id'],
    ['its id is that of a real call, and neither has a result', [call('toolu_1'), REAL], [], 'duplicate_tool_call_id'],
    ['a real call beside it has no id either', [call(''), call('', 'weather', '{"city":"Chicago"}')], [result(''), result('', 'weather', 'sunny')], 'duplicate_tool_call_id'],
  ] as [string, JsonObject[], JsonObject[], string][])('%s: nothing is left out: refused, or, with a repeated id on Chat Completions and Mistral, sent as stored', async (_label, calls, results, code) => {
    const { sent } = await send(lane, turn('said', calls, results));
    if ((lane === 'chat' || lane === 'mistral') && code === 'duplicate_tool_call_id') expect(sent).toEqual({ code: null, calls: calls.map((one) => [one.id, one.name]), results: results.map((one) => [one.tool_call_id, one.result]), turns: 1 });
    else expect(sent).toEqual(refused(code));
  });
});

// The way on that the notes give for a turn that switched models and was
// stored with calls nothing places: its calls and their results are removed.
describe('anthropic: a stored turn that switched models, thinking and marker first', () => {
  const BLOCKS: JsonObject = { content_blocks: [{ type: 'thinking', thinking: 'a', signature: 's1' }, { type: 'fallback' }, { type: 'text', text: 'again' }] };

  it('with its calls and their results: refused', async () => {
    expect((await send('anthropic', turn('again', [REAL], [RAN], BLOCKS))).sent).toEqual(refused('unreplayable_stored_content'));
  });

  it('without them: its text is sent', async () => {
    const { sent, body } = await send('anthropic', turn('again', [], [], BLOCKS));
    expect(sent).toEqual(NONE);
    expect((JSON.parse(body) as { messages: JsonObject[] }).messages[1]).toEqual({ role: 'assistant', content: [{ type: 'fallback' }, { type: 'text', text: 'again' }] });
  });
});

describe.each(LANES)('%s: a stored call with no name and no arguments, in other conversations', (lane) => {
  it('beside text, and no new message after it: the text is sent alone', async () => {
    const { sent, body, kept } = await sendAll(lane, turn('said', [call('call_x')], [result('call_x')]).map((message) => messageFromObject(message)));
    const list = JSON.parse(body) as { input?: JsonObject[]; messages?: JsonObject[] };
    expect({ ...sent, kept }).toEqual({ ...NONE, kept: true });
    expect((list.input ?? list.messages)!.map((item) => item.role)).toEqual(['user', 'assistant']);
  });

  it('5,000 calls in one step, every other one with no name and no arguments: the real ones and their results are sent', async () => {
    const at = Array.from({ length: 5000 }, (_, i) => i);
    const { sent, kept } = await send(lane, turn('said', at.map((i) => (i % 2 === 1 ? call(`toolu_${i}`, 'weather', '{"city":"Chicago"}') : call(`call_${i}`))), at.map((i) => (i % 2 === 1 ? result(`toolu_${i}`, 'weather', 'sunny') : result(`call_${i}`)))));
    const real = at.filter((i) => i % 2 === 1);
    expect({ ...sent, kept }).toEqual({ code: null, calls: real.map((i) => [`toolu_${i}`, 'weather']), results: real.map((i) => [`toolu_${i}`, 'sunny']), turns: 1, kept: true });
  });

  // Only an app can build such a message. The errors are those of v0.13.1:
  // a call that is left out before it changes nothing about them.
  const without = (message: Message, list: string): Message => { Reflect.deleteProperty(message, list); return message; };
  describe.each<[string, () => Message[]]>([['alone', () => []], ['after a call that is left out', () => turn('said', [call('call_x')], [result('call_x')]).map((message) => messageFromObject(message))]])('a damaged message, %s', (_place, first) => {
    it.each<[string, () => Message, RegExp]>([
      ['a turn without its list of calls', () => without(new AssistantMessage('said'), 'toolCalls'), /^TypeError: .*toolCalls/],
      ['a turn whose calls are no list', () => Object.assign(new AssistantMessage('said'), { toolCalls: {} }) as unknown as Message, /^TypeError: .*toolCalls/],
      ['a message that is null', () => null as unknown as Message, /^TypeError: .*null/],
      ['a call that is a text', () => new AssistantMessage('said', ['weather'] as unknown as AssistantMessage['toolCalls']), /^invalid_tool_call_id$/],
      ['results without their list', () => without(new ToolResultMessage([]), 'toolResults'), /^TypeError: .*toolResults/],
    ])('%s: the error it always gave, and nothing is sent', async (_label, damaged, error) => {
      requests = 0;
      const got = await sendAll(lane, [...first(), damaged(), new UserMessage('e')]).then(({ sent }) => sent.code ?? 'sent', (thrown: unknown) => String(thrown));
      expect(got).toMatch(error);
      expect(requests).toBe(0);
    });
  });
});

it('anthropic: a stored call with no name and no arguments that the stored blocks hold too: refused', async () => {
  const blocks: JsonObject = { content_blocks: [{ type: 'text', text: 'said' }, { type: 'tool_use', id: 'call_x', name: '', input: {} }] };
  expect((await send('anthropic', turn('said', [call('call_x')], [result('call_x')], blocks))).sent).toEqual(refused('unreplayable_stored_content'));
});
