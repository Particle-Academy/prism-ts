import { describe, expect, it } from 'vitest';
import { AssistantMessage, ObjectSchema, Prism, PrismError, StringSchema, Tool, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// A stored conversation with a call that has no result. An approved one, with a
// later turn behind the approval, is sent with a result that says that none is
// stored; every other goes out as it is stored. When the provider answers 400
// and a call that was sent has no result, the error says what the app can do.
//
// Assertions read only what is sent, and the error the app gets.

type Lane = 'anthropic' | 'responses' | 'chat' | 'mistral';
type Way = 'text' | 'structured' | 'stream';
const LANES: Lane[] = ['anthropic', 'responses', 'chat', 'mistral'];
const WAYS: Way[] = ['text', 'structured', 'stream'];
const FORMS = LANES.flatMap((lane) => WAYS.map((way) => ({ lane, way, title: `${lane}, ${way}` })));
const NO_RESULT = 'Tool call has no stored result, it may have run';
const WAY_OUT = 'This conversation holds a tool call without a result. Store a result for it, or remove the call, then send again.';
const A = 'abcDEF123';
const B = 'xyzXYZ789';

let ran = 0;
const TOOL = new Tool().as('lookup').for('Look it up').using(() => { ran += 1; return Promise.resolve('ran'); });

interface Sent { code: string | null; message: string; bodies: JsonObject[] }

/** One request whose answer is an error of this status: what was sent, and the error. */
async function send(lane: Lane, way: Way, messages: Message[], status = 500, providerOptions: JsonObject = {}): Promise<Sent> {
  const sent: Sent = { code: null, message: '', bodies: [] };
  const keep = (request: HttpRequest): void => { sent.bodies.push(JSON.parse(String(request.body)) as JsonObject); };
  const body = { error: { type: 'invalid_request_error', message: 'made up' } };
  const transport: HttpTransport = (request) => { keep(request); return Promise.resolve({ status, headers: {}, body, rawBody: JSON.stringify(body) }); };
  const streamTransport: HttpStreamTransport = (request) => { keep(request); return Promise.resolve({ status, headers: {}, chunks: (async function* () { yield JSON.stringify(body); })() }); };
  const own = { apiKey: 'k', transport, streamTransport };
  const [provider, options] = lane === 'chat' ? ['openai', { ...own, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }] : [lane === 'responses' ? 'openai' : lane, own];
  try {
    if (way === 'structured') await Prism.structured().using(provider, 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withTools([TOOL]).withMessages(messages).withProviderOptions(providerOptions).asStructured();
    else {
      const pending = Prism.text().using(provider, 'm', options).withTools([TOOL]).withMessages(messages).withProviderOptions(providerOptions);
      if (way === 'text') await pending.asText();
      else for await (const _event of pending.asStream()) { /* the request is what is read */ }
    }
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    sent.code = error.code;
    sent.message = error.message;
  }
  return sent;
}

const blocksOf = (body: JsonObject): JsonObject[] => (body.messages as JsonObject[]).flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : []));

/** The results a request holds: the id each is for, and its text. */
function resultsIn(lane: Lane, body: JsonObject): [unknown, unknown][] {
  if (lane === 'responses') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output]);
  if (lane === 'anthropic') return blocksOf(body).filter((block) => block.type === 'tool_result').map((block) => [block.tool_use_id, block.content]);
  return (body.messages as JsonObject[]).filter((message) => message.role === 'tool').map((message) => [message.tool_call_id, message.content]);
}

/** The calls a request holds, by the id a result is for. */
function callsIn(lane: Lane, body: JsonObject): unknown[] {
  if (lane === 'responses') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call').map((item) => item.call_id);
  if (lane === 'anthropic') return blocksOf(body).filter((block) => block.type === 'tool_use').map((block) => block.id);
  return (body.messages as JsonObject[]).flatMap((message) => (Array.isArray(message.tool_calls) ? message.tool_calls as JsonObject[] : [])).map((call) => call.id);
}

const request = (id: string, approval = `for ${id}`): JsonObject => ({ approval_id: approval, tool_call_id: id });
const answer = (approved: unknown, approval = `for ${A}`): JsonObject => ({ approval_id: approval, approved } as JsonObject);
const asked = (calls = [new ToolCall(A, 'lookup', {})], requests = [request(A)]): AssistantMessage => new AssistantMessage('', calls, {}, requests);
const answered = (...answers: JsonObject[]): ToolResultMessage => new ToolResultMessage([], answers);
const Q = new UserMessage('q');
const ON = new UserMessage('go on');

describe.each(FORMS)('$title: an approved call with no result', ({ lane, way }) => {
  it('is sent with a result that says none is stored, and no tool runs', async () => {
    ran = 0;
    const messages = [Q, asked(), answered(answer(true)), ON];
    const before = JSON.stringify(messages.map((message) => message.toObject()));
    const { bodies } = await send(lane, way, messages);
    expect(bodies.map((body) => [callsIn(lane, body), resultsIn(lane, body)])).toEqual([[[A], [[A, NO_RESULT]]]]);
    expect(ran).toBe(0);
    expect(JSON.stringify(messages.map((message) => message.toObject()))).toBe(before);
  });
});

describe.each(LANES)('%s: which calls get that result', (lane) => {
  const results = async (messages: Message[]): Promise<[unknown, unknown][]> => {
    const { bodies } = await send(lane, 'text', messages);
    expect(bodies).toHaveLength(1);
    return resultsIn(lane, bodies[0]!);
  };

  it('one with an assistant turn behind the approval', async () => {
    expect(await results([Q, asked(), answered(answer(true)), new AssistantMessage('done'), ON])).toEqual([[A, NO_RESULT]]);
  });

  it.each([
    ['a no', [answer(false)]],
    ['a yes, then a no', [answer(true), answer(false)]],
    ['a no, then a yes', [answer(false), answer(true)]],
    ['no answer', []],
    ['an answer that is only like a yes', [answer('true')]],
    ['a number for a yes', [answer(1)]],
    ['the text 1 for a yes', [answer('1')]],
    ['the text false for a yes', [answer('false')]],
    ['the text no for a yes', [answer('no')]],
    ['an empty list for a yes', [answer([])]],
    ['an empty object for a yes', [answer({})]],
    ['a yes for another approval', [answer(true, 'other')]],
  ])('not one with %s', async (_label, answers) => {
    expect(await results([Q, asked(), answered(...answers), ON])).toEqual([]);
  });

  it('not one whose approval came last: it may still run', async () => {
    expect(await results([Q, asked(), answered(answer(true))])).toEqual([]);
  });

  it('not one that no approval request names', async () => {
    expect(await results([Q, asked([new ToolCall(A, 'lookup', {})], [request(B, `for ${A}`)]), answered(answer(true)), ON])).toEqual([]);
  });

  it('one with two approval requests, one answered yes and one not answered', async () => {
    const two = asked([new ToolCall(A, 'lookup', {})], [request(A, 'first'), request(A, 'second')]);
    expect(await results([Q, two, answered(answer(true, 'first')), ON])).toEqual([[A, NO_RESULT]]);
  });

  it('not one with two approval requests, one answered yes and one no', async () => {
    const two = asked([new ToolCall(A, 'lookup', {})], [request(A, 'first'), request(A, 'second')]);
    expect(await results([Q, two, answered(answer(true, 'first'), answer(false, 'second')), ON])).toEqual([]);
  });

  it.each<[string, JsonObject[]]>([
    ['another call of its turn', [request(A, 'shared'), request(B, 'shared')]],
    ['a call that is not there', [request(A, 'shared'), request('gone', 'shared')]],
  ])('not one whose approval_id a request for %s holds too: the yes may be for that one', async (_label, requests) => {
    const two = asked([new ToolCall(A, 'lookup', {}), new ToolCall(B, 'lookup', {})], requests);
    expect(await results([Q, two, answered(answer(true, 'shared')), ON])).toEqual([]);
  });

  it('not one that a request of a later turn asked for again and got a no, in every order of the answers', async () => {
    const again = new AssistantMessage('again', [], {}, [request(A, 'second')]);
    expect(await results([Q, asked(), answered(answer(true)), again, answered(answer(false, 'second')), ON])).toEqual([]);
    expect(await results([Q, asked(), again, answered(answer(false, 'second')), answered(answer(true)), ON])).toEqual([]);
    expect(await results([Q, asked(), answered(answer(true)), again, ON])).toEqual([[A, NO_RESULT]]);
    expect(await results([Q, asked(), answered(answer(true)), again, answered(answer(true, 'second')), ON])).toEqual([[A, NO_RESULT]]);
  });

  it('one whose id got a no in an earlier turn: that was for another call, some servers use a finished id again', async () => {
    const earlier = new AssistantMessage('earlier', [], {}, [request(A, 'old')]);
    expect(await results([Q, earlier, answered(answer(false, 'old')), ON, asked(), answered(answer(true)), ON])).toEqual([[A, NO_RESULT]]);
  });

  it('not one whose approval_id a request of an earlier turn holds too', async () => {
    const earlier = asked([new ToolCall(B, 'lookup', {})], [request(B, 'shared')]);
    const own = asked([new ToolCall(A, 'lookup', {})], [request(A, 'shared')]);
    expect(await results([Q, earlier, new ToolResultMessage([new ToolResult(B, 'lookup', {}, 'stored')]), ON, own, answered(answer(true, 'shared')), ON])).toEqual([[B, 'stored']]);
  });

  it('the same request stored twice: a yes counts, and a no wins over it in both orders', async () => {
    const twice = (): AssistantMessage => asked([new ToolCall(A, 'lookup', {})], [request(A, 'shared'), request(A, 'shared')]);
    expect(await results([Q, twice(), answered(answer(true, 'shared')), ON])).toEqual([[A, NO_RESULT]]);
    expect(await results([Q, twice(), answered(answer(true, 'shared'), answer(true, 'shared')), ON])).toEqual([[A, NO_RESULT]]);
    expect(await results([Q, twice(), answered(answer(true, 'shared'), answer(false, 'shared')), ON])).toEqual([]);
    expect(await results([Q, twice(), answered(answer(false, 'shared'), answer(true, 'shared')), ON])).toEqual([]);
  });

  it('the same request stored twice, and its call id names two calls: a yes does not count, whether they are the same or differ', async () => {
    for (const other of [new ToolCall(A, 'lookup', {}), new ToolCall(A, 'other', {}), new ToolCall(A, 'lookup', { q: 2 })]) {
      const two = asked([new ToolCall(A, 'lookup', {}), other], [request(A, 'shared'), request(A, 'shared')]);
      const { code, bodies } = await send(lane, 'text', [Q, two, answered(answer(true, 'shared')), ON]);
      if (lane === 'anthropic' || lane === 'responses') expect({ code, sent: bodies.length }).toEqual({ code: 'duplicate_tool_call_id', sent: 0 });
      else expect(bodies.map((body) => resultsIn(lane, body))).toEqual([[]]);
    }
  });

  it('a shared approval_id: a yes does not count, and a no counts for each call that holds it', async () => {
    const two = (): AssistantMessage => asked([new ToolCall(A, 'lookup', {}), new ToolCall(B, 'lookup', {})], [request(A, 'own'), request(A, 'shared'), request(B, 'shared')]);
    expect(await results([Q, two(), answered(answer(true, 'own'), answer(true, 'shared')), ON])).toEqual([[A, NO_RESULT]]);
    expect(await results([Q, two(), answered(answer(true, 'own'), answer(false, 'shared')), ON])).toEqual([]);
  });

  it('not one whose yes is stored again at the end, behind a later turn: the last answer counts, and it may still run', async () => {
    expect(await results([Q, asked(), answered(answer(true)), ON, answered(answer(true))])).toEqual([]);
  });

  it('not one that has a result: the stored one is sent', async () => {
    expect(await results([Q, asked(), new ToolResultMessage([new ToolResult(A, 'lookup', {}, 'stored')], [answer(true)]), ON])).toEqual([[A, 'stored']]);
  });

  it('beside a call that has its result: each has one, its own', async () => {
    const two = asked([new ToolCall(A, 'lookup', {}), new ToolCall(B, 'lookup', {})]);
    const sent = await results([Q, two, new ToolResultMessage([new ToolResult(B, 'lookup', {}, 'stored')], [answer(true)]), ON]);
    expect(new Map(sent)).toEqual(new Map([[A, NO_RESULT], [B, 'stored']]));
    expect(sent).toHaveLength(2);
  });

  it('not one whose arguments cannot be read: it is refused as before, and nothing is sent', async () => {
    const { code, bodies } = await send(lane, 'text', [Q, asked([new ToolCall(A, 'lookup', '{"q":')]), answered(answer(true)), ON]);
    expect({ code, sent: bodies.length }).toEqual({ code: 'malformed_tool_call_arguments', sent: 0 });
  });

  it('records that are no list of objects say nothing', async () => {
    const odd = { type: 'tool_result', toolResults: [], toolApprovalResponses: [null, 'yes'] } as unknown as ToolResultMessage;
    const none = { type: 'tool_result', toolResults: [] } as unknown as ToolResultMessage;
    expect(await results([Q, asked(), odd, none, ON])).toEqual([]);
  });
});

it.each(['chat', 'mistral'] as const)('%s: not one whose id another call has too', async (lane) => {
  const { bodies } = await send(lane, 'text', [Q, asked(), answered(answer(true)), ON, new AssistantMessage('', [new ToolCall(A, 'lookup', {})]), new ToolResultMessage([new ToolResult(A, 'lookup', {}, 'stored')]), ON]);
  expect(bodies.map((body) => resultsIn(lane, body))).toEqual([[[A, 'stored']]]);
});

it('responses: a call under two ids gets it under its call_id', async () => {
  const { bodies } = await send('responses', 'text', [Q, asked([new ToolCall(A, 'lookup', {}, 'call_1')]), answered(answer(true)), ON]);
  expect(bodies.map((body) => resultsIn('responses', body))).toEqual([[['call_1', NO_RESULT]]]);
});

it('responses: a no in a later turn counts under either id of the call', async () => {
  for (const id of [A, 'call_1']) {
    const { bodies } = await send('responses', 'text', [Q, asked([new ToolCall(A, 'lookup', {}, 'call_1')]), answered(answer(true)), new AssistantMessage('again', [], {}, [request(id, 'second')]), answered(answer(false, 'second')), ON]);
    expect(bodies.map((body) => resultsIn('responses', body))).toEqual([[]]);
  }
});

it('responses: not one in a request that continues a stored response', async () => {
  const { bodies } = await send('responses', 'text', [Q, asked(), answered(answer(true)), ON], 500, { previous_response_id: 'resp_1' });
  expect(bodies.map((body) => resultsIn('responses', body))).toEqual([[]]);
});

describe.each(FORMS)('$title: the provider refuses the request', ({ lane, way }) => {
  const open = [Q, new AssistantMessage('', [new ToolCall(A, 'lookup', {})]), ON];

  it('with 400, and a call has no result: the error says so, with what to do', async () => {
    const { code, message, bodies } = await send(lane, way, open, 400);
    expect({ code, sent: bodies.length }).toEqual({ code: 'provider_response_error', sent: 1 });
    expect(message).toContain('error [400]: made up. ');
    expect(message.endsWith(WAY_OUT)).toBe(true);
    expect(message).not.toContain(A);
  });

  it.each([
    ['another status', open, 500],
    ['every call has its result', [Q, new AssistantMessage('', [new ToolCall(A, 'lookup', {})]), new ToolResultMessage([new ToolResult(A, 'lookup', {}, 'r')]), ON], 400],
    ['the call was sent with a made result', [Q, asked(), answered(answer(true)), ON], 400],
    ['no call at all', [Q], 400],
  ] as [string, Message[], number][])('not with %s', async (_label, messages, status) => {
    const { code, message } = await send(lane, way, messages, status);
    expect(code).toBe('provider_response_error');
    expect(message).not.toContain('without a result');
  });
});

it.each(['chat', 'mistral'] as const)('%s: an id used by two calls, one of them without a result: the error says so', async (lane) => {
  const call = new AssistantMessage('', [new ToolCall(A, 'lookup', {})]);
  const { message } = await send(lane, 'text', [Q, call, new ToolResultMessage([new ToolResult(A, 'lookup', {}, 'r')]), ON, call, ON], 400);
  expect(message.endsWith(WAY_OUT)).toBe(true);
});
