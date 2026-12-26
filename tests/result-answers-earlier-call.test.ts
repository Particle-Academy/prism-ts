import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  ObjectSchema,
  Prism,
  PrismError,
  StringSchema,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import { registeredProviders } from '../src/providers/registry.js';
import { PAIRING_KEYS } from '../src/value-objects/messages/tool-call-ids.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message } from '../src/index.js';

// On Anthropic and OpenAI Responses a tool result answers only a call sent
// before it in the same request, under the id that provider pairs it by on the
// wire: the call id, or the call_id. A result that answers no call sent before it
// is refused with `unresolved_tool_result` before anything is sent. Chat
// Completions and Mistral send a stored conversation as it is.
// On OpenAI Responses, a request continuing a stored response
// (`previous_response_id`) may answer the calls that response holds.
// Assertions read only the refusal code, the request count and the bytes sent.

type Route = 'anthropic' | 'responses' | 'chat_completions' | 'mistral';
type Entry = 'text' | 'structured' | 'stream';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat_completions', 'mistral'];
const ENTRIES: Entry[] = ['text', 'structured', 'stream'];
const SCHEMA = new ObjectSchema('answer', 'The answer', [new StringSchema('answer', 'The answer')], { requiredFields: ['answer'] });

class Stop extends Error {}

async function send(route: Route, entry: Entry, messages: Message[], options: JsonObject = {}): Promise<{ code: string | null; requests: number; body: JsonObject | null }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.reject(new Stop()); };
  const streamTransport: HttpStreamTransport = (request) => { sent.push(request); return Promise.reject(new Stop()); };
  const provider = route === 'responses' || route === 'chat_completions' ? 'openai' : route;
  const config = { apiKey: 'k', transport, streamTransport, ...(route === 'chat_completions' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {}) };
  try {
    if (entry === 'structured') {
      await Prism.structured().using(provider, 'm', config).withSchema(SCHEMA).withMessages(messages).withProviderOptions(options).asStructured();
    } else if (entry === 'stream') {
      for await (const _event of Prism.text().using(provider, 'm', config).withMessages(messages).withProviderOptions(options).asStream()) { /* drain */ }
    } else {
      await Prism.text().using(provider, 'm', config).withMessages(messages).withProviderOptions(options).asText();
    }
  } catch (error) {
    if (error instanceof PrismError && sent.length === 0) return { code: error.code, requests: 0, body: null };
    if (sent.length === 0) return { code: `raw:${String(error)}`, requests: 0, body: null };
  }
  return { code: null, requests: sent.length, body: JSON.parse(String(sent[0]!.body)) as JsonObject };
}

const U = (text = 'q'): UserMessage => new UserMessage(text);
const rid = (route: Route, id: string): string | null => (route === 'responses' ? `call_${id}` : null);
const call = (route: Route, id: string): ToolCall => new ToolCall(id, 'lookup', { q: id }, rid(route, id));
const result = (route: Route, id: string, content = `found ${id}`): ToolResult => new ToolResult(id, 'lookup', { q: id }, content, rid(route, id));

const refused = { code: 'unresolved_tool_result', requests: 0 };

/** On Chat Completions and Mistral the conversation is sent as it is: every call and result in its place, under its own id. Elsewhere it is refused, and nothing is sent. */
async function refusedOrAsStored(route: Route, entry: Entry, messages: Message[], refusal: { code?: string; requests: number }): Promise<void> {
  const outcome = await send(route, entry, messages);
  if (route !== 'chat_completions' && route !== 'mistral') { expect(outcome).toMatchObject(refusal); return; }
  expect(outcome).toMatchObject({ code: null, requests: 1 });
  const sent = (outcome.body!.messages as JsonObject[]).flatMap((message) => (message.role === 'tool' ? [['result', message.tool_call_id, message.content]]
    : ((message.tool_calls ?? []) as JsonObject[]).map((made) => ['call', made.id, (made.function as JsonObject).name, (made.function as JsonObject).arguments])));
  expect(sent).toEqual(messages.flatMap((message) => (message.type === 'tool_result' ? message.toolResults.map((one) => ['result', one.toolCallId, one.result])
    : message.type === 'assistant' ? message.toolCalls.map((made) => ['call', made.id, made.name, JSON.stringify(made.arguments)]) : [])));
}

/** The ids the calls and the results of a sent body carry, in order. */
function idsSent(route: Route, body: JsonObject | null): { calls: unknown[]; results: unknown[] } {
  const items = (body?.messages ?? body?.input ?? []) as JsonObject[];
  if (route === 'responses') return { calls: items.filter((item) => item.type === 'function_call').map((item) => item.call_id), results: items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id) };
  if (route === 'anthropic') { const blocks = items.flatMap((item) => item.content as JsonObject[]); return { calls: blocks.filter((block) => block.type === 'tool_use').map((block) => block.id), results: blocks.filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id) }; }
  return { calls: items.flatMap((item) => (item.tool_calls ?? []) as JsonObject[]).map((made) => made.id), results: items.filter((item) => item.role === 'tool').map((item) => item.tool_call_id) };
}

describe.each(ROUTES.flatMap((route) => ENTRIES.map((entry) => ({ route, entry }))))('$route, $entry', ({ route, entry }) => {
  it('a result ahead of the call it would answer is refused on Anthropic and OpenAI Responses, sending nothing; Chat Completions and Mistral send it as stored', async () => {
    await refusedOrAsStored(route, entry, [U(), new ToolResultMessage([result(route, 'x')]), new AssistantMessage('', [call(route, 'x')]), U('e')], refused);
  });

  it('a result answering a call of a later turn is refused on Anthropic and OpenAI Responses, sending nothing; Chat Completions and Mistral send it as stored', async () => {
    await refusedOrAsStored(route, entry, [
      U(), new AssistantMessage('', [call(route, 'a')]), new ToolResultMessage([result(route, 'a'), result(route, 'b', 'early')]),
      U('n'), new AssistantMessage('', [call(route, 'b')]), new ToolResultMessage([result(route, 'b')]), U('e'),
    ], route === 'anthropic' ? { requests: 0 } : refused);
  });

  it('a result answering no call of the request is refused on Anthropic and OpenAI Responses, sending nothing; Chat Completions and Mistral send it as stored', async () => {
    await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [call(route, 'x')]), new ToolResultMessage([result(route, 'x'), result(route, 'ghost')]), U('e')], refused);
  });

  it('a result with an empty id (on OpenAI Responses, an empty result id) that no call has is refused on Anthropic and OpenAI Responses, sending nothing; Chat Completions and Mistral send it as stored', async () => {
    const empty = route === 'responses' ? new ToolResult('x', 'lookup', {}, 'r', '') : new ToolResult('', 'lookup', {}, 'r');
    await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [call(route, 'x')]), new ToolResultMessage([result(route, 'x'), empty]), U('e')], refused);
  });

  it('control: results after the calls they answer are sent', async () => {
    const outcome = await send(route, entry, [
      U(), new AssistantMessage('', [call(route, 'a'), call(route, 'b')]), new ToolResultMessage([result(route, 'b'), result(route, 'a')]),
      U('n'), new AssistantMessage('', [call(route, 'c')]), new ToolResultMessage([result(route, 'c')]), U('e'),
    ]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
  });
});

describe('openai responses: a request continuing a stored response', () => {
  it.each(ENTRIES)('%s: may answer the calls that response holds', async (entry) => {
    const outcome = await send('responses', entry, [new ToolResultMessage([result('responses', 'held')])], { previous_response_id: 'resp_0' });
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.body!.input).toEqual([{ type: 'function_call_output', call_id: 'call_held', output: 'found held' }]);
  });

  it.each(ENTRIES)('%s: still refuses a result ahead of a call sent in the request', async (entry) => {
    expect(await send('responses', entry, [U(), new ToolResultMessage([result('responses', 'x')]), new AssistantMessage('', [call('responses', 'x')]), U('e')], { previous_response_id: 'resp_0' })).toMatchObject(refused);
  });

  it.each(ENTRIES)('%s: without one, a result answering no call of the request is refused, sending nothing', async (entry) => {
    expect(await send('responses', entry, [new ToolResultMessage([result('responses', 'held')])])).toMatchObject(refused);
  });
});

describe.each(ENTRIES)('responses, %s: only a previous_response_id that is an id continues a stored response', (entry) => {
  it.each([[''], [' '], [0], [false], [{}], [['resp_0']]] as [JsonObject[string]][])('previous_response_id %j: a result answering no call of the request is refused, sending nothing', async (value) => {
    expect(await send('responses', entry, [new ToolResultMessage([result('responses', 'held')])], { previous_response_id: value })).toMatchObject(refused);
  });

  it('control: previous_response_id resp_0 lets it through', async () => {
    expect(await send('responses', entry, [new ToolResultMessage([result('responses', 'held')])], { previous_response_id: 'resp_0' })).toMatchObject({ code: null, requests: 1 });
  });
});

describe('results are paired by the key each provider\'s wire format carries, an empty id included', () => {
  // Anthropic, Mistral and Chat Completions pair a result with its call by the
  // call's id; OpenAI Responses by the call_id (a call's result id, else its
  // id). A stored call id that is empty is sent, and pairs, like any other; an
  // empty call_id on OpenAI Responses pairs nothing.
  const chatShaped: Route[] = ['anthropic', 'chat_completions', 'mistral'];

  describe.each(chatShaped.flatMap((route) => ENTRIES.map((entry) => ({ route, entry }))))('$route, $entry', ({ route, entry }) => {
    it('a stored tool call with an empty id and its result are sent under it', async () => {
      const outcome = await send(route, entry, [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r')]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      expect(idsSent(route, outcome.body)).toEqual({ calls: [''], results: [''] });
    });

    it('a stored tool call with an empty id, unanswered, is sent under it', async () => {
      const outcome = await send(route, entry, [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' })]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      expect(idsSent(route, outcome.body)).toEqual({ calls: [''], results: [] });
    });

    it('a tool result with an empty id that no call has is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [call(route, 'x')]), new ToolResultMessage([result(route, 'x'), new ToolResult('', 'lookup', {}, 'r')]), U('e')], refused);
    });
  });

  describe.each(ENTRIES)('responses, %s', (entry) => {
    it('an unanswered tool call whose call_id is empty (no result id, an empty id) is sent as stored', async () => {
      const outcome = await send('responses', entry, [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' })]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      expect(idsSent('responses', outcome.body)).toEqual({ calls: [''], results: [] });
    });

    it('a tool result with an empty result id is refused, sending nothing', async () => {
      expect(await send('responses', entry, [U(), new AssistantMessage('', [call('responses', 'x')]), new ToolResultMessage([new ToolResult('x', 'lookup', {}, 'r', '')]), U('e')])).toMatchObject(refused);
    });

    it('a stored function_call with an empty call_id, beside a call of the same name and arguments, holds no call and is refused, sending nothing', async () => {
      const c1 = new ToolCall('c1', 'lookup', { q: 'a' });
      expect(await send('responses', entry, [U(), new AssistantMessage('', [c1], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: '', name: 'lookup', arguments: '{"q":"a"}' }] }), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r')]), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    });

    it('a stored function_call with an empty call_id, holding no call, is refused, sending nothing', async () => {
      expect(await send('responses', entry, [U(), new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: '', name: 'lookup', arguments: '{}' }] }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    });

    it('a stored function_call with an empty call_id in a later turn than two stored function_calls sharing a call_id: the shared call_id is refused, sending nothing', async () => {
      const shared = { output_items: [{ type: 'function_call', id: 'fc_a', call_id: 'k', name: 'lookup', arguments: '{}' }, { type: 'function_call', id: 'fc_b', call_id: 'k', name: 'lookup', arguments: '{}' }] };
      expect(await send('responses', entry, [U(), new AssistantMessage('', [], shared), U('n'), new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: '', name: 'lookup', arguments: '{}' }] }), U('e')])).toMatchObject({ code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('control: a call with an empty id and a result id is paired by that result id, and sent', async () => {
      const outcome = await send('responses', entry, [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' }, 'call_1')]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r', 'call_1')]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      const input = outcome.body!.input as JsonObject[];
      // The call goes out under its pairing key, and its result under the same.
      expect(input.filter((item) => item.type === 'function_call').map((item) => item.call_id)).toEqual(['call_1']);
      expect(input.filter((item) => item.type === 'function_call_output')).toEqual([{ type: 'function_call_output', call_id: 'call_1', output: 'r' }]);
    });

    it('a tool result with an empty id and no result id answers the one call with an empty id, and is sent under its call_id', async () => {
      const outcome = await send('responses', entry, [U(), new AssistantMessage('', [new ToolCall('', 'lookup', { q: 'a' }, 'call_1')]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r')]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
      expect(idsSent('responses', outcome.body)).toEqual({ calls: ['call_1'], results: ['call_1'] });
    });

    it('a tool result with an empty id and no result id, answering no call, is refused, sending nothing', async () => {
      expect(await send('responses', entry, [U(), new AssistantMessage('hi', []), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r')]), U('e')])).toMatchObject(refused);
    });

    it('a tool result with an empty id and no result id, beside a call with another id, is refused, sending nothing', async () => {
      expect(await send('responses', entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('', 'lookup', {}, 'r')]), U('e')])).toMatchObject(refused);
    });
  });

  describe.each(chatShaped.flatMap((route) => ENTRIES.map((entry) => ({ route, entry }))))('$route, $entry: within one step no call id repeats on Anthropic', ({ route, entry }) => {
    const step = (results: ToolResult[]): Message[] => [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' }), new ToolCall('c1', 'search', { q: 'b' })]), new ToolResultMessage(results), U('e')];

    it('two calls of one step sharing an id, both answered, are refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, step([new ToolResult('c1', 'lookup', {}, 'r1'), new ToolResult('c1', 'search', {}, 'r2')]), { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('two calls of one step sharing an id, one answered, are refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, step([new ToolResult('c1', 'lookup', {}, 'r1')]), { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('one call answered by two results is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1'), new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')], { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('one call answered by two results in two tool messages, a user message between them, is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), U('n'), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')], { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('two assistant turns with no tool result between them are one step: one id in both is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new AssistantMessage('', [new ToolCall('c1', 'search', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1'), new ToolResult('c1', 'search', {}, 'r2')]), U('e')], { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('two assistant turns with only a user message between them are one step: one id in both is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), U('n'), new AssistantMessage('', [new ToolCall('c1', 'search', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'search', {}, 'r2')]), U('e')], { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('one id in turns separated only by their results is refused on Anthropic, sending nothing, and sent on Chat Completions and Mistral, where each use is finished', async () => {
      const outcome = await send(route, entry, [
        U(), new AssistantMessage('', [new ToolCall('call_0', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('call_0', 'lookup', {}, 'r1')]),
        new AssistantMessage('', [new ToolCall('call_0', 'search', { q: 'b' })]), new ToolResultMessage([new ToolResult('call_0', 'search', {}, 'r2')]),
        new AssistantMessage('', [new ToolCall('call_0', 'lookup', { q: 'c' }), new ToolCall('call_1', 'search', { q: 'd' })]), new ToolResultMessage([new ToolResult('call_1', 'search', {}, 'r4'), new ToolResult('call_0', 'lookup', {}, 'r3')]), U('e'),
      ]);
      expect(outcome).toMatchObject(route === 'anthropic' ? { code: 'duplicate_tool_call_id', requests: 0 } : { code: null, requests: 1 });
    });

    it('one call answered again after a text-only assistant turn, which starts no step, is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), new AssistantMessage('t'), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')], { code: 'duplicate_tool_call_id', requests: 0 });
    });

    it('a call answered again in a later step is refused as a repeated id on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      const want = { code: 'duplicate_tool_call_id', requests: 0 };
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), new AssistantMessage('', [new ToolCall('c2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')], want);
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), new AssistantMessage('t'), new AssistantMessage('', [new ToolCall('c2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')], want);
    });

    it('a result answering, once, a call of an earlier step is refused on Anthropic, sending nothing; Chat Completions and Mistral send it as stored', async () => {
      await refusedOrAsStored(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' }), new ToolCall('c2', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), new AssistantMessage('', [new ToolCall('c3', 'lookup', { q: 'c' })]), new ToolResultMessage([new ToolResult('c2', 'lookup', {}, 'r2'), new ToolResult('c3', 'lookup', {}, 'r3')]), U('e')], refused);
    });

    it('control: a result after a text-only assistant turn answers the call before it, and is sent', async () => {
      const outcome = await send(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new AssistantMessage('t'), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
    });

    it('a result after a user message answers the call before it, and is sent', async () => {
      const outcome = await send(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), U('n'), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), U('e')]);
      expect(outcome).toMatchObject({ code: null, requests: 1 });
    });

    it('after a text-only assistant turn, a turn that calls c1 again is refused on Anthropic, sending nothing, and sent on Chat Completions and Mistral, where the first use is finished', async () => {
      expect(await send(route, entry, [U(), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r1')]), new AssistantMessage('t'), U('n'), new AssistantMessage('', [new ToolCall('c1', 'lookup', { q: 'b' })]), new ToolResultMessage([new ToolResult('c1', 'lookup', {}, 'r2')]), U('e')])).toMatchObject(route === 'anthropic' ? { code: 'duplicate_tool_call_id', requests: 0 } : { code: null, requests: 1 });
    });

    it('one id in two steps (each step numbering its calls from call_0) is refused on Anthropic, sending nothing, and sent on Chat Completions and Mistral, where the first use is finished', async () => {
      const outcome = await send(route, entry, [
        U(), new AssistantMessage('', [new ToolCall('call_0', 'lookup', { q: 'a' })]), new ToolResultMessage([new ToolResult('call_0', 'lookup', {}, 'r1')]),
        U('n'), new AssistantMessage('', [new ToolCall('call_0', 'search', { q: 'b' })]), new ToolResultMessage([new ToolResult('call_0', 'search', {}, 'r2')]), U('e'),
      ]);
      expect(outcome).toMatchObject(route === 'anthropic' ? { code: 'duplicate_tool_call_id', requests: 0 } : { code: null, requests: 1 });
    });
  });

  it('every built-in provider is classified by the key its wire format pairs results by', () => {
    // A provider whose wire format pairs results by tool NAME must be added to
    // PAIRING_KEYS as such, and its mapper must pair by that key: an empty or a
    // repeated id says nothing on such a wire.
    for (const provider of registeredProviders()) expect(PAIRING_KEYS).toHaveProperty([provider]);
    expect(Object.keys(PAIRING_KEYS).sort()).toEqual([...registeredProviders()].sort());
  });
});

// A second result for a call that a result of an earlier step already answered
// is a repeated result, refused as one on Anthropic and OpenAI Responses.
describe.each(ROUTES.flatMap((route) => ENTRIES.map((entry) => ({ route, entry }))))('$route, $entry: a call answered in an earlier step is not answered again', ({ route, entry }) => {
  it('a second result for it, after a later step\'s call, is refused as a repeated id on Anthropic and OpenAI Responses, sending nothing; Chat Completions and Mistral send it as stored', async () => {
    const messages = [U(), new AssistantMessage('', [call(route, 'c1')]), new ToolResultMessage([result(route, 'c1')]), new AssistantMessage('', [call(route, 'c2')]), new ToolResultMessage([result(route, 'c2'), result(route, 'c1', 'again')]), U('e')];
    await refusedOrAsStored(route, entry, messages, { code: 'duplicate_tool_call_id', requests: 0 });
  });
});

describe.each((['chat_completions', 'mistral'] as Route[]).flatMap((route) => ENTRIES.map((entry) => ({ route, entry }))))('$route, $entry: a late result', ({ route, entry }) => {
  it('a result for an earlier step\'s call that no result answered is sent as stored', async () => {
    const messages = [U(), new AssistantMessage('', [call(route, 'c1'), call(route, 'c3')]), new ToolResultMessage([result(route, 'c1')]), new AssistantMessage('', [call(route, 'c2')]), new ToolResultMessage([result(route, 'c2'), result(route, 'c3')]), U('e')];
    await refusedOrAsStored(route, entry, messages, refused);
  });
});
