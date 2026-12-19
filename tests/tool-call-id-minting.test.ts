import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCallEvent,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, ToolCall } from '../src/index.js';

/**
 * A tool call a provider response carries with no id, or an empty one, gets a
 * fresh id when the response is read: `<provider>_` and a ULID, or on Mistral
 * nine characters of `[a-zA-Z0-9]`. It is random, kept like a provider's own
 * id, and the next request of the conversation is sent under it.
 */

type Route = 'anthropic' | 'openai' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'openai', 'chat', 'mistral'];

const CROCKFORD = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';
const ALNUM = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz';

/** Whether `id` is a minted id of `route`. */
function isMinted(route: Route, id: string): boolean {
  if (route === 'mistral') return id.length === 9 && [...id].every((char) => ALNUM.includes(char));
  const prefix = route === 'anthropic' ? 'anthropic_' : 'openai_';
  const rest = id.slice(prefix.length);
  return id.startsWith(prefix) && rest.length === 26 && [...rest].every((char) => CROCKFORD.includes(char));
}

const provider = (route: Route): string => (route === 'chat' ? 'openai' : route);
const config = (route: Route, extra: JsonObject | Record<string, unknown>): Record<string, unknown> => (route === 'chat' ? { apiKey: 'k', apiFormat: 'chat_completions', ...extra } : { apiKey: 'k', ...extra });

/**
 * A reply holding two tool calls, each with `id` (absent when undefined). It
 * finishes as a stop: this port runs no tool loop, and reads the calls as
 * they are.
 */
function replyWith(route: Route, id: string | undefined): JsonObject {
  const withId = (call: JsonObject): JsonObject => (id === undefined ? call : { ...call, id });
  if (route === 'anthropic') {
    return {
      id: 'msg_1', type: 'message', role: 'assistant', model: 'm', stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
      content: [withId({ type: 'tool_use', name: 'probe', input: { q: 'a' } }), withId({ type: 'tool_use', name: 'probe', input: { q: 'b' } })],
    };
  }
  if (route === 'openai') {
    return {
      id: 'r1', model: 'm', status: 'completed', usage: { input_tokens: 1, output_tokens: 1 },
      output: [withId({ type: 'function_call', call_id: 'call_a', name: 'probe', arguments: '{"q":"a"}' }), withId({ type: 'function_call', call_id: 'call_b', name: 'probe', arguments: '{"q":"b"}' })],
    };
  }
  return {
    id: 'c1', model: 'm', usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 },
    choices: [{ index: 0, finish_reason: 'stop', message: { role: 'assistant', content: '', tool_calls: [
      withId({ type: 'function', function: { name: 'probe', arguments: '{"q":"a"}' } }),
      withId({ type: 'function', function: { name: 'probe', arguments: '{"q":"b"}' } }),
    ] } }],
  };
}

const TEXT_REPLY: Record<Route, JsonObject> = {
  openai: { id: 'r2', model: 'm', status: 'completed', output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_2', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  chat: { id: 'c2', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } },
  mistral: { id: 'c2', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

function replying(replies: JsonObject[]): { transport: HttpTransport; calls: HttpRequest[] } {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    const reply = replies[calls.length] ?? replies.at(-1)!;
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };

  return { transport, calls };
}

/** The ids the tool calls of a sent body go out under (the pairing id: call_id on Responses). */
function sentCallIds(route: Route, request: HttpRequest | undefined): string[] {
  const body = JSON.parse(String(request?.body ?? '{}')) as JsonObject;
  if (route === 'openai') return (body.input as JsonObject[]).filter((item) => item.type === 'function_call').map((item) => String(item.call_id));
  const messages = body.messages as JsonObject[];
  if (route === 'anthropic') return messages.flatMap((message) => (Array.isArray(message.content) ? (message.content as JsonObject[]) : [])).filter((block) => block.type === 'tool_use').map((block) => String(block.id));
  return messages.flatMap((message) => (Array.isArray(message.tool_calls) ? (message.tool_calls as JsonObject[]) : [])).map((call) => String(call.id));
}

describe('a tool call read with no id gets a fresh one', () => {
  // A Responses call with no item id has none made up: it is read under its
  // call_id, and sent with no item id.
  for (const [label, id] of [['no item id', undefined], ['an empty item id', '']] as const) {
    it(`openai: a response whose calls carry ${label} is read under their call_ids, and the next request sends no item id`, async () => {
      const { transport, calls } = replying([replyWith('openai', id), TEXT_REPLY.openai]);
      const response = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();

      expect(response.toolCalls.map((call) => [call.id, call.resultId, call.providerItemId])).toEqual([['call_a', 'call_a', null], ['call_b', 'call_b', null]]);
      const history: Message[] = [
        new UserMessage('go'),
        new AssistantMessage('', response.toolCalls),
        new ToolResultMessage(response.toolCalls.map((call) => new ToolResult(call.id, call.name, call.parsedArguments() as JsonObject, `ok ${call.id}`, call.resultId))),
      ];
      await Prism.text().using('openai', 'm', config('openai', { transport })).withMessages(history).asText();

      const input = (JSON.parse(String(calls[1]!.body)) as { input: JsonObject[] }).input;
      const sent = input.filter((item) => item.type === 'function_call');
      expect(sent.map((item) => item.call_id)).toEqual(['call_a', 'call_b']);
      for (const item of sent) expect(item).not.toHaveProperty('id');
    });
  }

  for (const route of ROUTES) {
    for (const [label, id] of route === 'openai' ? [] : [['no id', undefined], ['an empty id', '']] as const) {
      it(`${route}: a response whose calls carry ${label} is read with fresh, distinct ids, and the next request is sent under them`, async () => {
        const { transport, calls } = replying([replyWith(route, id), TEXT_REPLY[route]]);
        const response = await Prism.text().using(provider(route), 'm', config(route, { transport })).withPrompt('go').asText();

        const ids = response.toolCalls.map((call) => call.id);
        expect(ids).toHaveLength(2);
        for (const minted of ids) expect(isMinted(route, minted)).toBe(true);
        expect(new Set(ids).size).toBe(2);

        const history: Message[] = [
          new UserMessage('go'),
          new AssistantMessage('', response.toolCalls),
          new ToolResultMessage(response.toolCalls.map((call) => new ToolResult(call.id, call.name, call.parsedArguments() as JsonObject, `ok ${call.id}`, call.resultId))),
        ];
        const next = await Prism.text().using(provider(route), 'm', config(route, { transport })).withMessages(history).asText().then(() => null, (thrown: unknown) => thrown);

        expect(next).toBeNull();
        expect(calls).toHaveLength(2);
        expect(sentCallIds(route, calls[1])).toEqual(ids);
      });
    }

    it(`${route}: a call the provider gave an id keeps it`, async () => {
      const reply = replyWith(route, 'call_kept');
      // The second call under an id of its own: one response's calls under one id are refused (below).
      const second = (route === 'anthropic' ? reply.content : route === 'openai' ? reply.output : ((reply.choices as JsonObject[])[0]!.message as JsonObject).tool_calls) as JsonObject[];
      second[1]!.id = 'call_other';
      const { transport } = replying([reply]);
      const response = await Prism.text().using(provider(route), 'm', config(route, { transport })).withPrompt('go').asText();

      expect(response.toolCalls.map((call) => call.id)).toEqual(['call_kept', 'call_other']);
    });

    // On Responses the model's call id is the call_id (below); a repeated item id alone repeats none.
    if (route !== 'openai') it(`${route}: two calls the provider gave one id: refused when received, as a repeated id`, async () => {
      const { transport } = replying([replyWith(route, 'call_kept')]);
      const error = await Prism.text().using(provider(route), 'm', config(route, { transport })).withPrompt('go').asText().then(() => null, (thrown: unknown) => thrown);

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('duplicate_tool_call_id');
    });

    if (route !== 'openai') it(`${route}: the same response read twice gets different ids`, async () => {
      const { transport } = replying([replyWith(route, undefined)]);
      const first = await Prism.text().using(provider(route), 'm', config(route, { transport })).withPrompt('go').asText();
      const second = await Prism.text().using(provider(route), 'm', config(route, { transport })).withPrompt('go').asText();

      expect(first.toolCalls[0]!.id).not.toBe(second.toolCalls[0]!.id);
    });
  }
});

const frames = (events: unknown[]): HttpStreamTransport => () => Promise.resolve({
  status: 200,
  headers: {},
  chunks: (async function* () {
    yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join('') + 'data: [DONE]\n\n';
  })(),
});

/** Stream events holding one tool call with `id` (absent when undefined). */
function streamWith(route: Route, id: string | undefined): unknown[] {
  const withId = (call: JsonObject): JsonObject => (id === undefined ? call : { ...call, id });
  if (route === 'anthropic') {
    return [
      { type: 'message_start', message: { id: 'm1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
      { type: 'content_block_start', index: 0, content_block: withId({ type: 'tool_use', name: 'probe', input: {} }) },
      { type: 'content_block_delta', index: 0, delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } },
      { type: 'content_block_stop', index: 0 },
      { type: 'message_stop' },
    ];
  }
  if (route === 'openai') {
    const item = { type: 'function_call', name: 'probe', arguments: '{"q":"a"}', ...(id === undefined ? {} : { id, call_id: id }) };
    return [{ type: 'response.output_item.done', item }];
  }
  return [
    { id: 'c', model: 'm', choices: [{ index: 0, delta: { tool_calls: [withId({ index: 0, type: 'function', function: { name: 'probe', arguments: '{"q":"a"}' } })] }, finish_reason: null }] },
    { id: 'c', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
  ];
}

async function streamedCalls(route: Route, events: unknown[]): Promise<ToolCall[]> {
  const seen: ToolCall[] = [];
  for await (const event of Prism.text().using(provider(route), 'm', config(route, { streamTransport: frames(events) })).withPrompt('p').asStream()) {
    if (event instanceof ToolCallEvent) seen.push(event.toolCall);
  }

  return seen;
}

describe('a streamed tool call with no id gets a fresh one', () => {
  for (const route of ROUTES) {
    for (const [label, id] of [['no id', undefined], ['an empty id', '']] as const) {
      it(`${route}: a streamed call with ${label} is read with a fresh id`, async () => {
        const calls = await streamedCalls(route, streamWith(route, id));

        expect(calls).toHaveLength(1);
        expect(isMinted(route, calls[0]!.id)).toBe(true);
      });
    }

    it(`${route}: a streamed call the provider gave an id keeps it`, async () => {
      const calls = await streamedCalls(route, streamWith(route, 'call_kept'));

      expect(calls.map((call) => call.id)).toEqual(['call_kept']);
    });
  }

  for (const route of ['chat', 'mistral'] as const) {
    it(`${route}: the first id a streamed call's fragments carry is kept`, async () => {
      const calls = await streamedCalls(route, [
        { id: 'c', model: 'm', choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'abcdefghi', type: 'function', function: { name: 'probe', arguments: '{"q":' } }] }, finish_reason: null }] },
        { id: 'c', model: 'm', choices: [{ index: 0, delta: { tool_calls: [{ index: 0, id: 'jklmnopqr', function: { arguments: '"a"}' } }] }, finish_reason: null }] },
        { id: 'c', model: 'm', choices: [{ index: 0, delta: {}, finish_reason: 'tool_calls' }] },
      ]);

      expect(calls.map((call) => call.id)).toEqual(['abcdefghi']);
    });
  }
});

describe('OpenAI Responses: a call with no call_id gets a fresh one', () => {
  /** A reply holding two function_calls with item ids, each with `callId` as its call_id (absent when undefined). */
  const replyWithCallId = (callId: string | undefined, itemIds = true): JsonObject => ({
    id: 'r1', model: 'm', status: 'completed', usage: { input_tokens: 1, output_tokens: 1 },
    output: ['a', 'b'].map((q) => ({
      type: 'function_call',
      ...(itemIds ? { id: `fc_${q}` } : {}),
      ...(callId === undefined ? {} : { call_id: callId }),
      name: 'probe',
      arguments: `{"q":"${q}"}`,
    })),
  });

  for (const [label, callId] of [['no call_id', undefined], ['an empty call_id', '']] as const) {
    it(`a response whose calls carry ${label} is read with fresh, distinct call_ids, and the next request pairs under them`, async () => {
      const { transport, calls } = replying([replyWithCallId(callId), TEXT_REPLY.openai]);
      const response = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();

      expect(response.toolCalls.map((call) => call.id)).toEqual(['fc_a', 'fc_b']);
      const callIds = response.toolCalls.map((call) => call.resultId ?? '');
      for (const minted of callIds) expect(isMinted('openai', minted)).toBe(true);
      expect(new Set(callIds).size).toBe(2);

      const history: Message[] = [
        new UserMessage('go'),
        new AssistantMessage('', response.toolCalls),
        new ToolResultMessage(response.toolCalls.map((call) => new ToolResult(call.id, call.name, call.parsedArguments() as JsonObject, `ok ${call.id}`, call.resultId))),
      ];
      await Prism.text().using('openai', 'm', config('openai', { transport })).withMessages(history).asText();

      const input = (JSON.parse(String(calls[1]!.body)) as { input: JsonObject[] }).input;
      expect(input.filter((item) => item.type === 'function_call').map((item) => [item.id, item.call_id])).toEqual([['fc_a', callIds[0]], ['fc_b', callIds[1]]]);
      expect(input.filter((item) => item.type === 'function_call_output').map((item) => item.call_id)).toEqual(callIds);
    });
  }

  it('a call with neither an item id nor a call_id gets a fresh call_id, is read under it, and has no item id', async () => {
    const { transport } = replying([replyWithCallId(undefined, false)]);
    const response = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();

    const callIds = response.toolCalls.map((call) => call.resultId ?? '');
    for (const minted of callIds) expect(isMinted('openai', minted)).toBe(true);
    expect(new Set(callIds).size).toBe(2);
    expect(response.toolCalls.map((call) => call.id)).toEqual(callIds);
    expect(response.toolCalls.map((call) => call.providerItemId)).toEqual([null, null]);
  });

  it('the same response read twice gets different call_ids', async () => {
    const { transport } = replying([replyWithCallId(undefined)]);
    const first = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();
    const second = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();

    expect(first.toolCalls[0]!.resultId).not.toBe(second.toolCalls[0]!.resultId);
  });

  it('a call the provider gave a call_id keeps it', async () => {
    const reply = replyWithCallId('call_kept');
    ((reply.output as JsonObject[])[1]!).call_id = 'call_other';
    const { transport } = replying([reply]);
    const response = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText();

    expect(response.toolCalls.map((call) => call.resultId)).toEqual(['call_kept', 'call_other']);
  });

  it('two calls the provider gave one call_id: refused when received, as a repeated id', async () => {
    const { transport } = replying([replyWithCallId('call_kept')]);
    const error = await Prism.text().using('openai', 'm', config('openai', { transport })).withPrompt('go').asText().then(() => null, (thrown: unknown) => thrown);

    expect(error).toBeInstanceOf(PrismError);
    expect((error as PrismError).code).toBe('duplicate_tool_call_id');
  });

  for (const [label, callId] of [['no call_id', undefined], ['an empty call_id', '']] as const) {
    it(`a streamed call with an item id and ${label} keeps its item id as its id, and is answered under a fresh call_id`, async () => {
      const item = { type: 'function_call', id: 'fc_1', name: 'probe', arguments: '{"q":"a"}', ...(callId === undefined ? {} : { call_id: callId }) };
      const seen: ToolCallEvent[] = [];
      for await (const event of Prism.text().using('openai', 'm', config('openai', { streamTransport: frames([{ type: 'response.output_item.done', item }]) })).withPrompt('p').asStream()) {
        if (event instanceof ToolCallEvent) seen.push(event);
      }

      expect(seen).toHaveLength(1);
      expect(seen[0]!.toolCall.id).toBe('fc_1');
      expect(seen[0]!.toolCall.providerItemId).toBe('fc_1');
      expect(isMinted('openai', seen[0]!.toolCall.resultId ?? '')).toBe(true);
      expect(seen[0]!.messageId).toBe('fc_1');
    });
  }

  it('a streamed call with neither an item id nor a call_id gets a fresh call_id, is read under it, and has no item id', async () => {
    const item = { type: 'function_call', name: 'probe', arguments: '{"q":"a"}' };
    const seen: ToolCallEvent[] = [];
    for await (const event of Prism.text().using('openai', 'm', config('openai', { streamTransport: frames([{ type: 'response.output_item.done', item }]) })).withPrompt('p').asStream()) {
      if (event instanceof ToolCallEvent) seen.push(event);
    }

    expect(isMinted('openai', seen[0]!.toolCall.resultId ?? '')).toBe(true);
    expect(seen[0]!.toolCall.id).toBe(seen[0]!.toolCall.resultId);
    expect(seen[0]!.toolCall.providerItemId).toBeNull();
  });
});
