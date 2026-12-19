import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

/**
 * Every client call a request sends is answered in it, and every result it
 * sends answers a call in it, checked on the WIRE BODY of the public send.
 * What is not is refused with `unreplayable_stored_content`, after every
 * other check.
 */

type Route = 'anthropic' | 'openai' | 'mistral' | 'chat_completions';
const ROUTES: readonly Route[] = ['anthropic', 'openai', 'mistral', 'chat_completions'];

const REPLIES: Record<Route, JsonObject> = {
  openai: {
    id: 'r1', model: 'm', status: 'completed',
    output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
    usage: { input_tokens: 1, output_tokens: 1 },
  },
  anthropic: {
    id: 'msg_1', type: 'message', role: 'assistant', model: 'm',
    content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
  },
  mistral: { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
  chat_completions: { id: 'c', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

async function send(route: Route, messages: Message[], options: JsonObject = {}): Promise<{ body: JsonObject | null; error: unknown; requests: number }> {
  const calls: HttpRequest[] = [];
  const reply = REPLIES[route];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const pending = route === 'chat_completions'
    ? Prism.text().using('openai', 'm', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : Prism.text().using(route, 'm', { transport, apiKey: 'k' });
  const error = await pending.withProviderOptions(options).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);

  return { body: calls.length > 0 ? (JSON.parse(String(calls[0]!.body)) as JsonObject) : null, error, requests: calls.length };
}

function refusedWith(error: unknown, code: string, requests: number): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe(code);
  expect(requests).toBe(0);
}

/** A call's result id on Responses (its call_id), none elsewhere. */
const rid = (route: Route, callId: string): string | null => (route === 'openai' ? callId : null);

describe('a result that names no call anywhere in the request', () => {
  for (const route of ROUTES) {
    it(`${route}: before any assistant turn: refused`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new ToolResultMessage([new ToolResult('x', 'f', {}, 'ok', rid(route, 'x'))]),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: beside the result of a call: refused`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
        new ToolResultMessage([new ToolResult('a', 'f', {}, 'ok', rid(route, 'a')), new ToolResult('x', 'f', {}, 'ok', rid(route, 'x'))]),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });
  }

  describe('openai: continuing a stored response (previous_response_id)', () => {
    const leading = (...callIds: string[]): Message[] => [
      new UserMessage('go'),
      new ToolResultMessage(callIds.map((callId) => new ToolResult(callId, 'f', {}, `ok ${callId}`, callId))),
      new UserMessage('next'),
    ];

    it('results before any assistant turn, each under its own call_id: sent', async () => {
      const { body, error } = await send('openai', leading('call_p', 'call_q'), { previous_response_id: 'resp_1' });

      expect(error).toBeNull();
      const outputs = ((body?.input ?? []) as JsonObject[]).filter((item) => item.type === 'function_call_output');
      expect(outputs.map((item) => [item.call_id, item.output])).toEqual([['call_p', 'ok call_p'], ['call_q', 'ok call_q']]);
    });

    it('the same with no previous_response_id: refused', async () => {
      const { error, requests } = await send('openai', leading('call_p'));

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it('two such results under one call_id: refused as a continuation not complete as given', async () => {
      const { error, requests } = await send('openai', leading('call_p', 'call_p'), { previous_response_id: 'resp_1' });

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it('such a result after an assistant turn: refused', async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('thinking'),
        new ToolResultMessage([new ToolResult('call_p', 'f', {}, 'ok', 'call_p')]),
        new UserMessage('next'),
      ], { previous_response_id: 'resp_1' });

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it('such a result whose call_id a call in the body carries: refused', async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('go'),
        new ToolResultMessage([new ToolResult('call_p', 'f', {}, 'early', 'call_p')]),
        new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_p')]),
        new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_p')]),
        new UserMessage('next'),
      ], { previous_response_id: 'resp_1' });

      expect(error).toBeInstanceOf(PrismError);
      expect(requests).toBe(0);
    });
  });
});

describe('a result that names only a later step\'s call', () => {
  for (const route of ROUTES) {
    it(`${route}: pairs with no call of the later step: refused, never sent`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
        new ToolResultMessage([new ToolResult('a', 'f', { q: 1 }, 'ok a', rid(route, 'a')), new ToolResult('b', 'f', { q: 2 }, 'early b', rid(route, 'b'))]),
        new UserMessage('more'),
        new AssistantMessage('', [new ToolCall('b', 'f', { q: 2 }, rid(route, 'b'))]),
        new ToolResultMessage([new ToolResult('b', 'f', { q: 2 }, 'ok b', rid(route, 'b'))]),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });
  }
});

describe('a client call no result answers', () => {
  for (const route of ROUTES) {
    it(`${route}: followed by a user message: refused`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: as the last message: refused`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: in an earlier turn, a later turn answered: refused`, async () => {
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
        new UserMessage('next'),
        new AssistantMessage('', [new ToolCall('b', 'f', { q: 2 }, rid(route, 'b'))]),
        new ToolResultMessage([new ToolResult('b', 'f', {}, 'ok', rid(route, 'b'))]),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: a result of any content, a status of running included, answers it`, async () => {
      const { error } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }, rid(route, 'a'))]),
        new ToolResultMessage([new ToolResult('a', 'f', {}, { status: 'running' }, rid(route, 'a'))]),
      ]);

      expect(error).toBeNull();
    });
  }

  it('anthropic: a pending server tool use is not a client call: sent', async () => {
    const { error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 'searching' }, { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'q' } }] }),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
  });

  it('openai: a pending mcp call is not a client call: sent', async () => {
    const { error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [], { output_items: [{ type: 'message', id: 'msg_0', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'calling' }] }, { type: 'mcp_call', id: 'mcp_1', name: 'lookup', server_label: 's', arguments: '{}' }] }),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
  });
});

describe('stored lists that hold a value that is not an object', () => {
  it('anthropic: beside a tool_use with an empty id: refused as having no id', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [5, { type: 'tool_use', id: '', name: 'f', input: {} }] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'invalid_tool_call_id', requests);
  });

  it('anthropic: beside an answered call whose arguments cannot be used: refused, never sent with {}', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad')], { content_blocks: [5] }),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'ok')]),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('anthropic: in an earlier message, beside a later answered call whose arguments cannot be used: refused as stored content', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [5] }),
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad')], { content_blocks: [] }),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'ok')]),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('anthropic: beside an UNANSWERED call whose arguments cannot be used: that call is refused as malformed', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad')], { content_blocks: [5] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'malformed_tool_call_arguments', requests);
  });

  it('openai: beside an answered call whose arguments cannot be used: refused, never sent with "{}"', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad', 'call_a')], { output_items: [5] }),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'ok', 'call_a')]),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });
});

describe('openai: a stored item under a call\'s item id with another call_id', () => {
  const sameItemId = (args: string | JsonObject): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [new ToolCall('fc_1', 'f', args, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_Y', name: 'f', arguments: '{"q":1}' }] }),
    new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_1')]),
  ];
  // A later step whose result contradicts its call under an id another step repeats: a pairing refusal.
  const contradiction: Message[] = [
    new AssistantMessage('', [new ToolCall('fc_7', 'f', { q: 'a' }, 'call_7')]),
    new ToolResultMessage([new ToolResult('fc_7', 'f', { q: 'a' }, 'ok', 'call_7')]),
    new AssistantMessage('', [new ToolCall('fc_8', 'f', { q: 'b' }, 'call_7')]),
    new ToolResultMessage([new ToolResult('fc_8', 'f', { q: 'a' }, 'ok', 'call_7')]),
  ];

  it('beside the call it contradicts, answered: refused as stored content', async () => {
    const { error, requests } = await send('openai', [...sameItemId({ q: 1 }), new UserMessage('next')]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('is refused as stored content before a pairing contradiction elsewhere in the request', async () => {
    const { error, requests } = await send('openai', [...sameItemId({ q: 1 }), ...contradiction, new UserMessage('next')]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('claims an answered call whose arguments cannot be used: refused, never sent with "{}"', async () => {
    const { error, requests } = await send('openai', [...sameItemId('{bad'), ...contradiction, new UserMessage('next')]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });
});

describe('openai: calls sharing a call_id, fewer of them answered', () => {
  const later: Message[] = [
    new AssistantMessage('', [new ToolCall('fc_2', 'f', { q: 2 }, 'call_x'), new ToolCall('fc_3', 'f', { q: 3 }, 'call_x')]),
    new ToolResultMessage([new ToolResult('fc_2', 'f', {}, 'ok', 'call_x')]),
    new UserMessage('next'),
  ];

  it('refused as a call id two calls share', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')]),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_1')]),
      ...later,
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('after a stored call nothing holds or answers: the pairing refusal comes first', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')], { output_items: [
        { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{"q":1}' },
        { type: 'function_call', id: 'fc_s', call_id: 'call_s', name: 'f', arguments: '{"q":9}' },
      ] }),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_1')]),
      ...later,
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});
