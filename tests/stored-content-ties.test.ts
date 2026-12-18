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
 * How replayed stored provider content (Anthropic `content_blocks`, OpenAI
 * Responses `output_items`) ties to the tool calls of its message, checked on
 * the WIRE BODY of the public send.
 */

type Route = 'anthropic' | 'openai';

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
};

async function send(route: Route, messages: Message[]): Promise<{ body: JsonObject | null; error: unknown; requests: number }> {
  const calls: HttpRequest[] = [];
  const reply = REPLIES[route];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const error = await Prism.text().using(route, 'm', { transport, apiKey: 'k' }).withMessages(messages).asText().then(() => null, (thrown: unknown) => thrown);

  return { body: calls.length > 0 ? (JSON.parse(String(calls[0]!.body)) as JsonObject) : null, error, requests: calls.length };
}

/** The blocks of every Anthropic message sent, in order. */
function blocksOf(body: JsonObject | null): JsonObject[] {
  return ((body?.messages ?? []) as { content: JsonObject[] | string }[]).flatMap((message) => (Array.isArray(message.content) ? message.content : []));
}

function refusedWith(error: unknown, code: string, requests: number): void {
  expect(error).toBeInstanceOf(PrismError);
  expect((error as PrismError).code).toBe(code);
  expect(requests).toBe(0);
}

describe('a tool call no stored block holds (Anthropic)', () => {
  it('is appended after the stored blocks and sent', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'a' }), new ToolCall('toolu_2', 'probe', { q: 'b' })], {
        content_blocks: [{ type: 'text', text: 'working' }, { type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'a' }, 'ok a'), new ToolResult('toolu_2', 'probe', { q: 'b' }, 'ok b')]),
    ]);

    expect(error).toBeNull();
    const assistant = ((body?.messages ?? []) as { role: string; content: JsonObject[] }[]).find((message) => message.role === 'assistant')!;
    expect(assistant.content.map((block) => [block.type, block.id])).toEqual([['text', undefined], ['tool_use', 'toolu_1'], ['tool_use', 'toolu_2']]);
  });

  it('is appended under an id of its own when its id is a stored block\'s', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'b' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
    ]);

    // The stored block holds no call of its message (its input is not the
    // call's): it keeps its id, and the call is appended after it under one
    // of its own.
    expect(error).toBeNull();
    expect(blocksOf(body).filter((block) => block.type === 'tool_use').map((block) => [block.id, block.input])).toEqual([['toolu_1', { q: 'a' }], ['toolu_1_1', { q: 'b' }]]);
  });

  it('a result naming both that call and the stored block it shares an id with is refused, sending nothing', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'b' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'b' }, 'ok b')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('with arguments that cannot be parsed is refused as malformed, even when answered', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'a' }), new ToolCall('toolu_2', 'probe', '{bad')], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'a' }, 'ok a'), new ToolResult('toolu_2', 'probe', {}, 'ok b')]),
    ]);

    refusedWith(error, 'malformed_tool_call_arguments', requests);
  });

  it('with arguments that cannot be parsed, on a message with no stored content, is sent with {} once answered', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_2', 'probe', '{bad')]),
      new ToolResultMessage([new ToolResult('toolu_2', 'probe', {}, 'ok b')]),
    ]);

    expect(error).toBeNull();
    expect(blocksOf(body).filter((block) => block.type === 'tool_use').map((block) => block.input)).toEqual([{}]);
  });
});

describe('a tool call no stored item holds (OpenAI Responses)', () => {
  it('with arguments that cannot be parsed is refused as malformed, even when answered', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'probe', '{bad', 'call_2')], {
        output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'probe', arguments: '{"q":"a"}' }],
      }),
      new ToolResultMessage([new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1'), new ToolResult('fc_2', 'probe', {}, 'ok b', 'call_2')]),
    ]);

    refusedWith(error, 'malformed_tool_call_arguments', requests);
  });

  it('with arguments that cannot be parsed, on a message with no stored items, is sent with {} once answered', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_2', 'probe', '{bad', 'call_2')]),
      new ToolResultMessage([new ToolResult('fc_2', 'probe', {}, 'ok b', 'call_2')]),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call').map((item) => item.arguments)).toEqual(['{}']);
  });

  it('a stored function_call with an empty item id and a usable call_id is sent without an id key', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1')], {
        output_items: [{ type: 'function_call', id: '', call_id: 'call_1', name: 'probe', arguments: '{"q":"a"}' }],
      }),
      new ToolResultMessage([new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1')]),
    ]);

    expect(error).toBeNull();
    const calls = ((body?.input ?? []) as JsonObject[]).filter((item) => item.type === 'function_call');
    expect(calls).toHaveLength(1);
    expect(Object.hasOwn(calls[0]!, 'id')).toBe(false);
    expect(calls[0]!.call_id).toBe('call_1');
  });
});

describe('a stored Anthropic block with no id', () => {
  it('a tool_use block with no id key is refused as having no id, sending nothing', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', name: 'probe', input: { q: 'a' } }] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'invalid_tool_call_id', requests);
  });

  it('a tool_result block with no tool_use_id key is refused as having no id, sending nothing', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_result', content: 'stray' }] }),
      new UserMessage('next'),
    ]);

    refusedWith(error, 'invalid_tool_call_id', requests);
  });

  for (const [label, block] of [
    ['with no tool_use_id key', { type: 'web_search_tool_result', content: [] }],
    ['with a tool_use_id of ""', { type: 'web_search_tool_result', tool_use_id: '', content: [] }],
    ['with a numeric tool_use_id', { type: 'code_execution_tool_result', tool_use_id: 5, content: {} }],
  ] as const) {
    it(`a server tool result block ${label} is refused as having no id, sending nothing`, async () => {
      const { error, requests } = await send('anthropic', [
        new UserMessage('go'),
        new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 't' }, block as JsonObject] }),
        new UserMessage('next'),
      ]);

      refusedWith(error, 'invalid_tool_call_id', requests);
    });
  }

  it('other block types need no id', async () => {
    const { error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 'hello' }] }),
      new UserMessage('next'),
    ]);

    expect(error).toBeNull();
  });
});

describe('stored content ties to its call by id and arguments, never by name', () => {
  it('anthropic: a stored tool_use with the call\'s id and input but another name holds the call', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'a' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'renamed', input: { q: 'a' } }],
      }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'a' }, 'ok a')]),
    ]);

    expect(error).toBeNull();
    const uses = blocksOf(body).filter((block) => block.type === 'tool_use');
    expect(uses.map((block) => [block.id, block.name])).toEqual([['toolu_1', 'renamed']]);
  });

  it('openai: a stored function_call with the call\'s ids and arguments but another name holds the call', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1')], {
        output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'renamed', arguments: '{"q":"a"}' }],
      }),
      new ToolResultMessage([new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1')]),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call').map((item) => [item.id, item.call_id, item.name])).toEqual([['fc_1', 'call_1', 'renamed']]);
  });

  it('openai: a result is sent under its call\'s call_id, never its item id', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'probe', { q: 'b' }, 'call_2')]),
      new ToolResultMessage([new ToolResult('fc_2', 'probe', { q: 'b' }, 'ok b', 'call_2'), new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1')]),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output])).toEqual([['call_2', 'ok b'], ['call_1', 'ok a']]);
  });

  it('openai: a result whose id names no call is sent as the output of the call sent under its call_id', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1')]),
      new ToolResultMessage([new ToolResult('fc_9', 'probe', { q: 'a' }, 'ok a', 'call_1')]),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output])).toEqual([['call_1', 'ok a']]);
  });

  it('openai: a result whose id names no call, and whose name is not that of the call sent under its call_id, is refused, sending nothing', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'delete', { q: 'a' }, 'call_1')]),
      new ToolResultMessage([new ToolResult('fc_9', 'lookup', {}, 'stray', 'call_1')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: a result whose id names one call and whose call_id another is refused, sending nothing', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'probe', { q: 'b' }, 'call_2')]),
      new ToolResultMessage([new ToolResult('fc_2', 'probe', { q: 'a' }, 'ok a', 'call_1'), new ToolResult('fc_1', 'probe', { q: 'b' }, 'ok b', 'call_2')]),
    ]);

    refusedWith(error, 'unresolved_tool_result', requests);
  });
});

/**
 * Conversations the wire property test once drew, reduced and pinned here so
 * they hold whatever that test's seeds draw.
 */
describe('fixed cases from the wire property', () => {
  it('openai: a result whose id names no call, carrying a call\'s call_id, is sent as that call\'s output', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('', 'f', { q: 1 }, 'fc_a')], {
        output_items: [{ type: 'function_call', id: '', call_id: 'fc_a', name: 'f', arguments: '{"q":1}' }],
      }),
      new ToolResultMessage([new ToolResult('ghost_1', 'f', {}, 'stray', 'fc_a')]),
      new UserMessage('end'),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call')).toEqual([{ type: 'function_call', call_id: 'fc_a', name: 'f', arguments: '{"q":1}' }]);
    expect(items.filter((item) => item.type === 'function_call_output')).toEqual([{ type: 'function_call_output', call_id: 'fc_a', output: 'stray' }]);
  });

  it('anthropic: two calls sharing an id and arguments: the stored block holds the first, and is sent under its stored name', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('fc_b', 'f', { q: 1 }), new ToolCall('a', 'f', { q: 2 }), new ToolCall('fc_b', 'g', { q: 1 })], {
        content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_use', id: 'fc_b', name: 'g', input: { q: 1 } }],
      }),
      new ToolResultMessage([new ToolResult('fc_b', 'g', { q: 1 }, 'out g'), new ToolResult('fc_b', 'f', { q: 1 }, 'out f')]),
      new UserMessage('end'),
    ]);

    expect(error).toBeNull();
    const blocks = blocksOf(body);
    expect(blocks.filter((block) => block.type === 'tool_use')).toEqual([
      { type: 'tool_use', id: 'fc_b', name: 'g', input: { q: 1 } },
      { type: 'tool_use', id: 'a', name: 'f', input: { q: 2 } },
      { type: 'tool_use', id: 'fc_b_1', name: 'g', input: { q: 1 } },
    ]);
    expect(blocks.filter((block) => block.type === 'tool_result').map((block) => [block.tool_use_id, block.content])).toEqual([['fc_b', 'out f'], ['fc_b_1', 'out g']]);
  });

  it('anthropic: a stored block whose input cannot be used never holds a call whose arguments cannot be used either', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('call_b', 'g', '{bad'), new ToolCall('call_a', 'f', { q: 1 }), new ToolCall('call_b', 'g', { q: 2 })], {
        content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_use', id: 'call_b', name: 'f', input: '{bad' }],
      }),
      new ToolResultMessage([new ToolResult('call_a', 'f', { q: 1 }, 'out a'), new ToolResult('call_b', 'g', {}, 'out bad'), new ToolResult('call_b', 'g', { q: 2 }, 'out b')]),
      new UserMessage('end'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: a stored item whose arguments cannot be used never holds a call whose arguments cannot be used either', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('a', 'f', ']'), new ToolCall('a', 'g', { q: 1 })], {
        output_items: [
          { type: 'function_call', id: '', call_id: 'a', name: 'g', arguments: '{bad' },
          { type: 'function_call', id: 'a', call_id: 'a', name: 'g', arguments: '{"q":1}' },
        ],
      }),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'out bad'), new ToolResult('a', 'g', { q: 1 }, 'out g')]),
      new UserMessage('end'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});

/**
 * A call whose arguments cannot be used is held only by the provider's own
 * record of it: a stored block or item with its id, its tool name and the
 * very same raw argument text. Anything else (another name, other text, a
 * {} placeholder) holds no such call: it is appended, and the refusals
 * decide.
 */
describe('a call with unusable arguments and the stored record of it', () => {
  it('anthropic: the identical record holds the answered call, sent with {}', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('t1', 'f', '{bad')], { content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_use', id: 't1', name: 'f', input: '{bad' }] }),
      new ToolResultMessage([new ToolResult('t1', 'f', {}, 'failed')]),
      new UserMessage('end'),
    ]);

    expect(error).toBeNull();
    const blocks = blocksOf(body);
    expect(blocks.filter((block) => block.type === 'tool_use')).toEqual([{ type: 'tool_use', id: 't1', name: 'f', input: {} }]);
    expect(blocks.filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id)).toEqual(['t1']);
  });

  for (const [label, block] of [
    ['other raw text', { type: 'tool_use', id: 't1', name: 'f', input: '{worse' }],
    ['another name', { type: 'tool_use', id: 't1', name: 'g', input: '{bad' }],
    ['a {} placeholder', { type: 'tool_use', id: 't1', name: 'f', input: {} }],
  ] as const) {
    it(`anthropic: a stored block with ${label} holds no such call, so the clashing id is refused`, async () => {
      const { error, requests } = await send('anthropic', [
        new UserMessage('q'),
        new AssistantMessage('t', [new ToolCall('t1', 'f', '{bad')], { content_blocks: [{ type: 'text', text: 't' }, block as JsonObject] }),
        new ToolResultMessage([new ToolResult('t1', 'f', {}, 'failed')]),
        new UserMessage('end'),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      // The appended call's id clashes with the unheld stored one, and that
      // check comes first: one code, every time.
      expect((error as PrismError).code).toBe('duplicate_tool_call_id');
      expect(requests).toBe(0);
    });
  }

  it('openai: the identical record holds the answered call, sent once with {}', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('fc_1', 'f', '{bad', 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{bad' }] }),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'failed', 'call_1')]),
      new UserMessage('end'),
    ]);

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call').map((item) => [item.call_id, item.arguments])).toEqual([['call_1', '{}']]);
    expect(items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id)).toEqual(['call_1']);
  });

  for (const [label, item] of [
    ['other raw text', { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{worse' }],
    ['another name', { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'g', arguments: '{bad' }],
    ['a {} placeholder', { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{}' }],
  ] as const) {
    it(`openai: a stored item with ${label} holds no such call, so the clashing id is refused`, async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('q'),
        new AssistantMessage('t', [new ToolCall('fc_1', 'f', '{bad', 'call_1')], { output_items: [item as JsonObject] }),
        new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'failed', 'call_1')]),
        new UserMessage('end'),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      // The appended call's id clashes with the unheld stored one, and that
      // check comes first: one code, every time.
      expect((error as PrismError).code).toBe('duplicate_tool_call_id');
      expect(requests).toBe(0);
    });
  }
});

/**
 * Arguments a result states are a claim about its call: concrete ones (not
 * absent, not {}) against a call or stored entry whose arguments cannot be
 * read contradict it. Shared with the other cores.
 */
describe('a result stating arguments against an entry whose arguments cannot be read', () => {
  it('anthropic: two results stating arguments, for a call and a stored tool_use with unreadable input holding none, are refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: '1' })], { content_blocks: [{ type: 'tool_use', id: 'a', name: 'f', input: '{bad' }] }),
      new ToolResultMessage([new ToolResult('a', 'f', { q: '1' }, 'one'), new ToolResult('a', 'f', { q: '1' }, 'two')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: two results stating arguments, for a call and a stored function_call with unreadable arguments holding none, are refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: '1' })], { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'a', name: 'f', arguments: '{bad' }] }),
      new ToolResultMessage([new ToolResult('a', 'f', { q: '1' }, 'one'), new ToolResult('a', 'f', { q: '1' }, 'two')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('anthropic: a result stating arguments against the answered malformed call it ties to by identical record is refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad'), new ToolCall('a', 'f', { q: '1' })], { content_blocks: [{ type: 'tool_use', id: 'a', name: 'f', input: '{bad' }] }),
      new ToolResultMessage([new ToolResult('a', 'f', { q: '1' }, 'one'), new ToolResult('a', 'f', { q: '1' }, 'two')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: a result stating arguments against the held malformed call of a shared call_id is refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_x', 'f', '{bad', 'a'), new ToolCall('b', 'f', { q: '1' }, 'a')], { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'a', name: 'f', arguments: '{bad' }] }),
      new ToolResultMessage([new ToolResult('fc_x', 'f', { q: '1' }, 'one', 'a'), new ToolResult('b', 'f', { q: '1' }, 'two', 'a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: the same shape with results stating {} is sent', async () => {
    const { error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_x', 'f', '{bad', 'a'), new ToolCall('b', 'f', { q: '1' }, 'a')], { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'a', name: 'f', arguments: '{bad' }] }),
      new ToolResultMessage([new ToolResult('fc_x', 'f', {}, 'one', 'a'), new ToolResult('b', 'f', {}, 'two', 'a')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
  });

  // Stored entries holding no call, sharing an id: results take them in
  // order, and must not contradict the call each states.
  const storedOnly: Record<'anthropic' | 'openai', (args: JsonObject) => Message[]> = {
    anthropic: (args) => [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'a', name: 'f', input: '{bad' }, { type: 'tool_use', id: 'a', name: 'f', input: { d: 1 } }] }),
      new ToolResultMessage([new ToolResult('a', 'f', args, 'one'), new ToolResult('a', 'f', args, 'two')]),
      new UserMessage('again'),
    ],
    openai: (args) => [
      new UserMessage('go'),
      new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'x1', call_id: 'a', name: 'f', arguments: '{bad' }, { type: 'function_call', id: 'x2', call_id: 'a', name: 'f', arguments: '{"d":1}' }] }),
      new ToolResultMessage([new ToolResult('a', 'f', args, 'one'), new ToolResult('a', 'f', args, 'two')]),
      new UserMessage('again'),
    ],
  };
  for (const route of ['anthropic', 'openai'] as const) {
    for (const args of [{ q: '1' }, { d: 1 }]) {
      it(`${route}: results stating ${JSON.stringify(args)} for stored entries holding no call, one unreadable, are refused`, async () => {
        const { error, requests } = await send(route, storedOnly[route](args));

        refusedWith(error, 'duplicate_tool_call_id', requests);
      });
    }

    it(`${route}: results stating {} for the same stored entries are sent`, async () => {
      const { error } = await send(route, storedOnly[route]({}));

      expect(error).toBeNull();
    });
  }

  for (const [label, args] of [['no arguments', {}], ['{}', {}]] as const) {
    it(`anthropic: the identical-record replay with a result stating ${label} is still sent`, async () => {
      const { error, body } = await send('anthropic', [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('a', 'f', '{bad')], { content_blocks: [{ type: 'tool_use', id: 'a', name: 'f', input: '{bad' }] }),
        new ToolResultMessage([new ToolResult('a', 'f', args, 'one')]),
        new UserMessage('again'),
      ]);

      expect(error).toBeNull();
      expect(blocksOf(body).filter((block) => block.type === 'tool_use')).toEqual([{ type: 'tool_use', id: 'a', name: 'f', input: {} }]);
    });
  }
});

/** A stored Anthropic server tool use is sent under its id: one with no usable id is refused. */
describe('a stored server tool use with no usable id', () => {
  for (const type of ['server_tool_use', 'mcp_tool_use', 'web_fetch_tool_use']) {
    for (const [label, id] of [['no id', undefined], ['a null id', null], ['an id of ""', ''], ['a numeric id', 7]] as const) {
      it(`anthropic: a ${type} with ${label} is refused with invalid_tool_call_id`, async () => {
        const block: JsonObject = { type, name: 'web_search', input: { query: 'x' } };
        if (id !== undefined) block.id = id;
        const { error, requests } = await send('anthropic', [
          new UserMessage('go'),
          new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 't' }, block] }),
          new UserMessage('again'),
        ]);

        refusedWith(error, 'invalid_tool_call_id', requests);
      });
    }
  }
});

/** OpenAI Responses pairing across a run of calls, shared with the other cores. */
describe('Responses pairing across a run', () => {
  const functionCalls = (body: JsonObject | null): JsonObject[] => ((body?.input ?? []) as JsonObject[]).filter((item) => item.type === 'function_call');
  const outputs = (body: JsonObject | null): Record<string, unknown> => Object.fromEntries(((body?.input ?? []) as JsonObject[])
    .filter((item) => item.type === 'function_call_output').map((item) => [String(item.output), item.call_id]));

  it('a result with an empty id answers no call, so the malformed call it seems to answer is refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', '{bad', 'call_a')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'failed', 'b')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'malformed_tool_call_arguments', requests);
  });

  it('a stored record with an empty item id is sent without an id key', async () => {
    const item = { type: 'function_call', id: '', call_id: 'c', name: 'g', arguments: '{bad' };
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'g', '{bad', 'c')], { output_items: [item] }),
      new ToolResultMessage([new ToolResult('', 'g', {}, 'failed', 'c')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(functionCalls(body)).toEqual([{ type: 'function_call', call_id: 'c', name: 'g', arguments: '{}' }]);
    expect(item.id).toBe('');
  });

  it('in a run, a result naming an id answers the tool call with it, not an earlier stored item holding no call', async () => {
    const decoy = { type: 'function_call', id: 'c', call_id: 'call_a', name: 'f', arguments: '{"d":1}' };
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_b', 'f', { q: 1 })], { output_items: [decoy] }),
      new AssistantMessage('', [new ToolCall('c', 'f', { q: 2 })]),
      new ToolResultMessage([new ToolResult('fc_b', 'f', {}, 'first'), new ToolResult('c', 'f', { q: 2 }, 'second')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    const byArgs = Object.fromEntries(functionCalls(body).map((item) => [String(item.arguments), item.call_id]));
    expect(outputs(body).second).toBe(byArgs['{"q":2}']);
    expect(outputs(body).second).not.toBe('call_a');
  });

  it('where calls share a call id, a result found by it naming the other call by its own id is refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'g', { q: 1 }, 'b'), new ToolCall('x', 'g', { q: 2 }, 'b')]),
      new ToolResultMessage([new ToolResult('x', 'g', {}, 'for x', 'b'), new ToolResult('a', 'g', {}, 'for a', 'b')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('a stored item holding no call lends no call id to a result naming a call by its id', async () => {
    const decoy = { type: 'function_call', id: 'b', call_id: 'a', name: 'f', arguments: '{"d":1}' };
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('b', 'f', { q: 1 }, 'c')], { output_items: [decoy] }),
      new ToolResultMessage([new ToolResult('b', 'f', { q: 1 }, 'ok', 'a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unresolved_tool_result', requests);
  });
});
