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

  it('a stored block under its id with its name and other input is refused as a call id two calls share', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'b' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
    ]);

    // The stored block restates the call under its id and name with other
    // input: two calls under one id.
    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('the same, with a result naming that id: refused as a call id two calls share, before any result is paired', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'b' })], {
        content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }],
      }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'b' }, 'ok b')]),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  // An answered call whose arguments cannot be parsed, whose id no stored
  // block in the request claims, is sent with {} beside its result, whatever
  // else the stored list holds; unanswered, it is refused.
  for (const [label, blocks] of [
    ['beside a stored block holding another call', [{ type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } }]],
    ['with an empty stored list', []],
    ['with a text-only stored list', [{ type: 'text', text: 'working' }]],
  ] as const) {
    const calls = (): ToolCall[] => (blocks.length === 1 && blocks[0]!.type === 'tool_use' ? [new ToolCall('toolu_1', 'probe', { q: 'a' })] : []);
    const answers = (): ToolResult[] => calls().map((call) => new ToolResult(call.id, 'probe', { q: 'a' }, 'ok a'));

    it(`with arguments that cannot be parsed, ${label}, is sent with {} once answered`, async () => {
      const { body, error } = await send('anthropic', [
        new UserMessage('go'),
        new AssistantMessage('', [...calls(), new ToolCall('toolu_2', 'probe', '{bad')], { content_blocks: [...blocks] }),
        new ToolResultMessage([...answers(), new ToolResult('toolu_2', 'probe', {}, 'ok b')]),
        new UserMessage('again'),
      ]);

      expect(error).toBeNull();
      const uses = blocksOf(body).filter((block) => block.type === 'tool_use');
      expect(uses.find((block) => block.id === 'toolu_2')).toEqual({ type: 'tool_use', id: 'toolu_2', name: 'probe', input: {} });
      expect(blocksOf(body).filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id)).toContain('toolu_2');
    });

    it(`with arguments that cannot be parsed, ${label}, unanswered: refused as malformed`, async () => {
      const { error, requests } = await send('anthropic', [
        new UserMessage('go'),
        new AssistantMessage('', [...calls(), new ToolCall('toolu_2', 'probe', '{bad')], { content_blocks: [...blocks] }),
        ...(calls().length > 0 ? [new ToolResultMessage(answers())] : []),
        new UserMessage('again'),
      ]);

      refusedWith(error, 'malformed_tool_call_arguments', requests);
    });
  }

  it('with arguments that cannot be parsed, whose id a stored block of another turn claims: refused as malformed', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_2', 'probe', { q: 'a' })], { content_blocks: [{ type: 'tool_use', id: 'toolu_2', name: 'probe', input: { q: 'a' } }] }),
      new ToolResultMessage([new ToolResult('toolu_2', 'probe', {}, 'ok a')]),
      new AssistantMessage('', [new ToolCall('toolu_2', 'probe', '{bad')], { content_blocks: [] }),
      new ToolResultMessage([new ToolResult('toolu_2', 'probe', {}, 'ok b')]),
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
  // The same on Responses, by call_id.
  for (const [label, stored] of [
    ['beside a stored item holding another call', [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'probe', arguments: '{"q":"a"}' }]],
    ['with a stored list holding only a message', [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'working' }] }]],
  ] as [string, JsonObject[]][]) {
    const calls = (): ToolCall[] => (stored[0]!.type === 'function_call' ? [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1')] : []);
    const answers = (): ToolResult[] => calls().map(() => new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1'));

    it(`with arguments that cannot be parsed, ${label}, is sent with "{}" once answered`, async () => {
      const { body, error } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('', [...calls(), new ToolCall('fc_2', 'probe', '{bad', 'call_2')], { output_items: [...stored] }),
        new ToolResultMessage([...answers(), new ToolResult('fc_2', 'probe', {}, 'ok b', 'call_2')]),
        new UserMessage('again'),
      ]);

      expect(error).toBeNull();
      const items = (body?.input ?? []) as JsonObject[];
      expect(items.find((item) => item.type === 'function_call' && item.call_id === 'call_2')?.arguments).toBe('{}');
      expect(items.filter((item) => item.type === 'function_call_output').map((item) => item.call_id)).toContain('call_2');
    });

    it(`with arguments that cannot be parsed, ${label}, unanswered: refused as malformed`, async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('', [...calls(), new ToolCall('fc_2', 'probe', '{bad', 'call_2')], { output_items: [...stored] }),
        ...(calls().length > 0 ? [new ToolResultMessage(answers())] : []),
        new UserMessage('again'),
      ]);

      refusedWith(error, 'malformed_tool_call_arguments', requests);
    });
  }

  it('with arguments that cannot be parsed, whose call_id a stored item of another turn claims: refused as malformed', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_2')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_2', name: 'probe', arguments: '{"q":"a"}' }] }),
      new ToolResultMessage([new ToolResult('fc_1', 'probe', {}, 'ok a', 'call_2')]),
      new AssistantMessage('', [new ToolCall('fc_2', 'probe', '{bad', 'call_2')], { output_items: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'working' }] }] }),
      new ToolResultMessage([new ToolResult('fc_2', 'probe', {}, 'ok b', 'call_2')]),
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

describe('stored content ties to its call by id, name and arguments', () => {
  // A stored entry under a call's id (on Responses, its call_id) that is not
  // that call: another name is refused as stored content; the same name with
  // other arguments as a call id two calls share.
  const shapes = [
    ['another name, the same arguments', 'lookup', { q: 'a' }, 'unreplayable_stored_content'],
    ['the same name, other arguments', 'probe', { q: 'z' }, 'duplicate_tool_call_id'],
    ['another name and other arguments', 'lookup', { q: 'z' }, 'unreplayable_stored_content'],
  ] as const;
  const anthropic = (name: string, input: JsonObject, tail: boolean): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'a' })], { content_blocks: [{ type: 'tool_use', id: 'toolu_1', name, input }] }),
    new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'a' }, 'ok a')]),
    ...(tail ? [new UserMessage('again')] : []),
  ];
  const responses = (name: string, args: JsonObject, tail: boolean): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [new ToolCall('fc_1', 'probe', { q: 'a' }, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name, arguments: JSON.stringify(args), status: 'completed' }] }),
    new ToolResultMessage([new ToolResult('fc_1', 'probe', { q: 'a' }, 'ok a', 'call_1')]),
    ...(tail ? [new UserMessage('again')] : []),
  ];

  for (const [label, name, args, code] of shapes) {
    for (const tail of [false, true]) {
      const after = tail ? ', a user message after' : '';
      it(`anthropic: a stored tool_use under the call's id with ${label}${after}: refused with ${code}`, async () => {
        const { error, requests } = await send('anthropic', anthropic(name, args, tail));

        refusedWith(error, code, requests);
      });

      it(`openai: a stored function_call under the call's call_id with ${label}${after}: refused with ${code}`, async () => {
        const { error, requests } = await send('openai', responses(name, args, tail));

        refusedWith(error, code, requests);
      });
    }
  }

  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: the same name with other arguments in one step and another name in a later step: the name decides, refused as stored content`, async () => {
      const build = route === 'anthropic' ? anthropic : responses;
      const first = build('probe', { q: 'z' }, false);
      const later = build('lookup', { q: 'a' }, true).slice(1);
      const { error, requests } = await send(route, [...first, ...later]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });
  }

  it('anthropic: a stored tool_use with the call\'s id, name and input holds the call', async () => {
    const { body, error } = await send('anthropic', anthropic('probe', { q: 'a' }, true));

    expect(error).toBeNull();
    expect(blocksOf(body).filter((block) => block.type === 'tool_use').map((block) => [block.id, block.name])).toEqual([['toolu_1', 'probe']]);
  });

  it('openai: a stored function_call with the call\'s ids, name and arguments holds the call', async () => {
    const { body, error } = await send('openai', responses('probe', { q: 'a' }, true));

    expect(error).toBeNull();
    const items = (body?.input ?? []) as JsonObject[];
    expect(items.filter((item) => item.type === 'function_call').map((item) => [item.id, item.call_id, item.name])).toEqual([['fc_1', 'call_1', 'probe']]);
  });

  it('anthropic: a stored tool_use another call of the message holds by name is not refused for sharing the id of a call with another name', async () => {
    const { error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('toolu_1', 'probe', { q: 'a' }), new ToolCall('toolu_1', 'lookup', { q: 'b' })], { content_blocks: [
        { type: 'tool_use', id: 'toolu_1', name: 'probe', input: { q: 'a' } },
        { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'b' } },
      ] }),
      new ToolResultMessage([new ToolResult('toolu_1', 'probe', { q: 'a' }, 'ok a'), new ToolResult('toolu_1', 'lookup', { q: 'b' }, 'ok b')]),
    ]);

    expect(error).toBeNull();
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

  it('anthropic: two calls sharing an id and arguments: the stored block holds the one with its name, and the other is appended', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('fc_b', 'f', { q: 1 }), new ToolCall('a', 'f', { q: 2 }), new ToolCall('fc_b', 'g', { q: 1 })], {
        content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_use', id: 'fc_b', name: 'g', input: { q: 1 } }],
      }),
      new ToolResultMessage([new ToolResult('fc_b', 'g', { q: 1 }, 'out g'), new ToolResult('fc_b', 'f', { q: 1 }, 'out f'), new ToolResult('a', 'f', { q: 2 }, 'out a')]),
      new UserMessage('end'),
    ]);

    expect(error).toBeNull();
    const blocks = blocksOf(body);
    expect(blocks.filter((block) => block.type === 'tool_use')).toEqual([
      { type: 'tool_use', id: 'fc_b', name: 'g', input: { q: 1 } },
      { type: 'tool_use', id: 'fc_b_1', name: 'f', input: { q: 1 } },
      { type: 'tool_use', id: 'a', name: 'f', input: { q: 2 } },
    ]);
    expect(blocks.filter((block) => block.type === 'tool_result').map((block) => [block.tool_use_id, block.content])).toEqual([['fc_b_1', 'out f'], ['a', 'out a'], ['fc_b', 'out g']]);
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

    // The block shares its id with calls, so it takes no result; the call
    // with unusable arguments is appended, and refused as such.
    refusedWith(error, 'malformed_tool_call_arguments', requests);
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

    // The item shares its call_id with calls, so it takes no result; the call
    // with unusable arguments is appended, and refused as such.
    refusedWith(error, 'malformed_tool_call_arguments', requests);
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
    it(`anthropic: a stored block with ${label} holds no such call, so the appended call is refused`, async () => {
      const { error, requests } = await send('anthropic', [
        new UserMessage('q'),
        new AssistantMessage('t', [new ToolCall('t1', 'f', '{bad')], { content_blocks: [{ type: 'text', text: 't' }, block as JsonObject] }),
        new ToolResultMessage([new ToolResult('t1', 'f', {}, 'failed')]),
        new UserMessage('end'),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      // The stored one shares the call's id, so it takes no result; the call,
      // appended with arguments that cannot be used, is refused as such.
      expect((error as PrismError).code).toBe('malformed_tool_call_arguments');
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
    it(`openai: a stored item with ${label} holds no such call, so the appended call is refused`, async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('q'),
        new AssistantMessage('t', [new ToolCall('fc_1', 'f', '{bad', 'call_1')], { output_items: [item as JsonObject] }),
        new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'failed', 'call_1')]),
        new UserMessage('end'),
      ]);

      expect(error).toBeInstanceOf(PrismError);
      // The stored one shares the call's id, so it takes no result; the call,
      // appended with arguments that cannot be used, is refused as such.
      expect((error as PrismError).code).toBe('malformed_tool_call_arguments');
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

/** The function_calls and outputs a Responses body sends, as `call_id[=output]`. */
function responsesWire(body: JsonObject | null): string[] {
  return ((body?.input ?? []) as JsonObject[])
    .filter((item) => item.type === 'function_call' || item.type === 'function_call_output')
    .map((item) => `${String(item.call_id)}${item.type === 'function_call_output' ? `=${String(item.output)}` : ''}`);
}

/**
 * A Responses call read without an item id has the id "": its result, with
 * the same "" and its call_id, pairs by that call_id, so a repeated call_id
 * is renamed like any other. Shared with the other cores.
 */
describe('Responses calls with no item id whose call_id repeats', () => {
  it('across two turns: each is sent under an id of its own, with its result', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a')]), new ToolResultMessage([new ToolResult('', 'f', {}, 'T1', 'call_a')]),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '2' }, 'call_a')]), new ToolResultMessage([new ToolResult('', 'f', {}, 'T2', 'call_a')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_a', 'call_a=T1', 'call_a_1', 'call_a_1=T2']);
    expect(((body?.input ?? []) as JsonObject[]).filter((item) => item.type === 'function_call').some((item) => 'id' in item)).toBe(false);
  });

  it('two calls of one step sharing it: each result takes them in order', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'g', { q: '2' }, 'call_a')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'R1', 'call_a'), new ToolResult('', 'g', {}, 'R2', 'call_a')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_a', 'call_a_1', 'call_a=R1', 'call_a_1=R2']);
  });

  it('calls of one step with different call_ids: each result goes to the call with its call_id, whatever the order', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_b')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'RB', 'call_b'), new ToolResult('', 'f', {}, 'RA', 'call_a')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_a', 'call_b', 'call_b=RB', 'call_a=RA']);
  });

  it('a step sharing it, with a result stating another call\'s arguments, is refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_a')]),
      new ToolResultMessage([new ToolResult('', 'f', { q: '2' }, 'R2', 'call_a'), new ToolResult('', 'f', { q: '1' }, 'R1', 'call_a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('a later turn\'s result naming an earlier turn\'s call_id answers nothing of its turn, and is refused as a late result', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a')]), new ToolResultMessage([new ToolResult('', 'f', {}, 'T1', 'call_a')]),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '2' }, 'call_b')]), new ToolResultMessage([new ToolResult('', 'f', {}, 'T2', 'call_a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('fewer results than calls sharing it are refused: which call each answers cannot be known', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_a')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'R1', 'call_a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('calls with different call_ids, both answered: sent', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_b')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'R1', 'call_a'), new ToolResult('', 'f', {}, 'R2', 'call_b')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_a', 'call_b', 'call_a=R1', 'call_b=R2']);
  });

  it('calls with different call_ids, one answered: refused as stored content', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_b')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'R1', 'call_a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('more results than calls sharing it are refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_a')]),
      new ToolResultMessage([new ToolResult('', 'f', {}, 'R1', 'call_a'), new ToolResult('', 'f', {}, 'R2', 'call_a'), new ToolResult('', 'f', {}, 'R3', 'call_a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});

/**
 * Where a call's id repeats anywhere in the request (another step too, renamed
 * on the wire), a result must not contradict the call it pairs with; only an
 * id that appears once in the whole request leaves its result's arguments
 * uncompared. Shared with the other cores.
 */
describe('a call id repeated across steps', () => {
  const steps = (route: 'anthropic' | 'openai', second: JsonObject): Message[] => {
    const rid = (callId: string): string | null => (route === 'openai' ? callId : null);
    return [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('c1', 'probe', { q: 'a' }, rid('call_a'))]),
      new ToolResultMessage([new ToolResult('c1', 'probe', { q: 'a' }, 'ok a', rid('call_a'))]),
      new AssistantMessage('', [new ToolCall('c1', 'probe', { q: 'b' }, rid('call_b'))]),
      new ToolResultMessage([new ToolResult('c1', 'probe', second, 'ok again', rid('call_b'))]),
      new UserMessage('again'),
    ];
  };

  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: the later step's result stating the earlier call's arguments is refused`, async () => {
      const { error, requests } = await send(route, steps(route, { q: 'a' }));

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });

    it(`${route}: the later step's result stating its own call's arguments is sent`, async () => {
      const { error } = await send(route, steps(route, { q: 'b' }));

      expect(error).toBeNull();
    });

    it(`${route}: the later step's result stating no arguments is sent`, async () => {
      const { error } = await send(route, steps(route, {}));

      expect(error).toBeNull();
    });

    it(`${route}: a result naming another tool than its call, where the id repeats in another step, is refused`, async () => {
      const messages = steps(route, {});
      messages[4] = new ToolResultMessage([new ToolResult('c1', 'other', {}, 'ok again', route === 'openai' ? 'call_b' : null)]);
      const { error, requests } = await send(route, messages);

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });
  }
});

/** Stored content holding no call counts by its ids when finding the ids that repeat in the request. */
describe('a stored entry holding no call whose id repeats in another step', () => {
  // Step one: a stored tool_use holding no call, answered. Step two: a call under the same id.
  const anthropic = (first: JsonObject, second: JsonObject): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'probe', input: { q: 'a' } }] }),
    new ToolResultMessage([new ToolResult('c1', 'probe', first, 'ok a')]),
    new AssistantMessage('', [new ToolCall('c1', 'probe', { q: 'b' })]),
    new ToolResultMessage([new ToolResult('c1', 'probe', second, 'ok b')]),
    new UserMessage('again'),
  ];
  // The same on Responses: a stored function_call holding no call, then a call under its call_id.
  const responses = (first: JsonObject, second: JsonObject): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_s', call_id: 'call_x', name: 'probe', arguments: '{"q":"a"}' }] }),
    new ToolResultMessage([new ToolResult('fc_s', 'probe', first, 'ok a', 'call_x')]),
    new AssistantMessage('', [new ToolCall('fc_2', 'probe', { q: 'b' }, 'call_x')]),
    new ToolResultMessage([new ToolResult('fc_2', 'probe', second, 'ok b', 'call_x')]),
    new UserMessage('again'),
  ];

  it("anthropic: the later step's result stating the stored entry's arguments is refused", async () => {
    const { error, requests } = await send('anthropic', anthropic({}, { q: 'a' }));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it("anthropic: the stored entry's result stating the later call's arguments is refused", async () => {
    const { error, requests } = await send('anthropic', anthropic({ q: 'b' }, {}));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('anthropic: results stating their own arguments, or none, are sent', async () => {
    expect((await send('anthropic', anthropic({}, { q: 'b' }))).error).toBeNull();
    expect((await send('anthropic', anthropic({ q: 'a' }, { q: 'b' }))).error).toBeNull();
    expect((await send('anthropic', anthropic({}, {}))).error).toBeNull();
  });

  it("openai: the later step's result stating the stored item's arguments is refused", async () => {
    const { error, requests } = await send('openai', responses({}, { q: 'a' }));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it("openai: the stored item's result stating the later call's arguments is refused", async () => {
    const { error, requests } = await send('openai', responses({ q: 'b' }, {}));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('openai: results stating their own arguments, or none, are sent', async () => {
    expect((await send('openai', responses({}, { q: 'b' }))).error).toBeNull();
    expect((await send('openai', responses({ q: 'a' }, { q: 'b' }))).error).toBeNull();
    expect((await send('openai', responses({}, {}))).error).toBeNull();
  });

  it("a stored entry whose id appears once in the request leaves its result's arguments uncompared", async () => {
    const lone = [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'c1', name: 'probe', input: { q: 'a' } }] }),
      new ToolResultMessage([new ToolResult('c1', 'probe', { q: 'zz' }, 'ok a')]),
      new UserMessage('again'),
    ];

    expect((await send('anthropic', lone)).error).toBeNull();
  });
});

/** A lone call's arguments are never compared with its result's. Shared with the other cores. */
describe('a result for a lone call', () => {
  it('anthropic: stating other arguments, by its id: sent', async () => {
    const { error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: '1' })]),
      new ToolResultMessage([new ToolResult('a', 'f', { q: '2' }, 'r')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
  });

  for (const [label, id] of [['an id naming no call', 'ghost'], ['an empty id', '']] as const) {
    it(`openai: stating other arguments, with ${label} and its call_id: sent under that call_id`, async () => {
      const { body, error } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('fc_a', 'f', { q: '1' }, 'call_a')]),
        new ToolResultMessage([new ToolResult(id, 'f', { q: '2' }, 'r', 'call_a')]),
        new UserMessage('again'),
      ]);

      expect(error).toBeNull();
      expect(responsesWire(body)).toEqual(['call_a', 'call_a=r']);
    });

    it(`openai: naming another tool, with ${label} and its call_id: refused`, async () => {
      const { error, requests } = await send('openai', [
        new UserMessage('go'),
        new AssistantMessage('', [new ToolCall('fc_a', 'delete', { q: '1' }, 'call_a')]),
        new ToolResultMessage([new ToolResult(id, 'lookup', {}, 'r', 'call_a')]),
        new UserMessage('again'),
      ]);

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });
  }
});

/**
 * Stored content carrying a call that no tool call of its message holds and
 * no result answers is a call the host never saw and never answered: refused
 * before anything is sent. Shared with the other cores.
 */
describe('stored content carrying a call nothing holds or answers', () => {
  it('anthropic: a stored tool_use beside the record of the turn\'s call, unanswered: refused', async () => {
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('t1', 'f', { q: 1 })], { content_blocks: [
        { type: 'tool_use', id: 't1', name: 'f', input: { q: 1 } },
        { type: 'tool_use', id: 'toolu_X', name: 'other_tool', input: { q: 'x' } },
      ] }),
      new ToolResultMessage([new ToolResult('t1', 'f', {}, 'ok')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('openai: a stored function_call beside the record of the turn\'s call, unanswered: refused', async () => {
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')], { output_items: [
        { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{"q":1}' },
        { type: 'function_call', id: 'fc_X', call_id: 'call_X', name: 'other_tool', arguments: '{"q":"x"}' },
      ] }),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_1')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('anthropic: stored blocks on a message with no tool calls, the stored call answered: sent', async () => {
    const { body, error } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'tool_use', id: 'toolu_X', name: 'f', input: { q: 1 } }] }),
      new ToolResultMessage([new ToolResult('toolu_X', 'f', {}, 'ok')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(blocksOf(body).filter((block) => block.type === 'tool_result').map((block) => block.tool_use_id)).toEqual(['toolu_X']);
  });

  it('openai: stored items on a message with no tool calls, the stored call answered: sent', async () => {
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [], { output_items: [{ type: 'function_call', id: 'fc_X', call_id: 'call_X', name: 'f', arguments: '{"q":1}' }] }),
      new ToolResultMessage([new ToolResult('call_X', 'f', {}, 'ok')]),
      new UserMessage('again'),
    ]);

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_X', 'call_X=ok']);
  });

  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: stored content on a message with no tool calls, the stored call unanswered: refused`, async () => {
      const additional = route === 'anthropic'
        ? { content_blocks: [{ type: 'tool_use', id: 'toolu_X', name: 'other_tool', input: { q: 'x' } }] }
        : { output_items: [{ type: 'function_call', id: 'fc_X', call_id: 'call_X', name: 'other_tool', arguments: '{"q":"x"}' }] };
      const { error, requests } = await send(route, [
        new UserMessage('go'),
        new AssistantMessage('', [], additional),
        new UserMessage('again'),
      ]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });
  }
});

/**
 * A result placed by its call_id alone (its own id names no call, or is
 * empty) where several calls share that call_id: every call sharing it must
 * be answered, or which one each result answers cannot be known. Shared with
 * the other cores.
 */
/** Every turn is checked for stored content nothing holds or answers, not only the first or the last. */
describe('stored content nothing holds or answers, in any turn', () => {
  // A turn whose call is answered, with (when `extra`) a stored call beside it that nothing holds or answers.
  const turn = (route: 'anthropic' | 'openai', n: number, extra: boolean): Message[] => {
    const id = route === 'anthropic' ? `t${n}` : `fc_${n}`;
    const rid = route === 'anthropic' ? null : `call_${n}`;
    const additional = route === 'anthropic'
      ? { content_blocks: [{ type: 'tool_use', id, name: 'f', input: { q: n } }, ...(extra ? [{ type: 'tool_use', id: `toolu_X${n}`, name: 'other_tool', input: { q: 'x' } }] : [])] }
      : { output_items: [{ type: 'function_call', id, call_id: rid, name: 'f', arguments: `{"q":${n}}` }, ...(extra ? [{ type: 'function_call', id: `fc_X${n}`, call_id: `call_X${n}`, name: 'other_tool', arguments: '{"q":"x"}' }] : [])] };
    return [
      new AssistantMessage('', [new ToolCall(id, 'f', { q: n }, rid)], additional),
      new ToolResultMessage([new ToolResult(id, 'f', {}, `ok ${n}`, rid)]),
    ];
  };

  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: in an earlier turn, followed by a turn holding none: refused`, async () => {
      const { error, requests } = await send(route, [new UserMessage('go'), ...turn(route, 1, true), ...turn(route, 2, false), new UserMessage('again')]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: in a later turn, after a turn holding none: refused`, async () => {
      const { error, requests } = await send(route, [new UserMessage('go'), ...turn(route, 1, false), ...turn(route, 2, true), new UserMessage('again')]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: in a middle turn of three: refused`, async () => {
      const { error, requests } = await send(route, [new UserMessage('go'), ...turn(route, 1, false), ...turn(route, 2, true), ...turn(route, 3, false), new UserMessage('again')]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    });

    it(`${route}: no turn carrying one: sent`, async () => {
      const { error } = await send(route, [new UserMessage('go'), ...turn(route, 1, false), ...turn(route, 2, false), new UserMessage('again')]);

      expect(error).toBeNull();
    });
  }

  it('anthropic: a stored block under a pending call\'s id, naming another tool: refused', async () => {
    const restated = { content_blocks: [
      { type: 'tool_use', id: 't1', name: 'f', input: { q: 1 } },
      { type: 'tool_use', id: 't1', name: 'other_tool', input: { q: 1 } },
    ] };
    for (const after of [[], [new UserMessage('again')]]) {
      const { error, requests } = await send('anthropic', [new UserMessage('go'), new AssistantMessage('', [new ToolCall('t1', 'f', { q: 1 })], restated), ...after]);

      refusedWith(error, 'unreplayable_stored_content', requests);
    }
  });

  it('anthropic: the same stored block beside an answered call: refused', async () => {
    const restated = { content_blocks: [
      { type: 'tool_use', id: 't1', name: 'f', input: { q: 1 } },
      { type: 'tool_use', id: 't1', name: 'other_tool', input: { q: 1 } },
    ] };
    const { error, requests } = await send('anthropic', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('t1', 'f', { q: 1 })], restated),
      new ToolResultMessage([new ToolResult('t1', 'f', {}, 'ok')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  it('openai: a stored item sharing only a call\'s item id, under a call_id of its own: refused', async () => {
    const restated = { output_items: [
      { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{"q":1}' },
      { type: 'function_call', id: 'fc_1', call_id: 'call_Y', name: 'other_tool', arguments: '{"q":1}' },
    ] };
    const answered = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')], restated),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'ok', 'call_1')]),
      new UserMessage('again'),
    ]);
    refusedWith(answered.error, 'unreplayable_stored_content', answered.requests);

    const pending = await send('openai', [new UserMessage('go'), new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')], restated)]);
    refusedWith(pending.error, 'unreplayable_stored_content', pending.requests);
  });
});

describe('a result placed by a call_id several calls share', () => {
  const step = (calls: ToolCall[], results: ToolResult[]): Message[] => [
    new UserMessage('go'), new AssistantMessage('', calls), new ToolResultMessage(results), new UserMessage('again'),
  ];
  const withItemIds = [new ToolCall('fc_1', 'f', { q: '1' }, 'call_a'), new ToolCall('fc_2', 'f', { q: '2' }, 'call_a')];
  for (const [label, messages] of [
    ['two calls with item ids, one result with an empty id', step(withItemIds, [new ToolResult('', 'f', {}, 'R', 'call_a')])],
    ['two calls with item ids, one result whose id is the call_id', step(withItemIds, [new ToolResult('call_a', 'f', {}, 'R', 'call_a')])],
    ['a call with an empty item id first, then one with an item id, one result with an empty id', step([new ToolCall('', 'f', { q: '1' }, 'call_a'), new ToolCall('x', 'f', { q: '2' }, 'call_a')], [new ToolResult('', 'f', {}, 'R', 'call_a')])],
    ['a call with an item id first, then one with an empty item id, one result with an empty id', step([new ToolCall('x', 'f', { q: '1' }, 'call_a'), new ToolCall('', 'f', { q: '2' }, 'call_a')], [new ToolResult('', 'f', {}, 'R', 'call_a')])],
  ] as const) {
    it(`openai: ${label}: refused`, async () => {
      const { error, requests } = await send('openai', messages as unknown as Message[]);

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });
  }

  it('openai: two calls with item ids, each answered by a result placed by the call_id: sent, each on its own call', async () => {
    const { body, error } = await send('openai', step(withItemIds, [new ToolResult('', 'f', {}, 'R1', 'call_a'), new ToolResult('', 'f', {}, 'R2', 'call_a')]));

    expect(error).toBeNull();
    expect(responsesWire(body)).toEqual(['call_a', 'call_a_1', 'call_a=R1', 'call_a_1=R2']);
  });

  it('openai: two calls with item ids, one answered by its own id: refused as a call id two calls share', async () => {
    const { error, requests } = await send('openai', step(withItemIds, [new ToolResult('fc_1', 'f', {}, 'R', 'call_a')]));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });
});

/**
 * A stored block or item holding no call that shares an id with a call of its
 * message takes no result: a result naming that id answers the call, and
 * results past the calls are refused. Shared with the other cores.
 */
describe('a stored entry holding no call that shares an id with a call', () => {
  // The call's record, and a second stored entry under the call's id and name with other arguments.
  const anthropic = (call: ToolCall, results: number): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [call], { content_blocks: [{ type: 'tool_use', id: 'b', name: 'g', input: typeof call.arguments === 'string' ? call.arguments : { q: 1 } }, { type: 'tool_use', id: 'b', name: 'g', input: { d: 1 } }] }),
    new ToolResultMessage(Array.from({ length: results }, (_unused, n) => new ToolResult('b', 'g', {}, `r${n}`))),
    new UserMessage('again'),
  ];
  const openai = (results: number): Message[] => [
    new UserMessage('go'),
    new AssistantMessage('', [new ToolCall('fc_b', 'g', { q: 1 }, 'b')], { output_items: [{ type: 'function_call', id: 'fc_b', call_id: 'b', name: 'g', arguments: '{"q":1}' }, { type: 'function_call', id: 'fc_d', call_id: 'b', name: 'g', arguments: '{"d":1}' }] }),
    new ToolResultMessage(Array.from({ length: results }, (_unused, n) => new ToolResult('fc_b', 'g', {}, `r${n}`, 'b'))),
    new UserMessage('again'),
  ];

  it('anthropic: an unreadable call held by its record, a second stored entry with its id and two results: refused', async () => {
    const { error, requests } = await send('anthropic', anthropic(new ToolCall('b', 'g', '{bad'), 2));

    refusedWith(error, 'duplicate_tool_call_id', requests);
  });

  it('anthropic: an unreadable call held by its record, a second stored entry with its id and one result: the result answers the call, and the entry, which nothing answers, is refused', async () => {
    const { error, requests } = await send('anthropic', anthropic(new ToolCall('b', 'g', '{bad'), 1));

    refusedWith(error, 'unreplayable_stored_content', requests);
  });

  // Where the call's arguments can be read, the second entry restates it with other arguments.
  for (const results of [1, 2]) {
    it(`anthropic: a readable call held by its record, a second stored entry with its id and name and other input, ${results} result(s): refused as a call id two calls share`, async () => {
      const { error, requests } = await send('anthropic', anthropic(new ToolCall('b', 'g', { q: 1 }), results));

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });

    it(`openai: a call held by its item, a second stored item with its call_id and name and other arguments, ${results} result(s): refused as a call id two calls share`, async () => {
      const { error, requests } = await send('openai', openai(results));

      refusedWith(error, 'duplicate_tool_call_id', requests);
    });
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
    const restated = { type: 'function_call', id: 'c', call_id: 'call_a', name: 'f', arguments: '{"d":1}' };
    const { body, error } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('fc_b', 'f', { q: 1 })], { output_items: [restated] }),
      new AssistantMessage('', [new ToolCall('c', 'f', { q: 2 })]),
      // The stored item is answered by its own call_id: stored content carrying a
      // call nothing answers is not sent.
      new ToolResultMessage([new ToolResult('fc_b', 'f', {}, 'first'), new ToolResult('c', 'f', { q: 2 }, 'second'), new ToolResult('call_a', 'f', {}, 'third')]),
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

  it('a stored item under a call\'s item id with another call_id is refused as stored content', async () => {
    const restated = { type: 'function_call', id: 'b', call_id: 'a', name: 'f', arguments: '{"d":1}' };
    const { error, requests } = await send('openai', [
      new UserMessage('go'),
      new AssistantMessage('', [new ToolCall('b', 'f', { q: 1 }, 'c')], { output_items: [restated] }),
      new ToolResultMessage([new ToolResult('b', 'f', { q: 1 }, 'ok', 'a')]),
      new UserMessage('again'),
    ]);

    refusedWith(error, 'unreplayable_stored_content', requests);
  });
});
