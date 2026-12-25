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
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// Stored content in the shapes a provider or another Prism port writes it.
// Assertions read only the refusal code, the request count and the bytes sent.

type Route = 'openai' | 'anthropic';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; wire: JsonValue[]; raw: string }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: sent.length, wire: [], raw: '' };
  }
  const raw = String(sent[0]?.body);
  const body = JSON.parse(raw) as JsonObject;
  return { code: null, requests: sent.length, wire: (route === 'openai' ? body.input : body.messages) as JsonValue[], raw };
}

const U = (text = 'q'): UserMessage => new UserMessage(text);

describe('anthropic: a stored tool_use whose empty input is a list', () => {
  // An empty input decoded and re-encoded by a language without a distinct
  // empty map is stored as []. It is the turn's own call with no arguments.
  const conversation = (input: JsonValue): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('toolu_1', 'lookup', {})], { content_blocks: [{ type: 'thinking', thinking: 't', signature: 's' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input }] }),
    new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'ok')]),
    U('e'),
  ];

  it('is the turn\'s call, sent with object input', async () => {
    const outcome = await send('anthropic', conversation([]));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ role: 'assistant', content: [{ type: 'thinking', thinking: 't', signature: 's' }, { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: {} }] });
  });

  it('is sent with the same bytes as the same block stored with {}', async () => {
    const list = await send('anthropic', conversation([]));
    const object = await send('anthropic', conversation({}));
    expect(object).toMatchObject({ code: null, requests: 1 });
    expect(list.raw).toBe(object.raw);
  });

  it('an input with arguments is not that call', async () => {
    expect(await send('anthropic', conversation({ k: 1 }))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('openai: a shell call the provider runs in a hosted container', () => {
  // openai 7.79.0 resources/responses/responses.d.mts:4878, ResponseFunctionShellToolCall.environment:
  // ResponseLocalEnvironment | ResponseContainerReference | null. A container
  // reference is a container the provider runs (/v1/containers).
  const message = { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 'hi' }] };
  const shell = (environment: JsonValue | undefined, callId = 'call_sh'): JsonObject => ({
    type: 'shell_call', id: 'sh_1', call_id: callId, status: 'completed',
    action: { commands: ['ls'], max_output_length: null, timeout_ms: null },
    ...(environment === undefined ? {} : { environment }),
  });
  const output = (callId = 'call_sh'): JsonObject => ({ type: 'shell_call_output', id: 'sho_1', call_id: callId, status: 'completed', max_output_length: null, output: [] });
  const hosted = { type: 'container_reference', container_id: 'cntr_1' };
  const wireOf = (items: JsonObject[]) => send('openai', [U(), new AssistantMessage('hi', [], { output_items: items }), U('e')]);
  const notSent = [{ role: 'user', content: [{ type: 'input_text', text: 'q' }] }, message, { role: 'user', content: [{ type: 'input_text', text: 'e' }] }];

  it('the call and its output are accepted and not sent back', async () => {
    const outcome = await wireOf([shell(hosted), output(), message]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire).toEqual(notSent);
  });

  it('the call alone is accepted and not sent back', async () => {
    const outcome = await wireOf([shell(hosted), message]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire).toEqual(notSent);
  });

  it.each([
    ['a local environment', { type: 'local' }],
    ['no environment', null],
    ['an absent environment', undefined],
    ['an environment type in another case', { type: 'Container_Reference', container_id: 'cntr_1' }],
    ['an environment that is not an object', 'container_reference'],
  ])('a shell call with %s is run by the client, and refused', async (_label, environment) => {
    expect(await wireOf([shell(environment), message])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await wireOf([shell(environment), output(), message])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('an output with no hosted call of its call_id in the turn is refused', async () => {
    expect(await wireOf([output(), message])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await wireOf([shell(hosted, 'call_a'), output('call_b'), message])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await wireOf([shell({ type: 'local' }, 'call_l'), shell(hosted, 'call_h'), output('call_l'), message])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('openai: stored function_call arguments are sent only when they read one way', () => {
  const conversation = (args: string, call: JsonObject): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('fc_1', 'lookup', call, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: args }] }),
    new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]),
    U('e'),
  ];

  it.each([
    ['a repeated key', '{"q":"a","q":"b"}', { q: 'b' }],
    ['a repeated key, matching the first value', '{"q":"b","q":"a"}', { q: 'b' }],
    ['a key repeated in a nested object', '{"o":{"k":1,"k":2}}', { o: { k: 2 } }],
    ['a key repeated in an object inside a list', '{"l":[{"k":1,"k":2}]}', { l: [{ k: 2 }] }],
    ['a key repeated through an escape', '{"q":"a","\\u0071":"b"}', { q: 'b' }],
  ])('arguments with %s are refused, and nothing is sent', async (_label, args, call) => {
    expect(await send('openai', conversation(args, call))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['spacing of its own', '{ "q" : "a",  "n":1 }', { q: 'a', n: 1 }],
    ['the same key in sibling objects', '{"a":{"k":1},"b":{"k":2}}', { a: { k: 1 }, b: { k: 2 } }],
    ['a value that spells a key', '{"q":"\\"q\\":1","r":"q"}', { q: '"q":1', r: 'q' }],
    ['keys that differ only in case', '{"q":1,"Q":2}', { q: 1, Q: 2 }],
    ['an escaped key that is not repeated', '{"\\u0071":"a","r":[1,{"q":2}]}', { q: 'a', r: [1, { q: 2 }] }],
  ])('arguments with %s are sent byte for byte as stored', async (_label, args, call) => {
    const outcome = await send('openai', conversation(args, call));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: args });
    expect(outcome.raw).toContain(JSON.stringify(args));
  });
});

describe('a stored call whose argument keys are in another order than the call\'s', () => {
  const anthropic = (input: JsonValue, call: JsonObject): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('toolu_1', 'lookup', call)], { content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'lookup', input }] }),
    new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'ok')]),
    U('e'),
  ];
  const openai = (args: string, call: JsonObject): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('fc_1', 'lookup', call, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: args }] }),
    new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]),
    U('e'),
  ];

  it.each([
    ['top level', { b: 1, a: 2 }, { a: 2, b: 1 }],
    ['a nested object', { o: { y: 1, x: [{ q: 1, p: 2 }] }, n: null }, { n: null, o: { y: 1, x: [{ p: 2, q: 1 }] } }],
  ])('anthropic, keys reordered at the %s: held and sent, the input as stored', async (_label, input, call) => {
    const outcome = await send('anthropic', anthropic(input, call));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ role: 'assistant', content: [{ type: 'tool_use', id: 'toolu_1', name: 'lookup', input }] });
    expect(outcome.raw).toContain(JSON.stringify({ type: 'tool_use', id: 'toolu_1', name: 'lookup', input }));
  });

  it.each([
    ['top level', '{"b":1, "a":2}', { a: 2, b: 1 }],
    ['a nested object', '{"o":{"y":1,"x":[{"q":1,"p":2}]},"n":null}', { n: null, o: { y: 1, x: [{ p: 2, q: 1 }] } }],
  ])('openai, keys reordered at the %s: held and sent, the arguments byte for byte as stored', async (_label, args, call) => {
    const outcome = await send('openai', openai(args, call));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: args });
    expect(outcome.raw).toContain(JSON.stringify(args));
  });

  it.each([
    ['a different value', { a: 2, b: 2 }, '{"b":2,"a":2}'],
    ['a list in another order', { l: [2, 1] }, '{"l":[2,1]}'],
    ['a key more', { a: 2, b: 1, c: 0 }, '{"b":1,"a":2,"c":0}'],
  ])('a stored call with %s is still not the call', async (_label, input, args) => {
    expect(await send('anthropic', anthropic(input, { a: 2, b: 1, l: [1, 2] }))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await send('openai', openai(args, { a: 2, b: 1, l: [1, 2] }))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('stored content is read once, before it is checked', () => {
  const later = <T extends object>(target: T, key: string, value: JsonValue, reads: number): T => {
    let count = 0;
    return new Proxy(target, { get: (object, property, receiver) => (property === key && ++count > reads ? value : Reflect.get(object, property, receiver)) });
  };
  const getter = (base: JsonObject, key: string, first: JsonValue, then: JsonValue, reads: number): JsonObject => {
    let count = 0;
    const block = { ...base };
    Object.defineProperty(block, key, { enumerable: true, configurable: true, get: () => (++count > reads ? then : first) });
    return block;
  };
  const READS = Array.from({ length: 25 }, (_, reads) => reads);

  it('anthropic: a block whose type, name or input reads differently later never reaches the wire that way', async () => {
    for (const reads of READS) {
      for (const block of [
        getter({ id: 'toolu_x', name: 'other', input: { q: 'b' } }, 'type', 'text', 'tool_use', reads),
        getter({ type: 'tool_use', id: 'toolu_1', input: { q: 'a' } }, 'name', 'lookup', 'other', reads),
        getter({ type: 'tool_use', id: 'toolu_1', name: 'lookup' }, 'input', { q: 'a' }, { q: 'b' }, reads),
        later({ type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } }, 'name', 'other', reads),
      ]) {
        const outcome = await send('anthropic', [U(), new AssistantMessage('', [new ToolCall('toolu_1', 'lookup', { q: 'a' })], { content_blocks: [{ type: 'text', text: 't' }, block] }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'ok')]), U('e')]);
        expect(outcome.code, `after ${reads} reads`).toBe('unreplayable_stored_content');
        expect(outcome.requests).toBe(0);
      }
    }
  });

  it('openai: an item whose type, name, arguments or call_id reads differently later never reaches the wire that way', async () => {
    for (const reads of READS) {
      for (const item of [
        getter({ id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}', role: 'user', content: [] }, 'type', 'function_call', 'message', reads),
        getter({ type: 'function_call', id: 'fc_1', call_id: 'call_1', arguments: '{"q":"a"}' }, 'name', 'lookup', 'other', reads),
        later({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' }, 'arguments', '{"q":"b"}', reads),
        later({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' }, 'call_id', 'call_2', reads),
      ]) {
        const outcome = await send('openai', [U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [item] }), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]), U('e')]);
        expect(outcome.code, `after ${reads} reads`).toBe('unreplayable_stored_content');
        expect(outcome.requests).toBe(0);
      }
    }
  });

  it('anthropic: thinking blocks that read differently later never reach the wire that way', async () => {
    for (const reads of READS) {
      const block = later({ type: 'thinking', thinking: 't', signature: 's', tool_use_id: 'toolu_1', content: 'x' }, 'type', 'tool_result', reads);
      const outcome = await send('anthropic', [U(), new AssistantMessage('hi', [], { thinking_blocks: [block] }), U('e')]);
      expect(outcome.code, `after ${reads} reads`).toBe('unreplayable_stored_content');
      expect(outcome.requests).toBe(0);
    }
  });

  it('a stored list that is a proxy is refused, and nothing is sent', async () => {
    expect(await send('anthropic', [U(), new AssistantMessage('hi', [], { content_blocks: new Proxy([{ type: 'text', text: 'hi' }], {}) }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await send('openai', [U(), new AssistantMessage('hi', [], { output_items: new Proxy([{ type: 'message', id: 'm', role: 'assistant', content: [] }], {}) }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('a stored value that holds itself is refused, and nothing is sent', async () => {
    const block: JsonObject = { type: 'text', text: 'hi' };
    block.self = block;
    expect(await send('anthropic', [U(), new AssistantMessage('hi', [], { content_blocks: [block] }), U('e')])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('control: a value two blocks share, a __proto__ key and deep nesting are sent as stored', async () => {
    const shared = [{ type: 'char_location', cited_text: 'c', document_index: 0, start_char_index: 0, end_char_index: 1 }];
    let deep: JsonValue = { leaf: [0.1, 1e21, null, true, false, '', [], {}] };
    for (let level = 0; level < 200; level += 1) deep = { nested: [deep] };
    const blocks = [{ type: 'text', text: 'a', citations: shared }, { type: 'text', text: 'b', citations: shared }, JSON.parse('{"type":"container_upload","file_id":"f","__proto__":{"k":1}}') as JsonObject, { type: 'container_upload', file_id: 'g', extra: deep }];
    const outcome = await send('anthropic', [U(), new AssistantMessage('ab', [], { content_blocks: blocks }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).toContain(`${JSON.stringify(blocks[0])},${JSON.stringify(blocks[1])}`);
    expect(outcome.raw).toContain('"__proto__":{"k":1}');
    expect(outcome.raw).toContain(JSON.stringify(blocks[3]));
  });
});

describe('openai: deeply nested stored arguments', () => {
  it('are judged with a refusal code, never a raw error, and nothing unchecked is sent', async () => {
    const depth = 20_000;
    const args = `{"a":${'['.repeat(depth)}${']'.repeat(depth)}}`;
    const outcome = await send('openai', [U(), new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { a: [] }, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: args }] }), new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]), U('e')]);
    expect(outcome).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('stored content nested past any depth a provider writes', () => {
  const deep = (depth: number): JsonObject => {
    let value: JsonObject = { leaf: true };
    for (let level = 0; level < depth; level += 1) value = { nested: [value] };
    return value;
  };

  it('anthropic: a block holding it is refused with a code, and nothing is sent', async () => {
    const outcome = await send('anthropic', [U(), new AssistantMessage('a', [], { content_blocks: [{ type: 'text', text: 'a' }, { type: 'container_upload', file_id: 'f', extra: deep(20_000) }] }), U('e')]);
    expect(outcome).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('anthropic: thinking blocks holding it are refused with a code, and nothing is sent', async () => {
    const outcome = await send('anthropic', [U(), new AssistantMessage('a', [], { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's', extra: deep(20_000) }] }), U('e')]);
    expect(outcome).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('openai: an item holding it is refused with a code, and nothing is sent', async () => {
    const outcome = await send('openai', [U(), new AssistantMessage('a', [], { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 'a', annotations: [deep(20_000)] }] }] }), U('e')]);
    expect(outcome).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('control: content nested as deep as a provider writes is sent as stored', async () => {
    const block = { type: 'container_upload', file_id: 'f', extra: deep(200) };
    const outcome = await send('anthropic', [U(), new AssistantMessage('a', [], { content_blocks: [{ type: 'text', text: 'a' }, block] }), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).toContain(JSON.stringify(block));
  });
});

describe('a tool call\'s own arguments nested past any depth', () => {
  // Such arguments are unusable: never sent as given, sent as {} once
  // answered with a published arguments-error text, and refused with a code, sending nothing, when unanswered.
  const deepArguments = (): JsonObject => {
    let value: JsonObject = { leaf: true };
    for (let level = 0; level < 20_000; level += 1) value = { nested: [value] };
    return value;
  };

  it.each(['anthropic', 'openai'] as const)('%s: answered, the call is sent with no arguments', async (route) => {
    const outcome = await send(route, [U(), new AssistantMessage('', [new ToolCall('call_1', 'lookup', deepArguments())]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, 'Tool call arguments for tool lookup are not valid JSON')]), U('e')]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.raw).not.toContain('"nested"');
    expect(outcome.wire[1]).toEqual(route === 'anthropic'
      ? { role: 'assistant', content: [{ type: 'tool_use', id: 'call_1', name: 'lookup', input: {} }] }
      : { type: 'function_call', call_id: 'call_1', name: 'lookup', arguments: '{}' });
  });

  it.each(['anthropic', 'openai'] as const)('%s: unanswered, the call is refused with a code, and nothing is sent', async (route) => {
    expect(await send(route, [U(), new AssistantMessage('', [new ToolCall('call_1', 'lookup', deepArguments())]), U('e')])).toMatchObject({ code: 'malformed_tool_call_arguments', requests: 0 });
  });
});

describe('openai: a stored function_call for a call with a result id carries that call\'s item id', () => {
  const conversation = (item: JsonObject): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')], { output_items: [item] }),
    new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]),
    U('e'),
  ];

  it('an item id that is another item\'s is refused, and nothing is sent', async () => {
    expect(await send('openai', conversation({ type: 'function_call', id: 'fc_2', call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' }))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['the call\'s own item id', { id: 'fc_1' }, { id: 'fc_1' }],
    ['no item id', {}, {}],
    ['an empty item id, which is no item id', { id: '' }, {}],
  ])('control: %s is sent as stored', async (_label, stored, sent) => {
    const outcome = await send('openai', conversation({ type: 'function_call', ...stored, call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' }));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ type: 'function_call', ...sent, call_id: 'call_1', name: 'lookup', arguments: '{"q":"a"}' });
  });
});

describe('anthropic: a block of a type the API documents later', () => {
  const conversation = (blocks: JsonValue[]): Message[] => [U(), new AssistantMessage('hi', [], { content_blocks: blocks }), U('e')];

  it('stored by this package from a response, the turn replays with the block as stored', async () => {
    const later = { type: 'later_note', text: 'x', detail: { level: 1 } };
    const first: JsonObject = { id: 'msg_0', model: 'm', content: [{ type: 'text', text: 'hi' }, later], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
    const sent: HttpRequest[] = [];
    const transport: HttpTransport = (request) => {
      sent.push(request);
      const body = sent.length === 1 ? first : BODIES.anthropic;
      return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
    };
    const response = await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withMessages([U()]).asText();
    await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withMessages([U(), new AssistantMessage(response.text, [], response.additionalContent), U('e')]).asText();
    expect(sent).toHaveLength(2);
    const replayed = (JSON.parse(String(sent[1]!.body)) as { messages: { content: JsonValue }[] }).messages[1]!.content;
    expect(replayed).toEqual([{ type: 'text', text: 'hi' }, later]);
  });

  it.each([
    ['plain content', { type: 'later_block', data: 'x' }],
    ['content with an id of its own', { type: 'later_citation_list', id: 'cit_1', items: [] }],
    ['content with a nested name', { type: 'later_card', card: { name: 'n', input: 'i' } }],
    ['nested plain content', { type: 'later_list', items: [{ type: 'later_item', text: 'x', meta: { id: 'm_1' } }] }],
  ] as [string, JsonObject][])('%s is sent as stored', async (_label, block) => {
    const outcome = await send('anthropic', conversation([{ type: 'text', text: 'hi' }, block]));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ role: 'assistant', content: [{ type: 'text', text: 'hi' }, block] });
  });

  it.each([
    ['naming a tool result', { type: 'later_answer', tool_use_id: 'toolu_1', content: 'r' }],
    ['carrying an id and a name', { type: 'later_invocation', id: 'x_1', name: 'lookup' }],
    ['carrying an id and an input', { type: 'later_invocation', id: 'x_1', input: { q: 'a' } }],
    ['carrying an id, a name and an input', { type: 'later_invocation', id: 'x_1', name: 'lookup', input: { q: 'a' } }],
    ['naming a tool result under another key case', { type: 'later_answer', Tool_Use_Id: 'toolu_1', content: 'r' }],
    ['a type that folds onto a tool use', { type: 'later_tooluse', data: 'x' }],
    ['a type that folds onto a tool result', { type: 'later_tool_result', data: 'x' }],
    ['a padded type', { type: ' later_block', data: 'x' }],
    ['a type with capitals', { type: 'Later_Block', data: 'x' }],
    ['a type with a hyphen', { type: 'later-block', data: 'x' }],
    ['an empty type', { type: '', data: 'x' }],
    ['holding a nested tool use', { type: 'later_wrapper', content: [{ type: 'tool_use', id: 'toolu_9', name: 'lookup', input: { q: 'x' } }] }],
    ['holding a nested tool result', { type: 'later_wrapper', content: [{ type: 'tool_result', tool_use_id: 'toolu_1', content: 'r' }] }],
    ['holding a deeply nested object with an id and a name', { type: 'later_wrapper', a: { b: [{ c: [{ id: 'x_1', name: 'lookup' }] }] } }],
    ['holding a nested block of a type that folds onto a tool use', { type: 'later_wrapper', content: [{ type: 'server_tool_use', data: 'x' }] }],
    ['typed as a tool call', { type: 'tool_call', name: 'lookup', input: { q: 'a' } }],
    ['typed as a function call', { type: 'function_call', name: 'lookup', arguments: '{}' }],
    ['typed as a later tool call', { type: 'later_toolcall', name: 'lookup' }],
    ['holding a nested block typed as a function call', { type: 'later_wrapper', content: [{ type: 'function_call', name: 'lookup' }] }],
  ] as [string, JsonObject][])('a block %s is refused, ahead of a fallback block too, and nothing is sent', async (_label, block) => {
    expect(await send('anthropic', conversation([{ type: 'text', text: 'hi' }, block]))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
    expect(await send('anthropic', conversation([block, { type: 'fallback' }, { type: 'text', text: 'hi' }]))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('openai: stored arguments and the call\'s arguments, both text, compare by exact number value', () => {
  const conversation = (stored: string, call: string | JsonObject): Message[] => [
    U(),
    new AssistantMessage('', [new ToolCall('fc_1', 'lookup', call, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: stored }] }),
    new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1')]),
    U('e'),
  ];
  const sentAsStored = async (stored: string, call: string | JsonObject): Promise<void> => {
    const outcome = await send('openai', conversation(stored, call));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual({ type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: stored });
    expect(outcome.raw).toContain(JSON.stringify(stored));
  };

  it('a large integer id round-trips and is sent, byte for byte', async () => {
    await sentAsStored('{"id":12345678901234567890}', '{"id":12345678901234567890}');
  });

  it.each([
    ['a large integer', '{"id":12345678901234567890}', '{"id":12345678901234567000}'],
    ['a long decimal', '{"amount":1.0000000000000000001}', '{"amount":1}'],
    ['a nested number', '{"o":{"n":[9007199254740993]}}', '{"o":{"n":[9007199254740992]}}'],
  ])('%s that differs only past double precision is refused, and nothing is sent', async (_label, stored, call) => {
    expect(await send('openai', conversation(stored, call))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['1.0 for 1', '{"n":1.0}', '{"n":1}'],
    ['1e2 for 100', '{"n":1e2}', '{"n":100}'],
    ['1E+2 for 100.00', '{"n":1E+2}', '{"n":100.00}'],
    ['-0 for 0', '{"n":-0}', '{"n":0}'],
    ['0.10 for 1e-1', '{"n":0.10}', '{"n":1e-1}'],
  ])('the same value spelled differently (%s) is held, and sent as stored', async (_label, stored, call) => {
    await sentAsStored(stored, call);
  });

  it('a call held as an object compares the parsed value', async () => {
    await sentAsStored('{"id":12345678901234567890}', { id: 12345678901234567000 });
  });

  it('call text read after its raw control characters are escaped compares by exact value too: a large integer that differs is refused, and nothing is sent', async () => {
    expect(await send('openai', conversation('{"amount":12345678901234567890,"memo":"a\\tb"}', '{"amount":12345678901234567000,"memo":"a\tb"}'))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('control: call text with a raw control character holds the same stored value, sent as stored', async () => {
    await sentAsStored('{"amount":12345678901234567890,"memo":"a\\tb"}', '{"amount":12345678901234567890,"memo":"a\tb"}');
  });
});

describe('openai: a call that names no provider item', () => {
  // A call whose id is empty, or is its result id, carries no item id, so a
  // stored item of its call_id, name and arguments holds it under the item id
  // the item carries, unless that id is another call's of the turn.
  const twoCalls = (second: ToolCall, item: JsonObject, first: ToolCall = new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1')): Message[] => [
    U(),
    new AssistantMessage('', [first, second], { output_items: [item] }),
    new ToolResultMessage([new ToolResult(first.id, first.name, {}, 'ok', first.resultId), new ToolResult(second.id, second.name, {}, 'ok', second.resultId)]),
    U('e'),
  ];
  const stored = (id: string): JsonObject => ({ type: 'function_call', id, call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' });

  it.each([
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][])('when %s, a stored item carrying another call\'s id holds it not, and is refused', async (_label, call) => {
    expect(await send('openai', twoCalls(call, stored('fc_1')))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][])('when %s, a stored item carrying the item id another call is stored under holds it not, and is refused', async (_label, call) => {
    const first = new ToolCall('x', 'lookup', { q: 'a' });
    const messages: Message[] = [
      U(),
      new AssistantMessage('', [first, call], { output_items: [{ type: 'function_call', id: 'fc_x', call_id: 'x', name: 'lookup', arguments: '{"q":"a"}' }, stored('fc_x')] }),
      new ToolResultMessage([new ToolResult('x', 'lookup', {}, 'ok'), new ToolResult(call.id, call.name, {}, 'ok', call.resultId)]),
      U('e'),
    ];
    expect(await send('openai', messages)).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][])('when %s, a stored item carrying the item id of another stored item of the turn holds it not, and is refused', async (_label, call) => {
    const messages: Message[] = [
      U(),
      new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), call], { output_items: [{ type: 'reasoning', id: 'rs_1', summary: [] }, stored('rs_1')] }),
      new ToolResultMessage([new ToolResult('fc_1', 'lookup', {}, 'ok', 'call_1'), new ToolResult(call.id, call.name, {}, 'ok', call.resultId)]),
      U('e'),
    ];
    expect(await send('openai', messages)).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][])('when %s, a stored item carrying another call\'s result id as its item id holds it not, and is refused', async (_label, call) => {
    expect(await send('openai', twoCalls(call, stored('call_1')))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each([
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][])('control: when %s, a stored item carrying an item id of its own holds it, sent as stored', async (_label, call) => {
    const outcome = await send('openai', twoCalls(call, stored('fc_own')));
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire[1]).toEqual(stored('fc_own'));
  });
});

describe('openai: two stored function_calls of one step under one call_id', () => {
  // Within one step no call_id may repeat, stored or not: refused as one id,
  // before any stored item is matched to a call.
  const fc = (id: string, callId: string, args: string): JsonObject => ({ type: 'function_call', id, call_id: callId, name: 'lookup', arguments: args });
  it.each([
    ['the calls have their own call_ids', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'a' }, 'call_2')]],
    ['the calls share it too', [new ToolCall('fc_1', 'lookup', { q: 'a' }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 'b' }, 'call_1')]],
    ['the calls name no item', [new ToolCall('call_1', 'lookup', { q: 'a' }, 'call_1')]],
  ] as [string, ToolCall[]][])('when %s, is refused with duplicate_tool_call_id, sending nothing', async (_label, calls) => {
    const messages: Message[] = [
      U(),
      new AssistantMessage('', calls, { output_items: [fc('fc_1', 'call_1', '{"q":"a"}'), fc('fc_2', 'call_1', '{"q":"a"}')] }),
      new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, 'ok', call.resultId))),
      U('e'),
    ];
    expect(await send('openai', messages)).toMatchObject({ code: 'duplicate_tool_call_id', requests: 0 });
  });
});

describe('openai: a call that names no provider item takes no item id another item or call of the request carries', () => {
  const stored = (id: string): JsonObject => ({ type: 'function_call', id, call_id: 'call_2', name: 'lookup', arguments: '{"q":"b"}' });
  const calls = [
    ['its id is its result id', new ToolCall('call_2', 'lookup', { q: 'b' }, 'call_2')],
    ['its id is empty', new ToolCall('', 'lookup', { q: 'b' }, 'call_2')],
  ] as [string, ToolCall][];
  const earlier = (items: JsonObject[], call: ToolCall = new ToolCall('fc_0', 'lookup', { q: 'z' }, 'call_0')): Message[] => [
    U('first'),
    new AssistantMessage('', [call], { output_items: [...items, { type: 'function_call', id: call.id, call_id: call.resultId, name: 'lookup', arguments: '{"q":"z"}' }] }),
    new ToolResultMessage([new ToolResult(call.id, 'lookup', {}, 'ok', call.resultId)]),
  ];
  const turn = (call: ToolCall, items: JsonObject[]): Message[] => [
    U(),
    new AssistantMessage('', [call], { output_items: items }),
    new ToolResultMessage([new ToolResult(call.id, call.name, {}, 'ok', call.resultId)]),
    U('e'),
  ];

  it.each(calls)('when %s, an item id a provider-run item of the turn carries is refused', async (_label, call) => {
    expect(await send('openai', turn(call, [{ type: 'web_search_call', id: 'ws_1', status: 'completed' }, stored('ws_1')]))).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each(calls)('when %s, an item id an earlier turn\'s reasoning item carries is refused', async (_label, call) => {
    expect(await send('openai', [...earlier([{ type: 'reasoning', id: 'rs_0', summary: [] }]), ...turn(call, [stored('rs_0')])])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each(calls)('when %s, an item id an earlier turn\'s message item carries is refused', async (_label, call) => {
    expect(await send('openai', [...earlier([{ type: 'message', id: 'msg_0', role: 'assistant', content: [{ type: 'output_text', text: 'a' }] }]), ...turn(call, [stored('msg_0')])])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each(calls)('when %s, an item id that is an earlier call\'s call_id is refused', async (_label, call) => {
    expect(await send('openai', [...earlier([]), ...turn(call, [stored('call_0')])])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it.each(calls)('control: when %s, an item id of its own, beside an earlier turn, is sent as stored', async (_label, call) => {
    const outcome = await send('openai', [...earlier([{ type: 'reasoning', id: 'rs_0', summary: [] }]), ...turn(call, [stored('fc_own')])]);
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(outcome.wire).toContainEqual(stored('fc_own'));
  });
});
