import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  CacheStability,
  Prism,
  PrismError,
  SystemMessage,
  Tool,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// G-391.2: prompt caching marks and system messages in the message list, on
// Anthropic. Every assertion here reads the request that was SENT (or that
// nothing was sent), never a mapper's internals. The oracle below checks
// what Anthropic would answer with a 400 from the body alone: more than four
// marks, a mark that is not {type: ephemeral[, ttl: 5m|1h]}, a 1h mark after a
// 5m one in render order, an explicit mark on the last block whose TTL differs
// from the top-level one, and a system message anywhere but after a user turn
// and before an assistant turn or the end.

const OK = {
  id: 'msg_1', type: 'message', role: 'assistant', model: 'm',
  content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
};

/** A model that takes a system message in the list, and one that does not. */
const ACCEPTS = 'claude-opus-5-5';
const REFUSES = 'claude-sonnet-5';

interface Sent { code: string | null; requests: number; body: JsonObject }

async function send(messages: Message[], options: {
  model?: string;
  system?: SystemMessage[];
  tools?: Tool[];
  providerOptions?: JsonObject;
} = {}): Promise<Sent> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) });
  };
  let pending = Prism.text().using('anthropic', options.model ?? ACCEPTS, { apiKey: 'k', transport }).withMessages(messages);
  if (options.system !== undefined) pending = pending.withSystemPrompts(options.system);
  if (options.tools !== undefined) pending = pending.withTools(options.tools);
  if (options.providerOptions !== undefined) pending = pending.withProviderOptions(options.providerOptions);
  try {
    await pending.asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : String(error), requests: sent.length, body: {} };
  }
  return { code: null, requests: sent.length, body: JSON.parse(String(sent[0]?.body)) as JsonObject };
}

const isObject = (value: unknown): value is JsonObject => value !== null && typeof value === 'object' && !Array.isArray(value);

/** Every mark in render order (tools, system, messages), skipping tool inputs and schemas, then the top-level one. */
function marksOf(body: JsonObject): { holder: JsonObject; control: JsonValue }[] {
  const found: { holder: JsonObject; control: JsonValue }[] = [];
  const walk = (value: JsonValue | undefined): void => {
    if (Array.isArray(value)) { value.forEach(walk); return; }
    if (!isObject(value)) return;
    for (const [key, child] of Object.entries(value)) {
      if (key === 'input' || key === 'input_schema') continue;
      if (key === 'cache_control') found.push({ holder: value, control: child });
      else walk(child);
    }
  };
  walk(body.tools);
  walk(body.system);
  walk(body.messages);
  if ('cache_control' in body) found.push({ holder: body, control: body.cache_control! });
  return found;
}

/** What Anthropic would refuse in this body, or null. Reads the body only. */
function anthropicWouldRefuse(body: JsonObject): string | null {
  const marks = marksOf(body);
  if (marks.length > 4) return 'more than four marks';
  const ttls: string[] = [];
  for (const { control } of marks) {
    if (!isObject(control) || control.type !== 'ephemeral' || Object.keys(control).some((key) => key !== 'type' && key !== 'ttl')) return 'a malformed mark';
    if (control.ttl !== undefined && control.ttl !== '5m' && control.ttl !== '1h') return 'an unknown ttl';
    ttls.push(control.ttl === '1h' ? '1h' : '5m');
  }
  if (ttls.join(',').includes('5m') && ttls.slice(ttls.indexOf('5m')).includes('1h')) return 'a 1h mark after a 5m one';
  const messages = Array.isArray(body.messages) ? body.messages.filter(isObject) : [];
  if (isObject(body.cache_control)) {
    const last = messages.at(-1);
    const blocks = Array.isArray(last?.content) ? last.content.filter(isObject) : [];
    const landing = [...blocks].reverse().find((block) => !['thinking', 'redacted_thinking', 'fallback', 'connector_text'].includes(String(block.type)));
    if (landing !== undefined && isObject(landing.cache_control) && (landing.cache_control.ttl ?? '5m') !== (body.cache_control.ttl ?? '5m')) return 'a last-block mark disagreeing with the top-level one';
  }
  for (const [at, item] of messages.entries()) {
    if (item.role !== 'system') continue;
    if (at === 0 || messages[at - 1]!.role !== 'user') return 'a system message not after a user turn';
    if (at + 1 < messages.length && messages[at + 1]!.role !== 'assistant') return 'a system message followed by a non-assistant turn';
  }
  return null;
}

/** Sent and acceptable, or refused with `code` before anything was sent. */
function expectSentClean(result: Sent): void {
  expect(result.code).toBeNull();
  expect(result.requests).toBe(1);
  expect(anthropicWouldRefuse(result.body)).toBeNull();
}

function expectRefused(result: Sent, code: string): void {
  expect(result).toMatchObject({ code, requests: 0 });
}

const ephemeral = (ttl?: string): JsonObject => (ttl === undefined ? { cacheType: 'ephemeral' } : { cacheType: 'ephemeral', cacheTtl: ttl });
const marked = (text: string, ttl?: string): UserMessage => new UserMessage(text).withProviderOptions(ephemeral(ttl));
const tool = (name: string, options: JsonObject = {}): Tool => new Tool().as(name).for('d').withProviderOptions(options);

describe('G-391.2 system prompts as blocks', () => {
  it('sends the joined string, byte for byte, when no system prompt asks for a mark', async () => {
    const result = await send([new UserMessage('q')], { system: [new SystemMessage('a'), new SystemMessage(''), new SystemMessage('b')] });
    expectSentClean(result);
    expect(result.body.system).toBe('a\n\nb');
    expect(marksOf(result.body)).toEqual([]);
  });

  it('sends one block per prompt, the mark on the prompt that asked for it only (B1 on block 1, block 2 unmarked)', async () => {
    const result = await send([new UserMessage('q')], {
      system: [new SystemMessage('stable').withProviderOptions(ephemeral('1h')), new SystemMessage(''), new SystemMessage('volatile')],
    });
    expectSentClean(result);
    expect(result.body.system).toEqual([
      { type: 'text', text: 'stable', cache_control: { type: 'ephemeral', ttl: '1h' } },
      { type: 'text', text: 'volatile' },
    ]);
  });
});

describe('G-391.2 marks on tools, messages and the request', () => {
  it('puts a tool\'s mark after its schema, and the top-level automatic mark on the request', async () => {
    const result = await send([new UserMessage('q')], {
      tools: [tool('a', ephemeral()), tool('b')],
      providerOptions: { cache_control: { type: 'ephemeral' } },
    });
    expectSentClean(result);
    const tools = result.body.tools as JsonObject[];
    expect(Object.keys(tools[0]!)).toEqual(['name', 'description', 'input_schema', 'cache_control']);
    expect(tools[1]).not.toHaveProperty('cache_control');
    expect(result.body.cache_control).toEqual({ type: 'ephemeral' });
  });

  it('marks a message on its final block that can carry one, never on a thinking block, and never writes to the caller\'s stored blocks', async () => {
    const stored: JsonObject[] = [{ type: 'text', text: 'said' }, { type: 'thinking', thinking: 't', signature: 's' }];
    const assistant = new AssistantMessage('said', [], { content_blocks: stored }).withProviderOptions(ephemeral());
    const result = await send([new UserMessage('q'), assistant, new UserMessage('next')]);
    expectSentClean(result);
    const sentBlocks = (result.body.messages as JsonObject[])[1]!.content as JsonObject[];
    expect(sentBlocks[0]).toEqual({ type: 'text', text: 'said', cache_control: { type: 'ephemeral' } });
    expect(sentBlocks[1]).not.toHaveProperty('cache_control');
    expect(stored[0]).toEqual({ type: 'text', text: 'said' });
  });

  it('marks a tool result message on its last result, as the reference does, and honours tool_result_cache_type', async () => {
    const messages = [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 }), new ToolCall('b', 'f', { q: 2 })]),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'x'), new ToolResult('b', 'f', {}, 'y')]).withProviderOptions(ephemeral()),
    ];
    const result = await send(messages);
    expectSentClean(result);
    const results = (result.body.messages as JsonObject[])[2]!.content as JsonObject[];
    expect(results.map((block) => 'cache_control' in block)).toEqual([false, true]);

    const byOption = await send(messages.slice(0, 2).concat(new ToolResultMessage([new ToolResult('a', 'f', {}, 'x'), new ToolResult('b', 'f', {}, 'y')])), { providerOptions: { tool_result_cache_type: 'ephemeral' } });
    expectSentClean(byOption);
    expect(((byOption.body.messages as JsonObject[])[2]!.content as JsonObject[])[1]).toHaveProperty('cache_control', { type: 'ephemeral' });
  });

  it('marks a copy, not the message: copyWithProviderOptions leaves the kept message unmarked across requests', async () => {
    const kept = new UserMessage('history');
    const first = await send([kept.copyWithProviderOptions(ephemeral())]);
    expect(marksOf(first.body)).toHaveLength(1);
    const second = await send([kept, new AssistantMessage('a'), new UserMessage('newest').copyWithProviderOptions(ephemeral())]);
    expect(marksOf(second.body)).toHaveLength(1);
    expect(kept.providerOptions()).toEqual({});
  });

  it('derives one mark from cache hints on the last stable message before the first volatile one, beside the caller\'s own marks', async () => {
    const result = await send([
      new UserMessage('manual').withCacheHint(CacheStability.Stable),
      new AssistantMessage('read').withCacheHint(CacheStability.Stable, '1h'),
      new UserMessage('now').withCacheHint(CacheStability.Volatile),
      new AssistantMessage('later').withCacheHint(CacheStability.Stable),
    ], { tools: [tool('a', ephemeral('1h'))] });
    expectSentClean(result);
    const items = result.body.messages as JsonObject[];
    expect((items[1]!.content as JsonObject[])[0]).toHaveProperty('cache_control', { type: 'ephemeral', ttl: '1h' });
    expect(marksOf(result.body)).toHaveLength(2);
  });

  it('keeps rebuilt replays marked: an answered malformed call does not drop its message\'s mark', async () => {
    const result = await send([
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('a', 'f', '{bad')]).withProviderOptions(ephemeral()),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'error')]),
    ]);
    expectSentClean(result);
    expect(((result.body.messages as JsonObject[])[1]!.content as JsonObject[])[0]).toMatchObject({ type: 'tool_use', input: {}, cache_control: { type: 'ephemeral' } });
  });
});

describe('G-391.2 the breakpoint budget, checked on the request built', () => {
  const four = (): { tools: Tool[]; system: SystemMessage[]; messages: Message[] } => ({
    tools: [tool('a', ephemeral())],
    system: [new SystemMessage('s').withProviderOptions(ephemeral())],
    messages: [marked('one'), new AssistantMessage('r'), marked('two')],
  });

  it('drops the automatic mark first when the caller\'s marks fill the budget', async () => {
    const { tools, system, messages } = four();
    const result = await send(messages, { tools, system, providerOptions: { cache_control: { type: 'ephemeral' } } });
    expectSentClean(result);
    expect(result.body).not.toHaveProperty('cache_control');
    expect(marksOf(result.body)).toHaveLength(4);
  });

  it('drops the derived mark before refusing anything', async () => {
    const { tools, system } = four();
    const result = await send([marked('one'), new AssistantMessage('r').withCacheHint(CacheStability.Stable), marked('two')], { tools, system });
    expectSentClean(result);
    expect(((result.body.messages as JsonObject[])[1]!.content as JsonObject[])[0]).not.toHaveProperty('cache_control');
  });

  it('refuses five explicit marks, sending nothing', async () => {
    const { tools, system, messages } = four();
    expectRefused(await send([...messages, new AssistantMessage('r'), marked('three')], { tools, system }), 'cache_breakpoint_conflict');
  });

  it('counts marks already in replayed stored content, so a fifth arriving that way is refused', async () => {
    const { tools, system, messages } = four();
    const stored = new AssistantMessage('r', [], { content_blocks: [{ type: 'text', text: 'r', cache_control: { type: 'ephemeral' } }] });
    expectRefused(await send([messages[0]!, stored, messages[2]!], { tools: [...tools, tool('b', ephemeral())], system }), 'cache_breakpoint_conflict');
  });

  it('counts a cache_control a user message\'s attributes spread beside its content', async () => {
    const { tools, system, messages } = four();
    expectRefused(await send([...messages, new AssistantMessage('r'), new UserMessage('x', [], { cache_control: { type: 'ephemeral' } })], { tools, system }), 'cache_breakpoint_conflict');
  });
});

describe('G-391.2 TTL ordering', () => {
  it('refuses an explicit 1h mark after an explicit 5m one in render order (a 5m tool, a 1h system block)', async () => {
    expectRefused(await send([new UserMessage('q')], {
      tools: [tool('a', ephemeral())],
      system: [new SystemMessage('s').withProviderOptions(ephemeral('1h'))],
    }), 'cache_breakpoint_conflict');
  });

  it('allows a 1h mark before a 5m one', async () => {
    expectSentClean(await send([marked('q')], { system: [new SystemMessage('s').withProviderOptions(ephemeral('1h'))] }));
  });

  it('drops a 1h automatic mark that would follow a 5m explicit one', async () => {
    const result = await send([new UserMessage('q')], {
      system: [new SystemMessage('s').withProviderOptions(ephemeral())],
      providerOptions: { cache_control: { type: 'ephemeral', ttl: '1h' } },
    });
    expectSentClean(result);
    expect(result.body).not.toHaveProperty('cache_control');
  });

  it('drops a 1h derived mark that would follow a 5m explicit one', async () => {
    const result = await send([new UserMessage('q').withCacheHint(CacheStability.Stable, '1h')], { system: [new SystemMessage('s').withProviderOptions(ephemeral())] });
    expectSentClean(result);
    expect(marksOf(result.body)).toHaveLength(1);
  });

  it('refuses an explicit mark on the last block whose TTL differs from the top-level one, and sends one that agrees', async () => {
    expectRefused(await send([marked('q', '1h')], { providerOptions: { cache_control: { type: 'ephemeral' } } }), 'cache_breakpoint_conflict');
    expectSentClean(await send([marked('q', '1h')], { providerOptions: { cache_control: { type: 'ephemeral', ttl: '1h' } } }));
  });
});

describe('G-391.2 marks Anthropic does not accept are refused, sending nothing', () => {
  it.each([
    ['a cacheType that is not ephemeral', [new UserMessage('q').withProviderOptions({ cacheType: 'persistent' })], {}],
    ['a cacheTtl Anthropic does not know', [marked('q', '2h')], {}],
    ['a cacheType that is an object', [new UserMessage('q').withProviderOptions({ cacheType: { type: 'ephemeral', ttl: '1h', extra: 1 } })], {}],
    ['a top-level cache_control that is a string', [new UserMessage('q')], { cache_control: 'ephemeral' }],
    ['a top-level cache_control with an extra key', [new UserMessage('q')], { cache_control: { type: 'ephemeral', scope: 'org' } }],
    ['a tool_result_cache_type that is not ephemeral', [new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', {})]), new ToolResultMessage([new ToolResult('a', 'f', {}, 'x')])], { tool_result_cache_type: 'forever' }],
    ['a stored block holding a mark with an unknown ttl', [new UserMessage('q'), new AssistantMessage('r', [], { content_blocks: [{ type: 'text', text: 'r', cache_control: { type: 'ephemeral', ttl: '24h' } }] }), new UserMessage('n')], {}],
  ] as const)('%s', async (_label, messages, providerOptions) => {
    expectRefused(await send([...messages], { providerOptions: providerOptions as JsonObject }), 'invalid_cache_control');
  });

  it('does not read a cache_control field inside a tool\'s input or schema as a mark', async () => {
    const result = await send([new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', { cache_control: 'x' })]), new ToolResultMessage([new ToolResult('a', 'f', {}, 'x')])]);
    expectSentClean(result);
  });
});

describe('G-391.2 system messages in the message list (G-441)', () => {
  it('sends a system message after the newest user message as a mid-conversation system message', async () => {
    const result = await send([new UserMessage('q'), new AssistantMessage('a'), new UserMessage('newest'), new SystemMessage('context')]);
    expectSentClean(result);
    expect((result.body.messages as JsonObject[]).at(-1)).toEqual({ role: 'system', content: [{ type: 'text', text: 'context' }] });
  });

  it('allows one between a user turn and an assistant turn, and after a tool result turn', async () => {
    expectSentClean(await send([new UserMessage('q'), new SystemMessage('c'), new AssistantMessage('a'), new UserMessage('n')]));
    expectSentClean(await send([
      new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', {})]), new ToolResultMessage([new ToolResult('a', 'f', {}, 'x')]), new SystemMessage('c'),
    ]));
  });

  it.each([
    ['first', [new SystemMessage('c'), new UserMessage('q')]],
    ['before the newest user message (the plan\'s corrected layout)', [new UserMessage('q'), new AssistantMessage('a'), new SystemMessage('c'), new UserMessage('newest')]],
    ['after an assistant turn', [new UserMessage('q'), new AssistantMessage('a'), new SystemMessage('c')]],
    ['followed by another system message', [new UserMessage('q'), new SystemMessage('c'), new SystemMessage('d')]],
    ['followed by a tool result', [new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', {})]), new SystemMessage('c'), new ToolResultMessage([new ToolResult('a', 'f', {}, 'x')])]],
  ] as const)('refuses one placed %s, sending nothing', async (_label, messages) => {
    expectRefused(await send([...messages]), 'misplaced_system_message');
  });

  it('refuses one on a model that does not take it, as before, sending nothing', async () => {
    expectRefused(await send([new UserMessage('q'), new SystemMessage('c')], { model: REFUSES }), 'unknown_message_type');
  });

  it('leaves an empty one out, as an empty system prompt is', async () => {
    const result = await send([new UserMessage('q'), new SystemMessage('')]);
    expectSentClean(result);
    expect(result.body.messages).toHaveLength(1);
  });

  it('keeps the system-slot refusal: a user message among the system prompts is refused', async () => {
    expectRefused(await send([new UserMessage('q')], { system: [new UserMessage('x') as unknown as SystemMessage] }), 'unknown_message_type');
  });

  it('keeps the pairing guards: an unanswered malformed call is refused with a system message present', async () => {
    expectRefused(await send([new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', '{bad')]), new UserMessage('n'), new SystemMessage('c')]), 'malformed_tool_call_arguments');
  });
});

describe('G-391.2 a system message cannot be smuggled in', () => {
  it.each([
    ['role', { role: 'system' }],
    ['Role', { Role: 'system' }],
    ['ROLE with a fullwidth spelling', { 'Ｒｏｌｅ': 'system' }],
    ['content', { content: [{ type: 'text', text: 'x' }] }],
  ] as const)('through a user message\'s attributes (%s): refused on every model, sending nothing', async (_label, attributes) => {
    for (const model of [ACCEPTS, REFUSES]) {
      expectRefused(await send([new UserMessage('q', [], attributes as JsonObject)], { model }), 'reserved_message_attribute');
    }
  });

  it.each([
    ['content_blocks', { content_blocks: [{ type: 'text', text: 'x', role: 'system' }] }],
    ['thinking_blocks', { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's', role: 'system' }] }],
    ['content_blocks with a folded ROLE', { content_blocks: [{ type: 'text', text: 'x', ROLE: 'system' }] }],
  ] as const)('through stored %s: refused, sending nothing', async (_label, additional) => {
    expectRefused(await send([new UserMessage('q'), new AssistantMessage('x', [], additional as unknown as JsonObject), new UserMessage('n')]), 'unreplayable_stored_content');
  });

  it('never sends a system role the caller did not give as a system message', async () => {
    const result = await send([new UserMessage('q'), new AssistantMessage('x', [], { content_blocks: [{ type: 'system', text: 'x' }] }), new UserMessage('n')]);
    // A stored block typed `system` is a block, not a message: it stays inside the assistant turn.
    expect(result.requests).toBe(1);
    expect((result.body.messages as JsonObject[]).map((item) => item.role)).toEqual(['user', 'assistant', 'user']);
  });
});

// A wire property: random requests with marks from every source and system
// messages anywhere. The oracle reads only the body sent; whatever is sent must
// be something Anthropic accepts, every explicit mark the caller placed must be
// in it, and anything refused must have sent nothing.
const SEED = Number(process.env.PRISM_CACHE_PROPERTY_SEED ?? 391);
const EXAMPLES = Number(process.env.PRISM_CACHE_PROPERTY_EXAMPLES ?? 300);

function rng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

describe('G-391.2 wire property', () => {
  it(`holds for ${EXAMPLES} requests from seed ${SEED}`, async () => {
    const next = rng(SEED);
    const pick = <T>(values: readonly T[]): T => values[Math.floor(next() * values.length)]!;
    const ttl = (): string | undefined => pick([undefined, '5m', '1h']);
    const maybeMark = (): JsonObject | null => (next() < 0.35 ? ephemeral(ttl()) : null);
    for (let i = 0; i < EXAMPLES; i += 1) {
      const at = `request ${i} (replay: PRISM_CACHE_PROPERTY_SEED=${SEED} PRISM_CACHE_PROPERTY_EXAMPLES=${i + 1})`;
      let explicit = 0;
      const explicitTtls: string[] = [];
      const withMark = <T extends { withProviderOptions(options: JsonObject): T }>(value: T): T => {
        const mark = maybeMark();
        if (mark === null) return value;
        explicit += 1;
        explicitTtls.push(mark.cacheTtl === '1h' ? '1h' : '5m');
        return value.withProviderOptions(mark);
      };
      const tools = Array.from({ length: Math.floor(next() * 3) }, (_, n) => withMark(new Tool().as(`t${n}`).for('d')));
      const system = Array.from({ length: Math.floor(next() * 3) }, (_, n) => withMark(new SystemMessage(`s${n}`)));
      const messages: Message[] = [];
      for (let turn = 0, turns = 1 + Math.floor(next() * 4); turn < turns; turn += 1) {
        const user = withMark(new UserMessage(`u${turn}`));
        if (next() < 0.3) user.withCacheHint(pick([CacheStability.Stable, CacheStability.Volatile]), ttl() ?? null);
        messages.push(user);
        if (next() < 0.25) messages.push(new SystemMessage(`c${turn}`));
        if (turn < turns - 1 || next() < 0.3) {
          const assistant = withMark(new AssistantMessage(`a${turn}`));
          if (next() < 0.3) assistant.withCacheHint(CacheStability.Stable, ttl() ?? null);
          messages.push(assistant);
        }
      }
      const providerOptions: JsonObject = next() < 0.4 ? { cache_control: ttl() === '1h' ? { type: 'ephemeral', ttl: '1h' } : { type: 'ephemeral' } } : {};
      const result = await send(messages, { tools, system, providerOptions });
      if (result.code !== null) {
        expect(result.requests, at).toBe(0);
        expect(['cache_breakpoint_conflict', 'misplaced_system_message'], at).toContain(result.code);
        // Never refused for marks the caller's own could all be sent with.
        const ordered = !explicitTtls.join(',').includes('5m') || !explicitTtls.slice(explicitTtls.indexOf('5m')).includes('1h');
        if (result.code === 'cache_breakpoint_conflict' && !('cache_control' in providerOptions)) expect(explicit > 4 || !ordered, at).toBe(true);
        continue;
      }
      expect(anthropicWouldRefuse(result.body), at).toBeNull();
      const placed = marksOf(result.body).filter(({ holder }) => holder !== result.body).length;
      expect(placed, at).toBeGreaterThanOrEqual(explicit);
    }
  });
});
