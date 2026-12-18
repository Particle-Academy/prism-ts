import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { DroppedCacheMark, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, ToolResultValue } from '../src/index.js';

// A mark key in any ASCII case is a mark; a replayed tool result is known by
// its position; each tool result's output is read once per call. Entered where
// a caller enters (asText, asStream), the wire body recorded.

const CHAT_OK = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
const OPENAI_OK = { id: 'resp_1', model: 'm', status: 'completed', output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
const MARK = { type: 'ephemeral' };

const ROUTES = [
  ['mistral', 'mistral', 'mistral-large-latest', CHAT_OK],
  ['openai-responses', 'openai', 'gpt-test', OPENAI_OK],
  ['anthropic', 'anthropic', 'claude-sonnet-5-5', ANTHROPIC_OK],
] as const;

/** Every ASCII case of the mark key, each one a mark. */
const VARIANTS = ['cache_control', 'Cache_Control', 'CACHE_CONTROL', 'cAcHe_CoNtRoL'];

/** Keys that only look like it: a Greek omicron for the o, a fullwidth c, a trailing space, no underscore. Data. */
const LOOKALIKES = [`cache_contr${String.fromCodePoint(0x03bf)}l`, `${String.fromCodePoint(0xff43)}ache_control`, 'cache_control ', 'cachecontrol'];

const isAscii = (key: string): boolean => [...key].every((char) => char.codePointAt(0)! < 0x80);

function keysFoldingToTheMark(value: unknown): number {
  let count = 0;
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const current = stack.pop();
    if (typeof current === 'string' && (current.startsWith('{') || current.startsWith('['))) {
      try { stack.push(JSON.parse(current)); } catch { /* text */ }
    } else if (Array.isArray(current)) {
      stack.push(...(current as unknown[]));
    } else if (typeof current === 'object' && current !== null) {
      for (const [key, child] of Object.entries(current)) {
        if (isAscii(key) && key.toLowerCase() === 'cache_control') count += 1;
        stack.push(child);
      }
    }
  }
  return count;
}

function casedOutput(): JsonObject {
  return {
    Cache_Control: { ...MARK },
    rows: VARIANTS.map((variant) => ({ [variant]: { ...MARK }, text: variant })),
    lookalikes: Object.fromEntries(LOOKALIKES.map((key) => [key, 1])),
  };
}

const answered = (output: unknown) => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output as ToolResultValue)])];

function recording(reply: object): { transport: HttpTransport; streamTransport: HttpStreamTransport; requests: HttpRequest[] } {
  const requests: HttpRequest[] = [];
  return {
    requests,
    transport: (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply as JsonObject, rawBody: JSON.stringify(reply) }); },
    streamTransport: (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() }); },
  };
}

async function send(route: readonly [string, string, string, object], messages: unknown[], mode: 'text' | 'stream', hook?: (dropped: readonly DroppedCacheMark[]) => void): Promise<unknown> {
  const [, provider, model, reply] = route;
  const wire = recording(reply);
  const pending = Prism.text().using(provider, model, { apiKey: 'k', transport: wire.transport, streamTransport: wire.streamTransport }).withMessages(messages as never);
  if (hook) pending.withOnCacheMarksDropped(hook);
  if (mode === 'text') await pending.asText();
  else {
    try { for await (const _event of pending.asStream()) { /* drained */ } } catch (error) { if ((error as { code?: string }).code === 'invalid_tool_output') throw error; }
  }
  expect(wire.requests).toHaveLength(1);
  return JSON.parse(wire.requests[0]!.body!) as unknown;
}

const toolOutputMark = (type: string, id: string) => ({ origin: 'tool_output', reason: 'tool_output', type, id, step: 0 });

describe.each(['text', 'stream'] as const)('in tool output, the mark key in any ASCII case (%s)', (mode) => {
  it.each(ROUTES)('never leaves, and each counts as one mark (%s)', async (...route) => {
    const heard: DroppedCacheMark[] = [];
    const body = await send(route, answered(casedOutput()), mode, (dropped) => { heard.push(...dropped); });

    expect(keysFoldingToTheMark(body)).toBe(0);
    expect(JSON.stringify(heard)).toBe(JSON.stringify(Array.from({ length: 5 }, () => toolOutputMark('tool_result', 'call_1'))));
  });

  it.each(ROUTES)('leaves a key that only looks like it, as data (%s)', async (...route) => {
    const raw = JSON.stringify(await send(route, answered(casedOutput()), mode));

    for (const lookalike of LOOKALIKES) expect(raw.includes(JSON.stringify(lookalike).slice(1, -1)) || raw.includes(JSON.stringify(JSON.stringify(lookalike)).slice(3, -3))).toBe(true);
  });
});

describe('on replayed stored content, the mark key in another case at the top level', () => {
  it.each([['content_blocks', 'Cache_Control'], ['content_blocks', 'CACHE_CONTROL'], ['thinking_blocks', 'cache_Control'], ['output_items', 'Cache_Control']] as const)('is refused at %s (%s), and nothing is sent', async (position, variant) => {
    const block = position === 'content_blocks'
      ? { type: 'text', text: 't', [variant]: { ...MARK } }
      : position === 'thinking_blocks'
        ? { type: 'thinking', thinking: 't', signature: 's', [variant]: { ...MARK } }
        : { type: 'message', id: 'msg_1', role: 'assistant', content: [{ type: 'output_text', text: 't' }], [variant]: { ...MARK } };
    const route = position === 'output_items' ? ROUTES[1] : ROUTES[2];
    const wire = recording(route[3]);
    const error = await Prism.text().using(route[1], route[2], { apiKey: 'k', transport: wire.transport })
      .withMessages([new UserMessage('q'), new AssistantMessage('a', [], { [position]: [block] } as never)])
      .asText().then(() => null, (caught: unknown) => caught);

    expect(error).toMatchObject({ code: 'unreplayable_stored_content' });
    expect(wire.requests).toHaveLength(0);
  });
});

/** A tool result message answering each stored client tool_use among `blocks`, or none. */
function answering(blocks: readonly JsonObject[]): ToolResultMessage[] {
  const uses = blocks.filter((block) => block.type === 'tool_use' && typeof block.id === 'string');
  return uses.length === 0 ? [] : [new ToolResultMessage(uses.map((block) => new ToolResult(String(block.id), String(block.name ?? ''), {}, 'ok')))];
}

async function replayed(blocks: JsonObject[], hook?: (dropped: readonly DroppedCacheMark[]) => void): Promise<JsonObject[]> {
  const wire = recording(ANTHROPIC_OK);
  const pending = Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport: wire.transport })
    // A stored tool_use is answered, as stored content carrying a call nothing
    // answers is not sent.
    .withMessages([new UserMessage('q'), new AssistantMessage('a', [], { content_blocks: blocks } as never), ...answering(blocks)]);
  if (hook) pending.withOnCacheMarksDropped(hook);
  await pending.asText();
  const body = JSON.parse(wire.requests[0]!.body!) as { messages: Array<{ content: JsonObject[] }> };
  return body.messages[1]!.content;
}

describe('a replayed tool result is known by its position', () => {
  it('a block with a tool_use_id is one, whatever its type', async () => {
    const heard: DroppedCacheMark[] = [];
    const sent = await replayed([
      { type: 'server_tool_use', id: 'srv_1', name: 'lookup', input: {} },
      { type: 'odd_result', tool_use_id: 'srv_1', content: [{ type: 'text', text: 'x', CACHE_CONTROL: { ...MARK } }], meta: { cache_control: { ...MARK } }, cache_control: { ...MARK } },
    ], (dropped) => { heard.push(...dropped); });

    expect(keysFoldingToTheMark(sent[1])).toBe(0);
    // Its own mark is tool output too: three marks, all reported.
    expect(JSON.stringify(heard)).toBe(JSON.stringify(Array.from({ length: 3 }, () => toolOutputMark('odd_result', 'srv_1'))));
  });

  it('a block with neither loses only its own mark', async () => {
    const heard: DroppedCacheMark[] = [];
    const nested = { type: 'text', text: 'x', cache_control: { ...MARK } };
    const sent = await replayed([{ type: 'odd', content: [nested], cache_control: { ...MARK } }], (dropped) => { heard.push(...dropped); });

    expect('cache_control' in sent[0]!).toBe(false);
    expect(sent[0]!.content).toEqual([nested]);
    expect(heard).toEqual([]);
  });

  it.each(['tool_use', 'server_tool_use', 'mcp_tool_use'])('a %s input is never touched', async (type) => {
    const input = { cache_control: { ...MARK }, Cache_Control: 1, q: [{ CACHE_CONTROL: 2 }] };
    const sent = await replayed([{ type, id: 'use_1', name: 'lookup', input }]);

    expect(JSON.stringify(sent[0]!.input)).toBe(JSON.stringify(input));
  });
});

describe.each(['text', 'stream'] as const)('each tool result is read once per call (%s)', (mode) => {
  it.each(ROUTES)('for the body and the report alike (%s)', async (...route) => {
    let reads = 0;
    // A different answer each time: what is reported must be what was sent.
    const output = { toJSON: () => { reads += 1; return reads === 1 ? { n: 1, cache_control: { ...MARK } } : { n: reads }; } };
    const heard: DroppedCacheMark[] = [];
    const body = await send(route, answered(output), mode, (dropped) => { heard.push(...dropped); });

    expect(reads).toBe(1);
    expect(heard).toHaveLength(1);
    // The one read, sent: as text where the provider sends output as text, as JSON where it does not.
    const raw = JSON.stringify(body);
    expect(raw.includes(JSON.stringify(JSON.stringify({ n: 1 })).slice(1, -1)) || raw.includes(JSON.stringify({ n: 1 }))).toBe(true);
    expect(raw).not.toContain('"n":2');
    expect(raw).not.toContain('n\\":2');
  });
});

describe('only the input of a tool call block is exempt', () => {
  const kinds = ['tool_use', 'server_tool_use', 'mcp_tool_use', 'odd_use', 'web_search_tool_result_use'];
  const cases = kinds.flatMap((kind) => [[kind, false], [kind, true]] as const);

  it.each(cases)('a %s (tool_use_id: %s) sends its input as stored and reports every other mark', async (kind, withId) => {
    // The input VALUE of a tool call is sent exactly as stored. Every other
    // key of the block (and all of any block holding a tool_use_id) is tool
    // output: its marks go, in any ASCII case at any depth, and are reported.
    const heard: DroppedCacheMark[] = [];
    const input = { cache_control: { ...MARK }, Cache_Control: 1, q: [{ CACHE_CONTROL: 2 }] };
    const block: JsonObject = {
      type: kind,
      id: 'use_1',
      ...(withId ? { tool_use_id: 'use_0' } : {}),
      name: 'lookup',
      input,
      content: [{ type: 'text', text: 't', cache_control: { ...MARK } }],
      meta: { CACHE_CONTROL: { ...MARK } },
      cache_control: { ...MARK },
    };
    const sent = await replayed([block], (dropped) => { heard.push(...dropped); });

    expect(JSON.stringify(sent[0]!.input)).toBe(JSON.stringify(input));
    const rest = Object.fromEntries(Object.entries(sent[0]!).filter(([key]) => key !== 'input'));
    expect(keysFoldingToTheMark(rest)).toBe(0);
    expect(Object.keys(sent[0]!)).toEqual(Object.keys(block).filter((key) => key !== 'cache_control'));
    // Reported under its tool_use_id, else its id. Its own mark goes
    // silently unless it answers a call (a tool_use_id): then it is counted.
    const expected = toolOutputMark(kind, withId ? 'use_0' : 'use_1');
    expect(JSON.stringify(heard)).toBe(JSON.stringify(Array.from({ length: withId ? 3 : 2 }, () => expected)));
  });

  // A stored result block, a server one (a type ending in `_tool_result`)
  // included, needs its tool_use_id: one with none is refused as having no
  // id, below.
  const results = ['tool_result', 'odd_tool_result', 'web_search_tool_result'].map((kind) => [kind, true] as const);
  it.each(results)('a replayed %s (tool_use_id: %s) reports every mark, its own included, under its tool_use_id or else its id', async (kind, withId) => {
    const heard: DroppedCacheMark[] = [];
    const block: JsonObject = {
      type: kind,
      id: 'use_1',
      ...(withId ? { tool_use_id: 'use_0' } : {}),
      input: { cache_control: { ...MARK }, Cache_Control: 1, q: [{ CACHE_CONTROL: 2 }] },
      content: [{ type: 'text', text: 't', cache_control: { ...MARK } }],
      meta: { CACHE_CONTROL: { ...MARK } },
      cache_control: { ...MARK },
    };
    const sent = await replayed([block], (dropped) => { heard.push(...dropped); });

    expect(keysFoldingToTheMark(sent)).toBe(0);
    const expected = toolOutputMark(kind, withId ? 'use_0' : 'use_1');
    expect(JSON.stringify(heard)).toBe(JSON.stringify(Array.from({ length: 6 }, () => expected)));
  });

  it.each(['tool_result', 'odd_tool_result', 'web_search_tool_result'])('a replayed %s with no tool_use_id is refused as having no id, sending nothing', async (kind) => {
    const wire = recording(ANTHROPIC_OK);
    const pending = Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport: wire.transport })
      .withMessages([new UserMessage('q'), new AssistantMessage('a', [], { content_blocks: [{ type: kind, id: 'use_1', content: 't' }] } as never)]);

    await expect(pending.asText()).rejects.toMatchObject({ code: 'invalid_tool_call_id' });
    expect(wire.requests).toHaveLength(0);
  });

  it('a block with a tool_use_id and no input is all tool output', async () => {
    const heard: DroppedCacheMark[] = [];
    const sent = await replayed([{ type: 'custom_use', tool_use_id: 'x', content: [{ type: 'text', text: 't', cache_control: { ...MARK } }] }], (dropped) => { heard.push(...dropped); });

    expect(keysFoldingToTheMark(sent)).toBe(0);
    expect(JSON.stringify(heard)).toBe(JSON.stringify([toolOutputMark('custom_use', 'x')]));
  });
});

/** Every value in `value`, a JSON string decoded, depth first. */
function valuesIn(value: unknown): unknown[] {
  const found: unknown[] = [];
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const current = stack.pop();
    found.push(current);
    if (typeof current === 'string' && (current.startsWith('{') || current.startsWith('['))) {
      try { stack.push(JSON.parse(current)); } catch { /* text */ }
    } else if (Array.isArray(current)) stack.push(...(current as unknown[]));
    else if (typeof current === 'object' && current !== null) stack.push(...Object.values(current));
  }
  return found;
}

describe.each(['text', 'stream'] as const)('a second send of the same request (%s)', (mode) => {
  it.each(ROUTES)('reads, strips and reports its tool output again (%s)', async (...route) => {
    const [, provider, model, reply] = route;
    const output: Record<string, unknown> = { v: 1 };
    const heard: DroppedCacheMark[][] = [];
    const wire = recording(reply);
    const { resolveProvider } = await import('../src/index.js');
    const config = { apiKey: 'k', transport: wire.transport, streamTransport: wire.streamTransport };
    const request = Prism.text().using(provider, model, config).withMessages(answered(output) as never).toRequest();
    request.reportCacheMarksTo((dropped) => { heard.push([...dropped]); });
    const target = resolveProvider(provider, config);
    const sendOnce = async (): Promise<unknown> => {
      wire.requests.length = 0;
      if (mode === 'text') await target.text(request);
      else {
        try { for await (const _event of target.stream(request)) { /* drained */ } } catch (error) { if ((error as { code?: string }).code === 'invalid_tool_output') throw error; }
      }
      expect(wire.requests).toHaveLength(1);
      return JSON.parse(wire.requests[0]!.body!) as unknown;
    };

    await sendOnce();
    output.v = 2;
    output.CACHE_CONTROL = { ...MARK };
    const second = await sendOnce();

    expect(valuesIn(second).some((each) => typeof each === 'object' && each !== null && (each as { v?: unknown }).v === 2)).toBe(true);
    expect(keysFoldingToTheMark(second)).toBe(0);
    expect(JSON.stringify(heard)).toBe(JSON.stringify([[toolOutputMark('tool_result', 'call_1')]]));
  });
});
