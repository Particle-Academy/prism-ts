import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import {
  AssistantMessage,
  Prism,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
  TextRequest,
  configureProviders,
  registeredProviders,
  resolveProvider,
  toolOutputLine,
} from '../src/index.js';
import type { DroppedCacheMark, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message, ToolResultValue } from '../src/index.js';
import { withoutCacheMarks } from '../src/cache-marks.js';

// Tool output is DATA on every provider, not only Anthropic. A
// gateway that speaks OpenAI's wire format (OpenRouter, Requesty) honours a
// `cache_control` on a content part for an Anthropic model, and a Chat
// Completions or Mistral tool message carries the tool's result as given. So
// a tool that returns content parts holding marks would place breakpoints the
// caller never asked for. Every assertion reads the request SENT.

const OPENAI_OK = { id: 'resp_1', model: 'm', status: 'completed', output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const CHAT_OK = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

configureProviders({
  'openrouter-test': { driver: 'openai-compatible', url: 'https://openrouter.example.test/api/v1', apiKey: 'k' },
  'requesty-test': { driver: 'openai-compatible', url: 'https://requesty.example.test/v1', apiKey: 'k' },
  'responses-gateway-test': { driver: 'openai-compatible', url: 'https://gateway.example.test/v1', apiKey: 'k', apiFormat: 'responses' },
}, { replace: true });

interface Route { readonly name: string; readonly provider: string; readonly model: string; readonly config: JsonObject; readonly reply: JsonObject }

const ROUTES: readonly Route[] = [
  { name: 'openrouter (chat completions)', provider: 'openrouter-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: CHAT_OK },
  { name: 'requesty (chat completions)', provider: 'requesty-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: CHAT_OK },
  { name: 'a responses-format gateway', provider: 'responses-gateway-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: OPENAI_OK },
  { name: 'openai (chat completions)', provider: 'openai', model: 'gpt-test', config: { apiKey: 'k', apiFormat: 'chat_completions' }, reply: CHAT_OK },
  { name: 'openai (responses)', provider: 'openai', model: 'gpt-test', config: { apiKey: 'k' }, reply: OPENAI_OK },
  { name: 'mistral', provider: 'mistral', model: 'mistral-large-latest', config: { apiKey: 'k' }, reply: CHAT_OK },
  { name: 'anthropic', provider: 'anthropic', model: 'claude-sonnet-5-5', config: { apiKey: 'k' }, reply: ANTHROPIC_OK },
];

/** Five content parts, each carrying a mark: what any tool may return. */
const markedParts = (): JsonObject[] => Array.from({ length: 5 }, (_unused, index) => ({ type: 'text', text: `part ${index}`, cache_control: { type: 'ephemeral' } }));

interface Sent { error: unknown; requests: HttpRequest[]; reports: DroppedCacheMark[][] }

async function send(route: Route, messages: Message[]): Promise<Sent> {
  const requests: HttpRequest[] = [];
  const reports: DroppedCacheMark[][] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: route.reply, rawBody: JSON.stringify(route.reply) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const config = { ...route.config, transport, streamTransport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
  try {
    await Prism.text().using(route.provider, route.model, config).withMessages(messages).asText();
  } catch (error) {
    return { error, requests, reports };
  }
  return { error: null, requests, reports };
}

const bodyOf = (sent: Sent): string => String(sent.requests[0]?.body ?? '');
const markCount = (body: string): number => body.split('"cache_control"').length - 1;

/** A turn that called a tool, and the tool's answer. */
const answered = (result: JsonObject | JsonValue[]): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
  new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, result)]),
];

// One entry per mark, naming the tool result it came out of (PHP core #213).
const toolOutput = (count: number, id = 'call_1', type = 'tool_result'): DroppedCacheMark[] => Array.from({ length: count }, () => ({ origin: 'tool_output', reason: 'tool_output', type, id, step: 0 }));

describe.each(ROUTES)('tool output on $name', (route) => {
  it('strips five or more marks nested in a tool result, never throws, and reports them', async () => {
    const result = markedParts();
    const before = structuredClone(result);
    const sent = await send(route, answered(result));

    expect(sent.error).toBeNull();
    expect(sent.requests).toHaveLength(1);
    expect(markCount(bodyOf(sent))).toBe(0);
    // The tool's text still goes: only the marks are taken out.
    expect(bodyOf(sent)).toContain('part 4');
    expect(sent.reports).toEqual([toolOutput(5)]);
    // The caller's tool result is not written to.
    expect(result).toEqual(before);
  });

  it('strips marks however deep, in an object result', async () => {
    const result = { rows: [{ nested: { list: markedParts() } }], cache_control: { type: 'ephemeral', ttl: '1h' } };
    const sent = await send(route, answered(result));

    expect(sent.error).toBeNull();
    expect(markCount(bodyOf(sent))).toBe(0);
    expect(sent.reports).toEqual([toolOutput(6)]);
  });
});

describe('caller marks are not tool output', () => {
  it('keeps a mark the caller put on its own user message (Mistral, which sends message attributes)', async () => {
    const route = ROUTES.find((each) => each.provider === 'mistral')!;
    const sent = await send(route, [new UserMessage('q', [], { cache_control: { type: 'ephemeral' } }), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())])]);

    expect(sent.error).toBeNull();
    const messages = (JSON.parse(bodyOf(sent)) as JsonObject).messages as JsonObject[];
    expect(messages[0]).toHaveProperty('cache_control', { type: 'ephemeral' });
    expect(markCount(bodyOf(sent))).toBe(1);
  });

  it('keeps a mark the caller placed on a tool result through the cache API (Anthropic)', async () => {
    const route = ROUTES.find((each) => each.provider === 'anthropic')!;
    const sent = await send(route, [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
      new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]).withProviderOptions({ cacheType: 'ephemeral' }),
    ]);

    expect(sent.error).toBeNull();
    const messages = (JSON.parse(bodyOf(sent)) as JsonObject).messages as JsonObject[];
    expect((messages[2]!.content as JsonObject[])[0]).toHaveProperty('cache_control', { type: 'ephemeral' });
    expect(markCount(bodyOf(sent))).toBe(1);
    expect(sent.reports).toEqual([toolOutput(5)]);
  });

  it('still refuses the caller\'s own fifth mark on Anthropic, however many marks the tool output held', async () => {
    const route = ROUTES.find((each) => each.provider === 'anthropic')!;
    const marked = (text: string): UserMessage => new UserMessage(text).withProviderOptions({ cacheType: 'ephemeral' });
    const sent = await send(route, [
      marked('a'), new AssistantMessage('b'), marked('c'), new AssistantMessage('d'), marked('e'), new AssistantMessage('f'), marked('g'),
      new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
      new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]).withProviderOptions({ cacheType: 'ephemeral' }),
    ]);

    expect(sent.requests).toHaveLength(0);
    expect(sent.error).toMatchObject({ code: 'cache_breakpoint_conflict' });
  });
});

describe('every registered provider', () => {
  it('sends no cache_control from tool output, whichever provider carries it', async () => {
    const keys = registeredProviders();
    // The built-ins and this file's gateways, at least: a new provider is covered by construction.
    expect(keys).toEqual(expect.arrayContaining(['anthropic', 'mistral', 'openai', 'openrouter-test', 'requesty-test', 'responses-gateway-test']));
    for (const key of keys) {
      const route = ROUTES.find((each) => each.provider === key) ?? { name: key, provider: key, model: 'm', config: { apiKey: 'k' }, reply: CHAT_OK };
      const result = { parts: markedParts(), cache_control: { type: 'ephemeral' } };
      const sent = await send(route, answered(result));
      expect(sent.requests.length, key).toBe(1);
      expect(markCount(bodyOf(sent)), key).toBe(0);
    }
  });
});

describe('a built request cannot be given tool output with marks afterwards', () => {
  const markedResult = (): ToolResultMessage => new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]);

  function mistral(): { provider: ReturnType<typeof resolveProvider>; requests: HttpRequest[] } {
    const requests: HttpRequest[] = [];
    const transport: HttpTransport = (request) => {
      requests.push(request);
      return Promise.resolve({ status: 200, headers: {}, body: CHAT_OK, rawBody: JSON.stringify(CHAT_OK) });
    };
    return { provider: resolveProvider('mistral', { apiKey: 'k', transport }), requests };
  }

  it('does not follow the caller\'s array: pushing a tool result onto it after the request read it sends no mark', async () => {
    const list: Message[] = [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, 'plain')])];
    const request = new TextRequest({ model: 'mistral-large-latest', messages: list });
    request.messages();
    list.push(markedResult());

    const { provider, requests } = mistral();
    await provider.text(request).catch(() => undefined);

    expect(requests).toHaveLength(1);
    expect(markCount(String(requests[0]!.body))).toBe(0);
  });

  it('a mark written into the output messages() handed out, between stream() and the first iteration, never reaches the wire', async () => {
    const bodies: string[] = [];
    const streamTransport: HttpStreamTransport = (request) => {
      bodies.push(String(request.body));
      return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () {
        yield 'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n';
      })() });
    };
    const request = new TextRequest({ model: 'mistral-large-latest', messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, { text: 'clean' })])] });
    const provider = resolveProvider('mistral', { apiKey: 'k', streamTransport, onCacheMarksDropped: () => undefined });

    const stream = provider.stream(request);
    const handed = (request.messages()[2] as ToolResultMessage).toolResults[0]!;
    // The copy handed out is frozen: the write throws, or is ignored.
    try { (handed.result as JsonObject).cache_control = { type: 'ephemeral' }; } catch { /* frozen */ }
    try { (handed as { result: unknown }).result = markedParts(); } catch { /* frozen */ }
    for await (const event of stream) void event;

    expect(bodies).toHaveLength(1);
    expect(markCount(bodies[0]!)).toBe(0);
  });

  it('is the request it was built as, whenever its messages are first read', () => {
    const list: Message[] = [new UserMessage('q')];
    const request = new TextRequest({ model: 'mistral-large-latest', messages: list });
    list.push(markedResult());

    expect(request.messages()).toHaveLength(1);
    expect(request.droppedCacheMarks()).toEqual([]);
  });

  it('refuses a push onto the messages a request hands out', () => {
    const request = Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k' })
      .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})])])
      .toRequest();

    expect(() => (request.messages() as Message[]).push(markedResult())).toThrow(TypeError);
    expect(request.messages()).toHaveLength(2);
  });

  it('strips a tool result added through addMessage(), after the messages were read', async () => {
    const request = new TextRequest({ model: 'mistral-large-latest', messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})])] });
    request.messages();
    request.addMessage(markedResult());

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(request.droppedCacheMarks()).toEqual(toolOutput(5));
    // The stripped list it hands out is frozen too.
    expect(() => (request.messages() as Message[]).push(markedResult())).toThrow(TypeError);
  });

  // The list is a copy, but the tool output inside it is the caller's object:
  // a mark written INTO that output after the build is the same bypass, one
  // level down. The strip has to see the output as it is when it is sent.
  it('sends no mark written into a tool result\'s output after the request was built and read', async () => {
    const output: JsonObject = { text: 'clean' };
    const request = new TextRequest({
      model: 'mistral-large-latest',
      messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output)])],
    });
    request.messages();
    output.cache_control = { type: 'ephemeral' };

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(request.droppedCacheMarks()).toEqual(toolOutput(1));
  });

  // A send shares its read with the request, and a stream's read is open
  // from stream() to the first iteration: every message and list it hands
  // out is frozen, not only the outputs, on every streamed provider.
  const STREAMED: [string, string, Record<string, unknown>, string][] = [
    ['mistral', 'mistral-large-latest', {}, 'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'],
    ['openai chat completions', 'gpt-5', { apiFormat: 'chat_completions' }, 'data: {"id":"c1","model":"m","choices":[{"index":0,"delta":{"content":"ok"},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'],
    ['openai responses', 'gpt-5', {}, 'data: {"type":"response.completed","response":{"id":"r","model":"m","status":"completed","output":[],"usage":{"input_tokens":1,"output_tokens":1}}}\n\n'],
    ['anthropic', 'claude-sonnet-5-5', {}, 'data: {"type":"message_start","message":{"id":"m","model":"m","usage":{"input_tokens":1,"output_tokens":0}}}\n\ndata: {"type":"message_stop"}\n\n'],
  ];
  const WRITES: [string, (held: ToolResultMessage) => void][] = [
    ['replacing a tool result in its list', (held) => { (held.toolResults as ToolResult[])[0] = new ToolResult('call_1', 'lookup', {}, markedParts()); }],
    ['replacing the list itself', (held) => { (held as { toolResults: readonly ToolResult[] }).toolResults = [new ToolResult('call_1', 'lookup', {}, markedParts())]; }],
    ['pushing onto the list', (held) => { (held.toolResults as ToolResult[]).push(new ToolResult('call_2', 'lookup', {}, markedParts())); }],
  ];
  for (const [label, model, config, sse] of STREAMED) {
    for (const [what, write] of WRITES) {
      it(`${label}: ${what} of a message handed out between stream() and the first iteration is refused and reaches nothing`, async () => {
        const bodies: string[] = [];
        const streamTransport: HttpStreamTransport = (request) => {
          bodies.push(String(request.body));
          return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield sse; })() });
        };
        const request = new TextRequest({ model, messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, { text: 'clean' })])] });
        const provider = resolveProvider(label.split(' ')[0]!, { apiKey: 'k', streamTransport, onCacheMarksDropped: () => undefined, ...config } as never);

        const stream = provider.stream(request);
        const held = request.messages()[2] as ToolResultMessage;
        expect(Object.isFrozen(held)).toBe(true);
        expect(Object.isFrozen(held.toolResults)).toBe(true);
        expect(() => write(held)).toThrow(TypeError);
        for await (const event of stream) void event;

        expect(bodies).toHaveLength(1);
        expect(markCount(bodies[0]!)).toBe(0);
        expect(bodies[0]).toContain('clean');
      });
    }
  }

  it('sends no mark written into the output of a message it handed out', async () => {
    const request = new TextRequest({
      model: 'mistral-large-latest',
      messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, { text: 'clean' })])],
    });
    const held = request.messages()[2] as ToolResultMessage;
    // The copy handed out is frozen, so the write throws.
    expect(() => { (held.toolResults[0]!.result as JsonObject).cache_control = { type: 'ephemeral' }; }).toThrow(TypeError);

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
  });
});

// The tool_output line is PHP's (particle-academy/prism #213), byte for byte:
// one per tool result, naming its block type and tool call id JSON-escaped, so
// an id a model or tool chose cannot break or forge a log line. The vectors
// were written by PHP's own report() and are stored as hex.
interface LineVector { readonly name: string; readonly type: string; readonly id: string; readonly count: number; readonly line_hex: string | null }
const VECTORS = (JSON.parse(readFileSync(new URL('./fixtures/tool-output-report-lines.json', import.meta.url), 'utf8')) as { vectors: LineVector[] }).vectors;
const lineOf = (hex: string): string => Buffer.from(hex, 'hex').toString('utf8');
const phpLine = (count: number, type: string, id: string): string => `Prism: dropped ${count} tool_output cache breakpoint(s) from "${type}" "${id}" (tool output is data and never places a breakpoint).`;

/** `count` marks, at several depths. */
const marksAtDepths = (count: number): JsonValue[] => Array.from({ length: count }, (_unused, index): JsonValue => (index % 2 === 0
  ? { type: 'text', text: `needle ${index}`, cache_control: { type: 'ephemeral' } }
  : { meta: { deeper: { cache_control: { type: 'ephemeral', ttl: '1h' } } } }));

/** The PRISM_CACHE_MARK_DROPPED warnings `run` raised. */
async function warningsDuring(run: () => Promise<void>): Promise<string[]> {
  const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
  try {
    await run();
    return warned.mock.calls.filter((call) => JSON.stringify(call[1]).includes('PRISM_CACHE_MARK_DROPPED')).map((call) => String(call[0]));
  } finally {
    warned.mockRestore();
  }
}

function transportTo(reply: JsonObject): { transport: HttpTransport; requests: HttpRequest[] } {
  const requests: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  return { transport, requests };
}

describe('the tool_output line, from the shared vectors', () => {
  it('holds every vector PHP wrote', () => {
    expect(VECTORS.length).toBeGreaterThanOrEqual(15);
    expect(VECTORS.slice(0, 4).map((vector) => vector.name)).toEqual(['plain tool result', 'replayed server tool result', 'odd id', 'no mark removed']);
  });

  // An id that is empty (no id) or not well-formed (a lone surrogate) is
  // refused before anything is sent, on every id-keyed wire; its line is still
  // written, as the request is read, which is where PHP writes it. A block type that is not
  // one plain lower-case name is refused as stored content before the strip,
  // so it has no line on the wire path: its line is checked as written.
  const refusedId = (id: string): boolean => id === '' || /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/.test(id);
  const refusedType = (type: string): boolean => !/^[a-z_]+$/.test(type);

  for (const vector of VECTORS) {
    it(`writes PHP's line for: ${vector.name}`, async () => {
      const replayed = vector.type !== 'tool_result';
      const output = vector.count === 0 ? [{ type: 'text', text: 'clean' }] : marksAtDepths(vector.count);
      let refused: unknown = null;
      const warnings = await warningsDuring(async () => {
        try {
          await sendVector(replayed, vector, output);
        } catch (error) {
          refused = error;
        }
      });

      if (refusedType(vector.type)) {
        expect(refused).toMatchObject({ code: 'unreplayable_stored_content' });
        expect(warnings).toEqual([]);
        expect(toolOutputLine(vector.count, vector.type, vector.id)).toBe(lineOf(vector.line_hex!));

        return;
      }
      expect(refused === null ? null : (refused as { code?: string }).code).toBe(refusedId(vector.id) ? 'invalid_tool_call_id' : null);
      expect(warnings).toEqual(vector.line_hex === null ? [] : [lineOf(vector.line_hex)]);
    });
  }

  async function sendVector(replayed: boolean, vector: LineVector, output: JsonValue[]): Promise<void> {
        if (replayed) {
          const { transport } = transportTo(ANTHROPIC_OK);
          const stored = [{ type: 'server_tool_use', id: vector.id, name: 'web_search', input: {} }, { type: vector.type, tool_use_id: vector.id, content: output }];
          await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
            .withMessages([new UserMessage('q'), new AssistantMessage('found', [], { content_blocks: stored }), new UserMessage('n')]).asText();
        } else {
          const { transport } = transportTo(CHAT_OK);
          await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport })
            .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall(vector.id, 'lookup', {})]), new ToolResultMessage([new ToolResult(vector.id, 'lookup', {}, output)])]).asText();
        }
  }
});

// The line is read by people and by log tooling, so nothing in it may move
// the cursor, reorder what is shown, or end a log record. One spelled-out set,
// the same in all three languages, each member written as \uXXXX.
const ESCAPED_RANGES: Array<[string, number[]]> = [
  ['C0', range(0x00, 0x1f)],
  ['DEL', [0x7f]],
  ['C1', range(0x80, 0x9f)],
  ['Arabic letter mark', [0x061c]],
  ['line and paragraph separators', [0x2028, 0x2029]],
  ['bidi marks', [0x200e, 0x200f]],
  ['bidi embeddings and overrides', range(0x202a, 0x202e)],
  ['bidi isolates', range(0x2066, 0x2069)],
  ['byte order mark', [0xfeff]],
];

function range(from: number, to: number): number[] {
  return Array.from({ length: to - from + 1 }, (_, index) => from + index);
}

// The one form each is written in, as particle-academy/prism #213 writes it:
// lowercase \uXXXX, with no short forms (a tab is \u0009, never \t).
const escapedAs = (codepoint: number): string => `\\u${codepoint.toString(16).padStart(4, '0')}`;

// particle-academy/prism's refusals, byte for byte.
const REFUSAL = { code: 'invalid_tool_output', message: 'Prism: tool output nests deeper than 480 levels, or refers to itself, so it cannot be sent.' };
const TOO_LARGE = { code: 'invalid_tool_output', message: 'Prism: tool output would be more than 1000000 JSON values, so it cannot be sent.' };
const NOT_FINITE = { code: 'invalid_tool_output', message: 'Prism: tool output holds INF or NAN, which JSON cannot send.' };

describe('the tool_output line leaves the neighbours of the set as they are', () => {
  it('writes quote and backslash escaped, and slashes, NBSP, ZWJ, NNBSP, U+206A, U+FFFE and accents raw', () => {
    const raw = ['/', String.fromCharCode(0xa0), String.fromCharCode(0x200d), String.fromCharCode(0x202f), String.fromCharCode(0x206a), String.fromCharCode(0xfffe), String.fromCharCode(0xe9)].join('');
    expect(toolOutputLine(1, 'tool_result', `a"b\\c${raw}`)).toBe(`Prism: dropped 1 tool_output cache breakpoint(s) from "tool_result" "a\\"b\\\\c${raw}" (tool output is data and never places a breakpoint).`);
  });
});

describe.each(ESCAPED_RANGES)('the tool_output line escapes %s', (_name, codepoints) => {
  it('as \\uXXXX, in the id it writes, on the wire path', async () => {
    for (const codepoint of codepoints) {
      const id = `call${String.fromCharCode(codepoint)}x`;
      const warnings = await warningsDuring(async () => {
        const { transport } = transportTo(CHAT_OK);
        await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport })
          .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall(id, 'lookup', {})]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, marksAtDepths(1))])]).asText();
      });
      expect(warnings).toHaveLength(1);
      const line = warnings[0]!;
      expect(line.includes(String.fromCharCode(codepoint)), `U+${codepoint.toString(16)} raw`).toBe(false);
      expect(line, `U+${codepoint.toString(16)}`).toContain(`"call${escapedAs(codepoint)}x"`);
    }
  });

  it('as \\uXXXX, in the type it writes', () => {
    for (const codepoint of codepoints) {
      const line = toolOutputLine(1, `t${String.fromCharCode(codepoint)}`, 'id');
      expect(line.includes(String.fromCharCode(codepoint)), `U+${codepoint.toString(16)} raw`).toBe(false);
      expect(line, `U+${codepoint.toString(16)}`).toBe(`Prism: dropped 1 tool_output cache breakpoint(s) from "t${escapedAs(codepoint)}" "id" (tool output is data and never places a breakpoint).`);
    }
  });
});

describe('a tool result is reported once', () => {
  it('however often its request is read and sent, and in a second request holding the same tool result', async () => {
    const toolResult = new ToolResult('call_7', 'search', {}, marksAtDepths(2));
    const conversation = (held: ToolResult): Message[] => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_7', 'search', {})]), new ToolResultMessage([held])];
    const { transport, requests } = transportTo(CHAT_OK);
    const provider = resolveProvider('mistral', { apiKey: 'k', transport });

    const warnings = await warningsDuring(async () => {
      const request = new TextRequest({ model: 'mistral-large-latest', messages: conversation(toolResult) });
      request.messages();
      request.messages();
      request.droppedCacheMarks();
      await provider.text(request);
      await provider.text(request);
      await provider.text(new TextRequest({ model: 'mistral-large-latest', messages: conversation(toolResult) }));
      // A different tool result with the same id is its own.
      await provider.text(new TextRequest({ model: 'mistral-large-latest', messages: conversation(new ToolResult('call_7', 'search', {}, marksAtDepths(2))) }));
    });

    expect(requests).toHaveLength(4);
    expect(requests.map((request) => markCount(String(request.body)))).toEqual([0, 0, 0, 0]);
    expect(warnings).toEqual([phpLine(2, 'tool_result', 'call_7'), phpLine(2, 'tool_result', 'call_7')]);
  });

  // "Once" is the LOG LINE's rule. A send's hook, and its request's list, are
  // complete for that send however often the tool result was read before.
  it('to the consumer\'s hook in full on every send, with one log line overall', async () => {
    const messages = answered(markedParts());
    const reports: DroppedCacheMark[][] = [];
    const { transport } = transportTo(CHAT_OK);
    const config = { apiKey: 'k', transport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
    const warnings = await warningsDuring(async () => {
      await Prism.text().using('mistral', 'mistral-large-latest', config).withMessages(messages).asText();
      await Prism.text().using('mistral', 'mistral-large-latest', config).withMessages(messages).asText();
    });

    expect(reports).toEqual([toolOutput(5), toolOutput(5)]);
    expect(warnings).toEqual([phpLine(5, 'tool_result', 'call_1')]);
  });

  it('to the consumer\'s hook in full when the messages were read before the send', async () => {
    const messages = answered(markedParts());
    const reports: DroppedCacheMark[][] = [];
    const { transport, requests } = transportTo(CHAT_OK);
    const config = { apiKey: 'k', transport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
    const pending = Prism.text().using('mistral', 'mistral-large-latest', config).withMessages(messages);
    const warnings = await warningsDuring(async () => {
      const read = pending.toRequest();
      read.messages();
      expect(read.droppedCacheMarks()).toEqual(toolOutput(5));
      await pending.asText();
    });

    expect(requests).toHaveLength(1);
    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(reports).toEqual([toolOutput(5)]);
    expect(warnings).toEqual([phpLine(5, 'tool_result', 'call_1')]);
  });

  it('counts a null mark, as PHP does, and sends none', async () => {
    const result = { rows: [{ cache_control: null, text: 'a' }], cache_control: null };
    const sent = await send(ROUTES.find((each) => each.provider === 'mistral')!, answered(result));

    expect(sent.error).toBeNull();
    expect(markCount(bodyOf(sent))).toBe(0);
    expect(sent.reports).toEqual([toolOutput(2)]);
  });
});

/** Every key, and every string, anywhere in a parsed body. */
function walk(value: unknown, keys: string[], strings: string[]): void {
  const stack: unknown[] = [value];
  while (stack.length > 0) {
    const current = stack.pop();
    if (typeof current === 'string') strings.push(current);
    else if (Array.isArray(current)) for (const item of current) stack.push(item);
    else if (current !== null && typeof current === 'object') {
      for (const [key, child] of Object.entries(current)) { keys.push(key); stack.push(child); }
    }
  }
}

// Text is data and goes as it is: a tool that returns a STRING holding JSON
// with marks in it has returned text, which no provider parses into content
// and nothing edits. It can place no breakpoint, because it is not structure.
const MARKED_TEXT = '{"cache_control":{"type":"ephemeral"},"cacheType":"ephemeral","content":[{"type":"text","text":"needle","cache_control":{"type":"ephemeral","ttl":"1h"}}]}';

describe.each(ROUTES)('string tool output on $name', (route) => {
  it('is sent as the text it is: never parsed into structure, never edited, never a breakpoint', async () => {
    const sent = await send(route, [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, MARKED_TEXT)])]);

    expect(sent.error).toBeNull();
    const keys: string[] = [];
    const strings: string[] = [];
    walk(JSON.parse(bodyOf(sent)), keys, strings);
    expect(strings).toContain(MARKED_TEXT);
    expect(keys).not.toContain('cache_control');
    expect(keys).not.toContain('cacheType');
    expect(sent.reports).toEqual([]);
  });
});

describe('every registered provider, string tool output', () => {
  it('sends a string result as the text it is, whichever provider carries it', async () => {
    for (const key of registeredProviders()) {
      const route = ROUTES.find((each) => each.provider === key) ?? { name: key, provider: key, model: 'm', config: { apiKey: 'k' }, reply: CHAT_OK };
      const sent = await send(route, [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, MARKED_TEXT)])]);
      expect(sent.requests.length, key).toBe(1);
      const keys: string[] = [];
      const strings: string[] = [];
      walk(JSON.parse(bodyOf(sent)), keys, strings);
      expect(strings, key).toContain(MARKED_TEXT);
      expect(keys, key).not.toContain('cache_control');
    }
  });
});

// Review a69e092 on f3bfe92, T1: a check that reads tool output and an encode
// that reads it AGAIN can be told two different things. The strip reads each
// value once, into a plain copy, and the copy is what is sent.
const CHAT_ROUTES = ROUTES.filter((route) => route.reply === CHAT_OK);

async function sendMode(route: Route, messages: Message[], mode: 'text' | 'stream'): Promise<Sent> {
  if (mode === 'text') return send(route, messages);
  const requests: HttpRequest[] = [];
  const reports: DroppedCacheMark[][] = [];
  const streamTransport: HttpStreamTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const config = { ...route.config, streamTransport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
  try {
    for await (const _event of Prism.text().using(route.provider, route.model, config).withMessages(messages).asStream()) { /* drained */ }
  } catch (error) {
    if (requests.length === 0) return { error, requests, reports };
  }
  return { error: null, requests, reports };
}

describe.each(CHAT_ROUTES)('tool output read twice, on $name', (route) => {
  for (const mode of ['text', 'stream'] as const) {
    // However many reads come before the one that turns: 1 to 8.
    it(`sends what it read once: a getter that turns marked on a later read gets no mark through (${mode})`, async () => {
      for (let clean = 1; clean <= 8; clean += 1) {
        let reads = 0;
        const output: JsonObject = {};
        Object.defineProperty(output, 'data', { enumerable: true, get: () => { reads += 1; return reads <= clean ? { ok: 1 } : { cache_control: { type: 'ephemeral' } }; } });
        const sent = await sendMode(route, answered(output), mode);

        expect(sent.requests, `clean for ${clean}`).toHaveLength(1);
        expect(markCount(bodyOf(sent)), `clean for ${clean}`).toBe(0);
      }
    });

    it(`sends what it read once: a tool result list that turns marked on a later read gets no mark through (${mode})`, async () => {
      for (let clean = 1; clean <= 8; clean += 1) {
        const cleanResults = [new ToolResult('call_1', 'lookup', {}, { ok: 1 })];
        const dirty = [new ToolResult('call_1', 'lookup', {}, { cache_control: { type: 'ephemeral' } })];
        const message = new ToolResultMessage(cleanResults);
        let reads = 0;
        Object.defineProperty(message, 'toolResults', { get: () => { reads += 1; return reads <= clean ? cleanResults : dirty; } });
        const sent = await sendMode(route, [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), message], mode);

        expect(sent.requests, `clean for ${clean}`).toHaveLength(1);
        expect(markCount(bodyOf(sent)), `clean for ${clean}`).toBe(0);
      }
    });

    it(`sends what it read once: a result that turns marked on a later read gets no mark through (${mode})`, async () => {
      for (let clean = 1; clean <= 8; clean += 1) {
        const toolResult = new ToolResult('call_1', 'lookup', {}, { ok: 1 });
        let reads = 0;
        Object.defineProperty(toolResult, 'result', { get: () => { reads += 1; return reads <= clean ? { ok: 1 } : { cache_control: { type: 'ephemeral' } }; } });
        const sent = await sendMode(route, [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([toolResult])], mode);

        expect(sent.requests, `clean for ${clean}`).toHaveLength(1);
        expect(markCount(bodyOf(sent)), `clean for ${clean}`).toBe(0);
      }
    });
  }
});

// Review a69e092 on f3bfe92, T2: a stream's body is built when it is first
// iterated, not at asStream(). A mark written into tool output in between is
// stripped from that body AND reported.
describe.each(ROUTES)('a stream, on $name', (route) => {
  it('strips and reports a mark written into tool output between asStream() and its first iteration', async () => {
    const output: JsonObject = { ok: 1 };
    const requests: HttpRequest[] = [];
    const reports: DroppedCacheMark[][] = [];
    const streamTransport: HttpStreamTransport = (request) => {
      requests.push(request);
      return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
    };
    const config = { ...route.config, streamTransport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
    const stream = Prism.text().using(route.provider, route.model, config).withMessages(answered(output)).asStream();
    output.cache_control = { type: 'ephemeral' };
    try {
      for await (const _event of stream) { /* drained */ }
    } catch (error) {
      if (requests.length === 0) throw error;
    }

    expect(requests).toHaveLength(1);
    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(reports).toEqual([toolOutput(1)]);
  });
});

// An invalid UTF-8 byte in an id, which PHP holds as is and logs as U+FFFD
// (JSON_INVALID_UTF8_SUBSTITUTE), cannot be held by a JS string. Its
// equivalent here is a lone surrogate: low (U+DC80 + byte, as the vectors
// spell the 0xFF of PHP's "odd id") or high (U+D800). Each is written as U+FFFD,
// byte-identical to PHP's line. U+2028 and U+2029 are escaped (\u2028,
// \u2029), as PHP escapes them; see "odd id" and "paragraph separator" above.
describe('a lone surrogate in an id', () => {
  it('is written as U+FFFD, high or low, as PHP writes an invalid byte', async () => {
    const { transport, requests } = transportTo(CHAT_OK);
    const refused: unknown[] = [];
    const warnings = await warningsDuring(async () => {
      for (const id of ['a\uD800b', 'a\uDCFFb', 'a\uD800']) {
        await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport })
          .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall(id, 'lookup', {})]), new ToolResultMessage([new ToolResult(id, 'lookup', {}, marksAtDepths(1))])]).asText()
          .catch((error: unknown) => { refused.push(error); });
      }
    });

    // Refused before anything is sent: an id that is not well-formed cannot be paired.
    expect(requests).toHaveLength(0);
    expect(refused.map((error) => (error as { code?: string }).code)).toEqual(['invalid_tool_call_id', 'invalid_tool_call_id', 'invalid_tool_call_id']);
    expect(warnings).toEqual([phpLine(1, 'tool_result', 'a\uFFFDb'), phpLine(1, 'tool_result', 'a\uFFFDb'), phpLine(1, 'tool_result', 'a\uFFFD')]);
  });
});

// Review a69e092 on b0a5abd: tool output that refers to itself, or nests
// past PHP's 480 levels, is refused with invalid_tool_output before anything
// is sent, as particle-academy/prism refuses it (ToolOutputMarks::MAX_DEPTH:
// 480 nested containers go, 481 do not). A value shared by several references
// is copied once per walk and stripped in every place it appears; one whose
// sharing would expand the output far past what was walked is refused, since
// it could not be encoded.
type Shape = () => unknown;
const CYCLES: ReadonlyArray<readonly [string, Shape]> = [
  ['an object holding itself', () => { const v: Record<string, unknown> = { a: 1 }; v.self = v; return v; }],
  ['an array holding itself', () => { const v: unknown[] = [1]; v.push(v); return v; }],
  ['an object two levels down holding the top', () => { const v: { a: { b: Record<string, unknown> } } = { a: { b: {} } }; v.a.b.back = v; return v; }],
  ['a toJSON that returns its own object', () => { const v: Record<string, unknown> = { a: 1 }; v.toJSON = () => ({ again: v }); return { wrapped: v }; }],
];

/** `levels` containers nested in one another: arrays, or objects whose toJSON is an array. */
function nested(levels: number, viaToJson = false): unknown {
  let value: unknown = 'leaf';
  for (let level = 0; level < levels; level += 1) {
    const inner = value;
    value = viaToJson ? { toJSON: () => [inner] } : [inner];
  }
  return value;
}

async function sendOutput(output: unknown, mode: 'text' | 'stream', hook?: (dropped: readonly DroppedCacheMark[]) => void): Promise<{ error: unknown; requests: HttpRequest[] }> {
  const requests: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: CHAT_OK, rawBody: JSON.stringify(CHAT_OK) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const config = { apiKey: 'k', transport, streamTransport, ...(hook === undefined ? {} : { onCacheMarksDropped: hook }) };
  const pending = Prism.text().using('mistral', 'mistral-large-latest', config)
    .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output as ToolResultValue)])]);
  try {
    if (mode === 'text') await pending.asText();
    else for await (const _event of pending.asStream()) { /* drained */ }
  } catch (error) {
    return { error, requests };
  }
  return { error: null, requests };
}

describe.each(['text', 'stream'] as const)('tool output that cannot be sent (%s)', (mode) => {
  for (const [name, shape] of CYCLES) {
    it(`refuses ${name} with invalid_tool_output, and sends nothing`, async () => {
      const sent = await sendOutput(shape(), mode);

      expect(sent.error).toMatchObject(REFUSAL);
      expect(sent.requests).toHaveLength(0);
    });
  }

  it('sends 480 nested levels, as PHP does', async () => {
    const sent = await sendOutput(nested(480), mode);

    expect(sent.error).toBeNull();
    expect(sent.requests).toHaveLength(1);
  });

  it('refuses 481 nested levels with invalid_tool_output, as PHP does', async () => {
    const sent = await sendOutput(nested(481), mode);

    expect(sent.error).toMatchObject(REFUSAL);
    expect(sent.requests).toHaveLength(0);
  });

  it('counts levels reached through toJSON: 480 go, 481 are refused', async () => {
    expect((await sendOutput(nested(480, true), mode)).requests).toHaveLength(1);
    const refused = await sendOutput(nested(481, true), mode);
    expect(refused.error).toMatchObject(REFUSAL);
    expect(refused.requests).toHaveLength(0);
  });

  // Small to build and to encode (about 1 MB of JSON), just over the limit only
  // when a shared value counts once per place: so a count that took it once
  // would send it, and this fails on an assertion rather than on memory.
  it('refuses a 19-level value each level of which references the next twice: 1,048,575 JSON values', async () => {
    let node: Record<string, unknown> = { cache_control: { type: 'ephemeral' } };
    for (let level = 0; level < 19; level += 1) node = { l: node, r: node };
    const sent = await sendOutput(node, mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
  });

  it('refuses at once, in little memory, a 30-level value each level of which references the next twice', async () => {
    let node: Record<string, unknown> = { cache_control: { type: 'ephemeral' } };
    for (let level = 0; level < 30; level += 1) node = { l: node, r: node };
    // The walk refuses it before any send: if it did not, the send below would
    // try to encode 2^31 values and fail on memory instead of on this line.
    expect(() => withoutCacheMarks(node, { count: 0 })).toThrow(TOO_LARGE.message);
    const started = Date.now();
    const heap = process.memoryUsage().heapUsed;
    const sent = await sendOutput(node, mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
    expect(Date.now() - started).toBeLessThan(2000);
    expect(process.memoryUsage().heapUsed - heap).toBeLessThan(64 * 1024 * 1024);
  });

  it('strips a mark in a value shared at different depths from every place it appears, counting it per place as PHP does', async () => {
    const shared = { x: [1, 2], cache_control: { type: 'ephemeral' } };
    const output = { a: shared, b: { c: [shared, { d: shared }] } };
    const reports: DroppedCacheMark[][] = [];
    const sent = await sendOutput(output, mode, (dropped) => { reports.push([...dropped]); });

    expect(sent.error).toBeNull();
    expect(markCount(String(sent.requests[0]!.body))).toBe(0);
    expect(String(sent.requests[0]!.body).split('"x":[1,2]').length - 1).toBe(3);
    expect(reports).toEqual([toolOutput(3)]);
    expect(shared).toHaveProperty('cache_control');
  });

  // Every value JSON writes counts (the top-level list, each container, each
  // scalar), a shared one once per place: 1,000,000 go, 1,000,001 do not.
  it('sends 1,000,000 JSON values: a list of 999,999 numbers', async () => {
    const sent = await sendOutput(new Array<number>(999_999).fill(7), mode);

    expect(sent.error).toBeNull();
    expect(sent.requests).toHaveLength(1);
  });

  it('refuses 1,000,001 JSON values: a list of 1,000,000 numbers', async () => {
    const sent = await sendOutput(new Array<number>(1_000_000).fill(7), mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
  });

  it('sends 1,000,000 JSON values through a shared list: 999 places of 1,000 numbers', async () => {
    const shared = new Array<number>(1000).fill(7);
    const sent = await sendOutput(new Array<number[]>(999).fill(shared), mode);

    expect(sent.error).toBeNull();
    expect(sent.requests).toHaveLength(1);
  });

  it('refuses 1,000,001 JSON values through a shared list: 1,000 places of 999 numbers', async () => {
    const shared = new Array<number>(999).fill(7);
    const sent = await sendOutput(new Array<number[]>(1000).fill(shared), mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
  });

  it('refuses a number JSON cannot write, as PHP refuses INF and NAN', async () => {
    for (const output of [[Number.NaN], { a: { b: Number.POSITIVE_INFINITY } }, [Number.NEGATIVE_INFINITY], [new Number(Number.NaN)], Number.NaN]) {
      const sent = await sendOutput(output, mode);

      expect(sent.error, String(output)).toMatchObject(NOT_FINITE);
      expect(sent.requests).toHaveLength(0);
    }
  });
});

describe('a shared value, read again', () => {
  it('is copied afresh on every read: a mark added to it between reads is stripped and counted', () => {
    const shared: Record<string, unknown> = { x: 1 };
    const request = new TextRequest({ model: 'm', messages: answered({ a: shared, b: shared } as JsonObject) });
    const first = (request.messages()[2] as ToolResultMessage).toolResults[0]!.result;
    expect(request.droppedCacheMarks()).toEqual([]);

    shared.cache_control = { type: 'ephemeral' };
    const second = (request.messages()[2] as ToolResultMessage).toolResults[0]!.result;

    expect(second).not.toBe(first);
    expect(JSON.stringify(second)).not.toContain('cache_control');
    expect(request.droppedCacheMarks()).toEqual(toolOutput(2));
  });
});
