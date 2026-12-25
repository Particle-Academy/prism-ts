import { describe, expect, it, vi } from 'vitest';
import { AssistantMessage, ObjectSchema, Prism, StringSchema, SystemMessage, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { DroppedCacheMark, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, ToolResultValue } from '../src/index.js';
import { withoutCacheMarks } from '../src/cache-marks.js';

// What the walk returns is what the encoder sends: the walk asks for a toJSON
// result as JSON.stringify asks (once, with its key), walks what it gives, and
// returns only plain arrays, objects and scalars, so the encoder has nothing
// left to resolve. An array is refused by its length before anything is
// allocated for it, so a sparse one cannot take the process down.

const CHAT_OK = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
const TOO_LARGE = { code: 'invalid_tool_output', message: 'Prism: tool output would be more than 1000000 JSON values, so it cannot be sent.' };
const MARK = { type: 'ephemeral' };
const phpLine = (count: number, type: string, id: string): string => `Prism: dropped ${count} tool_output cache breakpoint(s) from "${type}" "${id}" (tool output is data and never places a breakpoint).`;

async function sendOutput(output: unknown, mode: 'text' | 'stream'): Promise<{ error: unknown; requests: HttpRequest[] }> {
  const requests: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: CHAT_OK, rawBody: JSON.stringify(CHAT_OK) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const pending = Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport, streamTransport })
    .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output as ToolResultValue)])]);
  try {
    if (mode === 'text') await pending.asText();
    else for await (const _event of pending.asStream()) { /* drained */ }
  } catch (error) {
    return { error, requests };
  }
  return { error: null, requests };
}

function sparse(length: number): unknown[] {
  const array: unknown[] = [];
  array.length = length;
  return array;
}

describe.each(['text', 'stream'] as const)('an array longer than the value limit (%s)', (mode) => {
  for (const [name, length] of [['2^32-1', 2 ** 32 - 1], ['2,000,000', 2_000_000], ['1,000,000 at the root', 1_000_000]] as const) {
    it(`is refused by its length, ${name}, before anything is allocated or sent`, async () => {
      const before = process.memoryUsage().heapUsed;
      const sent = await sendOutput(name.endsWith('root') ? sparse(length) : { rows: sparse(length) }, mode);

      expect(sent.error).toMatchObject(TOO_LARGE);
      expect(sent.requests).toHaveLength(0);
      expect(process.memoryUsage().heapUsed - before).toBeLessThan(64 * 1024 * 1024);
    });
  }

  it('is sent at 999,999 entries in all (the root counted too)', () => {
    expect(() => withoutCacheMarks(sparse(999_999), { count: 0 })).not.toThrow();
  });
});

/** An array whose `length` answers `first`, then `later` on every read after. */
function flippingLength(first: number, later: number): { array: unknown[]; reads: () => number } {
  let reads = 0;
  const array = new Proxy(['a', 'b'], {
    get(target, key, receiver) {
      if (key === 'length') {
        reads += 1;
        return reads === 1 ? first : later;
      }
      return Reflect.get(target, key, receiver) as unknown;
    },
  });
  return { array, reads: () => reads };
}

/** An object claiming `count` own enumerable keys, counting each value read. */
function manyKeys(count: number): { object: object; gets: () => number } {
  let gets = 0;
  const keys = Array.from({ length: count }, (_, index) => `k${index}`);
  const object = new Proxy({}, {
    ownKeys: () => keys,
    getOwnPropertyDescriptor: () => ({ value: 1, enumerable: true, configurable: true, writable: true }),
    get: (_target, key) => {
      // `toJSON` is asked of every object, as JSON asks it; the values are what count.
      if (key === 'toJSON') return undefined;
      gets += 1;
      return 1;
    },
  });
  return { object, gets: () => gets };
}

describe.each(['text', 'stream'] as const)('a container judged by its size before it is copied (%s)', (mode) => {
  it.each([['at the root', false], ['nested', true]] as const)('sends what one reading of an array\'s length sized, %s', async (_name, nested) => {
    // Every read of the messages walks afresh, so a later walk may see the
    // later length; what is sent is always one whole walk, never an array
    // sized by one answer and filled by another (a trailing null).
    const flipping = flippingLength(1, 2);
    const sent = await sendOutput(nested ? { rows: flipping.array } : flipping.array, mode);

    expect(sent.requests).toHaveLength(1);
    const body = JSON.parse(sent.requests[0]!.body!) as { messages: Array<{ role: string; content: unknown }> };
    const content = body.messages.find((message) => message.role === 'tool')!.content;
    const decoded = (typeof content === 'string' ? JSON.parse(content) : content) as unknown;
    const array = (nested ? (decoded as { rows: unknown }).rows : decoded) as unknown[];
    expect([['a'], ['a', 'b']]).toContainEqual(array);
  });

  it('survives a length that grows to 2^32-1 after it was judged, without allocating it', async () => {
    const flipping = flippingLength(1, 2 ** 32 - 1);
    const before = process.memoryUsage().heapUsed;
    const sent = await sendOutput({ rows: flipping.array }, mode);

    // The first walk read 1; a later one reads 2^32-1 and refuses it by that
    // length. Either way nothing was allocated for the length it lied about,
    // and what was sent (if anything) is the 1-long walk.
    if (sent.error !== null) expect(sent.error).toMatchObject(TOO_LARGE);
    for (const request of sent.requests) expect(request.body).not.toContain('null,null');
    expect(process.memoryUsage().heapUsed - before).toBeLessThan(64 * 1024 * 1024);
  });

  it.each([['Uint8Array', () => new Uint8Array(50_000_000)], ['Float64Array', () => new Float64Array(2_000_000)], ['a typed array nested', () => ({ rows: new Uint8Array(50_000_000) })]] as const)('refuses a %s longer than the value limit by its length, in bounded time and memory', async (_name, make) => {
    const output = make();
    const before = process.memoryUsage().heapUsed;
    const started = performance.now();
    const sent = await sendOutput(output, mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
    expect(performance.now() - started).toBeLessThan(1000);
    expect(process.memoryUsage().heapUsed - before).toBeLessThan(64 * 1024 * 1024);
  });

  it('refuses an object with more keys than the value limit before reading a value', async () => {
    const many = manyKeys(1_000_001);
    const sent = await sendOutput({ rows: many.object }, mode);

    expect(sent.error).toMatchObject(TOO_LARGE);
    expect(sent.requests).toHaveLength(0);
    expect(many.gets()).toBe(0);
  });
});

describe('one walk of an array whose length changes between reads', () => {
  it.each([['grows to 2', 2], ['grows to 2^32-1', 2 ** 32 - 1]] as const)('reads its length once and copies what that sized (%s)', (_name, later) => {
    const flipping = flippingLength(1, later);

    expect(withoutCacheMarks({ rows: flipping.array }, { count: 0 })).toEqual({ rows: ['a'] });
    expect(flipping.reads()).toBe(1);
  });
});

/** An array whose `length` answers `value`, whatever that is. */
function lengthAnswering(value: unknown): unknown[] {
  return new Proxy([] as unknown[], { get: (target, key, receiver) => (key === 'length' ? value : Reflect.get(target, key, receiver) as unknown) });
}

/** A length that coerces to `first` the first time, then to `later`. */
function coercingLength(first: number, later: number): { valueOf: () => number; coercions: () => number } {
  let coercions = 0;
  return { valueOf: () => { coercions += 1; return coercions === 1 ? first : later; }, coercions: () => coercions };
}

describe('an array\'s length is coerced once and must be a whole number of entries', () => {
  it('coerces a length object once, and copies what that one answer sized', () => {
    const length = coercingLength(1, 2 ** 32 - 1);
    const before = process.memoryUsage().heapUsed;

    expect(withoutCacheMarks({ rows: lengthAnswering(length) }, { count: 0 })).toEqual({ rows: [null] });
    expect(length.coercions()).toBe(1);
    expect(process.memoryUsage().heapUsed - before).toBeLessThan(64 * 1024 * 1024);
  });

  it.each([['NaN', Number.NaN], ['-1', -1], ['Infinity', Number.POSITIVE_INFINITY], ['1.5', 1.5], ['2^32', 2 ** 32], ['a symbol', Symbol('n')]] as const)('refuses a length of %s before reading an entry', async (_name, value) => {
    const sent = await sendOutput({ rows: lengthAnswering(value) }, 'text');

    expect(sent.error).toMatchObject({ code: 'invalid_tool_output' });
    expect(sent.requests).toHaveLength(0);
  });

  it('takes a length that is a whole number in another form, as JSON does', () => {
    expect(withoutCacheMarks({ rows: lengthAnswering('2') }, { count: 0 })).toEqual({ rows: [null, null] });
  });
});

describe('a typed array or buffer view within the limit', () => {
  it.each([['Uint8Array', () => new Uint8Array([1, 2, 3])], ['Float32Array', () => new Float32Array([0.5])], ['DataView', () => new DataView(new ArrayBuffer(8))], ['ArrayBuffer', () => new ArrayBuffer(8)]] as const)('is sent as JSON sends it: %s', (_name, make) => {
    const value = { v: make() };

    expect(withoutCacheMarks(value, { count: 0 })).toEqual(JSON.parse(JSON.stringify(value)));
  });
});

// ---------------------------------------------------------------------------
// The walked value is the encoded value, less the marks.
// ---------------------------------------------------------------------------

/** A seeded generator, so a failure is reproducible. */
function rng(seed: number): () => number {
  let state = seed >>> 0 || 1;
  return () => {
    state ^= state << 13; state >>>= 0;
    state ^= state >>> 17;
    state ^= state << 5; state >>>= 0;
    return state / 2 ** 32;
  };
}

function generated(next: () => number, depth: number): unknown {
  const pick = <T>(items: readonly T[]): T => items[Math.floor(next() * items.length)]!;
  if (depth > 5 || next() < 0.3) return pick([null, true, false, 0, 7, -3, 1.5, 's', '', 'cache_control', undefined]);
  const shape = pick(['object', 'array', 'toJSON', 'toJSON-of-toJSON', 'marked', 'own-toJSON', 'date', 'boxed', 'keyed']);
  const children = (): unknown[] => Array.from({ length: Math.floor(next() * 4) }, () => generated(next, depth + 1));
  switch (shape) {
    case 'array': return children();
    case 'toJSON': { const inner = generated(next, depth + 1); return { toJSON: () => inner }; }
    // The encoder asks the outer one only; the object it returns is walked
    // for its entries, and its own toJSON is a function, left out.
    case 'toJSON-of-toJSON': { const inner = generated(next, depth + 1); return { toJSON: () => ({ toJSON: () => inner, cache_control: MARK, kept: 1 }) }; }
    case 'own-toJSON': return Object.assign(Object.create({ toJSON(this: { v: unknown }) { return { v: this.v, cache_control: MARK }; } }) as object, { v: generated(next, depth + 1) });
    case 'date': return new Date(Math.floor(next() * 1e12));
    case 'boxed': return pick([new Number(3), new String('x'), new Boolean(false)]);
    case 'keyed': { const seen: string[] = []; return { toJSON: (key: string) => { seen.push(key); return { key }; } }; }
    default: {
      const value: Record<string, unknown> = {};
      children().forEach((child, index) => { value[`k${index}`] = child; });
      if (shape === 'marked') value.cache_control = pick([MARK, null, { toJSON: () => MARK }]);
      return value;
    }
  }
}

function withoutMarks(plain: unknown): unknown {
  if (Array.isArray(plain)) return plain.map(withoutMarks);
  if (plain !== null && typeof plain === 'object') return Object.fromEntries(Object.entries(plain).filter(([key]) => key !== 'cache_control').map(([key, item]) => [key, withoutMarks(item)]));
  return plain;
}

function onlyPlain(value: unknown): boolean {
  if (Array.isArray(value)) return Object.getPrototypeOf(value) === Array.prototype && value.every(onlyPlain);
  if (value !== null && typeof value === 'object') {
    return Object.getPrototypeOf(value) === Object.prototype && !('toJSON' in value) && Object.values(value).every(onlyPlain);
  }
  return value === null || ['string', 'number', 'boolean'].includes(typeof value);
}

describe('the walk returns what the encoder sends', () => {
  it.each(Array.from({ length: 300 }, (_unused, seed) => seed + 1))('seed %i', (seed) => {
    const value = { output: generated(rng(seed), 0) };
    const encoded = JSON.parse(JSON.stringify(value)) as unknown;

    const walked = withoutCacheMarks(value, { count: 0 });

    expect(onlyPlain(walked)).toBe(true);
    expect(JSON.parse(JSON.stringify(walked))).toEqual(withoutMarks(encoded));
  });

  it('asks a toJSON once, with the key the encoder would pass', () => {
    const keys: string[] = [];
    const held = { toJSON: (key: string) => { keys.push(key); return { cache_control: MARK, v: 1 }; } };

    expect(withoutCacheMarks({ a: held, b: [held] }, { count: 0 })).toEqual({ a: { v: 1 }, b: [{ v: 1 }] });
    expect(keys).toEqual(['a']);
  });
});

// ---------------------------------------------------------------------------
// A replayed block's marks are logged once, however often it is sent.
// ---------------------------------------------------------------------------

describe('a replayed server tool result', () => {
  it('is logged once across three sends, and its marks never reach the wire', async () => {
    const stored = new AssistantMessage('found', [], {
      content_blocks: [
        { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} },
        { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [{ type: 'text', text: 'x', cache_control: MARK }] },
      ],
    });
    const requests: HttpRequest[] = [];
    const transport: HttpTransport = (request) => {
      requests.push(request);
      return Promise.resolve({ status: 200, headers: {}, body: ANTHROPIC_OK as JsonObject, rawBody: JSON.stringify(ANTHROPIC_OK) });
    };
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
    try {
      for (let send = 0; send < 3; send += 1) {
        await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport }).withMessages([new UserMessage('q'), stored, new UserMessage('n')]).asText();
      }
      const lines = warned.mock.calls.filter((call) => JSON.stringify(call[1]).includes('PRISM_CACHE_MARK_DROPPED')).map((call) => String(call[0]));

      expect(requests).toHaveLength(3);
      expect(requests.map((request) => String(request.body).includes('cache_control'))).toEqual([false, false, false]);
      expect(lines).toEqual([phpLine(1, 'web_search_tool_result', 'srvtoolu_1')]);
    } finally {
      warned.mockRestore();
    }
  });
});


// ---------------------------------------------------------------------------
// Sweep: the replay rules that run BEFORE the type check (which server tool
// use a fallback keeps, by a `*_tool_result` suffix; which blocks ahead of a
// fallback are dropped, by exact type) never drop a variant, so it is still
// checked, and refused.
// ---------------------------------------------------------------------------

const FALLBACK_VARIANTS: ReadonlyArray<readonly [string, JsonObject[]]> = [
  ['a result variant answering a server tool use', [
    { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: {} },
    { type: 'Web_Search_Tool_Result', tool_use_id: 'srvtoolu_1', content: [] },
    { type: 'fallback' },
    { type: 'text', text: 't' },
  ]],
  ['a thinking variant ahead of a fallback', [{ type: 'Thinking', thinking: 't', signature: 's' }, { type: 'fallback' }, { type: 'text', text: 't' }]],
  ['a server tool use variant ahead of a fallback', [{ type: 'Server_Tool_Use', id: 'srvtoolu_1', name: 'web_search', input: {} }, { type: 'fallback' }, { type: 'text', text: 't' }]],
  ['a tool use variant', [{ type: 'tool-use', id: 'toolu_1', name: 'lookup', input: {} }]],
];

describe('a replayed variant type, whatever the replay rules ahead of the check decide', () => {
  for (const [name, blocks] of FALLBACK_VARIANTS) {
    it(`refuses ${name}, and sends nothing`, async () => {
      const requests: HttpRequest[] = [];
      const transport: HttpTransport = (request) => {
        requests.push(request);
        return Promise.resolve({ status: 200, headers: {}, body: ANTHROPIC_OK as JsonObject, rawBody: JSON.stringify(ANTHROPIC_OK) });
      };
      const error = await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
        .withMessages([new UserMessage('q'), new AssistantMessage('found', [], { content_blocks: blocks }), new UserMessage('n')])
        .asText().then(() => null, (caught: unknown) => caught);

      expect(error).toMatchObject({ code: 'unreplayable_stored_content' });
      expect(requests).toHaveLength(0);
    });
  }
});


// ---------------------------------------------------------------------------
// The shared key rule, pinned for all three languages: at every position a
// mapper reads stored content by key, (a) a key holding any non-ASCII code
// point is refused; (b) two keys equal once A-Z alone is lower-cased are
// refused; (c) an ASCII key whose A-Z-lower-cased form is a structural key
// without being it is refused. No Unicode fold: there is no list of the folds
// decoders use (Java reads a dotless i key as "ID" ignoring case).
// ---------------------------------------------------------------------------

const OPENAI_OK = { id: 'resp_1', model: 'm', status: 'completed', output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };

const KEY_SETS: ReadonlyArray<readonly [string, JsonObject]> = [
  ['dotless i', { 'ıd': 'x' }],
  ['Kelvin sign', { 'Kind': 'x' }],
  ['long s', { 'ſignature': 'x' }],
  ['fullwidth', { 'ｉｄ': 'x' }],
  ['accented, structural nowhere', { 'café': 'x' }],
  ['zero width joiner', { 'na‍me': 'x' }],
  ['two keys equal once A-Z is lower-cased', { Note: 'a', note: 'b' }],
  ['ID', { ID: 'x' }],
  ['Call_Id', { Call_Id: 'x' }],
  ['TYPE', { TYPE: 'text' }],
];
const KEPT_KEYS: ReadonlyArray<readonly [string, JsonObject]> = [
  ['plain', { note: 'a' }],
  ['upper case, not structural, alone', { Note: 'a' }],
  ['ASCII punctuation', { 'x-y.z': 'a' }],
];
const POSITIONS = ['content_blocks', 'thinking_blocks', 'output_items'] as const;

async function sendKeyed(position: typeof POSITIONS[number], extra: JsonObject): Promise<{ error: unknown; requests: HttpRequest[] }> {
  const requests: HttpRequest[] = [];
  const reply = position === 'output_items' ? OPENAI_OK : ANTHROPIC_OK;
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply as JsonObject, rawBody: JSON.stringify(reply) });
  };
  const stored: JsonObject = position === 'output_items'
    ? { output_items: [{ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 't' }], ...extra }] }
    : position === 'thinking_blocks'
      ? { thinking_blocks: [{ type: 'thinking', thinking: 't', signature: 's', ...extra }] }
      : { content_blocks: [{ type: 'text', text: 't', ...extra }] };
  const [provider, model] = position === 'output_items' ? ['openai', 'gpt-test'] : ['anthropic', 'claude-sonnet-5-5'];
  const error = await Prism.text().using(provider, model, { apiKey: 'k', transport })
    .withMessages([new UserMessage('q'), new AssistantMessage('found', [], stored), new UserMessage('n')])
    .asText().then(() => null, (caught: unknown) => caught);
  return { error, requests };
}

describe.each(POSITIONS)('stored keys at %s follow the shared ASCII rule', (position) => {
  for (const [name, keys] of KEY_SETS) {
    it(`refuses ${name}, and sends nothing`, async () => {
      const sent = await sendKeyed(position, keys);

      expect(sent.error).toMatchObject({ code: 'unreplayable_stored_content' });
      expect(sent.requests).toHaveLength(0);
    });
  }
  for (const [name, keys] of KEPT_KEYS) {
    it(`sends ${name}`, async () => {
      const sent = await sendKeyed(position, keys);

      expect(sent.error).toBeNull();
      expect(sent.requests).toHaveLength(1);
    });
  }
});

it('does not judge a key inside an opaque value', async () => {
  const sent = await sendKeyed('content_blocks', {});
  expect(sent.error).toBeNull();
  const requests: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: ANTHROPIC_OK as JsonObject, rawBody: JSON.stringify(ANTHROPIC_OK) });
  };
  await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
    // The stored tool_use is answered: stored content carrying a call nothing answers is not sent.
    .withMessages([new UserMessage('q'), new AssistantMessage('found', [], { content_blocks: [{ type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { 'café': 1, 'ıd': 2, ID: 3 } }] }), new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'ok')]), new UserMessage('n')])
    .asText().catch(() => undefined);

  expect(requests).toHaveLength(1);
});


// ---------------------------------------------------------------------------
// A replayed assistant reply is the provider's content, not the host's: its
// own cache_control marks never carry the host's caching intent, so they are
// dropped before the caller's cacheType is applied. ONLY the key goes: a
// thinking block's signature, and every other field, key order included, are
// sent byte for byte, as Anthropic refuses altered thinking.
// ---------------------------------------------------------------------------

const SIGNED = (): JsonObject => ({ type: 'thinking', thinking: 'step one', cache_control: { type: 'ephemeral' }, signature: 'EqQBCkgIBBABGAIiQL' });
const UNSIGNED_MARK = { type: 'thinking', thinking: 'step one', signature: 'EqQBCkgIBBABGAIiQL' };
const REPLAYED_MARKS: ReadonlyArray<readonly [string, 'content_blocks' | 'thinking_blocks', JsonObject[], JsonObject[]]> = [
  ['content_blocks text', 'content_blocks', [{ type: 'text', cache_control: { type: 'ephemeral', ttl: '1h' }, text: 't' }], [{ type: 'text', text: 't' }]],
  ['content_blocks thinking', 'content_blocks', [SIGNED(), { type: 'text', text: 't' }], [UNSIGNED_MARK, { type: 'text', text: 't' }]],
  ['thinking_blocks', 'thinking_blocks', [SIGNED()], [UNSIGNED_MARK]],
  ['a null mark', 'content_blocks', [{ type: 'text', text: 't', cache_control: null }], [{ type: 'text', text: 't' }]],
];

async function replayed(stored: JsonObject, message?: AssistantMessage): Promise<JsonObject> {
  const requests: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: ANTHROPIC_OK as JsonObject, rawBody: JSON.stringify(ANTHROPIC_OK) });
  };
  await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
    .withMessages([new UserMessage('q'), message ?? new AssistantMessage('found', [], stored), new UserMessage('n')]).asText();
  expect(requests).toHaveLength(1);
  return JSON.parse(String(requests[0]!.body)) as JsonObject;
}

describe('a replayed reply', () => {
  for (const [name, key, blocks, sent] of REPLAYED_MARKS) {
    it(`carries none of its own cache marks (${name}); the rest goes byte for byte`, async () => {
      const held = JSON.stringify(blocks);
      const body = await replayed({ [key]: blocks });

      expect(JSON.stringify(body)).not.toContain('cache_control');
      const assistant = (body.messages as JsonObject[])[1]!;
      expect(assistant.role).toBe('assistant');
      const content = (assistant.content as JsonObject[]).slice(0, sent.length);
      expect(JSON.stringify(content)).toBe(JSON.stringify(sent));
      expect(JSON.stringify(blocks)).toBe(held);
    });
  }
});


// ---------------------------------------------------------------------------
// The dropped-marks hook, one delivery shape in all three languages: called
// once for each request with drops, before it is sent, with that request's
// marks, each carrying its `step` (0 here: this core makes one request per
// call and runs no tools); never with an empty list; a hook that throws sends
// nothing; droppedCacheMarks() is everything reported in the call.
// ---------------------------------------------------------------------------

const STRUCTURED_OK = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '{"a":"x"}' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
const markedOutput = (): JsonObject => ({ rows: [{ text: 'a', cache_control: MARK }, { text: 'b', cache_control: MARK }] });
const conversation = (output: JsonObject = markedOutput()) => [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output)])];
const TOOL_OUTPUT_MARK = { origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'call_1', step: 0 };

function recording(reply: object): { transport: HttpTransport; streamTransport: HttpStreamTransport; requests: HttpRequest[] } {
  const requests: HttpRequest[] = [];
  return {
    requests,
    transport: (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply as JsonObject, rawBody: JSON.stringify(reply) }); },
    streamTransport: (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() }); },
  };
}

async function drain(run: () => AsyncGenerator<unknown>): Promise<void> {
  try { for await (const _event of run()) { /* drained */ } } catch (error) { if ((error as { code?: string }).code === 'invalid_tool_output') throw error; }
}

describe('the dropped-marks hook', () => {
  const calls: DroppedCacheMark[][] = [];
  const hook = (dropped: readonly DroppedCacheMark[]): void => { calls.push([...dropped]); };

  it.each(['text', 'stream', 'structured'] as const)('hears one call per request, every mark at step 0, in the shared shape (%s)', async (mode) => {
    calls.length = 0;
    const wire = recording(mode === 'structured' ? STRUCTURED_OK : CHAT_OK);
    const config = { apiKey: 'k', transport: wire.transport, streamTransport: wire.streamTransport };
    if (mode === 'structured') {
      await Prism.structured().using('mistral', 'mistral-large-latest', config).withSchema(new ObjectSchema('result', 'Result', [new StringSchema('a', 'A')])).withMessages(conversation()).withOnCacheMarksDropped(hook).asStructured();
    } else {
      const pending = Prism.text().using('mistral', 'mistral-large-latest', config).withMessages(conversation()).withOnCacheMarksDropped(hook);
      if (mode === 'text') await pending.asText();
      else await drain(() => pending.asStream());
    }

    expect(wire.requests).toHaveLength(1);
    expect(calls).toHaveLength(1);
    expect(JSON.stringify(calls[0])).toBe(JSON.stringify([TOOL_OUTPUT_MARK, TOOL_OUTPUT_MARK]));
  });

  it('is never called for a request with nothing dropped', async () => {
    calls.length = 0;
    const wire = recording(CHAT_OK);
    await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport: wire.transport }).withMessages(conversation({ rows: [{ text: 'a' }] })).withOnCacheMarksDropped(hook).asText();

    expect(wire.requests).toHaveLength(1);
    expect(calls).toEqual([]);
  });

  it('hears tool output and a budget drop of one request in ONE call, before the send', async () => {
    calls.length = 0;
    const wire = recording(ANTHROPIC_OK);
    let sentBeforeHook = -1;
    await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport: wire.transport })
      .withSystemPrompt(new SystemMessage('s').withProviderOptions({ cacheType: 'ephemeral' }))
      .withProviderOptions({ cache_control: { type: 'ephemeral', ttl: '1h' } })
      .withMessages(conversation())
      .withOnCacheMarksDropped((dropped) => { sentBeforeHook = wire.requests.length; hook(dropped); })
      .asText();

    expect(wire.requests).toHaveLength(1);
    expect(sentBeforeHook).toBe(0);
    expect(calls).toHaveLength(1);
    expect(JSON.stringify(calls[0])).toBe(JSON.stringify([TOOL_OUTPUT_MARK, TOOL_OUTPUT_MARK, { origin: 'automatic', location: 'cache_control', reason: 'ttl_order', step: 0 }]));
  });

  it('leaves droppedCacheMarks() holding everything the call reported, breakpoints included', async () => {
    calls.length = 0;
    const wire = recording(ANTHROPIC_OK);
    const request = Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport: wire.transport })
      .withSystemPrompt(new SystemMessage('s').withProviderOptions({ cacheType: 'ephemeral' }))
      .withProviderOptions({ cache_control: { type: 'ephemeral', ttl: '1h' } })
      .withMessages(conversation()).toRequest();
    request.reportCacheMarksTo(hook);
    const { resolveProvider } = await import('../src/index.js');
    await resolveProvider('anthropic', { apiKey: 'k', transport: wire.transport }).text(request);

    expect(calls).toHaveLength(1);
    expect(request.droppedCacheMarks()).toEqual(calls.flat());
    expect(request.droppedCacheMarks()).toEqual(calls.flat());
  });

  it.each(['mistral', 'anthropic'] as const)('sends nothing when it throws, and the caller gets its error unchanged (%s)', async (provider) => {
    const wire = recording(provider === 'anthropic' ? ANTHROPIC_OK : CHAT_OK);
    const thrown = new Error('the hook said no');
    const error = await Prism.text().using(provider, provider === 'anthropic' ? 'claude-sonnet-5-5' : 'mistral-large-latest', { apiKey: 'k', transport: wire.transport })
      .withMessages(conversation()).withOnCacheMarksDropped(() => { throw thrown; })
      .asText().then(() => null, (caught: unknown) => caught);

    expect(error).toBe(thrown);
    expect(wire.requests).toHaveLength(0);
  });

  it('the provider-level hook still hears the same shape', async () => {
    calls.length = 0;
    const wire = recording(CHAT_OK);
    await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport: wire.transport, onCacheMarksDropped: hook }).withMessages(conversation()).asText();

    expect(JSON.stringify(calls)).toBe(JSON.stringify([[TOOL_OUTPUT_MARK, TOOL_OUTPUT_MARK]]));
  });

  it('still takes marks a caller built without a step, and delivers them with step 0', async () => {
    calls.length = 0;
    const { resolveProvider } = await import('../src/index.js');
    const provider = resolveProvider('mistral', { apiKey: 'k', onCacheMarksDropped: hook });
    // Built as a consumer built them before `step` existed: still accepted.
    provider.reportCacheMarksDropped([{ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id: 'call_1' }, { origin: 'derived', location: 'system.0', reason: 'breakpoint_limit' }]);

    expect(JSON.stringify(calls)).toBe(JSON.stringify([[TOOL_OUTPUT_MARK, { origin: 'derived', location: 'system.0', reason: 'breakpoint_limit', step: 0 }]]));
  });

  it('keeps the log line once per tool result, hook or not', async () => {
    const messages = conversation();
    const warned = vi.spyOn(process, 'emitWarning').mockImplementation(() => undefined);
    try {
      for (let send = 0; send < 2; send += 1) {
        const wire = recording(CHAT_OK);
        await Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k', transport: wire.transport }).withMessages(messages).withOnCacheMarksDropped(() => undefined).asText();
      }
      const lines = warned.mock.calls.filter((call) => JSON.stringify(call[1]).includes('PRISM_CACHE_MARK_DROPPED')).map((call) => String(call[0]));

      expect(lines).toEqual([phpLine(2, 'tool_result', 'call_1')]);
    } finally {
      warned.mockRestore();
    }
  });
});

// A stored tool call whose arguments are a list replays to Anthropic with an
// OBJECT input, which Anthropic requires: an empty list means no arguments,
// and a non-empty one is not an argument object, so the answered call's
// arguments are unusable and replaced by none. The same in every language.
describe('a stored call with list arguments', () => {
  it.each([[[]], [[1]], [[{}]], ['[]'], ['[1]']] as const)('replays to Anthropic with an object input (%j)', async (args) => {
    for (const stored of [false, true]) {
      const wire = recording(ANTHROPIC_OK);
      const call = stored ? ToolCall.fromObject({ id: 'call_1', name: 'lookup', arguments: args as JsonObject[keyof JsonObject] }) : new ToolCall('call_1', 'lookup', args as never);
      await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport: wire.transport })
        .withMessages([new UserMessage('q'), new AssistantMessage('', [call]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, 'r')])]).asText();

      const body = JSON.parse(wire.requests[0]!.body!) as { messages: Array<{ content: unknown }> };
      const uses = body.messages.flatMap((message) => (Array.isArray(message.content) ? message.content as Array<{ type: string; input?: unknown }> : [])).filter((block) => block.type === 'tool_use');
      expect(uses.map((use) => use.input)).toEqual([{}]);
    }
  });
});
