import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AssistantMessage,
  EmbeddingsRequest,
  fetchBinaryTransport,
  fetchStreamTransport,
  fetchTransport,
  FimRequest,
  ImagesRequest,
  ListBatchesRequest,
  ListFilesRequest,
  ModerationRequest,
  ObjectSchema,
  Prism,
  PrismError,
  StringSchema,
  TextRequest,
  TextToSpeechRequest,
  Tool,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpBinaryTransport, HttpRequest, StreamEvent } from '../src/index.js';

// Client options accept only timeout settings and a cancellation signal:
// `timeout`, `read_timeout` and `signal`. They cannot replace a guarded
// destination, headers, redirect policy or cap. Anything else is refused,
// coded, before anything is sent: when the options are given, when a request
// is built by hand, and again in the default transports.
//
// What is checked is what reaches `fetch` (stubbed: nothing leaves the
// process) and the refusal a caller sees.

const REFUSAL = { code: 'unsupported_client_option', message: 'Client options accept only timeout, read_timeout and signal.' };

const refusal = (act: () => unknown): { code: string; message: string } | null => {
  try {
    act();
    return null;
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, message: error.message };
  }
};

const asyncRefusal = async (act: () => Promise<unknown>): Promise<{ code: string; message: string } | null> => {
  try {
    await act();
    return null;
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, message: error.message };
  }
};

interface Seen { url: string; method: string | undefined; headers: Record<string, string>; body: unknown; keys: string[]; signal: AbortSignal | undefined }
let seen: Seen[] = [];
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

beforeEach(() => {
  seen = [];
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit & Record<string, unknown>) => {
    seen.push({ url: String(url), method: init.method, headers: { ...(init.headers as Record<string, string>) }, body: init.body, keys: Object.keys(init).sort(), signal: init.signal ?? undefined });
    return new Response(JSON.stringify(ANTHROPIC_OK), { status: 200, headers: { 'content-type': 'application/json' } });
  }));
});
afterEach(() => { vi.useRealTimers(); vi.unstubAllGlobals(); });

class Posing {
  readonly aborted = false;
  addEventListener(): void {}
  removeEventListener(): void {}
}

/** Options no client option may carry, one per kind. */
const REFUSED: [string, () => unknown][] = [
  ['a body', () => ({ body: '{"x":1}' })],
  ['a method', () => ({ method: 'PUT' })],
  ['a url', () => ({ url: 'https://other.example.test/' })],
  ['headers', () => ({ headers: { 'x-api-key': 'other' } })],
  ['duplex', () => ({ duplex: 'half' })],
  ['a dispatcher (the connection)', () => ({ dispatcher: {} })],
  ['a redirect policy', () => ({ redirect: 'follow' })],
  ['an unknown key', () => ({ foo: 1 })],
  ['a symbol key', () => ({ [Symbol('k')]: 1 })],
  ['a Request object', () => new Request('https://other.example.test/', { method: 'POST', body: 'x' })],
  ['an object that is not plain', () => new (class Options { timeout = 5; })()],
  ['an allowed key beside a refused one', () => ({ timeout: 5, body: 'x' })],
  ['a signal that is not an AbortSignal', () => ({ signal: new Posing() })],
];

/** Every pending request that takes client options. */
const PENDING: [string, () => { withClientOptions(options: Record<string, unknown>): unknown }][] = [
  ['text', () => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p')],
  ['structured', () => Prism.structured().using('openai', 'm', { apiKey: 'k' }).withPrompt('p')],
  ['embeddings', () => Prism.embeddings().using('openai', 'm', { apiKey: 'k' }).fromInput('x')],
  ['images', () => Prism.images().using('openai', 'm', { apiKey: 'k' }).withPrompt('x')],
  ['moderation', () => Prism.moderation().using('openai', 'm', { apiKey: 'k' }).withInput('x')],
  ['audio', () => Prism.audio().using('openai', 'm', { apiKey: 'k' }).withInput('x')],
  ['files', () => Prism.files().using('openai', { apiKey: 'k' })],
  ['batch', () => Prism.batch().using('openai', { apiKey: 'k' })],
  ['fim', () => Prism.fim().using('mistral', 'm', { apiKey: 'k' }).withPrompt('x')],
];

describe('a client option that is not a timeout setting or a signal is refused when it is given', () => {
  for (const [route, pending] of PENDING) {
    it.each(REFUSED)(`${route}: %s`, (_label, options) => {
      expect(refusal(() => pending().withClientOptions(options() as Record<string, unknown>))).toEqual(REFUSAL);
      expect(seen).toEqual([]);
    });
  }
});

describe('control: with a timeout, each of these requests is sent', () => {
  const allowed = { timeout: 5 };
  const schema = new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] });
  const SENT: [string, () => Promise<unknown>][] = [
    ['text', () => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions(allowed).asText()],
    ['structured', () => Prism.structured().using('openai', 'm', { apiKey: 'k' }).withPrompt('p').withSchema(schema).withClientOptions(allowed).asStructured()],
    ['embeddings', () => Prism.embeddings().using('openai', 'm', { apiKey: 'k' }).fromInput('x').withClientOptions(allowed).asEmbeddings()],
    ['images', () => Prism.images().using('openai', 'm', { apiKey: 'k' }).withPrompt('x').withClientOptions(allowed).generate()],
    ['moderation', () => Prism.moderation().using('openai', 'm', { apiKey: 'k' }).withInput('x').withClientOptions(allowed).asModeration()],
    ['audio', () => Prism.audio().using('openai', 'm', { apiKey: 'k' }).withInput('x').withVoice('alloy').withClientOptions(allowed).asAudio()],
    ['files', () => Prism.files().using('openai', { apiKey: 'k' }).withClientOptions(allowed).list()],
    ['batch', () => Prism.batch().using('openai', { apiKey: 'k' }).withClientOptions(allowed).list()],
    ['fim', () => Prism.fim().using('mistral', 'm', { apiKey: 'k' }).withPrompt('x').withClientOptions(allowed).asText()],
  ];
  it.each(SENT)('%s', async (_label, act) => {
    // The stubbed reply is Anthropic's; what a request makes of it is not read here.
    await act().catch(() => undefined);
    expect(seen).toHaveLength(1);
  });

  it.each([
    ['fetchTransport', (r: HttpRequest) => fetchTransport(r)],
    ['fetchStreamTransport', (r: HttpRequest) => fetchStreamTransport(r)],
    ['fetchBinaryTransport', (r: HttpRequest) => fetchBinaryTransport(r)],
  ] as [string, (r: HttpRequest) => Promise<unknown>][])('%s', async (_label, send) => {
    await send({ url: 'https://api.example.test/v1/x', method: 'POST', headers: { 'x-api-key': 'k' }, body: '{}', clientOptions: allowed });
    expect(seen).toHaveLength(1);
  });
});

describe('a request built by hand with such an option is refused', () => {
  const HAND_BUILT: [string, (clientOptions: Record<string, unknown>) => unknown][] = [
    ['text', (clientOptions) => new TextRequest({ model: 'm', clientOptions })],
    ['embeddings', (clientOptions) => new EmbeddingsRequest({ model: 'm', providerKey: 'openai', inputs: ['x'], clientOptions })],
    ['images', (clientOptions) => new ImagesRequest({ model: 'm', providerKey: 'openai', prompt: 'x', clientOptions } as never)],
    ['moderation', (clientOptions) => new ModerationRequest({ model: 'm', providerKey: 'openai', inputs: ['x'], clientOptions } as never)],
    ['audio', (clientOptions) => new TextToSpeechRequest({ model: 'm', providerKey: 'openai', input: 'x', clientOptions } as never)],
    ['files', (clientOptions) => new ListFilesRequest({ providerKey: 'openai', clientOptions } as never)],
    ['batch', (clientOptions) => new ListBatchesRequest({ providerKey: 'openai', clientOptions } as never)],
    ['fim', (clientOptions) => new FimRequest({ model: 'm', providerKey: 'mistral', prompt: 'x', clientOptions } as never)],
  ];
  it.each(HAND_BUILT)('%s', (_label, build) => {
    expect(refusal(() => build({ body: 'x' }))).toEqual(REFUSAL);
  });
});

describe('the default transports refuse such an option on their own', () => {
  const request = (clientOptions: Record<string, unknown>): HttpRequest => ({ url: 'https://api.example.test/v1/x', method: 'POST', headers: { 'x-api-key': 'k' }, body: '{}', clientOptions });
  it.each([
    ['fetchTransport', (r: HttpRequest) => fetchTransport(r)],
    ['fetchStreamTransport', (r: HttpRequest) => fetchStreamTransport(r)],
    ['fetchBinaryTransport', (r: HttpRequest) => fetchBinaryTransport(r)],
  ] as const)('%s', async (_label, send) => {
    for (const options of [{ body: 'x' }, { headers: { 'x-api-key': 'other' } }, { dispatcher: {} }, { method: 'GET' }]) {
      expect(await asyncRefusal(() => send(request(options)))).toEqual(REFUSAL);
    }
    expect(seen).toEqual([]);
  });
});

describe('what fetch receives is only what this package built', () => {
  it('with the allowed options set, auth and anthropic-beta are the configured ones, and fetch gets no other init key', async () => {
    const caller = new AbortController();
    await Prism.text().using('anthropic', 'm', { apiKey: 'k', betaFeatures: 'beta-1' }).withPrompt('p')
      .withClientOptions({ timeout: 5, signal: caller.signal }).asText();
    expect(seen).toHaveLength(1);
    expect(seen[0]!.headers['x-api-key']).toBe('k');
    expect(seen[0]!.headers['anthropic-beta']).toBe('beta-1');
    expect(seen[0]!.keys).toEqual(['body', 'headers', 'method', 'redirect', 'signal']);
    expect(seen[0]!.method).toBe('POST');
  });
});

describe('an option set to undefined, or a null signal, counts as not given', () => {
  it.each([
    ['signal', { signal: undefined }],
    ['signal, beside a timeout', { timeout: 5, signal: undefined }],
    ['a null signal', { signal: null }],
    ['all three', { timeout: undefined, read_timeout: undefined, signal: undefined }],
  ])('%s: the request is sent', async (_label, options) => {
    await Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions(options).asText();
    expect(seen).toHaveLength(1);
  });
});

describe('a transport of the app\'s own adds a header', () => {
  it('binaryTransport: it reaches the request', async () => {
    const answer = new Response(new Uint8Array([1, 2, 3]), { status: 200, headers: { 'content-type': 'audio/mpeg' } });
    const headers: (string | null)[] = [];
    vi.stubGlobal('fetch', vi.fn((_url: string, init: RequestInit) => { headers.push(new Headers(init.headers).get('x-app')); return Promise.resolve(answer); }));
    const binaryTransport: HttpBinaryTransport = (request) => fetchBinaryTransport({ ...request, headers: { ...request.headers, 'x-app': 'one' } });
    await Prism.audio().using('openai', 'tts', { apiKey: 'k', binaryTransport }).withInput('hello').withVoice('alloy').asAudio();
    expect(headers).toEqual(['one']);
  });
});

describe('every built-request refusal still fires with client options set', () => {
  const options = (): Record<string, unknown> => ({ timeout: 5, read_timeout: 5, signal: new AbortController().signal });
  const BAD = 'not json';
  const cases: [string, string, () => Promise<unknown>][] = [
    ['an invisible tool name', 'invalid_tool_name', () => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withClientOptions(options()).withPrompt('p').withTools([new Tool().as('​').for('d').using(() => 'r')]).asText()],
    ['a result answering no call', 'unresolved_tool_result', () => Prism.text().using('openai', 'm', { apiKey: 'k' }).withClientOptions(options()).withMessages([new UserMessage('q'), new ToolResultMessage([new ToolResult('a', 'f', {}, 'r')]), new UserMessage('e')]).asText()],
    ['an unanswered malformed call', 'malformed_tool_call_arguments', () => Prism.text().using('mistral', 'm', { apiKey: 'k' }).withClientOptions(options()).withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('abcDEF123', 'f', BAD)]), new UserMessage('e')]).asText()],
    ['two calls with one id', 'duplicate_tool_call_id', () => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withClientOptions(options()).withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('t', 'f', {}), new ToolCall('t', 'f', {})]), new ToolResultMessage([new ToolResult('t', 'f', {}, 'r')]), new UserMessage('e')]).asText()],
    ['a value that cannot be encoded', 'canonical_json_unencodable', () => Prism.text().using('openai', 'm', { apiKey: 'k' }).withClientOptions(options()).withPrompt('p').withProviderOptions({ metadata: { a: undefined } } as never).asText()],
    ['structured: a result answering no call', 'unresolved_tool_result', () => Prism.structured().using('anthropic', 'm', { apiKey: 'k' }).withClientOptions(options()).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages([new UserMessage('q'), new ToolResultMessage([new ToolResult('a', 'f', {}, 'r')]), new UserMessage('e')]).asStructured()],
    ['stream: a result answering no call', 'unresolved_tool_result', async () => {
      for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withClientOptions(options()).withMessages([new UserMessage('q'), new ToolResultMessage([new ToolResult('a', 'f', {}, 'r')]), new UserMessage('e')]).asStream() as AsyncIterable<StreamEvent>) void event;
    }],
  ];
  it.each(cases)('%s', async (_label, code, act) => {
    expect((await asyncRefusal(act))?.code).toBe(code);
    expect(seen).toEqual([]);
  });
});

describe('each allowed option still takes effect', () => {
  it('timeout: the request is cut off at its deadline', async () => {
    vi.useFakeTimers();
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => { init.signal?.addEventListener('abort', () => reject(init.signal?.reason)); })));
    const result = Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions({ timeout: 2 }).asText();
    const failure = expect(result).rejects.toMatchObject({ name: 'TimeoutError' });
    await vi.advanceTimersByTimeAsync(2_000);
    await failure;
  });

  it('read_timeout: a stream whose body stalls is cut off at its idle limit', async () => {
    vi.useFakeTimers();
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new ReadableStream<Uint8Array>(), { status: 200, headers: { 'content-type': 'text/event-stream' } })));
    const events: string[] = [];
    const run = (async () => {
      try {
        for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions({ read_timeout: 2 }).asStream() as AsyncIterable<StreamEvent>) events.push(String(event.toObject().type));
      } catch (error) {
        events.push(`threw:${(error as Error).name}`);
      }
    })();
    await vi.advanceTimersByTimeAsync(2_000);
    await run;
    expect(events.join(' ')).toMatch(/TimeoutError|error/);
  });

  it('signal: a caller abort cancels the request', async () => {
    const caller = new AbortController();
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => { init.signal?.addEventListener('abort', () => reject(init.signal?.reason)); })));
    const result = Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions({ signal: caller.signal }).asText();
    const failure = expect(result).rejects.toBe('caller cancellation');
    caller.abort('caller cancellation');
    await failure;
  });

  it('signal with timeout: the combined signal still enforces the deadline', async () => {
    vi.useFakeTimers();
    const caller = new AbortController();
    vi.stubGlobal('fetch', vi.fn(async (_url: string, init: RequestInit) => new Promise<Response>((_resolve, reject) => { init.signal?.addEventListener('abort', () => reject(init.signal?.reason)); })));
    const result = Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions({ signal: caller.signal, timeout: 2 }).asText();
    const failure = expect(result).rejects.toMatchObject({ name: 'TimeoutError' });
    await vi.advanceTimersByTimeAsync(2_000);
    await failure;
    expect(caller.signal.aborted).toBe(false);
  });

  it.each([
    ['timeout', { timeout: -1 }],
    ['timeout', { timeout: Number.NaN }],
    ['timeout', { timeout: true }],
    ['read_timeout', { read_timeout: -1 }],
    ['read_timeout', { read_timeout: Number.POSITIVE_INFINITY }],
    ['read_timeout', { read_timeout: '5' }],
  ] as const)('%s must be finite non-negative seconds: %o is refused', (_key, options) => {
    expect(() => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withPrompt('p').withClientOptions(options as Record<string, unknown>))
      .toThrow(new RangeError('Timeout must be finite nonnegative seconds.'));
  });
});
