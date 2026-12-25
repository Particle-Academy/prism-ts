import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';
import { inspect } from 'node:util';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { Anthropic, Document, Image, Mistral, OpenAI, Prism, PrismError, ToolCall, UserMessage, fetchBinaryTransport, fetchStreamTransport, fetchTransport, registerProvider } from '../src/index.js';

// A key or another setting that a header cannot carry is refused before the
// request is sent, and no error holds it, nor arguments that cannot be read.
//
// Every value is a dummy. Assertions read only the headers received, the
// request count, the error's code and everything the error prints.

const DUMMY = 'dummy-part-one';
let received: Headers[] = [];
beforeEach(() => {
  received = [];
  // The platform's own Request, so a value it refuses is refused as in use.
  vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
    received.push(new Request(url, init).headers);
    return new Response(JSON.stringify({ id: 'r', model: 'm', type: 'message', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], data: [{ embedding: [1], index: 0 }], usage: { input_tokens: 1, output_tokens: 1, prompt_tokens: 1, completion_tokens: 1, total_tokens: 1 } }), { status: 200, headers: { 'content-type': 'application/json' } });
  }));
});
afterEach(() => { vi.unstubAllGlobals(); });

/** The error of a call, and whether anything it prints, its causes included, holds the dummy. */
async function failure(act: () => unknown): Promise<{ code: string; holdsValue: boolean; message: string } | null> {
  try {
    await act();
    return null;
  } catch (error) {
    const printed = `${inspect(error, { depth: 10, showHidden: true })} ${String((error as Error).stack)} ${inspect((error as Error).cause)} ${JSON.stringify(error)} ${String(error)}`;
    return { code: error instanceof PrismError ? error.code : `raw:${(error as Error).name}`, holdsValue: printed.includes('dummy-'), message: (error as Error).message };
  }
}

const REST = "contains a character that can't be sent in a request header. The request was not sent.";
const SETTINGS = [
  { provider: 'openai', setting: 'apiKey', says: 'OpenAI API key', header: 'authorization', sent: `Bearer ${DUMMY}`, config: {} },
  { provider: 'openai', setting: 'organization', says: 'OpenAI organization', header: 'openai-organization', sent: DUMMY, config: { apiKey: 'k' } },
  { provider: 'openai', setting: 'project', says: 'OpenAI project', header: 'openai-project', sent: DUMMY, config: { apiKey: 'k' } },
  { provider: 'mistral', setting: 'apiKey', says: 'Mistral API key', header: 'authorization', sent: `Bearer ${DUMMY}`, config: {} },
  { provider: 'anthropic', setting: 'apiKey', says: 'Anthropic API key', header: 'x-api-key', sent: DUMMY, config: {} },
  { provider: 'anthropic', setting: 'betaFeatures', says: 'Anthropic beta features', header: 'anthropic-beta', sent: DUMMY, config: { apiKey: 'k' } },
  { provider: 'anthropic', setting: 'apiVersion', says: 'Anthropic API version', header: 'anthropic-version', sent: DUMMY, config: { apiKey: 'k' } },
] as const;
const text = (one: { provider: string; setting: string; config: object }, value: string): Promise<unknown> => Prism.text().using(one.provider, 'm', { ...one.config, [one.setting]: value }).withPrompt('q').asText();

describe.each(SETTINGS)('$provider, $setting', (one) => {
  it('a line break inside it: refused before sending, naming the setting, never the value', async () => {
    // Control: the same setting without the line break is sent.
    await text(one, DUMMY);
    expect(received.map((headers) => headers.get(one.header))).toEqual([one.sent]);

    const error = await failure(() => text(one, `${DUMMY}\ndummy-part-two`));
    expect(error).toEqual({ code: 'invalid_request_header', holdsValue: false, message: `The ${one.says} ${REST}` });
    expect(received).toHaveLength(1);
  });

  it('space, tab, CR and LF around it are not sent', async () => {
    await text(one, `\r\n \t${DUMMY}\t \r\n`);
    expect(received.map((headers) => headers.get(one.header))).toEqual([one.sent]);
  });
});

const [KEY] = SETTINGS;

it.each([['CR', '\r'], ['NUL', '\0'], ['U+0001', '\u0001'], ['U+001F', '\u001F'], ['DEL', '\u007F'], ['U+0100', '\u0100'], ['an emoji', '\u{1F600}'], ['a lone surrogate', '\uD800'], ['VT, at the end', '\u000B', ''], ['FF, at the end', '\f', '']])('%s in a key is refused, and the error does not hold the key', async (_label, character, after = 'x') => {
  expect(await failure(() => text(KEY, `${DUMMY}${character}${after}`))).toMatchObject({ code: 'invalid_request_header', holdsValue: false });
  expect(received).toHaveLength(0);
  await text(KEY, DUMMY);
  expect(received).toHaveLength(1);
});

it.each([['tab', '\t'], ['space', ' '], ['a tilde', '~'], ['U+0080', '\u0080'], ['U+009F', '\u009F'], ['U+00A0', '\u00A0'], ['an accented letter', '\u00E9'], ['U+00FF', '\u00FF']])('%s inside a key is sent as given', async (_label, character) => {
  expect(await failure(() => text(KEY, `${DUMMY}${character}x`))).toBeNull();
  expect(received.map((headers) => headers.get('authorization'))).toEqual([`Bearer ${DUMMY}${character}x`]);
});

it.each(SETTINGS)('$provider, $setting: U+0080 to U+00FF go out over the real fetch as one byte each, at both ends too', async (one) => {
  vi.unstubAllGlobals();
  // Node reads a header one character per byte.
  const values: unknown[] = [];
  const server = createServer((request, response) => {
    values.push(request.headers[one.header]);
    response.setHeader('content-type', 'application/json');
    response.end(JSON.stringify({ id: 'r', model: 'm', type: 'message', role: 'assistant', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { input_tokens: 1, output_tokens: 1, prompt_tokens: 1, completion_tokens: 1, total_tokens: 1 } }));
  });
  await new Promise<void>((done) => { server.listen(0, '127.0.0.1', done); });
  try {
    const all = String.fromCharCode(...Array.from({ length: 128 }, (_, at) => 0x80 + at));
    const url = `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1`;
    for (const value of [`${DUMMY}${all}x`, `\u00A0${DUMMY}\u00A0`]) {
      const Provider = { openai: OpenAI, mistral: Mistral, anthropic: Anthropic }[one.provider];
      registerProvider('local', () => new Provider({ ...one.config, [one.setting]: value, url }), { replace: true });
      expect(await failure(() => Prism.text().using('local', 'm').withPrompt('q').asText())).toBeNull();
      expect(values.pop()).toBe(one.sent.replace(DUMMY, value));
    }
  } finally {
    await new Promise((done) => { server.close(done); server.closeAllConnections(); });
  }
});

describe.each(SETTINGS.filter((one) => one.setting === 'apiKey'))('$provider', (one) => {
  it.each([['a space', ' '], ['space, tab, CR and LF', ' \t\r\n']])('a key of nothing but %s is refused before sending', async (_label, key) => {
    // Control: a key is sent.
    await text(one, DUMMY);
    expect(await failure(() => text(one, key))).toEqual({ code: 'invalid_request_header', holdsValue: false, message: `The ${one.says} is empty after white space was cut. The request was not sent.` });
    expect(received.map((headers) => headers.get(one.header))).toEqual([one.sent]);
  });

  it('an empty key is no key: the request is sent without its header', async () => {
    await text(one, '');
    expect(received.map((headers) => headers.get(one.header))).toEqual([null]);
  });
});

it('the setting is checked on every request, not when the provider is made', async () => {
  const provider = new OpenAI({ apiKey: DUMMY });
  const name = 'checked-each-time';
  registerProvider(name, () => provider);
  await Prism.text().using(name, 'm').withPrompt('q').asText();
  (provider as { apiKey: string }).apiKey = `${DUMMY}\ndummy-part-two`;
  expect(await failure(() => Prism.text().using(name, 'm').withPrompt('q').asText())).toMatchObject({ code: 'invalid_request_header', holdsValue: false });
  expect(received).toHaveLength(1);
});

const bad = { apiKey: `${DUMMY}\ndummy-part-two` };
it.each([
  ['stream', async (config: Record<string, string>) => { for await (const _event of Prism.text().using('openai', 'm', config).withPrompt('q').asStream()) { /* read to the end */ } }],
  ['chat completions', (config: Record<string, string>) => Prism.text().using('openai', 'm', { ...config, apiFormat: 'chat_completions' }).withPrompt('q').asText()],
  ['embeddings', (config: Record<string, string>) => Prism.embeddings().using('openai', 'm', config).fromInput('q').asEmbeddings()],
  ['speech', (config: Record<string, string>) => Prism.audio().using('openai', 'm', config).withInput('q').withVoice('v').asAudio()],
] as [string, (config: Record<string, string>) => Promise<unknown>][])('%s: a key with a line break is refused before sending, and is not in the error', async (_label, send) => {
  await failure(() => send({ apiKey: DUMMY }));
  expect(received.map((headers) => headers.get('authorization'))).toEqual([`Bearer ${DUMMY}`]);
  expect(await failure(() => send(bad))).toMatchObject({ code: 'invalid_request_header', holdsValue: false });
  expect(received).toHaveLength(1);
});

describe.each([['fetchTransport', fetchTransport], ['fetchStreamTransport', fetchStreamTransport], ['fetchBinaryTransport', fetchBinaryTransport]] as const)('%s, with a header the app adds', (_label, transport) => {
  const send = (headers: Record<string, string>): Promise<unknown> => transport({ url: 'https://llm.example.test/v1', method: 'POST', headers, body: '{}', clientOptions: {} });

  it('a value with a line break is refused, naming the header, never the value', async () => {
    await send({ 'X-Gateway-Key': `${DUMMY}\n` });
    expect(received.map((headers) => headers.get('x-gateway-key'))).toEqual([DUMMY]);

    const error = await failure(() => send({ 'X-Gateway-Key': `${DUMMY}\ndummy-part-two` }));
    expect(error).toEqual({ code: 'invalid_request_header', holdsValue: false, message: `The X-Gateway-Key header ${REST}` });
    expect(received).toHaveLength(1);
  });

  it('an accented letter, U+00A0 at the end and a control character that the platform\'s Headers accept are passed on to fetch as given', async () => {
    const value = `${DUMMY}\u0001\u00E9\u00A0`;
    await send({ 'X-Gateway-Key': value });
    expect(received.map((headers) => headers.get('x-gateway-key'))).toEqual([value]);
  });

  it.each([['CR', '\r'], ['NUL', '\0'], ['U+0100', '\u0100']])('%s in a value is refused, never repeating the value', async (_name, character) => {
    await send({ 'X-Gateway-Key': DUMMY });
    expect(await failure(() => send({ 'X-Gateway-Key': `${DUMMY}${character}x` }))).toMatchObject({ code: 'invalid_request_header', holdsValue: false });
    expect(received).toHaveLength(1);
  });

  it('a name that is no header name is refused, and not repeated', async () => {
    await send({ 'X-Gateway-Key': 'k' });
    expect(await failure(() => send({ [`${DUMMY}\n`]: 'k' }))).toEqual({ code: 'invalid_request_header', holdsValue: false, message: `A request header ${REST}` });
    expect(received).toHaveLength(1);
  });
});

describe('a media url that fetch cannot send is not in the error', () => {
  const USERINFO = 'Could not fetch the media payload: its url carries userinfo (a user name or password before the host), which fetch cannot send.';
  const publicHost = { resolve: () => Promise.resolve(['93.184.216.34']) };
  const ways: [string, (image: Image) => Promise<unknown>][] = [['fetch()', (image) => image.fetch()], ['fetchPublic()', (image) => image.fetchPublic({ resolver: publicHost })]];

  it.each(ways)('%s: a url with a user name and password', async (_label, get) => {
    await get(Image.fromUrl('https://media.example.test/a.png'));
    expect(received).toHaveLength(1);
    expect(await failure(() => get(Image.fromUrl('https://dummy-user:dummy-pass@media.example.test/a.png?sig=dummy-sig')))).toEqual({ code: 'unfetchable_media', holdsValue: false, message: USERINFO });
    expect(await failure(() => get(Image.fromUrl('https://dummy-user@media.example.test/a.png')))).toEqual({ code: 'unfetchable_media', holdsValue: false, message: USERINFO });
    expect(received).toHaveLength(1);
  });

  it('fetch(): a url that is not absolute', async () => {
    await Image.fromUrl('https://media.example.test/a.png').fetch();
    expect(await failure(() => Image.fromUrl('/a.png?sig=dummy-sig').fetch())).toEqual({ code: 'unfetchable_media', holdsValue: false, message: 'Could not fetch the media payload: its url is not an absolute url.' });
    expect(received).toHaveLength(1);
  });

  it('fetch(), with the real fetch and a local server: a url with a user name and password sends nothing', async () => {
    vi.unstubAllGlobals();
    let requests = 0;
    const server = createServer((_request, response) => { requests += 1; response.end('x'); });
    await new Promise<void>((done) => { server.listen(0, '127.0.0.1', done); });
    try {
      const at = `127.0.0.1:${(server.address() as AddressInfo).port}/a.png`;
      await Image.fromUrl(`http://${at}`).fetch();
      expect(requests).toBe(1);

      const error: unknown = await Image.fromUrl(`http://dummy-user:dummy-pass@${at}`).fetch().then(() => null, (thrown: unknown) => thrown);
      expect((error as PrismError).code).toBe('unfetchable_media');
      expect((error as Error).cause).toBeUndefined();
      for (const key of Reflect.ownKeys(error as object)) expect(inspect((error as Record<PropertyKey, unknown>)[key], { depth: 10, showHidden: true })).not.toMatch(/dummy-(user|pass)/);
      expect(requests).toBe(1);
    } finally {
      await new Promise((done) => { server.close(done); server.closeAllConnections(); });
    }
  });

  it('fetch(), with the real fetch and a local server: a redirect to something that is no url', async () => {
    vi.unstubAllGlobals();
    const server = createServer((request, response) => {
      if (request.url!.startsWith('/a.png')) response.writeHead(302, { location: 'http://[dummy-location' });
      response.end('x');
    });
    await new Promise<void>((done) => { server.listen(0, '127.0.0.1', done); });
    try {
      const origin = `http://127.0.0.1:${(server.address() as AddressInfo).port}`;
      expect(await failure(() => Image.fromUrl(`${origin}/b.png?sig=dummy-sig`).fetch())).toBeNull();
      expect(await failure(() => Image.fromUrl(`${origin}/a.png?sig=dummy-sig`).fetch())).toEqual({ code: 'redirect_refused', holdsValue: false, message: 'The media URL redirected to an invalid URL.' });
    } finally {
      await new Promise((done) => { server.close(done); server.closeAllConnections(); });
    }
  });

  it.each([
    ['a scheme that is not http or https', (at: string) => `ftp://${at}/dummy-path/a.png?sig=dummy-sig`, 0],
    ['a redirect to a scheme that is not http or https', (at: string) => `http://${at}/a.png?sig=dummy-sig`, 1],
  ] as const)('fetch(), with the real fetch and a local server: %s', async (_label, url, reached) => {
    vi.unstubAllGlobals();
    let requests = 0;
    const server = createServer((request, response) => {
      requests += 1;
      if (request.url!.startsWith('/a.png')) response.writeHead(302, { location: 'ftp://dummy-location.example.test/x' });
      response.end('x');
    });
    await new Promise<void>((done) => { server.listen(0, '127.0.0.1', done); });
    try {
      const at = `127.0.0.1:${(server.address() as AddressInfo).port}`;
      expect(await failure(() => Image.fromUrl(`http://${at}/b.png?sig=dummy-sig`).fetch())).toBeNull();
      const error = await failure(() => Image.fromUrl(url(at)).fetch());
      expect(error?.holdsValue).toBe(false);
      expect(requests).toBe(1 + reached);
    } finally {
      await new Promise((done) => { server.close(done); server.closeAllConnections(); });
    }
  });

  // The url asked for is on a host and a path that no text may hold.
  it.each([
    ['fetch(): a status', false, () => new Response('x', { status: 403 }), 'unfetchable_media', 'Could not fetch the media payload: the server responded 403.'],
    ['fetchPublic(): a status', true, () => new Response('x', { status: 403 }), 'unfetchable_media', 'Could not fetch the media payload: the server responded 403.'],
    ['fetchPublic(): a redirect to a refused destination', true, () => new Response(null, { status: 302, headers: { location: 'http://10.0.0.1/dummy-path' } }), 'redirect_refused', 'The media URL redirected to a refused destination.'],
    ['fetchPublic(): a redirect to something that is no url', true, () => new Response(null, { status: 302, headers: { location: 'http://[dummy-path' } }), 'redirect_refused', 'The media URL redirected to an invalid URL.'],
    ['fetchPublic(): too many redirects', true, () => new Response(null, { status: 302, headers: { location: '/dummy-path' } }), 'too_many_redirects', 'The media URL redirected more than 2 times.'],
    ['fetchPublic(): too large, as declared', true, () => new Response('x', { headers: { 'content-length': '9' } }), 'media_too_large', 'The media response declares 9 bytes, over the 2-byte cap.'],
    ['fetchPublic(): too large, as sent', true, () => new Response('xxxx'), 'media_too_large', 'The media response sent more than the 2-byte cap.'],
  ] as const)('the text names neither host nor path: %s', async (_name, guarded, answer, code, message) => {
    let reply: () => Response = () => new Response('x');
    vi.stubGlobal('fetch', vi.fn(() => Promise.resolve(reply())));
    const get = (): Promise<unknown> => {
      const image = Image.fromUrl('https://dummy-host.example.test/dummy-path?sig=dummy-sig');
      return guarded ? image.fetchPublic({ resolver: publicHost, maxRedirects: 2, maxBytes: 2 }) : image.fetch();
    };
    expect(await failure(get)).toBeNull();
    reply = answer;
    expect(await failure(get)).toEqual({ code, holdsValue: false, message });
  });

  it('fetchPublic(): a redirect to a url with a user name and password', async () => {
    let target = 'https://media.example.test/b.png';
    const asked: string[] = [];
    vi.stubGlobal('fetch', vi.fn(async (url: string, init: RequestInit) => {
      asked.push(new Request(url, init).url);
      return url.endsWith('/a.png') ? new Response(null, { status: 302, headers: { location: target } }) : new Response('x', { status: 200 });
    }));
    const get = (): Promise<unknown> => Image.fromUrl('https://media.example.test/a.png').fetchPublic({ resolver: publicHost });
    await get();
    expect(asked).toEqual(['https://media.example.test/a.png', 'https://media.example.test/b.png']);

    target = 'https://dummy-user:dummy-pass@media.example.test/b.png';
    expect(await failure(get)).toEqual({ code: 'redirect_refused', holdsValue: false, message: 'The media URL redirected to a refused destination.' });
    expect(asked).toHaveLength(3);
  });
});

describe('arguments and documents that cannot be read are not in the error', () => {
  it.each([
    ['text that is not JSON', 'dummy-part-one'],
    ['text cut off inside an object', '{"q": dummy-part-one'],
    ['text with a control character that is not JSON', '{"q":"\n","a":dummy-part-one}'],
  ] as [string, never][])('%s', async (_label, args) => {
    const error = await failure(() => new ToolCall('call_1', 'lookup', args).parsedArguments());
    expect(error).toMatchObject({ code: 'malformed_tool_call_arguments', holdsValue: false });
  });

  it('a text document that is not UTF-8', async () => {
    const bytes = new Uint8Array([...new TextEncoder().encode(DUMMY), 0xff]);
    const error = await failure(() => Prism.text().using('anthropic', 'm', { apiKey: 'k' }).withMessages([new UserMessage('q', [Document.fromRawContent(bytes, 'text/plain')])]).asText());
    expect(error).toMatchObject({ code: 'unsupported_media', holdsValue: false });
  });
});
