import { createServer } from 'node:http';
import type * as Http from 'node:http';
import { createRequire } from 'node:module';
import type { AddressInfo } from 'node:net';
import { brotliCompressSync, deflateRawSync, deflateSync, gzipSync } from 'node:zlib';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { Image } from '../src/index.js';
import type { PublicFetchOptions } from '../src/index.js';
import { requestPublicUrl } from '../src/internal/public-request.js';
import { LocalInternet } from './support/local-internet.js';

// Where the requests of a guarded media fetch really go. Real sockets and real
// TLS on this machine; the address of each connection is noted as it is opened.
const http = createRequire(import.meta.url)('node:http') as { Agent: typeof Http.Agent; globalAgent: Http.Agent };
let internet: LocalInternet;
beforeAll(async () => { internet = await LocalInternet.start(); });
beforeEach(() => { internet.forget(); });
afterEach(() => { vi.unstubAllGlobals(); vi.doUnmock('node:http'); });
afterAll(async () => { await internet.stop(); });

const answers = (table: Record<string, readonly string[]>): PublicFetchOptions => ({ resolver: { resolve: (host) => table[host] ?? [] } });
const text = (image: Image): string => new TextDecoder().decode(image.rawContent() ?? undefined);
const failure = async (attempt: Promise<unknown>): Promise<Error & { code?: string; cause?: Error & { code?: string } }> =>
  await attempt.then(() => { throw new Error('It did not fail.'); }, (error: unknown) => error as Error & { code?: string; cause?: Error & { code?: string } });
const settled = async (): Promise<void> => { await vi.waitFor(() => { expect(internet.open).toBe(0); }); };

describe('a guarded media fetch connects to the checked addresses only', () => {
  it('looks a name up once and connects to that answer', async () => {
    const resolve = vi.fn().mockReturnValueOnce(['93.184.216.34']).mockReturnValue(['10.0.0.5']);
    const image = await Image.fromUrl('http://public.test:8080/a.png?b=c#d').fetchPublic({ resolver: { resolve } });
    expect(text(image)).toBe('image');
    expect(resolve.mock.calls).toEqual([['public.test']]);
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 8080 }]);
    expect(internet.arrivals).toMatchObject([{ url: '/a.png?b=c', headers: { host: 'public.test:8080' } }]);
  });

  it('checks and connects anew for every redirect', async () => {
    const resolve = vi.fn().mockReturnValueOnce(['93.184.216.34']).mockReturnValueOnce(['151.101.1.1']).mockReturnValue(['10.0.0.5']);
    internet.respond = (_request, response, at) => {
      response.writeHead(302, { location: at === 0 ? '/second' : 'http://other.test/third' }).end();
    };
    expect((await failure(Image.fromUrl('http://public.test/first').fetchPublic({ resolver: { resolve } }))).code).toBe('redirect_refused');
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }, { host: '151.101.1.1', port: 80 }]);
    expect(internet.arrivals.map(({ url }) => url)).toEqual(['/first', '/second']);
  });

  it('does not follow a list the resolver changes after it was checked', async () => {
    const list = ['93.184.216.34'];
    const attempt = Image.fromUrl('http://public.test/x').fetchPublic({ resolver: { resolve: () => { void Promise.resolve().then(() => Promise.resolve()).then(() => { list[0] = '10.0.0.5'; }); return list; } } });
    await attempt;
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }]);
  });

  it.each([
    ['http://93.184.216.34/x', '93.184.216.34', 80, '93.184.216.34'],
    ['http://1572395042/x', '93.184.216.34', 80, '93.184.216.34'],
    ['http://[2606:4700:4700::1111]/x', '2606:4700:4700::1111', 80, '[2606:4700:4700::1111]'],
    ['http://[2606:4700:4700:0:0:0:0:1111]:8080/x', '2606:4700:4700::1111', 8080, '[2606:4700:4700::1111]:8080'],
  ])('%s: connects to the address without a look-up', async (url, host, port, header) => {
    const resolve = vi.fn();
    await Image.fromUrl(url).fetchPublic({ resolver: { resolve } });
    expect(resolve).not.toHaveBeenCalled();
    expect(internet.contacts).toEqual([{ host, port }]);
    expect(internet.arrivals[0]!.headers.host).toBe(header);
  });

  it('goes on to the next checked address when one refuses the connection or stays silent', async () => {
    const addresses = ['93.184.216.34', '2606:4700:4700::1111', '151.101.1.1', '8.8.8.8'];
    internet.behaviour = (address) => (address === '93.184.216.34' ? 'refuses' : address.includes(':') ? 'silent' : 'accepts');
    expect(text(await Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': addresses })))).toBe('image');
    expect(internet.contacts.map(({ host }) => host)).toEqual(addresses.slice(0, 3));
    expect(internet.arrivals).toHaveLength(1);
  });

  it('sends nothing to another address once one has accepted the connection', async () => {
    internet.respond = (request) => { request.socket.destroy(); };
    const error = await failure(Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34', '8.8.8.8'] })));
    expect(error).toMatchObject({ name: 'TypeError', message: 'fetch failed', cause: { code: 'ECONNRESET' } });
    expect(internet.contacts).toHaveLength(1);
  });

  it('fails as fetch does when no address accepts the connection', async () => {
    internet.behaviour = () => 'refuses';
    const error = await failure(Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34', '8.8.8.8'] })));
    expect(error).toMatchObject({ name: 'TypeError', message: 'fetch failed', cause: { code: 'ECONNREFUSED' } });
    expect(internet.contacts).toHaveLength(2);
  });

  it('opens a new connection for each request', async () => {
    internet.respond = (_request, response) => { response.writeHead(200, { connection: 'keep-alive' }).end('image'); };
    for (const address of ['93.184.216.34', '8.8.8.8']) await Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': [address] }));
    expect(internet.contacts.map(({ host }) => host)).toEqual(['93.184.216.34', '8.8.8.8']);
    await settled();
  });

  it('does not use a fetch the application has set', async () => {
    let asked = 0;
    vi.stubGlobal('fetch', () => { asked += 1; return Promise.resolve(new Response('other')); });
    expect(text(await Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toBe('image');
    expect(asked).toBe(0);
  });

  it('does not use a proxy', async () => {
    let asked = 0;
    const proxy = createServer((_request, response) => { asked += 1; response.end('proxy'); });
    proxy.on('connect', (_request, socket) => { asked += 1; socket.destroy(); });
    await new Promise<void>((resolve) => { proxy.listen(0, '127.0.0.1', resolve); });
    const at = `http://127.0.0.1:${(proxy.address() as AddressInfo).port}`;
    const agent = http.globalAgent;
    const names = ['HTTP_PROXY', 'http_proxy', 'HTTPS_PROXY', 'https_proxy', 'ALL_PROXY'];
    for (const name of [...names, 'NODE_USE_ENV_PROXY']) vi.stubEnv(name, name === 'NODE_USE_ENV_PROXY' ? '1' : at);
    // How Node itself makes every request without an agent of its own use the proxy.
    http.globalAgent = new http.Agent({ proxyEnv: { HTTP_PROXY: at } } as Http.AgentOptions);
    try {
      expect(text(await Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toBe('image');
      expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }]);
      expect(asked).toBe(0);
    } finally {
      http.globalAgent = agent;
      vi.unstubAllEnvs();
      await new Promise((resolve) => proxy.close(resolve));
    }
  });

  it.each([[[]], [['public.test']], [['93.184.216.34', '']]])('sends nothing when it is given %j to connect to', async (addresses) => {
    expect((await failure(requestPublicUrl('http://public.test/x', addresses, new AbortController().signal))).message).toBe('fetch failed');
    expect(internet.contacts).toEqual([]);
  });

  it('refuses a url with a user name before it connects', async () => {
    expect(await failure(Image.fromUrl('http://dummy-user:dummy-pass@public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toMatchObject({ code: 'unfetchable_media' });
    expect(internet.contacts).toEqual([]);
  });

  it('is refused, and not sent another way, where Node\'s HTTP client is missing', async () => {
    vi.doMock('node:http', () => { throw new Error('No such module.'); });
    const error = await failure(Image.fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })));
    expect(error).toMatchObject({ code: 'unfetchable_media', message: 'Could not fetch the media payload: this runtime cannot connect to a given address.' });
    expect(internet.contacts).toEqual([]);
  });
});

describe('a guarded media fetch over TLS', () => {
  const resolved = answers({ 'public.test': ['93.184.216.34'], 'public.test.': ['93.184.216.34'], 'other.test': ['8.8.8.8'] });

  it.each([['https://public.test/x', 'public.test'], ['https://public.test./x', 'public.test.'], ['https://PUBLIC.test:8443/x', 'public.test:8443']])('%s: asks for the name, not for the address', async (url, host) => {
    internet.certify(['public.test']);
    expect(text(await Image.fromUrl(url).fetchPublic(resolved))).toBe('image');
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: url.includes('8443') ? 8443 : 443 }]);
    expect(internet.arrivals).toMatchObject([{ secure: true, servername: 'public.test', headers: { host } }]);
  });

  it.each([
    ['for another name', ['other.test'], []],
    ['for the address only', [], ['93.184.216.34']],
  ] as const)('refuses a certificate %s and sends no request', async (_which, names, addresses) => {
    internet.certify(names, addresses);
    const error = await failure(Image.fromUrl('https://public.test/x').fetchPublic(resolved));
    expect(error).toMatchObject({ message: 'fetch failed', cause: { code: 'ERR_TLS_CERT_ALTNAME_INVALID' } });
    expect(internet.arrivals).toEqual([]);
  });

  it('refuses a certificate nobody trusts and sends no request', async () => {
    internet.certify(['public.test'], [], false);
    expect(await failure(Image.fromUrl('https://public.test/x').fetchPublic(resolved))).toMatchObject({ message: 'fetch failed', cause: { code: 'DEPTH_ZERO_SELF_SIGNED_CERT' } });
    expect(internet.arrivals).toEqual([]);
  });

  it('checks the certificate of a url that holds an address for that address', async () => {
    internet.certify([], ['93.184.216.34', '2606:4700:4700::1111']);
    await Image.fromUrl('https://93.184.216.34/x').fetchPublic(resolved);
    await Image.fromUrl('https://[2606:4700:4700::1111]/x').fetchPublic(resolved);
    expect(internet.arrivals.map(({ servername }) => servername)).toEqual([false, false]);
    expect(await failure(Image.fromUrl('https://8.8.8.8/x').fetchPublic(resolved))).toMatchObject({ cause: { code: 'ERR_TLS_CERT_ALTNAME_INVALID' } });
    expect(internet.arrivals).toHaveLength(2);
  });

  it('follows a redirect to another host under that host\'s name', async () => {
    internet.certify(['public.test', 'other.test']);
    internet.respond = (_request, response, at) => { if (at === 0) response.writeHead(307, { location: 'https://other.test/y' }).end(); else response.end('image'); };
    await Image.fromUrl('https://public.test/x').fetchPublic(resolved);
    expect(internet.contacts.map(({ host }) => host)).toEqual(['93.184.216.34', '8.8.8.8']);
    expect(internet.arrivals.map(({ servername, headers }) => [servername, headers.host])).toEqual([['public.test', 'public.test'], ['other.test', 'other.test']]);
  });
});

describe('the limits of a guarded media fetch on a real connection', () => {
  const resolved = answers({ 'public.test': ['93.184.216.34'] });
  const png = Buffer.from('image '.repeat(5000));

  it.each([
    ['an address that stays silent', () => { internet.behaviour = () => 'silent'; }],
    ['a server that never answers', () => { internet.respond = () => undefined; }],
    ['a body that stops', () => { internet.respond = (_request, response) => { response.write('ima'); }; }],
    ['redirects that each take their time', () => { internet.respond = (_request, response) => { setTimeout(() => response.writeHead(302, { location: '/again' }).end(), 120); }; }],
  ] as const)('the time limit covers %s, and the connection is closed', async (_what, arrange) => {
    arrange();
    const began = Date.now();
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, timeout: 0.3 }))).toMatchObject({ name: 'TimeoutError' });
    expect(Date.now() - began).toBeLessThan(5000);
    await settled();
  });

  it('a caller\'s signal ends the request', async () => {
    const controller = new AbortController();
    const reason = new Error('no longer wanted');
    internet.respond = () => { controller.abort(reason); };
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, signal: controller.signal }))).toBe(reason);
    await settled();
  });

  it('stops an endless body at the size limit and closes the connection', async () => {
    internet.respond = (_request, response) => {
      const more = (): void => { while (!response.destroyed && response.write(Buffer.alloc(65536))); if (!response.destroyed) response.once('drain', more); };
      more();
    };
    expect((await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, maxBytes: 100_000 }))).code).toBe('media_too_large');
    await settled();
  });

  it('does not wait for the body of a redirect or of an error', async () => {
    internet.respond = (_request, response, at) => { response.writeHead(at === 0 ? 302 : 404, { location: '/next' }).write('endless'); };
    expect((await failure(Image.fromUrl('http://public.test/x').fetchPublic(resolved))).message).toBe('Could not fetch the media payload: the server responded 404.');
    await settled();
  });

  it('fails when the connection ends before the body does', async () => {
    internet.respond = (request, response) => { response.writeHead(200, { 'content-length': '100' }).write('part', () => request.socket.destroy()); };
    await failure(Image.fromUrl('http://public.test/x').fetchPublic(resolved));
    await settled();
  });

  it.each([204, 205])('takes a %i answer as an empty body', async (status) => {
    internet.respond = (_request, response) => { response.writeHead(status).end(); };
    expect((await Image.fromUrl('http://public.test/x').fetchPublic(resolved)).rawContent()).toEqual(new Uint8Array(0));
  });

  it.each([
    ['gzip', gzipSync(png)], ['x-gzip', gzipSync(png)], ['deflate', deflateSync(png)], ['deflate', deflateRawSync(png)], ['br', brotliCompressSync(png)],
    ['gzip, br', brotliCompressSync(gzipSync(png))], [' GZIP ', gzipSync(png)], ['identity-like', png],
  ])('reads a body sent as %j as fetch does', async (coding, sent) => {
    internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding, 'content-type': 'image/png' }).end(sent); };
    const image = await Image.fromUrl('http://public.test/x').fetchPublic(resolved);
    const platform = Image.fromUrl('http://127.0.0.1:1234/x');
    await platform.fetch();
    expect(Buffer.from(image.rawContent()!)).toEqual(Buffer.from(platform.rawContent()!));
    expect(Buffer.from(image.rawContent()!)).toEqual(png);
    expect(image.mimeType()).toBe('image/png');
  });

  it.each([['gzip', gzipSync(Buffer.alloc(5_000_000))], ['deflate', deflateSync(Buffer.alloc(5_000_000))], ['br', brotliCompressSync(Buffer.alloc(5_000_000))]])('the size limit counts what a body sent as %s unpacks to', async (coding, sent) => {
    expect(sent.length).toBeLessThan(100_000);
    internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding }).end(sent); };
    expect((await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, maxBytes: 100_000 }))).code).toBe('media_too_large');
    await settled();
  });

  it('fails on a body that is not what its coding says, and on too many codings', async () => {
    internet.respond = (_request, response, at) => { response.writeHead(200, { 'content-encoding': at === 0 ? 'gzip' : 'gzip,gzip,gzip,gzip,gzip,gzip' }).end('not packed'); };
    await failure(Image.fromUrl('http://public.test/x').fetchPublic(resolved));
    await failure(Image.fromUrl('http://public.test/x').fetchPublic(resolved));
    await settled();
  });

  it('refuses the ports fetch refuses, and no others', async () => {
    internet.behaviour = () => 'refuses';
    const refused = async (attempt: Promise<unknown>): Promise<boolean> => (await failure(attempt)).cause?.message === 'bad port';
    const differ: number[] = [];
    let ports = 0;
    // Where every refused port lies.
    const ranges = [[1, 1000], [1700, 1730], [2040, 2060], [3650, 3670], [4040, 4050], [4180, 4200], [5050, 5070], [5990, 6010], [6560, 6570], [6660, 6700], [10070, 10090]];
    for (const port of ranges.flatMap(([from = 0, to = 0]) => Array.from({ length: to - from + 1 }, (_, at) => from + at))) {
      const url = `http://93.184.216.34:${port}/x`;
      const ours = await refused(requestPublicUrl(url, ['93.184.216.34'], new AbortController().signal));
      const theirs = await refused(fetch(`http://127.0.0.1:${port}/x`));
      if (ours) ports += 1;
      if (ours !== theirs) differ.push(port);
    }
    expect(differ).toEqual([]);
    expect(ports).toBeGreaterThan(70);
  }, 60_000);

  it('sends the headers fetch sends', async () => {
    await Image.fromUrl('http://public.test/x').fetchPublic(resolved);
    await Image.fromUrl('http://127.0.0.1:1234/x').fetch();
    const [ours, theirs] = internet.arrivals.map(({ headers }) => Object.entries(headers).filter(([name]) => name !== 'host' && name !== 'connection').sort());
    expect(ours).toEqual(theirs);
  });
});
