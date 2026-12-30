import { execFile } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import { createServer } from 'node:http';
import type * as Http from 'node:http';
import type * as Https from 'node:https';
import { createRequire, syncBuiltinESMExports } from 'node:module';
import * as net from 'node:net';
import type { AddressInfo } from 'node:net';
import { Readable } from 'node:stream';
import * as tls from 'node:tls';
import { promisify } from 'node:util';
import * as zlib from 'node:zlib';
import { brotliCompressSync, deflateRawSync, deflateSync, gzipSync } from 'node:zlib';
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import { Image } from '../src/index.js';
import type { PublicFetchOptions } from '../src/index.js';
import { requestPublicUrl } from '../src/internal/public-request.js';
import { LocalInternet } from './support/local-internet.js';

// Where the requests of a guarded media fetch really go. Real sockets and real
// TLS on this machine; the address of each connection is noted as it is opened.
const http = createRequire(import.meta.url)('node:http') as { Agent: typeof Http.Agent; globalAgent: Http.Agent; request: typeof Http.request };
const https = createRequire(import.meta.url)('node:https') as { Agent: typeof Https.Agent; globalAgent: Https.Agent; request: typeof Https.request };
let internet: LocalInternet;
beforeAll(async () => { internet = await LocalInternet.start(); });
beforeEach(() => { internet.forget(); });
afterEach(() => { vi.unstubAllGlobals(); });
afterAll(async () => { await internet.stop(); });

const answers = (table: Record<string, readonly string[]>): PublicFetchOptions => ({ resolver: { resolve: (host) => table[host] ?? [] } });
const text = (image: Image): string => new TextDecoder().decode(image.rawContent() ?? undefined);
const failure = async (attempt: Promise<unknown>): Promise<Error & { code?: string; cause?: Error & { code?: string } }> =>
  await attempt.then(() => { throw new Error('It did not fail.'); }, (error: unknown) => error as Error & { code?: string; cause?: Error & { code?: string } });
const settled = async (): Promise<void> => {
  await vi.waitFor(() => {
    expect(internet.open).toBe(0);
    // Each end closes on its own, one a moment after the other.
    expect(internet.sockets.filter((socket) => !socket.destroyed)).toHaveLength(0);
  });
};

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

  it('is judged here with the real client: a fetch that is no mock is never asked, redirect included', async () => {
    const asked: string[] = [];
    vi.stubGlobal('fetch', (url: string) => { asked.push(url); return Promise.resolve(new Response('other')); });
    expect(vi.isMockFunction(globalThis.fetch)).toBe(false);
    internet.respond = (_request, response, at) => { if (at === 0) response.writeHead(302, { location: 'http://other.test/b.png' }).end(); else response.end('the image'); };
    const image = await Image.fromUrl('http://public.test/a.png').fetchPublic(answers({ 'public.test': ['93.184.216.34'], 'other.test': ['8.8.8.8'] }));
    expect(asked).toEqual([]);
    expect(text(image)).toBe('the image');
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }, { host: '8.8.8.8', port: 80 }]);
    expect(internet.arrivals.map(({ url, headers }) => [headers.host, url])).toEqual([['public.test', '/a.png'], ['other.test', '/b.png']]);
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

  const lead = (host: string, port: number, secure: boolean, done: () => void): net.Socket => (secure ? tls.connect({ host, port }, done) : net.connect({ host, port }, done));
  class PlainByName extends http.Agent { override createConnection = (options: object, done: () => void): net.Socket => lead((options as { servername: string }).servername, 80, false, done); }
  class SecureByName extends https.Agent { override createConnection = (options: object, done: () => void): net.Socket => lead((options as { servername: string }).servername, 443, true, done); }
  class PlainByProxy extends http.Agent { override createConnection = (_options: object, done: () => void): net.Socket => lead('proxy.test', 3128, false, done); }
  class SecureByProxy extends https.Agent { override createConnection = (_options: object, done: () => void): net.Socket => lead('proxy.test', 3128, true, done); }
  class PlainWithArguments extends http.Agent { constructor(options: { must: { have: string } }) { super(); options.must.have.trim(); } }
  class SecureWithArguments extends https.Agent { constructor(options: { must: { have: string } }) { super(); options.must.have.trim(); } }
  const must = { must: { have: 'this' } };
  it.each([
    ['connects by name', () => new PlainByName(), () => new SecureByName()],
    ['connects to a proxy', () => new PlainByProxy(), () => new SecureByProxy()],
    ['cannot be made without arguments', () => new PlainWithArguments(must), () => new SecureWithArguments(must)],
  ])('does not use a global agent of the application whose class %s', async (_what, plain, secure) => {
    const [plainAgent, secureAgent] = [http.globalAgent, https.globalAgent];
    // Good for the proxy too, so that a request led there would really arrive.
    internet.certify(['public.test', 'proxy.test']);
    http.globalAgent = plain();
    https.globalAgent = secure();
    try {
      for (const scheme of ['http', 'https']) expect(text(await Image.fromUrl(`${scheme}://public.test/x`).fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toBe('image');
    } finally {
      http.globalAgent = plainAgent;
      https.globalAgent = secureAgent;
    }
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }, { host: '93.184.216.34', port: 443 }]);
    await settled();
  });

  it('does not use an agent class or a request function the application has put in place of Node\'s', async () => {
    const [plain, secure] = [{ ...http }, { ...https }];
    internet.certify(['public.test']);
    let asked = 0;
    const other = ((): never => { asked += 1; throw new Error('Not this one.'); }) as unknown;
    Object.assign(http, { Agent: PlainByName, request: other });
    Object.assign(https, { Agent: SecureByName, request: other });
    syncBuiltinESMExports();
    try {
      for (const scheme of ['http', 'https']) expect(text(await Image.fromUrl(`${scheme}://public.test/x`).fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toBe('image');
    } finally {
      Object.assign(http, { Agent: plain.Agent, request: plain.request });
      Object.assign(https, { Agent: secure.Agent, request: secure.request });
      syncBuiltinESMExports();
    }
    expect(asked).toBe(0);
    expect(internet.contacts.map(({ host }) => host)).toEqual(['93.184.216.34', '93.184.216.34']);
  });

  it('refuses port 0, in the url and in a redirect', async () => {
    const both = answers({ 'public.test': ['93.184.216.34'] });
    for (const url of ['http://public.test:0/x', 'https://public.test:0/x']) expect(await failure(Image.fromUrl(url).fetchPublic(both))).toMatchObject({ name: 'TypeError', message: 'fetch failed', cause: { message: 'bad port' } });
    expect(internet.contacts).toEqual([]);
    internet.respond = (_request, response) => { response.writeHead(302, { location: 'http://public.test:0/y' }).end(); };
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic(both))).toMatchObject({ message: 'fetch failed', cause: { message: 'bad port' } });
    expect(internet.contacts).toHaveLength(1);
  });

  it.each([[[]], [['public.test']], [['93.184.216.34', '']]])('sends nothing when it is given %j to connect to', async (addresses) => {
    expect((await failure(requestPublicUrl('http://public.test/x', addresses, new AbortController().signal))).message).toBe('fetch failed');
    expect(internet.contacts).toEqual([]);
  });

  it('refuses a url with a user name before it connects', async () => {
    expect(await failure(Image.fromUrl('http://dummy-user:dummy-pass@public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toMatchObject({ code: 'unfetchable_media' });
    expect(internet.contacts).toEqual([]);
  });

  /** The package loaded anew, without the setup file's stand-in. */
  const loadedAnew = async (): Promise<typeof Image> => {
    vi.doUnmock('../src/internal/public-request.js');
    vi.resetModules();

    return (await import('../src/index.js')).Image;
  };
  const getBuiltinModule = process.getBuiltinModule;
  afterEach(() => { process.getBuiltinModule = getBuiltinModule; });

  it.each(['node:http', 'node:https', 'node:stream', 'node:zlib'])('is refused, and not sent another way, where %s is missing', async (missing) => {
    process.getBuiltinModule = ((id: string) => (id === missing ? undefined : getBuiltinModule(id))) as typeof getBuiltinModule;
    const error = await failure((await loadedAnew()).fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })));
    expect(error).toMatchObject({ code: 'unfetchable_media', message: 'Could not fetch the media payload: this runtime cannot connect to a given address.' });
    expect(internet.contacts).toEqual([]);
  });

  it('is sent the same way where the runtime cannot be asked for a module by name', async () => {
    process.getBuiltinModule = undefined as unknown as typeof getBuiltinModule;
    expect(text(await (await loadedAnew()).fromUrl('http://public.test/x').fetchPublic(answers({ 'public.test': ['93.184.216.34'] })))).toBe('image');
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }]);
  });

  it.each(['imported right after the package', 'run in the tick in which its import resolves'])('has taken Node\'s client before code %s', async (when) => {
    // The built package in plain Node: the test runner pauses between two modules, and a late look would go unseen.
    const built = new URL('../dist/index.js', import.meta.url).href;
    const patch = `
      for (const name of ['node:http', 'node:https']) {
        const module = process.getBuiltinModule(name);
        module.request = () => { console.log('another request'); throw new Error('Not this one.'); };
        module.Agent = class { constructor() { console.log('another agent'); } };
      }
      process.getBuiltinModule('node:module').syncBuiltinESMExports();`;
    const start = when.startsWith('imported')
      ? `import { Image } from '${built}'; import 'data:text/javascript;base64,${Buffer.from(patch).toString('base64')}';`
      : `const { Image } = await import('${built}').then((module) => { ${patch} return module; });`;
    const { stdout } = await promisify(execFile)(process.execPath, ['--input-type=module', '--eval', `${start}
      process.getBuiltinModule('node:net').Socket.prototype.connect = function (...args) {
        console.log((Array.isArray(args[0]) ? args[0][0] : args[0]).host);
        setImmediate(() => this.destroy(new Error('No connection in this test.')));
        return this;
      };
      for (const scheme of ['http', 'https']) {
        await Image.fromUrl(scheme + '://public.test/x').fetchPublic({ resolver: { resolve: () => ['93.184.216.34'] } }).catch(() => undefined);
      }`], { windowsHide: true });
    expect(stdout.trim().split('\n')).toEqual(['93.184.216.34', '93.184.216.34']);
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
  // Where Node has it.
  const zstd = (body: Buffer): [string, Buffer][] => (typeof zlib.zstdCompressSync === 'function' ? [['zstd', zlib.zstdCompressSync(body)]] : []);
  const noise = randomBytes(400_000);
  const vast = Buffer.alloc(100_000_000);
  // What the streams between the connection and the reader may hold unread.
  const BUFFERED = 65_536;
  /** Notes every stream that unpacks a body, and how many bytes came out of it. */
  const unpacking = (onBytes: () => void = () => undefined): { made: Map<Readable, number>; stop: () => void } => {
    const made = new Map<Readable, number>();
    const prototype = Readable.prototype as unknown as { push: (this: Readable, chunk: unknown, encoding?: BufferEncoding) => boolean };
    const push = prototype.push;
    prototype.push = function (this: Readable, chunk: unknown, encoding?: BufferEncoding): boolean {
      if (chunk instanceof Uint8Array && /^(Gunzip|Inflate|InflateRaw|BrotliDecompress|ZstdDecompress)$/.test(this.constructor.name)) {
        made.set(this, (made.get(this) ?? 0) + chunk.byteLength);
        onBytes();
      }

      return push.call(this, chunk, encoding);
    };

    return { made, stop: () => { prototype.push = push; } };
  };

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

  it.each([
    ['101 with an upgrade', 'HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n\r\nrest'],
    ['101 without an upgrade', 'HTTP/1.1 101 Switching Protocols\r\n\r\nrest'],
    ['no HTTP at all', 'nothing of the kind\r\n\r\n'],
  ])('an answer that cannot be taken ends the call at once: %s', async (_what, answer) => {
    internet.respond = (request) => { request.socket.write(answer); };
    const began = Date.now();
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, timeout: 0 }))).toMatchObject({ name: 'TypeError', message: 'fetch failed', cause: expect.any(Error) as Error });
    expect(Date.now() - began).toBeLessThan(5000);
    await settled();
  });

  it('goes past informational answers to the real one', async () => {
    internet.respond = (_request, response) => {
      response.writeContinue();
      response.writeEarlyHints({ link: '</style.css>; rel=preload' });
      response.writeProcessing();
      response.end('image');
    };
    expect(text(await Image.fromUrl('http://public.test/x').fetchPublic(resolved))).toBe('image');
    await settled();
  });

  it('informational answers without end do not outlast the time limit', async () => {
    internet.respond = (request) => {
      const timer = setInterval(() => { request.socket.write('HTTP/1.1 103 Early Hints\r\nLink: </a>\r\n\r\n'); }, 10);
      request.socket.once('close', () => { clearInterval(timer); });
    };
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, timeout: 0.4 }))).toMatchObject({ name: 'TimeoutError' });
    await settled();
  });

  it('the time limit covers a server that accepts the connection and never answers the TLS handshake', async () => {
    internet.behaviour = () => 'raw';
    const began = Date.now();
    expect(await failure(Image.fromUrl('https://public.test/x').fetchPublic({ ...answers({ 'public.test': ['93.184.216.34', '8.8.8.8'] }), timeout: 0.6 }))).toMatchObject({ name: 'TimeoutError' });
    expect(Date.now() - began).toBeLessThan(5000);
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 443 }]);
    await settled();
  });

  it('without a time limit, a silent connection ends after 300 seconds, in the TLS handshake too', async () => {
    internet.behaviour = () => 'raw';
    for (const scheme of ['http', 'https']) {
      internet.sockets.length = 0;
      const attempt = failure(Image.fromUrl(`${scheme}://public.test/x`).fetchPublic({ ...resolved, timeout: 0 }));
      await vi.waitFor(() => { expect(internet.sockets[0]?.timeout).toBe(300_000); });
      internet.sockets[0]!.emit('timeout');
      expect(await attempt).toMatchObject({ name: 'TypeError', message: 'fetch failed', cause: { message: 'The connection was silent for too long.' } });
      await settled();
    }
  });

  it('the time limit covers all addresses together, and an address given twice is only another try', async () => {
    internet.behaviour = () => 'silent';
    const began = Date.now();
    const same = Array.from({ length: 8 }, () => '93.184.216.34');
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...answers({ 'public.test': same }), timeout: 0.7 }))).toMatchObject({ name: 'TimeoutError' });
    expect(Date.now() - began).toBeLessThan(5000);
    expect(internet.contacts.length).toBeGreaterThan(1);
    expect(internet.contacts.length).toBeLessThan(5);
    await settled();
  });

  it('very many addresses stay inside the time limit', async () => {
    internet.behaviour = () => 'refuses';
    const warned: string[] = [];
    const onWarning = (warning: Error): void => { warned.push(warning.name); };
    process.on('warning', onWarning);
    const many = Array.from({ length: 200_000 }, (_, at) => `93.${at >> 16}.${(at >> 8) & 255}.${at & 255}`);
    const began = Date.now();
    try {
      expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...answers({ 'public.test': many }), timeout: 1 }))).toMatchObject({ name: 'TimeoutError' });
      expect(Date.now() - began).toBeLessThan(5000);
      const tried = internet.contacts.length;
      expect(tried).toBeLessThan(many.length);
      await settled();
      expect(internet.contacts).toHaveLength(tried);
      expect(warned).toEqual([]);
    } finally {
      process.off('warning', onWarning);
    }
  });

  it.each(['refuses', 'silent'] as const)('an abort between two addresses leaves the next one alone: the first %s', async (first) => {
    const controller = new AbortController();
    const reason = new Error('no longer wanted');
    internet.behaviour = () => {
      if (first === 'silent') setTimeout(() => { controller.abort(reason); }, 20);
      // As late as it can be: while the refused connection is being given up.
      else queueMicrotask(() => { internet.sockets[0]!.prependOnceListener('error', () => { controller.abort(reason); }); });

      return first;
    };
    expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...answers({ 'public.test': ['93.184.216.34', '8.8.8.8'] }), signal: controller.signal }))).toBe(reason);
    await settled();
    expect(internet.contacts).toEqual([{ host: '93.184.216.34', port: 80 }]);
  });

  it.each([
    ['gzip', gzipSync(noise)], ['deflate', deflateSync(noise)], ['deflate', deflateRawSync(noise)], ['br', brotliCompressSync(noise)], ...zstd(noise),
    ['gzip, br', brotliCompressSync(gzipSync(noise))],
  ])('an abort in the middle of a body sent as %s closes everything', async (coding, sent) => {
    const controller = new AbortController();
    const reason = new Error('no longer wanted');
    let aborting = false;
    const { made, stop } = unpacking(() => {
      if (!aborting) setTimeout(() => { controller.abort(reason); }, 5);
      aborting = true;
    });
    try {
      internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding }).write(sent.subarray(0, sent.length >> 1)); };
      expect(await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, signal: controller.signal }))).toBe(reason);
      await settled();
      expect(made.size).toBeGreaterThan(0);
      await vi.waitFor(() => { expect([...made.keys()].filter((stream) => !stream.destroyed)).toHaveLength(0); });
    } finally {
      stop();
    }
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

  it.each([
    ['ends too early', { 'content-length': '100' }, 'part'],
    ['is not what its coding says', { 'content-encoding': 'gzip' }, 'not packed'],
    ['is not what its coding says', { 'content-encoding': 'deflate' }, 'not packed'],
  ])('a body that %s fails as fetch does', async (_what, headers, body) => {
    internet.respond = (request, response) => { response.writeHead(200, headers as Record<string, string>).write(body, () => setTimeout(() => request.socket.destroy(), 20)); };
    const error = await failure(Image.fromUrl('http://public.test/x').fetchPublic(resolved));
    expect(error).toMatchObject({ name: 'TypeError', message: 'terminated', cause: expect.any(Error) as Error });
    expect(error.cause!.message).not.toBe('');
    await settled();
  });

  it.each([
    ['deflate', deflateSync(png), true], ['deflate', deflateRawSync(png), true], ['br', brotliCompressSync(png), true], ['gzip', gzipSync(png), false],
  ])('extra bytes after a body sent as %s: at once, later, and one without an end', async (coding, sent, taken) => {
    internet.behaviour = () => 'raw';
    const head = `HTTP/1.1 200 OK\r\ncontent-encoding: ${coding}\r\ncontent-length: ${sent.length + 5}\r\n\r\n`;
    // One byte after a gzip body can be the start of the next part of it, so there the end is awaited.
    for (const way of taken ? ['at once', 'later', 'one byte, no end'] : ['at once', 'later']) {
      internet.serve = (socket) => {
        socket.write(head);
        if (way === 'later') { socket.write(sent); setTimeout(() => { socket.write('extra'); }, 40); }
        else socket.write(Buffer.concat([sent, Buffer.from(way === 'at once' ? 'extra' : 'x')]));
      };
      const attempt = Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, timeout: 0 });
      if (taken) expect(Buffer.from((await attempt).rawContent()!)).toEqual(png);
      else expect(await failure(attempt)).toMatchObject({ message: 'terminated', cause: { code: 'Z_DATA_ERROR' } });
      await settled();
    }
  });

  it.each([204, 205])('takes a %i answer as an empty body', async (status) => {
    internet.respond = (_request, response) => { response.writeHead(status).end(); };
    expect((await Image.fromUrl('http://public.test/x').fetchPublic(resolved)).rawContent()).toEqual(new Uint8Array(0));
  });

  it.each([
    ['gzip', gzipSync(png)], ['x-gzip', gzipSync(png)], ['deflate', deflateSync(png)], ['deflate', deflateRawSync(png)], ['br', brotliCompressSync(png)],
    ['gzip, br', brotliCompressSync(gzipSync(png))], ...zstd(png), [' GZIP ', gzipSync(png)], ['identity-like', png],
  ])('reads a body sent as %j as fetch does', async (coding, sent) => {
    internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding, 'content-type': 'image/png' }).end(sent); };
    const image = await Image.fromUrl('http://public.test/x').fetchPublic(resolved);
    const platform = Image.fromUrl('http://127.0.0.1:1234/x');
    await platform.fetch();
    // The `fetch` of Node 22 gives a zstd body as it came, although its zlib can unpack it.
    if (coding !== 'zstd' || !Buffer.from(platform.rawContent()!).equals(sent)) expect(Buffer.from(image.rawContent()!)).toEqual(Buffer.from(platform.rawContent()!));
    expect(Buffer.from(image.rawContent()!)).toEqual(png);
    expect(image.mimeType()).toBe('image/png');
  });

  it.each([['gzip', gzipSync(Buffer.alloc(5_000_000))], ['deflate', deflateSync(Buffer.alloc(5_000_000))], ['br', brotliCompressSync(Buffer.alloc(5_000_000))]])('the size limit counts what a body sent as %s unpacks to', async (coding, sent) => {
    expect(sent.length).toBeLessThan(100_000);
    internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding }).end(sent); };
    expect((await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, maxBytes: 100_000 }))).code).toBe('media_too_large');
    await settled();
  });

  it.each([
    ['gzip', gzipSync(vast)], ['deflate', deflateSync(vast)], ['deflate', deflateRawSync(vast)], ['br', brotliCompressSync(vast)], ...zstd(vast),
    ['gzip, gzip', gzipSync(gzipSync(vast))],
  ])('a small body sent as %s is unpacked no further than the size limit needs', async (coding, sent) => {
    expect(sent.length).toBeLessThan(200_000);
    const { made, stop } = unpacking();
    try {
      internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding }).end(sent); };
      expect((await failure(Image.fromUrl('http://public.test/x').fetchPublic({ ...resolved, maxBytes: 1_000_000 }))).code).toBe('media_too_large');
      await settled();
      expect(Math.max(...made.values())).toBeGreaterThan(1_000_000);
      for (const bytes of made.values()) expect(bytes).toBeLessThan(1_000_000 + BUFFERED);
      await vi.waitFor(() => { expect([...made.keys()].filter((stream) => !stream.destroyed)).toHaveLength(0); });
    } finally {
      stop();
    }
  });

  it.each([
    ['gzip', gzipSync(vast)], ['deflate', deflateSync(vast)], ['deflate', deflateRawSync(vast)], ['br', brotliCompressSync(vast)], ...zstd(vast),
  ])('a body sent as %s is unpacked only as fast as it is read, and an abort reaches the reader', async (coding, sent) => {
    const { made, stop } = unpacking();
    const controller = new AbortController();
    const reason = new Error('no longer wanted');
    try {
      internet.respond = (_request, response) => { response.writeHead(200, { 'content-encoding': coding }).write(sent); };
      const reader = (await requestPublicUrl('http://public.test/x', ['93.184.216.34'], controller.signal)).body!.getReader();
      const first = (await reader.read()).value!.byteLength;
      await new Promise((resolve) => setTimeout(resolve, 150));
      for (const bytes of made.values()) expect(bytes).toBeLessThan(first + 3 * BUFFERED);
      controller.abort(reason);
      expect(await failure((async () => { while (!(await reader.read()).done); })())).toBe(reason);
      await settled();
    } finally {
      stop();
    }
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
