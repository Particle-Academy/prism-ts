import type * as Http from 'node:http';
import type * as Https from 'node:https';
import { isIP } from 'node:net';
import type * as Stream from 'node:stream';
import type * as Zlib from 'node:zlib';
import { PrismError } from '../errors.js';

/** What the guarded media fetch reads of an answer: the same members as on a `Response`. */
export type PublicResponse = Pick<Response, 'status' | 'ok' | 'headers' | 'body'>;

/** How long one address may take to accept a connection when there is another one to try: Node's own default. */
const NEXT_ADDRESS_MS = 250;
/** How long the last address may take to accept a connection. */
const CONNECT_MS = 10_000;
/** How long a connection may stay silent. The request deadline is usually shorter. */
const SILENCE_MS = 300_000;

/**
 * The ports `fetch` refuses, because other protocols listen there: https://fetch.spec.whatwg.org/#port-blocking
 * And port 0, which no server has and which Node's client takes for no port given.
 */
const REFUSED_PORTS: ReadonlySet<string> = new Set([
  0, 1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119,
  123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989,
  990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080,
].map(String));

interface Client { request: typeof Http.request; Agent: typeof Http.Agent }
interface NodeModules {
  http: Client;
  https: Client;
  stream: Pick<typeof Stream, 'Transform' | 'pipeline'>;
  zlib: typeof Zlib;
}

/** Copies: what the app puts on these modules later does not apply here. */
function copied(http: typeof Http, https: typeof Https, stream: typeof Stream, zlib: typeof Zlib): NodeModules {
  return {
    http: { request: http.request, Agent: http.Agent },
    https: { request: https.request as Client['request'], Agent: https.Agent },
    stream: { Transform: stream.Transform, pipeline: stream.pipeline },
    zlib,
  };
}

const NAMES = ['node:http', 'node:https', 'node:stream', 'node:zlib'] as const;

/**
 * The modules of Node that send a request and read its answer, or null where the
 * runtime has none. Taken at once, while this module loads, so nothing of the
 * app runs in between. Asked for by name and not imported: a runtime or a bundle
 * without them still loads this package.
 */
function nodeModules(): NodeModules | null | Promise<NodeModules | null> {
  const { process } = globalThis as { process?: { getBuiltinModule?: (id: string) => object | undefined } };
  if (typeof process?.getBuiltinModule === 'function') {
    const [http, https, stream, zlib] = NAMES.map((id) => process.getBuiltinModule!(id));

    return http && https && stream && zlib ? copied(http as typeof Http, https as typeof Https, stream as typeof Stream, zlib as typeof Zlib) : null;
  }

  // Before Node 22.3. A little later than the above, which cannot be helped there. The names are not written into the
  // import, so that no bundler has to find these modules.
  return Promise.all(NAMES.map(async (id): Promise<unknown> => await import(/* webpackIgnore: true */ /* @vite-ignore */ id)))
    .then((modules) => copied(...modules as [typeof Http, typeof Https, typeof Stream, typeof Zlib]), () => null);
}
const NODE = nodeModules();

/** More codings than this in one answer are refused. */
const MAX_CODINGS = 5;

/**
 * One GET request that connects only to `addresses`, the addresses the host of
 * `url` was checked for. Redirects are handed back, not followed.
 *
 * Every connection is opened to an address, never to the name, so nothing here
 * looks the name up. The name is still what the `Host` header holds and what
 * the certificate is checked for. Each request has an agent and a connection of
 * its own and uses no proxy: a proxy would look the name up itself.
 *
 * It fails as `fetch` does, the body included: a `TypeError` with the reason as its cause.
 */
export async function requestPublicUrl(url: string, addresses: readonly string[], signal: AbortSignal): Promise<PublicResponse> {
  signal.throwIfAborted();
  const target = new URL(url);
  if (target.username !== '' || target.password !== '') throw failed(new Error('the url carries userinfo'));
  if (REFUSED_PORTS.has(target.port)) throw failed(new Error('bad port'));
  if (addresses.length === 0 || addresses.some((address) => isIP(address) === 0)) throw failed(new Error('no address to connect to'));

  const secure = target.protocol === 'https:';
  const node = await NODE;
  // Never through `fetch` instead: it would look the name up again.
  if (node === null) throw PrismError.unfetchableMedia('this runtime cannot connect to a given address');
  signal.throwIfAborted();

  const options: Http.RequestOptions & { servername: string } = {
    port: target.port === '' ? (secure ? 443 : 80) : Number(target.port),
    path: `${target.pathname}${target.search}`,
    method: 'GET',
    // The name the certificate is checked for. A url that holds an address has none, and is checked for that address.
    servername: isIP(target.hostname.replace(/^\[|\]$/g, '')) === 0 ? target.hostname.replace(/\.$/, '') : '',
    headers: {
      host: target.host,
      accept: '*/*',
      'accept-language': '*',
      'sec-fetch-mode': 'cors',
      'user-agent': 'node',
      'accept-encoding': secure ? 'br, gzip, deflate' : 'gzip, deflate',
    },
    signal,
  };

  let failure: unknown;
  for (const [at, address] of addresses.entries()) {
    const last = at === addresses.length - 1;
    try {
      return answer(await send(secure ? node.https : node.http, { ...options, host: address }, last ? CONNECT_MS : NEXT_ADDRESS_MS), signal, node);
    } catch (error) {
      signal.throwIfAborted();
      if (!(error instanceof NotConnected)) throw failed(error);
      failure = error.cause;
    }
  }
  throw failed(failure);
}

/** The address did not accept a connection, so nothing was sent to it. */
class NotConnected extends Error {}

function failed(cause: unknown): TypeError {
  return new TypeError('fetch failed', { cause });
}

/**
 * Settles whatever happens. A request ends with `response`, with `error`, or
 * with neither (an answer that switches protocols), and always with `close`.
 */
function send(client: Client, options: Http.RequestOptions, patience: number): Promise<Http.IncomingMessage> {
  return new Promise((resolve, reject) => {
    let connected = false;
    // Node's own agent, new for this request: with `agent: false` the class of the app's global agent would make the
    // connection, and an open connection of a shared agent can lead somewhere else.
    const agent = new client.Agent({ keepAlive: false });
    const sent = client.request({ ...options, agent });
    const timer = setTimeout(() => sent.destroy(new Error('The connection timed out.')), patience);
    const reached = (): void => {
      connected = true;
      clearTimeout(timer);
    };
    // The listener stays: an error after the answer has begun reaches the body, and must not end the process here.
    sent.on('error', (error) => {
      clearTimeout(timer);
      reject(connected ? error : new NotConnected('', { cause: error }));
    });
    sent.once('socket', (socket) => {
      if (socket.connecting) socket.once('connect', reached);
      else reached();
    });
    sent.setTimeout(SILENCE_MS, () => sent.destroy(new Error('The connection was silent for too long.')));
    sent.once('response', (response) => {
      reached();
      resolve(response);
    });
    sent.once('close', () => {
      clearTimeout(timer);
      agent.destroy();
      reject(new Error('The connection closed without an answer.'));
    });
    sent.end();
  });
}

function answer(incoming: Http.IncomingMessage, signal: AbortSignal, node: NodeModules): PublicResponse {
  const status = incoming.statusCode ?? 0;
  const headers = new Headers();
  try {
    if (status < 200) throw new Error('not a final answer');
    for (let at = 0; at + 1 < incoming.rawHeaders.length; at += 2) headers.append(incoming.rawHeaders[at]!, incoming.rawHeaders[at + 1]!);
    const found = { status, ok: status >= 200 && status < 300, headers };
    if (status === 204 || status === 205 || status === 304) {
      incoming.destroy();
      return { ...found, body: null };
    }
    const decoders = decodersOf(headers.get('content-encoding'), node);
    // A failure of one stream reaches the reader through the last one, and ending one ends them all.
    if (decoders.length > 0) node.stream.pipeline([incoming, ...decoders], () => undefined);
    return { ...found, body: bodyOf(incoming, decoders.at(-1) ?? incoming, signal) };
  } catch (error) {
    incoming.destroy();
    throw error;
  }
}

/** What `last` gives, read only as far as it is asked for. The connection is closed as soon as the body ends, fails or is cancelled. */
function bodyOf(incoming: Http.IncomingMessage, last: Stream.Readable, signal: AbortSignal): ReadableStream<Uint8Array<ArrayBuffer>> {
  // An error nobody is reading for must not end the process.
  for (const stream of new Set([incoming, last])) stream.on('error', () => undefined);
  const chunks = last[Symbol.asyncIterator]() as AsyncIterator<Uint8Array<ArrayBuffer>>;
  const close = (): void => {
    incoming.destroy();
    last.destroy();
  };

  return new ReadableStream({
    async pull(controller) {
      try {
        const { done, value } = await chunks.next();
        if (done !== true) return controller.enqueue(new Uint8Array(value));
        close();
        controller.close();
      } catch (error) {
        close();
        controller.error(signal.aborted ? signal.reason : new TypeError('terminated', { cause: error }));
      }
    },
    cancel: close,
  }, { highWaterMark: 0 });
}

/** What undoes the codings of a body, the last one first. A body with a coding this does not know is given as it came. */
function decodersOf(encoding: string | null, { stream, zlib }: NodeModules): Stream.Transform[] {
  const codings = (encoding ?? '').toLowerCase().split(',').map((coding) => coding.trim()).filter((coding) => coding !== '');
  if (codings.length > MAX_CODINGS) throw new Error('too many content codings');
  const sync = { flush: zlib.constants.Z_SYNC_FLUSH, finishFlush: zlib.constants.Z_SYNC_FLUSH };
  const decoders: Stream.Transform[] = [];
  for (const coding of codings.reverse()) {
    // Flushed as `fetch` does it: a body cut off inside a coding gives what was read of it.
    if (coding === 'gzip' || coding === 'x-gzip') decoders.push(zlib.createGunzip(sync));
    else if (coding === 'deflate') decoders.push(inflate(stream, (first) => ((first & 0x0f) === 8 ? zlib.createInflate(sync) : zlib.createInflateRaw(sync))));
    else if (coding === 'br') decoders.push(zlib.createBrotliDecompress({ flush: zlib.constants.BROTLI_OPERATION_FLUSH, finishFlush: zlib.constants.BROTLI_OPERATION_FLUSH }));
    // Not in every Node 22.
    else if (coding === 'zstd' && typeof zlib.createZstdDecompress === 'function') decoders.push(zlib.createZstdDecompress({ flush: zlib.constants.ZSTD_e_continue, finishFlush: zlib.constants.ZSTD_e_end }));
    else return [];
  }

  return decoders;
}

/** `deflate`, which servers send with the zlib header and without it. The first byte tells which. What comes after its end is ignored. */
function inflate({ Transform }: NodeModules['stream'], create: (first: number) => Stream.Transform): Stream.Transform {
  let inner: Stream.Transform | null = null;

  return new Transform({
    transform(chunk: Buffer, _encoding, done) {
      if (inner === null) {
        if (chunk.length === 0) return done();
        inner = create(chunk[0]!);
        inner.on('data', (data: Buffer) => { if (!this.push(data)) inner!.pause(); });
        // Here, not in flush(): the packed data can end before the body does, and a write after that is never answered.
        inner.once('end', () => this.push(null));
        inner.on('error', (error) => this.destroy(error));
      }
      inner.write(chunk, () => done());
    },
    read(size) {
      inner?.resume();
      Transform.prototype._read.call(this, size);
    },
    flush(done) {
      if (inner === null || inner.readableEnded) return done();
      inner.once('end', () => done());
      inner.end();
    },
    destroy(error, done) {
      inner?.destroy();
      done(error);
    },
  });
}
