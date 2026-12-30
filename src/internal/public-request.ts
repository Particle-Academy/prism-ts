import type { Agent as NodeAgent, IncomingMessage, RequestOptions, request as nodeRequest } from 'node:http';
import { isIP } from 'node:net';
import { Transform, pipeline } from 'node:stream';
import type { Readable } from 'node:stream';
import * as zlib from 'node:zlib';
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

/**
 * Node's own client, taken when this module is loaded: what the app puts in its
 * place on the `node:http` module object later does not apply here. Null where
 * the runtime has none.
 */
interface Client { request: typeof nodeRequest; Agent: typeof NodeAgent }
const taken = async (load: () => Promise<Client>): Promise<Client | null> => {
  try {
    const { request, Agent } = await load();

    return { request, Agent };
  } catch {
    return null;
  }
};
const HTTP = taken(() => import('node:http'));
const HTTPS = taken(() => import('node:https') as Promise<Client>);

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
  const client = await (secure ? HTTPS : HTTP);
  // Never through `fetch` instead: it would look the name up again.
  if (client === null) throw PrismError.unfetchableMedia('this runtime cannot connect to a given address');
  signal.throwIfAborted();

  const options: RequestOptions & { servername: string } = {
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
      return answer(await send(client, { ...options, host: address }, last ? CONNECT_MS : NEXT_ADDRESS_MS), signal);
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
function send(client: Client, options: RequestOptions, patience: number): Promise<IncomingMessage> {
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

function answer(incoming: IncomingMessage, signal: AbortSignal): PublicResponse {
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
    const decoders = decodersOf(headers.get('content-encoding'));
    // A failure of one stream reaches the reader through the last one, and ending one ends them all.
    if (decoders.length > 0) pipeline([incoming, ...decoders], () => undefined);
    return { ...found, body: bodyOf(incoming, decoders.at(-1) ?? incoming, signal) };
  } catch (error) {
    incoming.destroy();
    throw error;
  }
}

/** What `last` gives, read only as far as it is asked for. The connection is closed as soon as the body ends, fails or is cancelled. */
function bodyOf(incoming: IncomingMessage, last: Readable, signal: AbortSignal): ReadableStream<Uint8Array<ArrayBuffer>> {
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
function decodersOf(encoding: string | null): Transform[] {
  const codings = (encoding ?? '').toLowerCase().split(',').map((coding) => coding.trim()).filter((coding) => coding !== '');
  if (codings.length > MAX_CODINGS) throw new Error('too many content codings');
  const decoders: Transform[] = [];
  for (const coding of codings.reverse()) {
    // Flushed as `fetch` does it: a body cut off inside a coding gives what was read of it.
    if (coding === 'gzip' || coding === 'x-gzip') decoders.push(zlib.createGunzip(SYNC));
    else if (coding === 'deflate') decoders.push(new Inflate());
    else if (coding === 'br') decoders.push(zlib.createBrotliDecompress({ flush: zlib.constants.BROTLI_OPERATION_FLUSH, finishFlush: zlib.constants.BROTLI_OPERATION_FLUSH }));
    // Not in every Node 22.
    else if (coding === 'zstd' && typeof zlib.createZstdDecompress === 'function') decoders.push(zlib.createZstdDecompress({ flush: zlib.constants.ZSTD_e_continue, finishFlush: zlib.constants.ZSTD_e_end }));
    else return [];
  }

  return decoders;
}

const SYNC = { flush: zlib.constants.Z_SYNC_FLUSH, finishFlush: zlib.constants.Z_SYNC_FLUSH };

/** `deflate`, which servers send with the zlib header and without it. The first byte tells which. What comes after its end is ignored. */
class Inflate extends Transform {
  #inner: Transform | null = null;

  override _transform(chunk: Buffer, _encoding: BufferEncoding, done: () => void): void {
    if (this.#inner === null) {
      if (chunk.length === 0) return done();
      this.#inner = (chunk[0]! & 0x0f) === 8 ? zlib.createInflate(SYNC) : zlib.createInflateRaw(SYNC);
      this.#inner.on('data', (data: Buffer) => { if (!this.push(data)) this.#inner!.pause(); });
      // Here, not in _flush(): the packed data can end before the body does, and a write after that is never answered.
      this.#inner.once('end', () => this.push(null));
      this.#inner.on('error', (error) => this.destroy(error));
    }
    this.#inner.write(chunk, () => done());
  }

  override _read(size: number): void {
    this.#inner?.resume();
    super._read(size);
  }

  override _flush(done: () => void): void {
    if (this.#inner === null || this.#inner.readableEnded) return done();
    this.#inner.once('end', () => done());
    this.#inner.end();
  }

  override _destroy(error: Error | null, done: (error: Error | null) => void): void {
    this.#inner?.destroy();
    done(error);
  }
}
