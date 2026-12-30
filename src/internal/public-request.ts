import type { IncomingMessage, RequestOptions, request as nodeRequest } from 'node:http';
import { isIP } from 'node:net';
import { Readable, Transform, pipeline } from 'node:stream';
import { constants, createBrotliDecompress, createGunzip, createInflate, createInflateRaw } from 'node:zlib';
import { PrismError } from '../errors.js';

/** What the guarded media fetch reads of an answer: the same members as on a `Response`. */
export type PublicResponse = Pick<Response, 'status' | 'ok' | 'headers' | 'body'>;

/** How long one address may take to accept a connection when there is another one to try: Node's own default. */
const NEXT_ADDRESS_MS = 250;
/** How long the last address may take to accept a connection. */
const CONNECT_MS = 10_000;
/** How long a connection may stay silent. The request deadline is usually shorter. */
const SILENCE_MS = 300_000;

/** The ports `fetch` refuses, because other protocols listen there: https://fetch.spec.whatwg.org/#port-blocking */
const REFUSED_PORTS: ReadonlySet<string> = new Set([
  1, 7, 9, 11, 13, 15, 17, 19, 20, 21, 22, 23, 25, 37, 42, 43, 53, 69, 77, 79, 87, 95, 101, 102, 103, 104, 109, 110, 111, 113, 115, 117, 119,
  123, 135, 137, 139, 143, 161, 179, 389, 427, 465, 512, 513, 514, 515, 526, 530, 531, 532, 540, 548, 554, 556, 563, 587, 601, 636, 989,
  990, 993, 995, 1719, 1720, 1723, 2049, 3659, 4045, 4190, 5060, 5061, 6000, 6566, 6665, 6666, 6667, 6668, 6669, 6679, 6697, 10080,
].map(String));

/** More codings than this in one answer are refused. */
const MAX_CODINGS = 5;

/**
 * One GET request that connects only to `addresses`, the addresses the host of
 * `url` was checked for. Redirects are handed back, not followed.
 *
 * Every connection is opened to an address, never to the name, so nothing here
 * looks the name up. The name is still what the `Host` header holds and what
 * the certificate is checked for. Each request has a connection of its own and
 * uses no proxy: a proxy would look the name up itself.
 *
 * It fails as `fetch` does: a `TypeError` with the reason as its cause.
 */
export async function requestPublicUrl(url: string, addresses: readonly string[], signal: AbortSignal): Promise<PublicResponse> {
  signal.throwIfAborted();
  const target = new URL(url);
  if (target.username !== '' || target.password !== '') throw failed(new Error('the url carries userinfo'));
  if (REFUSED_PORTS.has(target.port)) throw failed(new Error('bad port'));
  if (addresses.length === 0 || addresses.some((address) => isIP(address) === 0)) throw failed(new Error('no address to connect to'));

  const secure = target.protocol === 'https:';
  let request: typeof nodeRequest;
  try {
    ({ request } = secure ? await import('node:https') : await import('node:http'));
  } catch {
    // Never through `fetch` instead: it would look the name up again.
    throw PrismError.unfetchableMedia('this runtime cannot connect to a given address');
  }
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
    // A new connection for this request alone. An agent's open connection can lead somewhere else.
    agent: false,
    signal,
  };

  let failure: unknown;
  for (const [at, address] of addresses.entries()) {
    const last = at === addresses.length - 1;
    try {
      return answer(await send(request, { ...options, host: address }, last ? CONNECT_MS : NEXT_ADDRESS_MS));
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

function send(request: typeof nodeRequest, options: RequestOptions, patience: number): Promise<IncomingMessage> {
  return new Promise((resolve, reject) => {
    let connected = false;
    const sent = request(options);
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
    sent.end();
  });
}

function answer(incoming: IncomingMessage): PublicResponse {
  const status = incoming.statusCode ?? 0;
  const headers = new Headers();
  try {
    for (let at = 0; at + 1 < incoming.rawHeaders.length; at += 2) headers.append(incoming.rawHeaders[at]!, incoming.rawHeaders[at + 1]!);
    const found = { status, ok: status >= 200 && status < 300, headers };
    if (status === 204 || status === 205 || status === 304) {
      incoming.destroy();
      return { ...found, body: null };
    }
    const decoders = decodersOf(headers.get('content-encoding'));
    // A failure of one stream reaches the reader through the last one, and cancelling the last one ends them all.
    const body = decoders.length === 0 ? incoming : pipeline([incoming, ...decoders], () => undefined) as unknown as Readable;
    return { ...found, body: Readable.toWeb(body) as unknown as ReadableStream<Uint8Array<ArrayBuffer>> };
  } catch (error) {
    incoming.destroy();
    throw error;
  }
}

/** What undoes the codings of a body, the last one first. A body with a coding this does not know is given as it came. */
function decodersOf(encoding: string | null): Transform[] {
  const codings = (encoding ?? '').toLowerCase().split(',').map((coding) => coding.trim()).filter((coding) => coding !== '');
  if (codings.length > MAX_CODINGS) throw new Error('too many content codings');
  const decoders: Transform[] = [];
  for (const coding of codings.reverse()) {
    // Flushed as `fetch` does it: a body cut off inside a coding gives what was read of it.
    if (coding === 'gzip' || coding === 'x-gzip') decoders.push(createGunzip({ flush: constants.Z_SYNC_FLUSH, finishFlush: constants.Z_SYNC_FLUSH }));
    else if (coding === 'deflate') decoders.push(new Inflate());
    else if (coding === 'br') decoders.push(createBrotliDecompress({ flush: constants.BROTLI_OPERATION_FLUSH, finishFlush: constants.BROTLI_OPERATION_FLUSH }));
    else return [];
  }

  return decoders;
}

/** `deflate`, which servers send with the zlib header and without it. The first byte tells which. */
class Inflate extends Transform {
  #inner: Transform | null = null;

  override _transform(chunk: Buffer, _encoding: BufferEncoding, done: () => void): void {
    if (this.#inner === null) {
      if (chunk.length === 0) return done();
      const flush = { flush: constants.Z_SYNC_FLUSH, finishFlush: constants.Z_SYNC_FLUSH };
      this.#inner = (chunk[0]! & 0x0f) === 8 ? createInflate(flush) : createInflateRaw(flush);
      this.#inner.on('data', (data: Buffer) => { if (!this.push(data)) this.#inner!.pause(); });
      this.#inner.on('error', (error) => this.destroy(error));
    }
    this.#inner.write(chunk, () => done());
  }

  override _read(size: number): void {
    this.#inner?.resume();
    super._read(size);
  }

  override _flush(done: () => void): void {
    if (this.#inner === null) return done();
    this.#inner.once('end', () => done());
    this.#inner.end();
  }

  override _destroy(error: Error | null, done: (error: Error | null) => void): void {
    this.#inner?.destroy();
    done(error);
  }
}
