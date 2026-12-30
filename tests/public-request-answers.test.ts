import { createHash } from 'node:crypto';
import type { Socket } from 'node:net';
import * as zlib from 'node:zlib';
import { afterAll, beforeAll, beforeEach, expect, it, vi } from 'vitest';
import { Image } from '../src/index.js';
import { LocalInternet } from './support/local-internet.js';

// Answers of all kinds, byte for byte, and what a guarded media fetch makes of
// each. The results are fixed values: what `fetch` of Node 24 made of the same
// bytes. A result is the length, the hash and the type of the image, or the
// name, the code and the message of the error and whether it has a cause.
type Serve = (socket: Socket, request: string) => void;
const CRLF = '\r\n';
const answer = (extra: readonly string[], body: string | Buffer = 'image', line = 'HTTP/1.1 200 OK'): Buffer =>
  Buffer.concat([Buffer.from(line + CRLF + extra.map((header) => header + CRLF).join('') + CRLF, 'latin1'), Buffer.from(body)]);
const packed = (coding: string, body: string | Buffer): Buffer => answer([`content-encoding: ${coding}`, `content-length: ${body.length}`], body);
const join = (...pieces: readonly (string | Buffer)[]): Buffer => Buffer.concat(pieces.map((piece) => Buffer.from(piece)));
const ends = (bytes: Buffer | string): Serve => (socket) => { socket.end(bytes); };
const stays = (bytes: Buffer | string): Serve => (socket) => { socket.write(bytes); };
/** Each piece a while after the one before; then the end, or none. */
const pieces = (all: readonly (string | Buffer)[], end = true): Serve => (socket) => {
  all.forEach((piece, at) => { setTimeout(() => { socket.write(piece); if (end && at === all.length - 1) socket.end(); }, at * 40); });
};
const redirect = (first: Buffer): Serve => (socket, request) => { socket.write(request.includes('/next') ? answer(['content-length: 5']) : first); };

const big = Buffer.from('image '.repeat(20_000));
const deflated = zlib.deflateSync(big);
const raw = zlib.deflateRawSync(big);
const gzipped = zlib.gzipSync(big);
const brotli = zlib.brotliCompressSync(big);
// zstdCompressSync(big), written down: not every Node 22 can make it.
const zstd = Buffer.from('KLUv/aDA1AEAdQAAMGltYWdlIAEAt9TJSxE=', 'base64');

const ANSWERS: Readonly<Record<string, readonly [Serve, string]>> = {
  'a body with a length': [stays(answer(['content-length: 5'])), '5 6105d6cc76af null'],
  'a body without a length': [ends(answer([])), '5 6105d6cc76af null'],
  'HTTP/1.0': [ends(answer([], 'image', 'HTTP/1.0 200 OK')), '5 6105d6cc76af null'],
  'deflate and more in one piece': [ends(packed('deflate', join(deflated, 'garbage'))), '120000 48a7766d65e3 null'],
  'deflate, then more later': [pieces([answer(['content-encoding: deflate'], ''), deflated, 'garbage', 'more']), '120000 48a7766d65e3 null'],
  'deflate, more later, no end': [pieces([join(answer(['content-encoding: deflate', `content-length: ${deflated.length + 7}`], ''), deflated), 'garbage'], false), '120000 48a7766d65e3 null'],
  'raw deflate, then more later': [pieces([answer(['content-encoding: deflate'], ''), raw, 'garbage']), '120000 48a7766d65e3 null'],
  'deflate, the end later': [pieces([answer(['content-encoding: deflate'], ''), deflated]), '120000 48a7766d65e3 null'],
  'deflate with its length': [stays(packed('deflate', deflated)), '120000 48a7766d65e3 null'],
  'gzip and more in one piece': [ends(packed('gzip', join(gzipped, 'garbage'))), 'TypeError undefined terminated +cause'],
  'gzip, then more later': [pieces([answer(['content-encoding: gzip'], ''), gzipped, 'garbage', 'x']), 'TypeError undefined terminated +cause'],
  'gzip in two parts': [ends(packed('gzip', join(zlib.gzipSync('ima'), zlib.gzipSync('ge')))), '5 6105d6cc76af null'],
  'br and more in one piece': [ends(packed('br', join(brotli, 'garbage'))), '120000 48a7766d65e3 null'],
  'br, then more later': [pieces([answer(['content-encoding: br'], ''), brotli, 'garbage', 'x']), '120000 48a7766d65e3 null'],
  'gzip cut off': [ends(packed('gzip', gzipped.subarray(0, 60))), '17551 0746d50988a8 null'],
  'deflate cut off': [ends(packed('deflate', deflated.subarray(0, 60))), '22969 059d2229ae5e null'],
  'br cut off': [ends(packed('br', brotli.subarray(0, 8))), '0 e3b0c44298fc null'],
  'empty gzip': [stays(packed('gzip', '')), '0 e3b0c44298fc null'],
  'empty deflate': [stays(packed('deflate', '')), '0 e3b0c44298fc null'],
  'empty br': [stays(packed('br', '')), '0 e3b0c44298fc null'],
  'zstd': [stays(packed('zstd', zstd)), '120000 48a7766d65e3 null'],
  'a known and an unknown coding': [stays(packed('gzip, foo', 'image')), '5 6105d6cc76af null'],
  'identity': [stays(packed('identity', 'image')), '5 6105d6cc76af null'],
  'gzip that is none': [stays(packed('gzip', 'image')), 'TypeError undefined terminated +cause'],
  'deflate that is none': [stays(packed('deflate', 'image')), 'TypeError undefined terminated +cause'],
  'gzip of deflate': [stays(packed('deflate, gzip', zlib.gzipSync(deflated))), '120000 48a7766d65e3 null'],
  '101 with an upgrade': [stays(answer(['upgrade: x', 'connection: upgrade'], '', 'HTTP/1.1 101 Switching')), 'TypeError undefined fetch failed +cause'],
  '200 with an upgrade': [stays(answer(['upgrade: x', 'connection: upgrade', 'content-length: 5'])), '5 6105d6cc76af null'],
  '100, then 200': [stays(join('HTTP/1.1 100 Continue' + CRLF + CRLF, answer(['content-length: 5']))), 'TypeError undefined fetch failed +cause'],
  '103, then 200': [stays(join(answer(['link: </a>'], '', 'HTTP/1.1 103 Early'), answer(['content-length: 5']))), '5 6105d6cc76af null'],
  '102, then the end': [ends('HTTP/1.1 102 P' + CRLF + CRLF), 'TypeError undefined fetch failed +cause'],
  '204 with a length': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 204 No')), '0 e3b0c44298fc null'],
  '205 with a body': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 205 R')), '0 e3b0c44298fc null'],
  '304': [stays(answer([], '', 'HTTP/1.1 304 N')), 'PrismError unfetchable_media Could not fetch the media payload: the server responded 304.'],
  '304 with a location': [stays(answer(['location: /x'], '', 'HTTP/1.1 304 N')), 'TimeoutError 23 Prism request timed out.'],
  '300 without a location': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 300 M')), 'PrismError unfetchable_media Could not fetch the media payload: the server responded 300.'],
  '206': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 206 P')), '5 6105d6cc76af null'],
  '999': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 999 P')), 'PrismError unfetchable_media Could not fetch the media payload: the server responded 999.'],
  '600': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 600 P')), 'PrismError unfetchable_media Could not fetch the media payload: the server responded 600.'],
  '099': [stays(answer(['content-length: 5'], 'image', 'HTTP/1.1 099 P')), 'TypeError undefined fetch failed +cause'],
  'a latin1 header': [stays(answer(['x: \xe9\xff', 'content-length: 5'])), '5 6105d6cc76af null'],
  'a control character in a header': [stays(answer(['x: a\x01b', 'content-length: 5'])), 'TypeError undefined fetch failed +cause'],
  'a latin1 type': [stays(answer(['content-type: image/\xe9', 'content-length: 5'])), '5 6105d6cc76af image/é'],
  'two types': [stays(answer(['content-type: a/b', 'content-type: c/d', 'content-length: 5'])), '5 6105d6cc76af a/b, c/d'],
  'two locations': [redirect(answer(['location: /next', 'location: /next2', 'content-length: 0'], '', 'HTTP/1.1 302 F')), '5 6105d6cc76af null'],
  'a header of 15,000 bytes': [stays(answer([`x: ${'a'.repeat(15_000)}`, 'content-length: 5'])), '5 6105d6cc76af null'],
  'a header of 20,000 bytes': [stays(answer([`x: ${'a'.repeat(20_000)}`, 'content-length: 5'])), 'TypeError undefined fetch failed +cause'],
  '2,500 headers': [stays(answer([...Array.from({ length: 2500 }, () => 'a:'), 'content-length: 5'])), '5 6105d6cc76af null'],
  'no HTTP': [ends('not http at all' + CRLF + CRLF), 'TypeError undefined fetch failed +cause'],
  'the end at once': [ends(''), 'TypeError undefined fetch failed +cause'],
  'a reset': [(socket) => { socket.resetAndDestroy(); }, 'TypeError undefined fetch failed +cause'],
  'a body cut short': [ends(answer(['content-length: 50'])), 'TypeError undefined terminated +cause'],
  'a body cut short by a reset': [(socket) => { socket.write(answer(['content-length: 50'])); setTimeout(() => { socket.resetAndDestroy(); }, 30); }, 'TypeError undefined terminated +cause'],
  'chunked, cut short': [ends(answer(['transfer-encoding: chunked'], '5\r\nimage\r\n')), 'TypeError undefined terminated +cause'],
  'chunked with trailers': [stays(answer(['transfer-encoding: chunked', 'trailer: x'], '5\r\nimage\r\n0\r\nx: y\r\n\r\n')), '5 6105d6cc76af null'],
  'chunked with a bad size': [stays(answer(['transfer-encoding: chunked'], 'zz\r\nimage')), 'TypeError undefined terminated +cause'],
  'chunked and a length': [stays(answer(['transfer-encoding: chunked', 'content-length: 5'], '5\r\nimage\r\n0\r\n\r\n')), 'TypeError undefined fetch failed +cause'],
  'two lengths': [stays(answer(['content-length: 5', 'content-length: 6'])), 'TypeError undefined fetch failed +cause'],
  'gzip that stops': [stays(answer(['content-encoding: gzip', 'content-length: 900'], gzipped.subarray(0, 60))), 'TimeoutError 23 Prism request timed out.'],
  'more than the length': [stays(answer(['content-length: 5'], 'imageEXTRA')), '5 6105d6cc76af null'],
  'a redirect with an endless gzip body': [redirect(answer(['content-encoding: gzip', 'location: /next'], gzipped.subarray(0, 60), 'HTTP/1.1 302 F')), '5 6105d6cc76af null'],
  '404 in gzip': [stays(answer(['content-encoding: gzip'], gzipped.subarray(0, 60), 'HTTP/1.1 404 F')), 'PrismError unfetchable_media Could not fetch the media payload: the server responded 404.'],
  'a redirect with a gzip body that is none': [redirect(answer(['content-encoding: gzip', 'location: /next', 'content-length: 5'], 'image', 'HTTP/1.1 302 F')), '5 6105d6cc76af null'],
  'a redirect with too many codings': [redirect(answer(['content-encoding: gzip,gzip,gzip,gzip,gzip,gzip', 'location: /next', 'content-length: 5'], 'image', 'HTTP/1.1 302 F')), 'TypeError undefined fetch failed +cause'],
  '101 without an upgrade': [stays(answer([], 'rest', 'HTTP/1.1 101 Switching')), 'TypeError undefined fetch failed +cause'],
  'gzip and one more byte': [ends(packed('gzip', join(gzipped, 'x'))), '120000 48a7766d65e3 null'],
  'gzip and zeros': [ends(packed('gzip', join(gzipped, Buffer.alloc(9)))), '120000 48a7766d65e3 null'],
  'br and one more byte, no end': [stays(answer(['content-encoding: br', `content-length: ${brotli.length + 5}`], join(brotli, 'x'))), '120000 48a7766d65e3 null'],
  'deflate and one more byte, no end': [stays(answer(['content-encoding: deflate', `content-length: ${deflated.length + 5}`], join(deflated, 'x'))), '120000 48a7766d65e3 null'],
  'gzip of deflate and more': [ends(packed('deflate, gzip', zlib.gzipSync(join(deflated, 'garbage')))), '120000 48a7766d65e3 null'],
  'zstd and more in one piece': [ends(packed('zstd', join(zstd, 'garbage'))), '120000 48a7766d65e3 null'],
  'zstd cut off': [ends(packed('zstd', zstd.subarray(0, 20))), 'TypeError undefined terminated +cause'],
  'empty zstd': [stays(packed('zstd', '')), 'TypeError undefined terminated +cause'],
  'zstd, the transfer cut off': [ends(answer(['content-encoding: zstd', `content-length: ${zstd.length + 9}`], zstd.subarray(0, 20))), 'TypeError undefined terminated +cause'],
  'zstd whole, the transfer cut off': [ends(answer(['content-encoding: zstd', `content-length: ${zstd.length + 9}`], zstd)), 'TypeError undefined terminated +cause'],
  'zstd in chunks without their end': [ends(answer(['content-encoding: zstd', 'transfer-encoding: chunked'], join(`14${CRLF}`, zstd.subarray(0, 20), CRLF))), 'TypeError undefined terminated +cause'],
};

// Two rows end in another way than the value beside them, and this is what they give.
const OTHERWISE: Readonly<Record<string, string>> = {
  '100, then 200': '5 6105d6cc76af null',
  '304 with a location': 'PrismUrlRefused too_many_redirects The media URL redirected more than 5 times.',
};

// The zlib of Node 22 reports nothing when a zstd body ends too early, so there these two are empty images.
const ON_NODE_22: Readonly<Record<string, string>> = {
  'zstd cut off': '0 e3b0c44298fc null',
  'empty zstd': '0 e3b0c44298fc null',
};
const now: Readonly<Record<string, string>> = process.versions.node.startsWith('22.') ? { ...OTHERWISE, ...ON_NODE_22 } : OTHERWISE;

let internet: LocalInternet;
beforeAll(async () => { internet = await LocalInternet.start(); });
beforeEach(() => { internet.forget(); internet.behaviour = () => 'raw'; });
afterAll(async () => { await internet.stop(); });

it.each(Object.entries(ANSWERS))('%s', async (name, [serve, expected]) => {
  internet.serve = serve;
  // A host of its own for each row, so that no connection of another one can serve it.
  const host = `h${Object.keys(ANSWERS).indexOf(name)}.test`;
  let result: string;
  try {
    const image = await Image.fromUrl(`http://${host}/a`).fetchPublic({ resolver: { resolve: () => ['93.184.216.34'] }, timeout: 1 });
    const bytes = image.rawContent()!;
    result = `${bytes.length} ${createHash('sha256').update(bytes).digest('hex').slice(0, 12)} ${image.mimeType()}`;
  } catch (thrown) {
    const error = thrown as Error & { code?: unknown };
    result = `${error.name} ${String(error.code)} ${error.message}${error.cause === undefined ? '' : ' +cause'}`;
  }
  if (name in now) expect(expected).not.toBe(now[name]);
  expect(result).toBe(now[name] ?? expected);
  // Red when an end is still open after a second.
  await vi.waitFor(() => {
    expect(internet.open).toBe(0);
    expect(internet.sockets.filter((socket) => !socket.destroyed)).toHaveLength(0);
  });
});
