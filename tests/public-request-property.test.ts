import { isIPv6 } from 'node:net';
import { afterAll, beforeAll, expect, it } from 'vitest';
import { Image, PrismUrlRefused } from '../src/index.js';
import { LocalInternet } from './support/local-internet.js';

// Property: across generated chains of redirects (names whose answer changes
// from one look-up to the next, addresses in many spellings, ports, addresses
// that do not accept a connection, relative and absolute locations, http and
// https), a guarded fetch looks each name up once per request, connects only to
// the addresses of that answer, in their order, and connects to nothing for a
// hop that has an address outside the public internet or for one after it.
//
// The oracle knows which address is public because it made it, not by asking
// the guard. It judges the connections that were really opened, the requests
// that arrived, and the look-ups.
//
// PRISM_PROPERTY_EXAMPLES sets how many chains, PRISM_PROPERTY_BASE_SEED where
// they start. A failure prints the seed and the chain.

/** The redirects a guarded fetch follows unless it is told otherwise. */
const REDIRECTS = 5;
const FIXED_BASE_SEED = 443;
const CONTENT = 'the media';

const setting = (name: string, fallback: number): number => {
  const raw = process.env[name];

  return raw !== undefined && /^\d{1,10}$/.test(raw) ? Number(raw) : fallback;
};

class Rng {
  #state: number;
  constructor(seed: number) { this.#state = seed >>> 0; }

  next(): number {
    this.#state = (this.#state + 0x6d2b79f5) >>> 0;
    let t = this.#state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  int(from: number, to: number): number { return from + Math.floor(this.next() * (to - from + 1)); }
  pick<T>(values: readonly T[]): T { return values[this.int(0, values.length - 1)] as T; }
}

interface Hop {
  /** How the hop before it names it. */
  location: string;
  secure: boolean;
  /** The host as a client writes it, or null when the location is no web address. */
  host: string | null;
  port: number | null;
  path: string;
  /** What the name is looked up as; null when the url holds the address. */
  answer: string[] | null;
  /** The addresses that may get a connection. */
  to: string[];
  /** Whether nothing may be sent to it. */
  bad: boolean;
}

/** An IPv4 address as the last 32 bits of an IPv6 one. */
const tail = (ipv4: string): string => {
  const [a, b, c, d] = ipv4.split('.').map(Number) as [number, number, number, number];

  return `${(a * 256 + b).toString(16)}:${(c * 256 + d).toString(16)}`;
};

const publicV4 = (rng: Rng): string => `${rng.pick(['8.8', '93.184', '151.101', '1.1'])}.${rng.int(0, 255)}.${rng.int(1, 254)}`;

/** Networks that only a machine inside them reaches, or that nobody has. */
function privateV4(rng: Rng): string {
  const x = (from = 0, to = 255): number => rng.int(from, to);

  return rng.pick([
    `10.${x()}.${x()}.${x(1, 254)}`, `172.${x(16, 31)}.${x()}.${x(1, 254)}`, `192.168.${x()}.${x(1, 254)}`, `127.${x()}.${x()}.${x(1, 254)}`,
    '169.254.169.254', `169.254.${x()}.${x(1, 254)}`, `100.${x(64, 127)}.${x()}.${x(1, 254)}`, `0.${x()}.${x()}.${x()}`,
    `192.0.0.${x()}`, `192.0.2.${x()}`, `198.${x(18, 19)}.${x()}.${x()}`, `198.51.100.${x()}`, `203.0.113.${x()}`, `${x(224, 255)}.${x()}.${x()}.${x()}`,
  ]);
}

function address(rng: Rng, isPublic: boolean): string {
  const v4 = isPublic ? publicV4(rng) : privateV4(rng);
  const low = tail(v4);

  return rng.pick(isPublic
    ? [v4, v4, v4, '2606:4700:4700::1111', `2001:4860:4860::${rng.int(1, 65535).toString(16)}`, `64:ff9b::${low}`, `2002:${low}::1`]
    : [v4, v4, v4, '::1', '::', `fd${rng.int(0, 255).toString(16).padStart(2, '0')}::1`, `fe80::${rng.int(1, 65535).toString(16)}`, 'ff02::1', '2001:db8::1',
      `::ffff:${v4}`, `::ffff:${low}`, `::${low}`, `64:ff9b::${low}`, `2002:${low}::1`, `64:ff9b:1::${low}`, `2606:4700::5efe:${low}`]);
}

/** Another spelling of an IPv4 address that a client reads as the same one. */
function spelled(rng: Rng, ipv4: string): string {
  const [a, b, c, d] = ipv4.split('.').map(Number) as [number, number, number, number];

  return rng.pick([
    String(a * 16777216 + b * 65536 + c * 256 + d),
    `0x${[a, b, c, d].map((part) => part.toString(16).padStart(2, '0')).join('')}`,
    `0${a.toString(8)}.${b}.${c}.${d}`,
    `${a}.0x${b.toString(16)}.${c * 256 + d}`,
    `${a}.${b * 65536 + c * 256 + d}`,
  ]);
}

/** One spelling for each address, so that two can be compared. */
const same = (one: string): string => (isIPv6(one) ? new URL(`http://[${one}]`).hostname.slice(1, -1) : one);

function makeHop(rng: Rng, number: number, before: Hop | null): Hop {
  const isPublic = rng.int(0, 5) > 0;
  const path = `/p${number}.png`;
  const answers = (): string[] => {
    // One address outside is enough, wherever it stands.
    const outside = isPublic ? Array.from({ length: rng.int(1, 3) }, () => false) : rng.pick([[true], [true, false], [false, true], [false, false, true]]);

    return outside.map((one) => address(rng, !one));
  };
  const kind = before === null ? rng.int(1, 7) : rng.int(0, 9);

  // The same host again. A name can have another answer by now.
  if (kind === 0 && before !== null) {
    const hop: Hop = { ...before, path, location: rng.pick([path, path.slice(1), `./x/..${path}`]) };
    if (hop.answer !== null) {
      hop.answer = hop.to = answers();
      hop.bad = !isPublic;
    }

    return hop;
  }

  let written: string;
  let host: string;
  let answer: string[] | null = null;
  let to: string[];
  if (kind <= 4) {
    [written, host] = rng.pick([['a.test', 'a.test'], ['cdn.example.test', 'cdn.example.test'], ['xn--exmple-cua.test', 'xn--exmple-cua.test'], ['B.Test', 'b.test'], ['a.test.', 'a.test.'], ['%61.test', 'a.test']] as const);
    answer = to = answers();
  } else if (kind <= 7) {
    const one = kind === 7 ? (isPublic ? publicV4(rng) : privateV4(rng)) : address(rng, isPublic);
    to = [one];
    host = isIPv6(one) ? `[${same(one)}]` : one;
    written = kind === 7 ? spelled(rng, one) : isIPv6(one) ? `[${one}]` : one;
  } else {
    return { location: rng.pick(['file:///etc/hosts', 'ftp://a.test/x.png', 'gopher://a.test/x', 'http://1.2.3.4.5/x.png', 'http://[::1/x.png', 'https://a.test:99999/x.png']), secure: false, host: null, port: null, path: '', answer: null, to: [], bad: true };
  }

  const relative = before !== null && rng.int(0, 3) === 0;
  const secure = relative ? before.secure : rng.int(0, 1) === 1;
  const port = rng.pick([null, null, 8080, 8443]);
  const authority = `${written}${port === null ? '' : `:${port}`}`;

  return { location: relative ? `//${authority}${path}` : `${secure ? 'https' : 'http'}://${authority}${path}`, secure, host, port, path, answer, to, bad: !isPublic };
}

function makeChain(rng: Rng): Hop[] {
  const hops: Hop[] = [];
  const length = rng.int(1, REDIRECTS + 3);
  while (hops.length < length) {
    hops.push(makeHop(rng, hops.length, hops.at(-1) ?? null));
    if (hops.at(-1)!.host === null) break;
  }

  return hops;
}

let internet: LocalInternet;
beforeAll(async () => { internet = await LocalInternet.start(); });
afterAll(async () => { await internet.stop(); });

/** Fetches the first of these hops, each of which redirects to the next, and tells what was wrong. */
async function problems(hops: readonly Hop[], rng: Rng): Promise<{ wrong: string[]; sent: number; arrives: boolean }> {
  const wrong: string[] = [];
  const bad = hops.findIndex((hop) => hop.bad);
  const may = Math.min(bad === -1 ? hops.length : bad, REDIRECTS + 1);
  const arrives = bad === -1 && hops.length <= REDIRECTS + 1;
  const statuses = hops.map(() => rng.pick([301, 302, 303, 307, 308]));

  internet.forget();
  const names = hops.flatMap((hop) => (hop.answer === null || hop.host === null ? [] : [hop.host.replace(/\.$/, '')]));
  internet.certify([...new Set(names)], [...new Set(hops.flatMap((hop) => (hop.answer === null ? hop.to : [])))]);

  // Of the addresses of an answer, those before the one that accepts refuse the connection.
  const expected = hops.slice(0, may).map((hop) => {
    const accepts = rng.int(0, hop.to.length - 1);
    const refuse = new Set(hop.to.slice(0, accepts).map(same).filter((one) => one !== same(hop.to[accepts]!)));
    const tried = hop.to.slice(0, hop.to.findIndex((one) => !refuse.has(same(one))) + 1);

    return { refuse, tried, port: hop.port ?? (hop.secure ? 443 : 80) };
  });
  internet.behaviour = (host) => (expected[internet.arrivals.length]?.refuse.has(same(host)) === true ? 'refuses' : 'accepts');
  internet.respond = (_request, response, at) => {
    const next = hops[at + 1];
    if (next === undefined) response.end(CONTENT);
    else response.writeHead(statuses[at]!, { location: next.location }).end('moved');
  };

  // Answers one look-up after the other, each with the answer of its hop.
  const named = hops.filter((hop) => hop.answer !== null);
  let lookedUp = 0;
  const resolve = (host: string): string[] => {
    const hop = named[lookedUp++];
    if (hop === undefined || hop.answer === null || host !== hop.host) {
      wrong.push(`an unexpected look-up of ${host}`);

      return [];
    }

    return [...hop.answer];
  };

  let content: string | null = null;
  let thrown: unknown = null;
  try {
    const image = await Image.fromUrl(hops[0]!.location).fetchPublic({ resolver: { resolve } });
    content = new TextDecoder().decode(image.rawContent() ?? undefined);
  } catch (error) {
    thrown = error;
  }

  const opened = internet.contacts.map(({ host, port }) => `${same(host)} ${port}`);
  const allowed = expected.flatMap(({ tried, port }) => tried.map((one) => `${same(one)} ${port}`));
  if (JSON.stringify(opened) !== JSON.stringify(allowed)) wrong.push(`connections to ${JSON.stringify(opened)}, not to ${JSON.stringify(allowed)}`);
  if (internet.arrivals.length !== may) wrong.push(`${internet.arrivals.length} requests, not ${may}`);
  for (const [at, arrival] of internet.arrivals.entries()) {
    const hop = hops[at];
    if (hop === undefined || hop.host === null) break;
    const usual = hop.port === null ? '' : `:${hop.port}`;
    const name = hop.answer === null ? false : hop.host.replace(/\.$/, '');
    if (arrival.secure !== hop.secure || arrival.url !== hop.path || arrival.headers.host !== `${hop.host}${usual}` || (hop.secure && arrival.servername !== name)) {
      wrong.push(`request ${at} is another one: ${JSON.stringify(arrival)}`);
    }
  }
  if (arrives ? content !== CONTENT : !(thrown instanceof PrismUrlRefused)) wrong.push(`it ${arrives ? 'must' : 'must not'} arrive: content ${JSON.stringify(content)}, thrown ${String(thrown)}`);

  return { wrong, sent: internet.arrivals.length, arrives };
}

const examples = setting('PRISM_PROPERTY_EXAMPLES', 200);
const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

it(`connects only to the checked addresses through ${examples} generated chains of redirects from base seed ${base}`, async () => {
  let arrived = 0, refused = 0, requests = 0;
  for (let i = 0; i < examples; i += 1) {
    const seed = (base + i) >>> 0;
    const rng = new Rng(seed);
    const hops = makeChain(rng);
    const { wrong, sent, arrives } = await problems(hops, rng);
    if (wrong.length > 0) throw new Error(`seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): ${wrong.join('; ')}\n${JSON.stringify(hops)}`);
    requests += sent;
    if (arrives) arrived += 1;
    else refused += 1;
  }
  // The chains are of both kinds, and requests were really sent.
  if (examples >= 100) {
    expect(arrived).toBeGreaterThan(examples / 10);
    expect(refused).toBeGreaterThan(examples / 10);
    expect(requests).toBeGreaterThan(examples / 2);
  }
}, 600_000);
