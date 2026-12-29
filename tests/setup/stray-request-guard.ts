import { createRequire, syncBuiltinESMExports } from 'node:module';
import { basename } from 'node:path';
import type * as Dns from 'node:dns';
import type * as Net from 'node:net';
import { afterEach, beforeAll, expect } from 'vitest';

// No test reaches a real host. fetch, DNS and socket connections to anything
// but loopback are refused before any connection is made, and the test that
// tried fails when it ends, whatever it caught. A suite that must reach a
// real provider is named in LIVE_SUITES, and only it runs without the guard.
// None is named today.
//
// Child processes a test starts are not covered: they load no setup file.

/** Test files allowed to reach real hosts, by file name. */
const LIVE_SUITES: readonly string[] = [];

const require = createRequire(import.meta.url);
const dns = require('node:dns') as typeof Dns;
const net = require('node:net') as typeof Net;

const LOOPBACK_NAMES = new Set(['localhost', 'localhost.']);
const isLoopback = (host: string): boolean => {
  const bare = host.startsWith('[') && host.endsWith(']') ? host.slice(1, -1) : host;
  if (LOOPBACK_NAMES.has(bare.toLowerCase())) return true;
  if (net.isIPv4(bare)) return bare.startsWith('127.');
  if (net.isIPv6(bare)) return bare === '::1';

  return false;
};

const strays: string[] = [];
let live = false;

class StrayRequestError extends Error {
  readonly code = 'STRAY_REQUEST';
}

const stray = (what: string): StrayRequestError => {
  strays.push(what);

  return new StrayRequestError(`stray request: ${what} (tests reach only loopback)`);
};

/** The stray requests recorded since the last call, which are then forgotten. */
export function takeStrayRequests(): string[] {
  return strays.splice(0);
}

/** Throws if a stray request was recorded; the records are cleared either way. */
export function assertNoStrayRequests(): void {
  const recorded = takeStrayRequests();
  if (recorded.length > 0) throw new Error(`stray request: this test tried to reach ${recorded.join(', ')}`);
}

const originalFetch = globalThis.fetch;
globalThis.fetch = (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]): Promise<Response> => {
  if (live) return originalFetch(input, init);
  const url = new URL(input instanceof Request ? input.url : String(input));
  if (!isLoopback(url.hostname)) return Promise.reject(stray(`fetch ${url.href}`));

  return originalFetch(input, init);
};

type Lookup = (hostname: string, ...rest: unknown[]) => unknown;
const guardName = (hostname: unknown): boolean => live || typeof hostname !== 'string' || net.isIP(hostname) !== 0 || isLoopback(hostname);
const callbackGuard = (original: Lookup): Lookup => function (this: unknown, hostname, ...rest) {
  if (guardName(hostname)) return original.call(this, hostname, ...rest);
  const error = stray(`dns ${hostname}`);
  const callback = rest.at(-1);
  if (typeof callback === 'function') process.nextTick(() => (callback as (error: Error) => void)(error));
  else throw error;

  return undefined;
};
const promiseGuard = (original: Lookup): Lookup => function (this: unknown, hostname, ...rest) {
  if (guardName(hostname)) return original.call(this, hostname, ...rest);

  return Promise.reject(stray(`dns ${hostname}`));
};
const RESOLVERS = ['lookup', 'lookupService', 'resolve', 'resolve4', 'resolve6', 'resolveAny', 'resolveCname', 'resolveMx', 'resolveNs', 'resolveTxt', 'resolveSrv', 'resolvePtr', 'resolveNaptr', 'resolveSoa', 'resolveCaa', 'reverse'] as const;
const dnsCallbacks = dns as unknown as Record<string, Lookup>;
const dnsPromises = dns.promises as unknown as Record<string, Lookup>;
for (const name of RESOLVERS) {
  if (typeof dnsCallbacks[name] === 'function') dnsCallbacks[name] = callbackGuard(dnsCallbacks[name]);
  if (typeof dnsPromises[name] === 'function') dnsPromises[name] = promiseGuard(dnsPromises[name]);
}

// Every TCP and TLS connection, http and https included, goes through here.
type Connect = (this: Net.Socket, ...args: unknown[]) => Net.Socket;
const socketPrototype = net.Socket.prototype as unknown as { connect: Connect };
const originalConnect = socketPrototype.connect;
socketPrototype.connect = function (this: Net.Socket, ...args: unknown[]): Net.Socket {
  if (live) return originalConnect.apply(this, args);
  const [first, second] = Array.isArray(args[0]) ? (args[0] as unknown[]) : args;
  let host = 'localhost';
  let port: unknown;
  if (typeof first === 'object' && first !== null) {
    const options = first as { host?: string | null; port?: unknown; path?: string | null };
    // A string path is a local socket or pipe; http passes path: null for TCP.
    if (typeof options.path === 'string') return originalConnect.apply(this, args);
    host = options.host ?? 'localhost';
    port = options.port;
  } else if (typeof first === 'string' && second === undefined && !/^\d+$/.test(first)) {
    return originalConnect.apply(this, args);
  } else {
    port = first;
    if (typeof second === 'string') host = second;
  }
  if (isLoopback(host)) return originalConnect.apply(this, args);
  const error = stray(`connect ${host}:${String(port)}`);
  process.nextTick(() => this.destroy(error));

  return this;
};

syncBuiltinESMExports();

beforeAll(() => {
  const path = expect.getState().testPath;
  live = path !== undefined && LIVE_SUITES.includes(basename(path));
});

afterEach(() => {
  assertNoStrayRequests();
});
