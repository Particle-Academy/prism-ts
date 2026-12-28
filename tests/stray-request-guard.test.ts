import { createServer } from 'node:http';
import * as http from 'node:http';
import { promises as dnsPromises } from 'node:dns';
import * as net from 'node:net';
import { describe, expect, it } from 'vitest';
import { assertNoStrayRequests, takeStrayRequests } from './setup/stray-request-guard.js';

// No test reaches a real host. Every test runs with a guard that refuses
// fetch, DNS and socket connections to anything but loopback, and fails the
// test that tried. Only a suite named in the guard as a live suite runs
// without it. The addresses used here are documentation addresses
// (RFC 5737) and reserved names (RFC 6761); the guard refuses them before
// any connection is made.

const refusal = async (attempt: () => Promise<unknown>): Promise<string | null> => {
  try {
    await attempt();
    return null;
  } catch (error) {
    return (error as { code?: string }).code ?? String(error);
  }
};

describe('the stray-request guard', () => {
  it('refuses fetch to a host that is not loopback, before any connection', async () => {
    expect(await refusal(() => fetch('http://192.0.2.1/x'))).toBe('STRAY_REQUEST');
    expect(takeStrayRequests()).toEqual(['fetch http://192.0.2.1/x']);
  });

  it('refuses a DNS lookup of a name that is not loopback', async () => {
    expect(await refusal(() => dnsPromises.lookup('stray.invalid'))).toBe('STRAY_REQUEST');
    expect(takeStrayRequests()).toEqual(['dns stray.invalid']);
  });

  it('refuses a socket connection to an address that is not loopback', async () => {
    expect(await refusal(() => new Promise((resolve, reject) => {
      const request = http.get('http://192.0.2.1/x', resolve);
      request.on('error', reject);
    }))).toBe('STRAY_REQUEST');
    expect(takeStrayRequests()).toEqual(['connect 192.0.2.1:80']);
  });

  it('fails the test that made a stray request', async () => {
    await refusal(() => fetch('https://stray.invalid/x'));
    expect(() => assertNoStrayRequests()).toThrow(/stray request/);
    expect(takeStrayRequests()).toEqual([]);
  });

  it('lets a test reach a server it started on loopback', async () => {
    const server = createServer((_request, response) => response.end('ok'));
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    try {
      const { port } = server.address() as net.AddressInfo;
      expect(await (await fetch(`http://127.0.0.1:${port}/`)).text()).toBe('ok');
      expect(await new Promise((resolve, reject) => { const socket = net.connect(port, '127.0.0.1', () => { socket.end(); resolve('connected'); }); socket.on('error', reject); })).toBe('connected');
      expect((await dnsPromises.lookup('localhost')).address).toMatch(/^(127\.0\.0\.1|::1)$/);
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
    expect(takeStrayRequests()).toEqual([]);
  });
});
