import { createServer } from 'node:http';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { Image, PrismError, PrismUrlRefused } from '../src/index.js';
import type { HostResolver } from '../src/index.js';

const publicResolver: HostResolver = { resolve: () => ['93.184.216.34'] };
afterEach(() => vi.unstubAllGlobals());

describe('the opt-in guarded media fetch', () => {
  it.each([
    ['file:///etc/passwd', 'scheme_not_allowed'],
    ['gopher://public.test/x', 'scheme_not_allowed'],
    ['//public.test/x.png', 'scheme_not_allowed'],
    ['http:public.test/x.png', 'scheme_not_allowed'],
    ['https://[invalid]/x', 'scheme_not_allowed'],
    ['http://169.254.169.254/latest/meta-data/', 'private_address_refused'],
    ['http://127.0.0.1/x', 'private_address_refused'],
    ['http://0x7f000001/x', 'private_address_refused'],
    ['http://2130706433/x', 'private_address_refused'],
    ['http://10.0.0.5/x', 'private_address_refused'],
    ['http://172.16.0.1/x', 'private_address_refused'],
    ['http://192.168.1.10/x', 'private_address_refused'],
    ['http://0.1.2.3/x', 'private_address_refused'],
    ['http://240.0.0.1/x', 'private_address_refused'],
    ['http://[::1]/x', 'private_address_refused'],
    ['http://[::]/x', 'private_address_refused'],
    ['http://[::127.0.0.1]/x', 'private_address_refused'],
    ['http://[::7f00:1]/x', 'private_address_refused'],
    ['http://[::2]/x', 'private_address_refused'],
    ['http://[fd00::1]/x', 'private_address_refused'],
    ['http://[fe80::1]/x', 'private_address_refused'],
    ['http://[::ffff:127.0.0.1]/x', 'private_address_refused'],
    ['http://[::ffff:93.184.216.34]/x', 'private_address_refused'],
  ])('refuses %s with %s before any request or DNS lookup', async (url, code) => {
    const fetch = vi.fn();
    const resolve = vi.fn(publicResolver.resolve);
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl(url).fetchPublic({ resolver: { resolve } })).rejects.toMatchObject({ code });
    expect(fetch).not.toHaveBeenCalled();
    expect(resolve).not.toHaveBeenCalled();
  });

  it.each([
    [[], 'host_did_not_resolve'],
    [['10.0.0.5'], 'private_address_refused'],
    [['93.184.216.34', '10.0.0.5'], 'private_address_refused'],
    [['10.0.0.5', '93.184.216.34'], 'private_address_refused'],
    [['2001:4860:4860::8888', '::1'], 'private_address_refused'],
    [['not-an-ip'], 'private_address_refused'],
    [['::127.0.0.1'], 'private_address_refused'],
    [['::7f00:1'], 'private_address_refused'],
  ] as const)('checks every DNS answer %j before sending', async (addresses, code) => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('https://evil.test/x').fetchPublic({
      resolver: { resolve: async () => addresses },
    })).rejects.toMatchObject({ code });
    expect(fetch).not.toHaveBeenCalled();
  });

  it('uses the shipped DNS resolver to refuse localhost before HTTP', async () => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('http://localhost/x').fetchPublic()).rejects.toMatchObject({ code: 'private_address_refused' });
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each(['http://169.254.169.254/x', '//127.0.0.1/x', 'file:///etc/passwd', 'http://private.test/x'])('refuses a redirect to %s before requesting the target', async location => {
      const fetch = vi.fn(async () => new Response(null, { status: 302, headers: { location } }));
      vi.stubGlobal('fetch', fetch);
      await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: {
        resolve: host => host === 'public.test' ? ['93.184.216.34'] : ['10.0.0.5'],
      } })).rejects.toMatchObject({ code: 'redirect_refused' });
      expect(fetch.mock.calls).toHaveLength(1);
      expect(fetch).toHaveBeenCalledWith('https://public.test/x', { redirect: 'manual', signal: expect.any(AbortSignal) });
    });

  it('rechecks the same hostname at each hop', async () => {
    const resolve = vi.fn().mockResolvedValueOnce(['93.184.216.34']).mockResolvedValueOnce(['10.0.0.5']);
    const fetch = vi.fn(async () => new Response(null, { status: 302, headers: { location: '/next' } }));
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('https://public.test/start').fetchPublic({ resolver: { resolve } }))
      .rejects.toMatchObject({ code: 'redirect_refused' });
    expect(resolve).toHaveBeenCalledTimes(2);
    expect(fetch).toHaveBeenCalledTimes(1);
  });

  it.each([0, 2, 5])('bounds a redirect loop to %i hops with the exact reference code', async maxRedirects => {
    const fetch = vi.fn(async () => new Response(null, { status: 302, headers: { location: '/again' } }));
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: publicResolver, maxRedirects }))
      .rejects.toMatchObject({ code: 'too_many_redirects' });
    expect(fetch).toHaveBeenCalledTimes(maxRedirects + 1);
  });

  it('uses five redirects by default', async () => {
    const fetch = vi.fn(async () => new Response(null, { status: 302, headers: { location: '/again' } }));
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: publicResolver }))
      .rejects.toMatchObject({ code: 'too_many_redirects' });
    expect(fetch).toHaveBeenCalledTimes(6);
  });

  it.each([302, 503])('cancels the unused body of a %i response before throwing', async status => {
    const cancel = vi.fn();
    const response = new Response(new ReadableStream({ cancel }), {
      status, headers: { location: '/again' },
    });
    vi.stubGlobal('fetch', vi.fn(async () => response));
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: publicResolver, maxRedirects: 0 }))
      .rejects.toMatchObject({ code: status === 302 ? 'too_many_redirects' : 'unfetchable_media' });
    expect(cancel).toHaveBeenCalledTimes(1);
  });

  it.each([-1, 1.5, Infinity, NaN])('rejects an invalid hop bound %s before sending', async maxRedirects => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: publicResolver, maxRedirects })).rejects.toThrow(RangeError);
    expect(fetch).not.toHaveBeenCalled();
  });

  it('fetches public IPv4 and IPv6 literals without DNS', async () => {
    const resolve = vi.fn();
    vi.stubGlobal('fetch', vi.fn(async () => new Response('image', { headers: { 'content-type': 'image/png' } })));
    for (const url of ['https://93.184.216.34/x', 'https://[2001:4860:4860::8888]/x']) {
      const image = Image.fromUrl(url);
      expect(await image.fetchPublic({ resolver: { resolve } })).toBe(image);
      expect(image.hasRawContent()).toBe(true);
      expect(image.mimeType()).toBe('image/png');
    }
    expect(resolve).not.toHaveBeenCalled();
  });

  it('follows public relative and absolute redirects manually, preserving an explicit mime type', async () => {
    const fetch = vi.fn()
      .mockResolvedValueOnce(new Response(null, { status: 302, headers: { location: '../next' } }))
      .mockResolvedValueOnce(new Response(null, { status: 307, headers: { location: 'https://other.test/final' } }))
      .mockResolvedValueOnce(new Response('bytes', { headers: { 'content-type': 'application/octet-stream' } }));
    vi.stubGlobal('fetch', fetch);
    const image = Image.fromUrl('https://public.test/a/start', 'image/png');
    await image.fetchPublic({ resolver: publicResolver });
    expect(fetch.mock.calls).toEqual([
      ['https://public.test/a/start', { redirect: 'manual', signal: expect.any(AbortSignal) }],
      ['https://public.test/next', { redirect: 'manual', signal: expect.any(AbortSignal) }],
      ['https://other.test/final', { redirect: 'manual', signal: expect.any(AbortSignal) }],
    ]);
    expect(image.rawContent()).toEqual(new TextEncoder().encode('bytes'));
    expect(image.mimeType()).toBe('image/png');
  });

  it('does not disguise resolver or transport failures as a URL refusal', async () => {
    const failure = new Error('unrelated failure');
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: {
      resolve: () => { throw failure; },
    } })).rejects.toBe(failure);
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(failure));
    await expect(Image.fromUrl('https://public.test/x').fetchPublic({ resolver: publicResolver })).rejects.toBe(failure);
  });

  it('redacts URL secrets when an admitted fetch fails', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(null, { status: 403 })));
    const error = await Image.fromUrl('https://alice:password@public.test/x?token=SECRET').fetchPublic({ resolver: publicResolver }).catch((thrown: unknown) => thrown);
    expect((error as Error).message).toBe('Could not fetch the media payload: the server responded 403.');
  });

  it('retains the existing no-URL error and PrismError catch compatibility', async () => {
    await expect(Image.fromBase64('aGk=').fetchPublic()).rejects.toMatchObject({ code: 'unfetchable_media' });
    const refusal = new PrismUrlRefused('private_address_refused', 'refused');
    expect(refusal).toBeInstanceOf(PrismError);
    expect(refusal.name).toBe('PrismUrlRefused');
  });

  it('prevents a real loopback request while unguarded fetch still reaches it', async () => {
    let requests = 0;
    const server = createServer((_req, res) => { requests++; res.end('bytes'); });
    await new Promise<void>(resolve => server.listen(0, '127.0.0.1', resolve));
    try {
      const address = server.address();
      if (address === null || typeof address === 'string') throw new Error('Expected TCP address');
      const url = `http://127.0.0.1:${address.port}/x`;
      await expect(Image.fromUrl(url).fetchPublic()).rejects.toMatchObject({ code: 'private_address_refused' });
      expect(requests).toBe(0);
      await Image.fromUrl(url).fetch();
      expect(requests).toBe(1);
    } finally {
      await new Promise<void>((resolve, reject) => server.close(error => error ? reject(error) : resolve()));
    }
  });
  // G-89. Every spelling below was ADMITTED by all three languages, so no
  // cross-language comparison could see it. CGNAT holds Alibaba Cloud's metadata
  // endpoint, and NAT64/6to4 addresses are 169.254.169.254 written in IPv6.
  const nonPublic = [
    '100.100.100.200', '100.64.0.1', '192.0.0.170', '192.0.2.1', '198.18.0.1',
    '198.51.100.1', '203.0.113.1', '224.0.0.1', '64:ff9b::a9fe:a9fe', '64:ff9b::169.254.169.254', '64:ff9b::7f00:1',
    '64:ff9b:1::a9fe:a9fe', '2002:a9fe:a9fe::', '2002:a00:5::1',
    '2001:0:4136:e378:8000:63bf:3fff:fdd2', '2001:db8::1', '100::1', 'fec0::1', 'ff02::1',
    '::ffff:7f00:1', '::7f00:1',
    '2002:808:808::5efe:7f00:1', '2002:808:808::5efe:169.254.169.254', '2002:808:808::200:5efe:a9fe:a9fe', '2001:4860::5efe:10.0.0.5', '2606:4700::5efe:127.0.0.1',
  ];

  it.each(nonPublic)('refuses the literal %s', async (address) => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    const host = address.includes(':') ? `[${address}]` : address;
    await expect(Image.fromUrl(`http://${host}/x.png`).fetchPublic({ resolver: publicResolver }))
      .rejects.toMatchObject({ code: 'private_address_refused' });
    expect(fetch).not.toHaveBeenCalled();
  });

  it.each(nonPublic)('refuses the DNS answer %s', async (address) => {
    const fetch = vi.fn();
    vi.stubGlobal('fetch', fetch);
    await expect(Image.fromUrl('http://evil.test/x.png').fetchPublic({ resolver: { resolve: () => [address] } }))
      .rejects.toMatchObject({ code: 'private_address_refused' });
    expect(fetch).not.toHaveBeenCalled();
  });

  // The controls. An IPv6-only host behind DNS64 is TOLD 64:ff9b:: addresses for
  // public sites, so refusing NAT64 outright would break every fetch there.
  it.each(['8.8.8.8', '64:ff9b::808:808', '2002:808:808::1', '2606:4700:4700::1111', '2606:4700::8.8.8.8', '2606:4700::5efe:8.8.8.8', '2002:808:808::5efe:808:808'])(
    'still fetches through the public answer %s', async (address) => {
      const fetch = vi.fn(async () => new Response('image', { headers: { 'content-type': 'image/png' } }));
      vi.stubGlobal('fetch', fetch);
      const image = Image.fromUrl('https://public.test/x.png');
      expect(await image.fetchPublic({ resolver: { resolve: () => [address] } })).toBe(image);
      expect(fetch).toHaveBeenCalledTimes(1);
    });
  // G-90. The URL is one the caller does not trust, so the size of its answer is
  // not theirs to choose either. Refused while streaming: an ENDLESS body must be
  // refused, which a read-it-all-then-check guard would never return from.
  it('refuses an endless body at the cap instead of reading it forever', async () => {
    let pulled = 0;
    const endless = new ReadableStream<Uint8Array>({
      pull(controller) { pulled += 1; controller.enqueue(new Uint8Array(1024)); },
    });
    vi.stubGlobal('fetch', vi.fn(async () => new Response(endless, { headers: { 'content-type': 'image/png' } })));
    await expect(Image.fromUrl('https://public.test/x.png').fetchPublic({ resolver: publicResolver, maxBytes: 4096 }))
      .rejects.toMatchObject({ code: 'media_too_large' });
    expect(pulled).toBeLessThan(16);
  });

  it('refuses a declared content-length over the cap before reading the body', async () => {
    const cancel = vi.fn();
    // highWaterMark 0: a stream otherwise pulls eagerly to fill its buffer, before anyone reads.
    const body = new ReadableStream<Uint8Array>({ pull() { throw new Error('the body must not be read'); }, cancel }, { highWaterMark: 0 });
    vi.stubGlobal('fetch', vi.fn(async () => new Response(body, { headers: { 'content-length': '999999999' } })));
    await expect(Image.fromUrl('https://public.test/x.png').fetchPublic({ resolver: publicResolver, maxBytes: 4096 }))
      .rejects.toMatchObject({ code: 'media_too_large' });
    expect(cancel).toHaveBeenCalled();
  });

  it('accepts a body exactly at the cap (the control)', async () => {
    vi.stubGlobal('fetch', vi.fn(async () => new Response(new Uint8Array(4096), { headers: { 'content-type': 'image/png' } })));
    const image = Image.fromUrl('https://public.test/x.png');
    expect(await image.fetchPublic({ resolver: publicResolver, maxBytes: 4096 })).toBe(image);
    expect(image.hasRawContent()).toBe(true);
  });

  it('caps at 32 MiB by default', async () => {
    const big = new Uint8Array(32 * 1024 * 1024 + 1);
    vi.stubGlobal('fetch', vi.fn(async () => new Response(big)));
    await expect(Image.fromUrl('https://public.test/x.png').fetchPublic({ resolver: publicResolver }))
      .rejects.toMatchObject({ code: 'media_too_large' });
  });
});
