import { vi } from 'vitest';
import type * as PublicRequest from '../../src/internal/public-request.js';

// The guarded media fetch sends its requests through requestPublicUrl(), which
// opens its own connections. A test that answers it with a mock in place of
// `fetch` (vi.stubGlobal('fetch', vi.fn(...))) judges what the guard asks for,
// not how it connects: there the mock is asked, as it would be for any other
// request. Without such a mock the real function runs, and
// tests/public-request.test.ts and its property test judge the connections.
vi.mock('../../src/internal/public-request.js', async (original) => {
  const actual = await original<typeof PublicRequest>();
  const requestPublicUrl: typeof actual.requestPublicUrl = async (url, addresses, signal) =>
    (vi.isMockFunction(globalThis.fetch) ? await globalThis.fetch(url, { redirect: 'manual', signal }) : await actual.requestPublicUrl(url, addresses, signal));

  return { ...actual, requestPublicUrl };
});
