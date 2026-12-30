import { defineConfig } from 'vitest/config';

export default defineConfig({
  test: {
    environment: 'node',
    include: ['tests/**/*.test.ts'],
    // No test reaches a real host; see tests/setup/stray-request-guard.ts.
    setupFiles: ['tests/setup/stray-request-guard.ts', 'tests/setup/public-request.ts'],
  },
});
