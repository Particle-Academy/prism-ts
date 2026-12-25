import { createHash } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

// Files whose bytes are pinned: copies of shared contracts, byte for byte. A
// file git treats as text can be rewritten on checkout (CRLF on Windows), so
// each is marked -text, and its pin is checked against the committed blob
// read through git as well as against the bytes on disk.
const root = fileURLToPath(new URL('..', import.meta.url));
const git = (...args: string[]): Buffer => execFileSync('git', ['-C', root, ...args], { maxBuffer: 1 << 26 });
const sha = (bytes: Buffer): string => createHash('sha256').update(bytes).digest('hex');

/** Each pinned file and its pin, spelled here and not read from the file. */
const PINS: Record<string, string> = {
  'tests/fixtures/stored-item-kinds.json': 'b9257808cf35d97fe549d9ba82c58bd8df22cea0d2baa98ced9a7aa11b52ea1c',
  'tests/fixtures/arguments-error-texts.json': '88e5de4a82e9fe6e05c957357e5cd5aa6c76e209fe1e54cc1642944ad21f9ae0',
  'tests/fixtures/responses-stream-cases.json': '9f4f8dd1c8116540c16508196a98dfd226f4c779c195bf5a918d1b47a651cf72',
  'tests/fixtures/fallback-stored-v0130.json': 'f14db341c3b3afa936b51042b97dfcdbb6a8814a257ccfb47b7ad8a77088fa70',
  'tests/fixtures/fallback-stored-v091.json': '6e5ed0f6e190d77af21676760d6fa50017d529574be1f154017e7944f012a951',
  'tests/fixtures/fallback-replay-head-2492603.json': '08fd2c86b01a6c8d661340028c91357d133235f475f273c634652c13219faca9',
};

describe.each(Object.entries(PINS))('%s', (path, pin) => {
  it('is marked -text, so no checkout rewrites its bytes', () => {
    expect(git('check-attr', 'text', '--', path).toString().trim()).toBe(`${path}: text: unset`);
  });

  it('has its pinned bytes as committed', () => {
    expect(sha(git('cat-file', 'blob', `HEAD:${path}`))).toBe(pin);
  });

  it('has its committed bytes on disk', () => {
    expect(sha(readFileSync(`${root}/${path}`))).toBe(pin);
  });
});
