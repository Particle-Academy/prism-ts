import { describe, expect, it } from 'vitest';
import { Anthropic, CacheStability, Prism, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject } from '../src/index.js';

// G-391.2: the model name and a cache hint's TTL are trimmed as PHP's trim()
// trims (" \t\n\r\0\x0B", nothing else), and in linear time. A regex of the
// form /^[set]+|[set]+$/g is quadratic on a long run of trim characters that
// a non-trim character follows: each start position in the run rescans it.
// Both values are the caller's, and a model name can come from configuration
// or a request a consumer forwards.

const OK = {
  id: 'msg_1', type: 'message', role: 'assistant', model: 'm',
  content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
};

/** A run of trim characters with a non-trim character on each side. */
const HOSTILE = `x${' '.repeat(100_000)}x`;

async function sentWithHint(ttl: string): Promise<JsonObject> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) });
  };
  await Prism.text().using('anthropic', 'claude-sonnet-5-5', { apiKey: 'k', transport })
    .withMessages([new UserMessage('q').withCacheHint(CacheStability.Stable, ttl)])
    .asText();
  const body = JSON.parse(String(sent[0]?.body)) as JsonObject;
  const blocks = (body.messages as JsonObject[])[0]!.content as JsonObject[];

  return blocks.at(-1)!.cache_control as JsonObject;
}

const elapsed = async (run: () => unknown): Promise<number> => {
  const started = performance.now();
  await run();

  return performance.now() - started;
};

describe('PHP trim, in linear time', () => {
  it('reads a model name holding a 100k run of spaces in well under 100ms', async () => {
    const anthropic = new Anthropic({ apiKey: 'k' });
    anthropic.acceptsSystemMessagesInConversation('warm-up');
    expect(await elapsed(() => anthropic.acceptsSystemMessagesInConversation(HOSTILE))).toBeLessThan(100);
    expect(anthropic.acceptsSystemMessagesInConversation(HOSTILE)).toBe(false);
  });

  it('reads a cache hint TTL holding a 100k run of spaces in well under 100ms', async () => {
    await sentWithHint('5m');
    expect(await elapsed(() => sentWithHint(HOSTILE))).toBeLessThan(100);
    // Unreadable, so the reference's default of an hour.
    expect(await sentWithHint(HOSTILE)).toEqual({ type: 'ephemeral', ttl: '1h' });
  });

  it('trims exactly PHP trim\'s set from a model name: \\0 and \\v yes; \\f and unicode spaces no', () => {
    const anthropic = new Anthropic({ apiKey: 'k' });
    for (const edge of [' ', '\t', '\n', '\r', '\0', '\v']) {
      expect(anthropic.acceptsSystemMessagesInConversation(`${edge}${edge}claude-opus-5-5${edge}`)).toBe(true);
    }
    for (const edge of ['\f', ' ', ' ', '　', '﻿', '​']) {
      expect(anthropic.acceptsSystemMessagesInConversation(`${edge}claude-opus-5-5`)).toBe(false);
      expect(anthropic.acceptsSystemMessagesInConversation(`claude-opus-5-5${edge}`)).toBe(false);
    }
  });

  it('trims exactly PHP trim\'s set from a cache hint TTL', async () => {
    // Trimmed, 2m is 120 seconds: the 5-minute default, no ttl. Not trimmed,
    // it is unreadable: an hour.
    for (const edge of [' ', '\t', '\n', '\r', '\0', '\v']) {
      expect(await sentWithHint(`${edge}${edge}2m${edge}`)).toEqual({ type: 'ephemeral' });
    }
    for (const edge of ['\f', ' ', ' ', '　', '﻿']) {
      expect(await sentWithHint(`${edge}2m`)).toEqual({ type: 'ephemeral', ttl: '1h' });
    }
  });
});
