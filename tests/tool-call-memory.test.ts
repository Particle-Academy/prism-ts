import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

const DIST = new URL('../dist/index.js', import.meta.url).href;

// A hard limit on the heap of a separate process: the engine either fits or
// exits, so the result does not depend on when a collection happens to run.
const HEAP_LIMIT_MB = 44;

const SCRIPT = `
  globalThis.fetch = () => { throw new Error('A test tried to use the network.'); };
  const { ToolCall } = await import(${JSON.stringify(DIST)});
  const text = '{"a":[' + '0,'.repeat(999999) + '0]}';
  console.log(JSON.stringify({ malformed: new ToolCall('c', 't', text).hasMalformedArguments() }));
`;

describe('a long argument list', () => {
  it('is checked inside a bounded heap', () => {
    const run = spawnSync(
      process.execPath,
      [`--max-old-space-size=${HEAP_LIMIT_MB}`, '--input-type=module', '-e', SCRIPT],
      { cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', timeout: 60_000 },
    );

    expect(run.status).toBe(0);
    expect(JSON.parse(run.stdout.trim())).toEqual({ malformed: false });
  }, 70_000);
});

// A stored block of a type this package does not document is walked to see
// whether it could carry a call or result, and encoded to be sent: a long
// list inside it is checked and sent inside the same bounded heap.
const BLOCK_SCRIPT = `
  globalThis.fetch = () => { throw new Error('A test tried to use the network.'); };
  const { Prism, UserMessage, AssistantMessage } = await import(${JSON.stringify(DIST)});
  const data = new Array(1000000).fill(0);
  const reply = { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  let sent = 0;
  const transport = (request) => { sent = String(request.body).length; return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withMessages([
    new UserMessage('q'),
    new AssistantMessage('done', [], { content_blocks: [{ type: 'custom_block', data }, { type: 'text', text: 'done' }] }),
    new UserMessage('next'),
  ]).asText();
  console.log(JSON.stringify({ sent: sent > 2000000 }));
`;

describe('a stored block holding a long list', () => {
  it('is checked and sent inside a bounded heap', () => {
    const run = spawnSync(
      process.execPath,
      [`--max-old-space-size=${HEAP_LIMIT_MB}`, '--input-type=module', '-e', BLOCK_SCRIPT],
      { cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', timeout: 60_000 },
    );

    expect(run.status).toBe(0);
    expect(JSON.parse(run.stdout.trim())).toEqual({ sent: true });
  }, 70_000);
});
