import { createHash, randomInt } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport } from '../src/index.js';

// Random streams of tool call pieces, the same generator and judge in every
// language. The generator knows which call each piece is meant for, and the
// judge reads only what was sent, what was meant and what came out: it holds
// no rule for joining pieces. A run prints its seed; PRISM_STREAM_SEED repeats
// it.

interface Piece { call: number; index: number | null; id: string; name: string; text: string }
interface Call { name: string; arguments: string }

const STREAMS = 5000;

/** The least share of streams that must give two or more calls as meant, one of them from pieces in several chunks: half of the least seen in ten seeds (840). */
const JOINED_FLOOR = 0.084;

/** xorshift32 on 32 bits without sign. */
function draws(seed: number): (n: number) => number {
  let x = seed >>> 0 || 1;

  return (n) => {
    x = (x ^ (x << 13)) >>> 0;
    x = (x ^ (x >>> 17)) >>> 0;
    x = (x ^ (x << 5)) >>> 0;

    return x % n;
  };
}

function stream(r: (n: number) => number): { chunks: Piece[][]; meant: Call[] } {
  const n = 1 + r(8);
  const mode = r(4);
  const reuse = r(16) === 0;
  const calls: { name: string; mark: number; text: string }[] = [];
  const chunks: Piece[][] = [];
  let last = 0;
  for (let i = 0; i < n; i += 1) {
    const first = calls.length === 0 || (calls.length < 4 && r(3) === 0);
    let k = calls.length;
    if (first) {
      const mark = reuse && k > 0 ? r(k) : k;
      calls.push({ name: 'fgh'.charAt(r(3)), mark, text: '' });
    } else {
      k = r(4) !== 0 ? last : r(calls.length);
    }
    const call = calls[k]!;
    let has: { index: boolean; id: boolean; name: boolean };
    if (mode === 0) has = { index: true, id: first, name: first };
    else if (mode === 1) has = { index: false, id: first || r(4) !== 0, name: first };
    else if (mode === 2) has = { index: false, id: false, name: first || r(4) === 0 };
    else {
      const index = r(2) === 1;
      const id = r(2) === 1;
      has = { index, id, name: first ? r(8) !== 0 : r(4) === 0 };
    }
    const text = `<${i}>`;
    call.text += text;
    last = k;
    const piece = { call: k, index: has.index ? call.mark : null, id: has.id ? 'abcd'.charAt(call.mark) : '', name: has.name ? call.name : '', text };
    if (i === 0 || r(2) === 0) {
      if (i > 0 && r(10) === 0) chunks.push([]);
      chunks.push([piece]);
    } else {
      chunks.at(-1)!.push(piece);
    }
  }

  return { chunks, meant: calls.map((call) => ({ name: call.name, arguments: call.text })) };
}

/** The exceptions a stream falls under, each with the calls it concerns, from what was sent and meant alone. */
function exceptions(chunks: Piece[][]): Map<string, Set<number>> {
  const found = new Map<string, Set<number>>();
  const add = (name: string, ...calls: number[]): void => { found.set(name, new Set([...found.get(name) ?? [], ...calls])); };
  const unmarked = (piece: Piece): boolean => piece.index === null && piece.id === '';
  const seen = new Set<number>();
  const owners = new Map<string, number>();
  let before: number[] = [];
  for (const chunk of chunks.filter((one) => one.length > 0)) {
    for (const piece of chunk) {
      const { call } = piece;
      const first = !seen.has(call);
      seen.add(call);
      const previous = before.at(-1);
      if (unmarked(piece) && chunk.length === 1 && previous !== undefined && call !== previous) add(first ? '3' : '1', call, previous);
      if (unmarked(piece) && piece.name !== '' && !first && (chunk.length > 1 || new Set(before).size > 1)) add('5', call);
      for (const mark of [piece.index === null ? null : `index ${piece.index}`, piece.id === '' ? null : `id ${piece.id}`]) {
        if (mark === null) continue;
        const owner = owners.get(mark) ?? call;
        owners.set(mark, owner);
        if (owner !== call) add('4', owner, call);
      }
    }
    before = chunk.map((piece) => piece.call);
  }

  return found;
}

function judge(chunks: Piece[][], meant: Call[], { calls, errors }: { calls: Call[]; errors: string[] }): string {
  if (errors.length > 0) return errors.length === 1 && calls.length === 0 ? 'failed' : 'WRONG';
  const text = (call: Call): string => `${call.name} ${call.arguments}`;
  if (calls.map(text).join('\n') === meant.map(text).join('\n')) return 'right';
  const excused = exceptions(chunks);
  if (excused.size === 0) return 'WRONG';
  const concerned = new Set([...excused.values()].flatMap((one) => [...one]));
  const left = calls.map(text);
  for (const [at, call] of meant.entries()) {
    if (concerned.has(at)) continue;
    const found = left.indexOf(text(call));
    if (found === -1) return 'WRONG';
    left.splice(found, 1);
  }

  return [...excused.keys()].sort().join(' + ');
}

async function received(format: 'chat_completions' | 'mistral', chunks: Piece[][]): Promise<{ calls: Call[]; errors: string[] }> {
  const data = (delta: object, finish: string | null): string => `data: ${JSON.stringify({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const body = chunks.map((pieces) => data({ tool_calls: pieces.map(({ index, id, name, text }) => ({ ...(index === null ? {} : { index }), ...(id === '' ? {} : { id }), type: 'function', function: { ...(name === '' ? {} : { name }), arguments: text } })) }, null)).join('')
    + data({}, 'tool_calls') + 'data: [DONE]\n\n';
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const pending = format === 'mistral'
    ? Prism.text().using('mistral', 'm', { apiKey: 'k', streamTransport })
    : Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' });
  const calls: Call[] = [];
  const errors: string[] = [];
  for await (const event of pending.withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) calls.push({ name: event.toolCall.name, arguments: event.toolCall.arguments as string });
    if (event instanceof ErrorEvent) errors.push(event.code);
  }

  return { calls, errors };
}

const given = process.env.PRISM_STREAM_SEED;
const seed = given === undefined || given === '' ? randomInt(1, 2 ** 32) : Number(given);

it('the generator and the exceptions are the ones every language uses', () => {
  const r = draws(387);
  const streams = Array.from({ length: STREAMS }, () => stream(r).chunks);
  const hash = (lines: string[]): string => createHash('sha256').update(lines.join('\n')).digest('hex');
  expect(hash(streams.map((chunks) => JSON.stringify(chunks.map((chunk) => chunk.map((piece) => [piece.call, piece.index, piece.id, piece.name, piece.text])))))).toBe('505836c67c1e040f16297b52e69a598b1ff570690f8f70b52786ea6a15206254');
  expect(hash(streams.map((chunks) => JSON.stringify(Object.fromEntries([...exceptions(chunks)].sort().map(([name, calls]) => [name, [...calls].sort()])))))).toBe('5981727a73a9605c42eb0096b7cc59b4d887211ff9c9ba5d2c76b5bfc69ba6b5');
});

describe.each(['chat_completions', 'mistral'] as const)('%s', (format) => {
  it(`${STREAMS} random streams give the calls that were meant, or fail, unless a named exception says why not`, async () => {
    process.stdout.write(`streamed calls, ${format}: PRISM_STREAM_SEED=${seed}\n`);
    expect(Number.isInteger(seed) && seed > 0 && seed < 2 ** 32).toBe(true);
    const r = draws(seed);
    const counts: Record<string, number> = {};
    const wrong: object[] = [];
    let joined = 0;
    for (let number = 1; number <= STREAMS; number += 1) {
      const { chunks, meant } = stream(r);
      const got = await received(format, chunks);
      const verdict = judge(chunks, meant, got);
      counts[verdict] = (counts[verdict] ?? 0) + 1;
      if (verdict === 'right' && meant.length > 1 && meant.some((_, call) => chunks.filter((chunk) => chunk.some((piece) => piece.call === call)).length > 1)) joined += 1;
      if (verdict === 'WRONG') wrong.push({ seed, number, chunks: JSON.stringify(chunks), meant, got });
    }
    process.stdout.write(`streamed calls, ${format}: ${JSON.stringify(counts)}, ${joined} right with several calls and one of them in several chunks\n`);
    expect(wrong).toEqual([]);
    expect(counts.right).toBeGreaterThan(STREAMS / 4);
    expect(joined, 'streams with several calls, one of them joined from several chunks').toBeGreaterThanOrEqual(STREAMS * JOINED_FLOOR);
  }, 60_000);
});
