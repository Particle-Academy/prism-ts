import { describe, expect, it } from 'vitest';
import { receivedCallIds } from '../src/internal/mint-call-id.js';

// The minting seam, with its random source injected so a collision can be
// forced: a minted id that is already taken (in the response or in the
// request's history) is drawn again, and Mistral's 9 letters and digits come
// from bytes drawn without modulo bias. Assertions read only the ids returned.

/** A random source that hands out the given byte runs in order, then repeats the last. */
function scripted(...runs: number[][]): (size: number) => Uint8Array {
  let next = 0;
  return (size: number): Uint8Array => {
    const run = runs[Math.min(next, runs.length - 1)]!;
    next += 1;
    return Uint8Array.from({ length: size }, (_unused, at) => run[at % run.length]!);
  };
}

describe('receivedCallIds', () => {
  it('chat: a mint equal to an id in the history is drawn again', () => {
    const taken = `call_${'00'.repeat(16)}`;
    const ids = receivedCallIds([''], 'call_hex', [taken], scripted([0x00], [0x01]));
    expect(ids).toEqual([`call_${'01'.repeat(16)}`]);
  });

  it('chat: a mint equal to another id of the response is drawn again', () => {
    const ids = receivedCallIds(['', `call_${'00'.repeat(16)}`], 'call_hex', [], scripted([0x00], [0x02]));
    expect(ids).toEqual([`call_${'02'.repeat(16)}`, `call_${'00'.repeat(16)}`]);
  });

  it('chat: two empty ids drawn alike are made distinct', () => {
    const ids = receivedCallIds(['', ''], 'call_hex', [], scripted([0x03], [0x03], [0x04]));
    expect(ids).toEqual([`call_${'03'.repeat(16)}`, `call_${'04'.repeat(16)}`]);
  });

  it('mistral: a mint equal to an id in the history is drawn again', () => {
    // Byte 0 is 'A', byte 1 is 'B'.
    const ids = receivedCallIds([''], 'mistral', ['AAAAAAAAA'], scripted([0], [1]));
    expect(ids).toEqual(['BBBBBBBBB']);
  });

  it('mistral: bytes that would bias the alphabet are skipped, never folded in', () => {
    // 248 and above are drawn again; 61 is the last character, '9'.
    const ids = receivedCallIds([''], 'mistral', [], scripted([255, 248, 61]));
    expect(ids).toEqual(['999999999']);
  });

  it('a visible id is kept, and is never drawn', () => {
    expect(receivedCallIds(['keep', '\u180e'], 'mistral', [], () => { throw new Error('drawn'); })).toEqual(['keep', '\u180e']);
  });
});
