import { describe, expect, it } from 'vitest';
import { Corpus } from '@particle-academy/prism-conformance';
import * as lib from '../src/index.js';
import * as driver from '../conformance/driver.mjs';

/**
 * A probe counts as having caught its defect only when the compared output
 * differs by bytes.
 *
 * A row can also fail because the probe itself threw, or because the builder
 * raised an error that carries no code. Neither is a detection: both say the
 * probe broke, not that the corpus caught anything. If they were counted, a
 * mutation that crashed the driver would pass for one the corpus discriminates.
 *
 * These rows feed hand-built report documents, so what is checked is the
 * verdict on known bytes, not a second copy of the rule.
 */

const corpus = Corpus.open();
const LANGUAGE = 'ts';

type Row = Record<string, unknown>;

function documents(results: Row[]): { suite: string; results: Row[] }[] {
  return [{ suite: 'synthetic', results }];
}

const judgeProbe = (driver as Record<string, unknown>).judgeProbe as
  | ((docs: unknown) => { detected: Record<string, string[]>; guardFailures: string[] })
  | undefined;

const probeVerdict = (driver as Record<string, unknown>).probeVerdict as
  | ((docs: unknown, expected: string[]) => { ok: boolean; missing: string[]; unexpected: string[]; guardFailures: string[] })
  | undefined;

describe('what counts as a detection', () => {
  it('a row the probe threw on is a guard failure, not a detection', () => {
    expect(typeof judgeProbe).toBe('function');

    const verdict = judgeProbe!(documents([{ id: 'a', status: 'fail', reason: 'threw: boom' }]));

    expect(verdict.detected).toEqual({});
    expect(verdict.guardFailures).toEqual(['synthetic/a: threw: boom']);
  });

  it('a row that threw while rehydrating is a guard failure, not a detection', () => {
    expect(typeof judgeProbe).toBe('function');

    const verdict = judgeProbe!(documents([{ id: 'b', status: 'fail', reason: 'threw while rehydrating: boom' }]));

    expect(verdict.detected).toEqual({});
    expect(verdict.guardFailures).toEqual(['synthetic/b: threw while rehydrating: boom']);
  });

  it('an error with no code is a guard failure, not a detection', () => {
    expect(typeof judgeProbe).toBe('function');

    const verdict = judgeProbe!(
      documents([{ id: 'c', status: 'fail', expected: 'invalid_request', actual: 'unmapped:boom' }]),
    );

    expect(verdict.detected).toEqual({});
    expect(verdict.guardFailures).toEqual(['synthetic/c: unmapped:boom']);
  });

  it('a failure whose compared bytes are equal is a guard failure, not a detection', () => {
    expect(typeof judgeProbe).toBe('function');

    const verdict = judgeProbe!(documents([{ id: 'd', status: 'fail', expected: '{"a":1}', actual: '{"a":1}' }]));

    expect(verdict.detected).toEqual({});
    expect(verdict.guardFailures).toEqual(['synthetic/d: compared bytes are equal']);
  });

  it('a failure whose compared bytes differ is a detection', () => {
    expect(typeof judgeProbe).toBe('function');

    const verdict = judgeProbe!(
      documents([
        { id: 'e', status: 'fail', expected: '{"a":1}', actual: '{"a":2}' },
        { id: 'f', status: 'pass' },
        { id: 'g', status: 'skip', reason: 'not ported' },
      ]),
    );

    expect(verdict.detected).toEqual({ synthetic: ['e'] });
    expect(verdict.guardFailures).toEqual([]);
  });
});

describe('the probe check itself', () => {
  it('fails a mutation that changes nothing', async () => {
    expect(typeof probeVerdict).toBe('function');

    const mutant = corpus.probes().probes.find((probe) => probe.kind === 'mutant' && probe.languages.includes(LANGUAGE));
    const declared = Object.entries(corpus.expectedProbeFailures(mutant!.id, LANGUAGE))
      .flatMap(([suite, ids]) => ids.map((id) => `${suite}/${id}`))
      .sort();

    // The identity mutation: the faithful run, judged as if it were the mutant.
    const identity = await driver.runCorpus({ lib, corpus, probe: 'faithful', language: LANGUAGE });
    const verdict = probeVerdict!(identity, declared);

    expect(declared.length).toBeGreaterThan(0);
    expect(verdict.ok).toBe(false);
    expect(verdict.missing).toEqual(declared);
  });

  it('fails a mutation whose only failures are probe errors', () => {
    expect(typeof probeVerdict).toBe('function');

    const verdict = probeVerdict!(documents([{ id: 'a', status: 'fail', reason: 'threw: boom' }]), ['synthetic/a']);

    expect(verdict.ok).toBe(false);
    expect(verdict.missing).toEqual(['synthetic/a']);
    expect(verdict.guardFailures).toEqual(['synthetic/a: threw: boom']);
  });

  it('fails a mutation whose only failures are uncoded errors', () => {
    expect(typeof probeVerdict).toBe('function');

    const verdict = probeVerdict!(
      documents([{ id: 'c', status: 'fail', expected: 'invalid_request', actual: 'unmapped:boom' }]),
      ['synthetic/c'],
    );

    expect(verdict.ok).toBe(false);
    expect(verdict.guardFailures).toEqual(['synthetic/c: unmapped:boom']);
  });

  it('passes a mutation that differs by bytes on exactly the declared rows', () => {
    expect(typeof probeVerdict).toBe('function');

    const verdict = probeVerdict!(
      documents([{ id: 'e', status: 'fail', expected: '{"a":1}', actual: '{"a":2}' }]),
      ['synthetic/e'],
    );

    expect(verdict).toEqual({ ok: true, missing: [], unexpected: [], guardFailures: [] });
  });
});

describe('every shipped mutant', () => {
  // Read straight off the report rows: a mutant whose failures include a throw
  // or an uncoded error is measuring the driver, not the corpus.
  for (const probe of corpus.probes().probes.filter((p) => p.kind === 'mutant' && p.languages.includes(LANGUAGE))) {
    it(`${probe.id} fails only by differing bytes`, async () => {
      const docs = await driver.runCorpus({ lib, corpus, probe: probe.id, language: LANGUAGE });
      const broken = docs.flatMap((doc) =>
        doc.results
          .filter((row) => row.status === 'fail')
          .filter(
            (row) =>
              !('expected' in row) ||
              !('actual' in row) ||
              (typeof row.actual === 'string' && row.actual.startsWith('unmapped:')) ||
              JSON.stringify(row.expected) === JSON.stringify(row.actual),
          )
          .map((row) => `${doc.suite}/${row.id}`),
      );

      expect(broken).toEqual([]);
    });
  }
});
