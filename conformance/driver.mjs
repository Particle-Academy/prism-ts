// Drives prism-ts from a corpus builder script.
//
// The library is INJECTED rather than imported, so the CLI can run the built
// package while the probe test runs the source — same driver, same corpus, same
// mutations, one code path.

import { compare } from '@particle-academy/prism-conformance';
import { mutate, mutateRehydration } from './mutations.mjs';
import { parseStream, violations } from './stream.mjs';

/**
 * Typed at the boundary so the probe test — which is TypeScript — gets real
 * types out of this module rather than a wall of implicit `any`.
 *
 * @typedef {typeof import('../src/index.js')} Library
 * @typedef {import('@particle-academy/prism-conformance').Corpus} Corpus
 * @typedef {import('@particle-academy/prism-conformance').Suite} Suite
 * @typedef {import('@particle-academy/prism-conformance').Language} Language
 * @typedef {{ id: string, status: 'pass' | 'skip' | 'fail', reason?: string | null, expected?: string, actual?: string }} CaseResult
 * @typedef {{ corpus_version: string, corpus_digest: string, language: string, suite: string, probe: string, results: CaseResult[] }} ReportDocument
 */

/** @type {Language} */
export const LANGUAGE = 'ts';

/**
 * Tagged constructs, as constructor arguments in canonical order.
 *
 * The corpus names a construct's arguments by their canonical (PHP) names; the
 * call SEQUENCE and the argument NAMES are the contract, the positional order
 * of any one language is not. This table is where the two meet.
 */
const CONSTRUCTS = {
  UserMessage: ['content', 'additionalContent', 'additionalAttributes'],
  AssistantMessage: ['content', 'toolCalls', 'additionalContent', 'toolApprovalRequests'],
  SystemMessage: ['content'],
  ToolResultMessage: ['toolResults', 'toolApprovalResponses'],
  ToolCall: ['id', 'name', 'arguments', 'resultId', 'reasoningId', 'reasoningSummary'],
  ToolResult: ['toolCallId', 'toolName', 'args', 'result', 'toolCallResultId', 'artifacts'],
  Usage: ['promptTokens', 'completionTokens', 'cacheWriteInputTokens', 'cacheReadInputTokens', 'thoughtTokens', 'cost', 'cacheWrite5mInputTokens', 'cacheWrite1hInputTokens'],
  Meta: ['id', 'model', 'rateLimits', 'serviceTier'],
  ProviderTool: ['type', 'name', 'options'],
};

function isObject(value) {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** Turn a `{"$": "..."}` construct into a real value object, depth first. */
export function hydrate(lib, value) {
  if (Array.isArray(value)) return value.map((item) => hydrate(lib, item));

  if (!isObject(value) || !('$' in value)) return value;

  const tag = value.$;

  if (tag === 'UsageAggregate') {
    const builder = new lib.ResponseBuilder();
    const conserved = (usage) => {
      if (usage.cacheWrite5mInputTokens !== null && usage.cacheWrite1hInputTokens !== null &&
        usage.cacheWriteInputTokens !== usage.cacheWrite5mInputTokens + usage.cacheWrite1hInputTokens) {
        throw new Error('Reported cache-write total disagrees with lifetime split.');
      }
    };
    for (const step of value.steps) {
      const usage = hydrate(lib, step);
      conserved(usage);
      builder.addStep(new lib.TextStep({ text: '{}', finishReason: lib.FinishReason.Stop, usage, meta: new lib.Meta('', '') }));
    }
    const usage = builder.toResponse().usage;
    conserved(usage);
    for (const [key, expected] of Object.entries(value.expected)) {
      if (usage.toObject()[key] !== expected) throw new Error(`Independent cache-write aggregate failed: ${key}`);
    }
    return usage;
  }

  if (tag === 'ToolChoice') return lib.toolChoiceFromName(value.case);
  if (tag === 'Tool') return hydrateTool(lib, value);
  if (MEDIA.has(tag)) return hydrateMedia(lib, value);
  if (tag === 'StringSchema') return new lib.StringSchema(value.name, value.description);
  if (tag === 'ObjectSchema') {
    return new lib.ObjectSchema(value.name, value.description, hydrate(lib, value.properties ?? []), {
      requiredFields: value.requiredFields ?? [],
    });
  }

  const parameters = CONSTRUCTS[tag];

  if (parameters === undefined) throw new Error(`Unknown construct ${tag}.`);

  const Construct = lib[tag];

  if (typeof Construct !== 'function') throw new Error(`The port exports no ${tag}.`);

  // Trailing arguments the case did not name are left off entirely so the
  // constructor's own defaults apply, rather than being forced to undefined.
  const args = parameters.map((name) => (name in value ? hydrate(lib, value[name]) : undefined));

  while (args.length > 0 && args.at(-1) === undefined) args.pop();

  return new Construct(...args);
}

/** The media constructs, built from a `from` discriminator rather than positional arguments. */
const MEDIA = new Set(['Image', 'Audio', 'Video', 'Document']);

/**
 * Build media the way a caller would, dispatching on the case's `from`.
 *
 * Never from a local path: a golden generated that way would record bytes read
 * off the machine that generated it. Raw content arrives as a UTF-8 string and
 * is encoded here, because the port takes bytes.
 *
 * A document's title is set with `titled()`. The reference passes it as the
 * factory's second argument, where this port's factories keep their base
 * meaning (the mime type) -- a deliberate divergence recorded in Document
 * itself. The corpus names the VALUE, so both routes meet at the same stored
 * form.
 */
function hydrateMedia(lib, spec) {
  const Construct = lib[spec.$];

  if (typeof Construct !== 'function') throw new Error(`The port exports no ${spec.$}.`);

  const isDocument = spec.$ === 'Document';
  const mimeType = spec.mimeType ?? null;
  const title = spec.title ?? null;

  if (!isDocument && title !== null) throw new Error('Only a Document has a title.');

  let media;

  switch (spec.from) {
    case 'url':
      media = Construct.fromUrl(spec.url, mimeType);
      break;
    case 'base64':
      media = Construct.fromBase64(spec.base64, mimeType);
      break;
    case 'rawContent':
      media = Construct.fromRawContent(new TextEncoder().encode(spec.rawContent), mimeType);
      break;
    case 'fileId':
      media = Construct.fromFileId(spec.fileId);
      break;
    case 'text':
      if (!isDocument) throw new Error('Only a Document is built from text.');
      media = Construct.fromText(spec.text);
      break;
    case 'chunks':
      if (!isDocument) throw new Error('Only a Document is built from chunks.');
      media = Construct.fromChunks(spec.chunks);
      break;
    default:
      throw new Error(`Unknown media source ${spec.from}.`);
  }

  if (title !== null) media.titled(title);
  if (spec.filename !== undefined) media.as(spec.filename);

  return media;
}

function hydrateTool(lib, spec) {
  let tool = new lib.Tool().as(spec.as).for(spec.for);

  for (const parameter of spec.parameters ?? []) {
    const Schema = { string: lib.StringSchema, number: lib.NumberSchema, boolean: lib.BooleanSchema }[parameter.type];

    if (Schema === undefined) throw new Error(`Unknown parameter type ${parameter.type}.`);

    tool = tool.withParameter(new Schema(parameter.name, parameter.description), parameter.required ?? true);
  }

  if (spec.providerOptions !== undefined) tool = tool.withProviderOptions(spec.providerOptions);

  // A tool needs a handler to be a tool, but the corpus never invokes one:
  // these suites pin mapping, not execution.
  return tool.using(() => 'conformance');
}

/** Replay a builder script against a fresh pending request. */
/**
 * The parser for the provider a case's builder names.
 *
 * Read from the SCRIPT rather than from the built request, so all three
 * languages answer this the same way: a request object exposes its provider
 * differently in each, and the script is the one shared artifact.
 *
 * This assumed OpenAI until 2026-09-05, which is the mechanical reason no
 * Anthropic row could exist in the corpus -- and therefore why G-48, reasoning
 * tokens dropped in all three languages, was invisible to every cross-language
 * check that existed.
 */
function parseFor(lib, script) {
  const provider = script.find((step) => step.call === 'using')?.args?.[0];

  if (script[0]?.call === 'structured') {
    const providers = { openai: [lib.OpenAI, '/responses'], anthropic: [lib.Anthropic, '/messages'], mistral: [lib.Mistral, '/chat/completions'] };
    const selected = providers[provider];
    if (selected === undefined) throw new Error(`No structured response-parse handler for provider ${provider}.`);
    return async (request, response) => {
      let calls = 0;
      const [Provider, endpoint] = selected;
      const native = new Provider({ apiKey: 'conformance-only', url: 'https://conformance.invalid/v1',
        transport: async (outbound) => {
          calls += 1;
          if (outbound.url !== `https://conformance.invalid/v1${endpoint}` || outbound.method !== 'POST') {
            throw new Error('Unexpected structured fixture request.');
          }
          return { status: 200, headers: {}, body: response, rawBody: lib.canonicalJson(response) };
        },
      });
      const parsed = await native.structured(request);
      if (calls !== 1) throw new Error('The structured fixture must make exactly one request.');
      return parsed;
    };
  }

  switch (provider) {
    case 'openai':
      return lib.parseTextResponse;
    case 'anthropic':
      return lib.parseAnthropicTextResponse;
    default:
      throw new Error(`No response-parse handler wired for provider ${provider}.`);
  }

}

export function pending(lib, script) {
  const structured = script?.[0]?.call === 'structured';
  if (structured && (script[0].args ?? []).length !== 0) {
    throw new Error('The structured factory takes no arguments.');
  }
  let request = structured ? lib.Prism.structured() : lib.Prism.text();

  for (const step of structured ? script.slice(1) : script ?? []) {
    if (typeof request[step.call] !== 'function') {
      throw new Error(`The port's builder has no method ${step.call}.`);
    }

    request = request[step.call](...(step.args ?? []).map((argument) => hydrate(lib, argument)));
  }

  return request;
}

function buildBody(lib, request, probe) {
  const body = request.provider() === 'anthropic'
    ? lib.buildAnthropicRequestBody(request) : lib.buildRequestBody(request);
  return mutate(probe, 'requestBody', body, { lib, request });
}

function rehydrate(lib, tag, object, probe) {
  const mutated = mutateRehydration(probe, { lib, tag, object });

  if (mutated !== null) return mutated;

  const Construct = lib[tag];

  if (typeof Construct?.fromObject !== 'function') {
    throw new Error(`The port cannot rebuild a ${tag}: no fromObject.`);
  }

  return Construct.fromObject(object);
}

/**
 * Evaluate one case.
 *
 * Returns `{ expected, actual }` for the primary assertion, plus an optional
 * `secondary` for the roundtrip suite's rehydration half — which is reported as
 * an ordinary fail on the same case id, because a value object that serialises
 * correctly and rebuilds wrong is exactly the defect this corpus exists to
 * catch, and hiding it behind its own status would let it be filtered out.
 */
async function evaluate(lib, manifest, testCase, probe) {
  switch (manifest.kind) {
    case 'stream-parse': {
      if (manifest.comparison.mode !== 'stream-properties' || manifest.comparison.exact_trace_gap !== 'G-125') {
        throw new Error('Stream property comparison requires the explicit G-125 trace divergence.');
      }
      const trace = await parseStream(lib, testCase);
      const actual = lib.canonicalJson(trace);
      const match = actual === testCase.expect.result_json;
      return {
        expected: '[]', actual: lib.canonicalJson(violations(trace, testCase.properties)),
        traceComparison: { status: match ? 'match' : 'known-divergence', gap: match ? null : 'G-125', expected: testCase.expect.result_json, actual },
      };
    }
    case 'request-payload': {
      const request = pending(lib, testCase.builder).toRequest();

      return { expected: testCase.expect.body_json, actual: lib.canonicalJson(buildBody(lib, request, probe)) };
    }

    case 'response-parse': {
      const request = pending(lib, testCase.builder).toRequest();
      const parsed = (await parseFor(lib, testCase.builder)(request, testCase.response)).toObject();

      return {
        expected: testCase.expect.result_json,
        actual: lib.canonicalJson(mutate(probe, 'parsedResult', parsed, { lib, request })),
      };
    }

    case 'roundtrip': {
      const subject = hydrate(lib, testCase.subject);
      const serialize = (value) => lib.canonicalJson(mutate(probe, 'serialized', value.toObject(), { lib }));
      const actual = serialize(subject);

      if (testCase.expect.rehydrates !== true) {
        return { expected: testCase.expect.serialized_json, actual };
      }

      return {
        expected: testCase.expect.serialized_json,
        actual,
        // Rebuild from what would actually have been STORED — the serialized
        // form — and require re-serialising it to return the identical bytes.
        secondary: () => ({
          expected: actual,
          actual: serialize(rehydrate(lib, testCase.subject.$, JSON.parse(actual), probe)),
          reason: 'rehydrated and re-serialised to different bytes',
        }),
      };
    }

    case 'error-code': {
      let code = 'no_error';

      try {
        const request = pending(lib, testCase.builder).toRequest();

        buildBody(lib, request, probe);
      } catch (error) {
        // Codes only. Prose is idiomatic per language and pinning it would hold
        // every implementation to a translation.
        code = typeof error?.code === 'string' ? error.code : `unmapped:${error?.message}`;
      }

      return { expected: testCase.expect.error_code, actual: code };
    }

    case 'container-identity': {
      // The one suite with no decoded input: it can only be answered by parsing
      // the raw text, which is what proves the raw-string channel is wired to
      // something rather than merely present.
      const left = JSON.stringify(JSON.parse(testCase.left_raw));
      const right = JSON.stringify(JSON.parse(testCase.right_raw));

      return {
        expected: lib.canonicalJson(testCase.expect.equal_after_parse),
        actual: lib.canonicalJson(left === right),
      };
    }

    default:
      throw new Error(`Unknown suite kind ${manifest.kind}.`);
  }
}

/**
 * Run one suite, returning a row for EVERY case including the skipped ones.
 *
 * @param {{ lib: Library, suite: Suite, probe?: string, language?: Language }} options
 * @returns {Promise<CaseResult[]>}
 */
export async function runSuite({ lib, suite, probe = 'faithful', language = LANGUAGE }) {
  /** @type {CaseResult[]} */
  const results = [];

  for (const testCase of suite.cases(language)) {
    if (testCase.skipped) {
      results.push({ id: testCase.id, status: 'skip', reason: testCase.skipReason });

      continue;
    }

    let outcome;

    try {
      outcome = await evaluate(lib, suite.manifest, testCase, probe);
    } catch (error) {
      results.push({ id: testCase.id, status: 'fail', reason: `threw: ${error?.message ?? String(error)}` });

      continue;
    }

    const traceDetails = outcome.traceComparison === undefined ? {} : { trace_comparison: outcome.traceComparison };
    if (!compare(outcome.expected, outcome.actual, testCase.tolerance)) {
      results.push({ id: testCase.id, status: 'fail', expected: outcome.expected, actual: outcome.actual, ...traceDetails });

      continue;
    }

    if (outcome.secondary === undefined) {
      results.push({ id: testCase.id, status: 'pass', ...traceDetails });

      continue;
    }

    let secondary;

    try {
      secondary = outcome.secondary();
    } catch (error) {
      results.push({ id: testCase.id, status: 'fail', reason: `threw while rehydrating: ${error?.message ?? String(error)}` });

      continue;
    }

    results.push(
      compare(secondary.expected, secondary.actual, testCase.tolerance)
        ? { id: testCase.id, status: 'pass' }
        : { id: testCase.id, status: 'fail', reason: secondary.reason, expected: secondary.expected, actual: secondary.actual },
    );
  }

  return results;
}

/**
 * Run every requested suite and return one report document per suite.
 *
 * @param {{ lib: Library, corpus: Corpus, suiteIds?: string[], probe?: string, language?: Language }} options
 * @returns {Promise<ReportDocument[]>}
 */
export async function runCorpus({ lib, corpus, suiteIds, probe = 'faithful', language = LANGUAGE }) {
  const documents = [];
  for (const suiteId of suiteIds ?? corpus.suiteIds()) {
      // A `security-corpus` suite is not run from here, and reporting nothing
      // for it is correct rather than a gap. Those suites have no `expect`:
      // each row records what every language PRODUCED, per language, and the
      // comparison lives in the family's own three repositories (e.g.
      // `prism-memory-ts/test/vector-storage-corpus.test.ts` and its two
      // siblings), where the code under test actually is. This runner drives
      // the port through the five golden-based kinds and nothing else.
      //
      // Named on stderr rather than skipped silently, for the same reason the
      // reference runner names it: a suite whose kind is a typo would otherwise
      // be run by nothing at all and report as fine.
      if (corpus.suite(suiteId).manifest.kind === 'security-corpus') {
        process.stderr.write(`${suiteId}: security-corpus, run in the family's own repos — not from here.\n`);
        continue;
      }
    documents.push({
      corpus_version: corpus.version,
      corpus_digest: corpus.digest(),
      language,
      suite: suiteId,
      probe,
      results: await runSuite({ lib, suite: corpus.suite(suiteId), probe, language }),
    });
  }
  return documents;
}

/**
 * The failing case ids per suite, which is what a probe is measured on.
 *
 * @param {ReportDocument[]} documents
 * @returns {Record<string, string[]>}
 */
export function failuresBySuite(documents) {
  /** @type {Record<string, string[]>} */
  const failures = {};

  for (const document of documents) {
    const ids = document.results.filter((result) => result.status === 'fail').map((result) => result.id);

    if (ids.length > 0) failures[document.suite] = ids;
  }

  return failures;
}

/**
 * What a probe actually caught, kept apart from what merely broke.
 *
 * A row is a DETECTION only when it carries both compared values and they
 * differ by bytes. A row that failed because the probe threw, or because the
 * builder raised an error with no code, measures the driver rather than the
 * corpus, so it is a guard failure and never counts as catching anything.
 *
 * `failuresBySuite` stays as it is: the CLI exits non-zero on any failing row,
 * which is the right answer for an ordinary run.
 *
 * @param {ReportDocument[]} documents
 * @returns {{ detected: Record<string, string[]>, guardFailures: string[] }}
 */
export function judgeProbe(documents) {
  /** @type {Record<string, string[]>} */
  const detected = {};
  /** @type {string[]} */
  const guardFailures = [];

  for (const document of documents) {
    const ids = [];

    for (const result of document.results) {
      if (result.status !== 'fail') continue;

      const problem = guardProblem(result);

      if (problem === null) ids.push(result.id);
      else guardFailures.push(`${document.suite}/${result.id}: ${problem}`);
    }

    if (ids.length > 0) detected[document.suite] = ids;
  }

  return { detected, guardFailures };
}

/** Why a failing row is not a detection, or null when it is one. */
function guardProblem(result) {
  if (!('expected' in result) || !('actual' in result)) {
    return typeof result.reason === 'string' ? result.reason : 'failed with nothing compared';
  }

  if (typeof result.actual === 'string' && result.actual.startsWith('unmapped:')) return result.actual;

  if (JSON.stringify(result.expected) === JSON.stringify(result.actual)) return 'compared bytes are equal';

  return null;
}

/**
 * A probe's verdict against the set of `suite/id` rows it is declared to fail.
 *
 * It passes only when the detections are exactly that set and nothing failed
 * for any other reason. A mutation that changes nothing detects nothing, so it
 * is missing every declared row and fails.
 *
 * @param {ReportDocument[]} documents
 * @param {string[]} expected
 */
export function probeVerdict(documents, expected) {
  const { detected, guardFailures } = judgeProbe(documents);
  const observed = Object.entries(detected).flatMap(([suite, ids]) => ids.map((id) => `${suite}/${id}`));
  const observedSet = new Set(observed);
  const expectedSet = new Set(expected);
  const missing = expected.filter((id) => !observedSet.has(id));
  const unexpected = observed.filter((id) => !expectedSet.has(id)).sort();

  return {
    ok: missing.length === 0 && unexpected.length === 0 && guardFailures.length === 0 && expected.length > 0,
    missing,
    unexpected,
    guardFailures,
  };
}
