import type { JsonObject, JsonValue } from '../../json.js';
import { isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';

/** Anthropic's limit on `cache_control` breakpoints in one request, the top-level automatic one included. */
export const MAX_CACHE_BREAKPOINTS = 4;

/**
 * Block types a breakpoint can never sit on. A mark meant for a message goes
 * on its final block that is none of these, as in the reference.
 */
export const UNCACHEABLE_TYPES: readonly string[] = ['thinking', 'redacted_thinking', 'fallback', 'connector_text'];

/** The lifetimes Anthropic accepts. A mark without one lives five minutes. */
const TTLS = ['5m', '1h'] as const;

type Ttl = (typeof TTLS)[number];

/**
 * Where a mark came from, which decides whether it may be dropped:
 *
 *   - `explicit`: the caller placed it (a message's, system prompt's or tool's
 *     `cacheType`, `tool_result_cache_type`, or a mark already in replayed
 *     stored content). Never dropped: a request that cannot keep it is refused.
 *   - `derived`: placed here from a message's cache hint (`withCacheHint`).
 *   - `automatic`: the request's top-level `cache_control`.
 *
 * Derived and automatic marks are dropped first, so that the caller's own
 * marks are what decide whether a request can be sent.
 */
export type CacheMarkOrigin = 'explicit' | 'derived' | 'automatic';

/** A mark dropped from the request, and why. */
export interface DroppedCacheMark {
  readonly origin: Exclude<CacheMarkOrigin, 'explicit'>;
  readonly reason: 'breakpoint_limit' | 'ttl_order';
}

/** Anything carrying provider options: a message or a tool. */
interface CarriesProviderOptions {
  providerOptions(path: string): JsonValue | undefined;
}

/**
 * The `cache_control` a message, system prompt or tool asks for through its
 * provider options (`cacheType`, `cacheTtl`), or null when it asks for none.
 * The same options and the same output as the reference: an unset or empty
 * `cacheType` asks for nothing, and `cacheTtl` is added only when set.
 */
export function cacheControlOf(source: CarriesProviderOptions): JsonObject | null {
  const type = source.providerOptions('cacheType');
  const ttl = source.providerOptions('cacheTtl');

  if (type === undefined || type === null || type === false || type === '' || type === 0) return null;

  const control: JsonObject = { type };
  if (ttl !== undefined && ttl !== null && ttl !== false && ttl !== '' && ttl !== 0) control.ttl = ttl;

  return control;
}

/**
 * Put `control` on the final block of `blocks` (among `candidates`, when given)
 * that can carry one, replacing that block in `blocks` with a marked copy so
 * that a caller's stored block is never written to. Returns the marked copy,
 * or null when no block can carry a mark.
 */
export function markFinalBlock(blocks: JsonValue[], control: JsonObject, candidates: readonly JsonValue[] = blocks): JsonObject | null {
  for (let index = candidates.length - 1; index >= 0; index -= 1) {
    const block = candidates[index];
    if (!isJsonObject(block) || UNCACHEABLE_TYPES.includes(String(block.type))) continue;
    const at = blocks.indexOf(block);
    if (at === -1) continue;
    const marked: JsonObject = { ...block, cache_control: { ...control } };
    blocks[at] = marked;

    return marked;
  }

  return null;
}

interface Mark {
  readonly holder: JsonObject;
  readonly origin: CacheMarkOrigin;
  readonly ttl: Ttl;
}

/**
 * Checks every `cache_control` mark in a BUILT Anthropic request body, and
 * drops or refuses what Anthropic would answer with a 400:
 *
 *   1. A mark that is not `{type: 'ephemeral'}` with an optional `ttl` of
 *      `5m` or `1h` is refused.
 *   2. Longer lifetimes must come first, in render order (tools, then system,
 *      then messages, then the automatic mark on the last block). A 1h mark
 *      after a 5m one drops the derived or automatic mark of the pair, and is
 *      refused when both are explicit.
 *   3. An explicit mark on the block the automatic mark would land on, with a
 *      different lifetime, is refused.
 *   4. More than four marks: automatic first, then derived marks (the latest
 *      first) are dropped; a request whose explicit marks alone exceed four is
 *      refused.
 *
 * Marks are found by walking the whole request, not by trusting how they were
 * placed, so a mark arriving in replayed stored content or anywhere else is
 * counted and checked like the rest. Only tool inputs and input schemas are
 * not walked: they are data, where a key named `cache_control` is a field.
 *
 * `origins` names the derived and automatic marks; any other mark is explicit.
 *
 * @throws PrismError code `invalid_cache_control`
 * @throws PrismError code `cache_breakpoint_conflict`
 */
export function enforceCacheBreakpoints(body: JsonObject, origins: ReadonlyMap<JsonObject, CacheMarkOrigin>): DroppedCacheMark[] {
  const marks: Mark[] = [];
  const collect = (value: JsonValue | undefined): void => {
    if (Array.isArray(value)) { value.forEach(collect); return; }
    if (!isJsonObject(value)) return;
    for (const [key, child] of Object.entries(value)) {
      if (key === 'input' || key === 'input_schema') continue;
      if (key === 'cache_control') { marks.push({ holder: value, origin: origins.get(value) ?? 'explicit', ttl: ttlOf(child) }); continue; }
      collect(child);
    }
  };
  collect(body.tools);
  collect(body.system);
  collect(body.messages);
  if ('cache_control' in body) marks.push({ holder: body, origin: 'automatic', ttl: ttlOf(body.cache_control) });

  const dropped: DroppedCacheMark[] = [];
  const drop = (mark: Mark, reason: DroppedCacheMark['reason']): void => {
    if (mark.origin === 'explicit') return;
    marks.splice(marks.indexOf(mark), 1);
    delete mark.holder.cache_control;
    dropped.push({ origin: mark.origin, reason });
  };

  // The automatic mark lands on the last block that can carry one; an explicit
  // mark already there must agree with it.
  const automatic = marks.find((mark) => mark.origin === 'automatic');
  const landing = automatic === undefined ? undefined : marks.find((mark) => mark.holder === lastCacheableBlock(body.messages));
  if (automatic !== undefined && landing !== undefined && landing.ttl !== automatic.ttl) {
    if (landing.origin === 'explicit') throw PrismError.cacheBreakpointConflict('an explicit cache mark on the last block has a different TTL from the request-level cache_control');
    drop(landing, 'ttl_order');
  }

  for (let pair = ttlInversion(marks); pair !== null; pair = ttlInversion(marks)) {
    const droppable = pair.filter((mark) => mark.origin !== 'explicit').sort((a, b) => rank(a) - rank(b));
    if (droppable.length === 0) throw PrismError.cacheBreakpointConflict('a cache mark with a 1h TTL follows one with a 5m TTL');
    drop(droppable[0]!, 'ttl_order');
  }

  while (marks.length > MAX_CACHE_BREAKPOINTS) {
    const next = marks.find((mark) => mark.origin === 'automatic') ?? marks.filter((mark) => mark.origin === 'derived').at(-1);
    if (next === undefined) throw PrismError.cacheBreakpointConflict(`the request carries more than ${MAX_CACHE_BREAKPOINTS} cache marks`);
    drop(next, 'breakpoint_limit');
  }

  return dropped;
}

/** Automatic before derived: the order droppable marks give way in. */
function rank(mark: Mark): number {
  return mark.origin === 'automatic' ? 0 : 1;
}

/** The first pair (a 5m mark, a later 1h mark), or null. */
function ttlInversion(marks: readonly Mark[]): [Mark, Mark] | null {
  const short = marks.find((mark) => mark.ttl === '5m');
  if (short === undefined) return null;
  const long = marks.slice(marks.indexOf(short) + 1).find((mark) => mark.ttl === '1h');

  return long === undefined ? null : [short, long];
}

/**
 * A mark's lifetime, after checking the mark is one Anthropic accepts: an
 * object holding `type: 'ephemeral'` and, optionally, a `ttl` of `5m` or `1h`,
 * and nothing else.
 *
 * @throws PrismError code `invalid_cache_control`
 */
function ttlOf(control: JsonValue | undefined): Ttl {
  if (!isJsonObject(control) || control.type !== 'ephemeral' || Object.keys(control).some((key) => key !== 'type' && key !== 'ttl')) {
    throw PrismError.invalidCacheControl();
  }
  if (control.ttl === undefined) return '5m';
  const ttl = TTLS.find((known) => known === control.ttl);
  if (ttl === undefined) throw PrismError.invalidCacheControl();

  return ttl;
}

/** The block the automatic mark lands on: the last block of the last message that can carry one. */
function lastCacheableBlock(messages: JsonValue | undefined): JsonObject | undefined {
  if (!Array.isArray(messages)) return undefined;
  const last = messages.at(-1);
  if (!isJsonObject(last) || !Array.isArray(last.content)) return undefined;
  for (let index = last.content.length - 1; index >= 0; index -= 1) {
    const block = last.content[index];
    if (isJsonObject(block) && !UNCACHEABLE_TYPES.includes(String(block.type))) return block;
  }

  return undefined;
}
