import type { JsonObject, JsonValue } from '../../json.js';
import { assertEncodable, isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { phpTrim } from '../../internal/php-trim.js';

/** Anthropic's limit on `cache_control` breakpoints in one request, the top-level automatic one included. */
export const MAX_CACHE_BREAKPOINTS = 4;

/**
 * Block types a breakpoint can never sit on. A mark meant for a message goes
 * on its final block that is none of these, as in the reference.
 */
export const UNCACHEABLE_TYPES: readonly string[] = ['thinking', 'redacted_thinking', 'fallback', 'connector_text'];

/** A mark's lifetime as the budget ranks it: 5m (or none) is short, 1h is long, anything else is not judged. */
type Rank = 'short' | 'long' | 'unknown';

/**
 * Where a mark came from, which decides whether it may be dropped:
 *
 *   - `explicit`: the caller placed it (a message's, system prompt's or tool's
 *     `cacheType`, `tool_result_cache_type`, or a mark already in replayed
 *     stored content). Never dropped: a request that cannot keep it is refused.
 *   - `derived`: placed here from a message's or system prompt's cache hint
 *     (`withCacheHint`).
 *   - `automatic`: the request's top-level `cache_control`.
 *
 * Derived and automatic marks are dropped first, so that the caller's own
 * marks are what decide whether a request can be sent.
 */
export type CacheMarkOrigin = 'explicit' | 'derived' | 'automatic';

/**
 * A mark dropped from the request, and why. `tool_output` is a mark that
 * arrived inside what a tool returned: data, stripped before the wire and
 * never counted against the four.
 */
export interface DroppedCacheMark {
  readonly origin: Exclude<CacheMarkOrigin, 'explicit'> | 'tool_output';
  /**
   * Where it was: `tools.2`, `system.0`, `messages.5.content.1` or
   * `cache_control` (the top-level mark). A mark stripped from tool output is
   * reported at the tool-result block that held it, however deep inside it was.
   */
  readonly location: string;
  readonly reason: 'breakpoint_limit' | 'ttl_order' | 'tool_output';
}

/**
 * Receives what a request dropped, once per request and only when something
 * was. This is how a stripped or dropped mark reaches the consumer: the
 * Anthropic provider's `onCacheMarksDropped`, or a process warning when none
 * is set.
 */
export type CacheMarkReport = (dropped: readonly DroppedCacheMark[]) => void;

/** The process warning a dropped mark raises when the consumer set no report. */
export const CACHE_MARK_DROPPED_WARNING = 'PRISM_CACHE_MARK_DROPPED';

/**
 * The report used when the consumer set none: one process warning per
 * origin, location and reason, with how many marks it covers. Not one per
 * mark: how many marks a tool's output carries is the tool's choice, and a
 * warning per mark would let it flood the consumer's logs. Silent where there
 * is no `process` (a browser), as the other warnings of this package are.
 */
export const warnDroppedCacheMarks: CacheMarkReport = (dropped) => {
  const emit = (globalThis as { process?: { emitWarning?: (message: string, options: { type: string; code: string }) => void } }).process?.emitWarning;
  const counts = new Map<string, number>();
  for (const mark of dropped) {
    const key = `origin=${mark.origin} location=${mark.location} reason=${mark.reason}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  for (const [key, count] of counts) {
    emit?.(`Anthropic cache marks dropped: ${key} count=${count}`, { type: 'PrismWarning', code: CACHE_MARK_DROPPED_WARNING });
  }
};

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


/** The reference's TTL grammar: digits, optional ASCII whitespace, an optional unit. */
const TTL_GRAMMAR = /^([0-9]+)[ \t\n\v\f\r]*([smhd])?$/i;

const UNIT_SECONDS: Readonly<Record<string, number>> = { s: 1, m: 60, h: 3600, d: 86400 };

/**
 * The mark a cache HINT derives (`withCacheHint(stability, ttl)`), with its
 * lifetime normalised as in the reference: the TTL is read with the
 * reference's grammar (`300`, `5m`, `1h`, `3600`; a TTL it cannot read counts
 * as an hour, its default), at least 60 seconds; up to 300 seconds is the
 * 5-minute default and carries no `ttl`, anything longer is `1h`. A hint
 * without a TTL carries none.
 */
export function hintCacheControl(ttl: string | null): JsonObject {
  if (ttl === null) return { type: 'ephemeral' };
  // Trimmed as PHP's trim() trims it, as the reference reads it.
  const match = TTL_GRAMMAR.exec(phpTrim(ttl));
  const seconds = match === null ? 3600 : Math.max(60, Number(match[1]) * UNIT_SECONDS[(match[2] ?? 's').toLowerCase()]!);

  return seconds <= 300 ? { type: 'ephemeral' } : { type: 'ephemeral', ttl: '1h' };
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
  readonly rank: Rank;
  readonly place: Place;
}

/**
 * Where a value sits, as a link to its parent. A location string is built
 * from it only for a mark that is reported, so walking deep content stays
 * linear in its size rather than paying for a path at every level.
 */
interface Place {
  readonly parent: Place | null;
  readonly key: string;
}

function locationOf(place: Place): string {
  const keys: string[] = [];
  for (let at: Place | null = place; at !== null; at = at.parent) keys.push(at.key);

  return keys.reverse().join('.');
}

/**
 * Checks every `cache_control` mark in a BUILT Anthropic request body, and
 * drops what Anthropic would answer with a 400 or refuses the request, by the
 * reference's rules, repeated until none fires:
 *
 *   1. Last-block conflict: when the automatic mark is present and the last
 *      block of the messages that can carry a mark already carries one with a
 *      different lifetime, the automatic mark is dropped.
 *   2. Lifetime order: longer lifetimes come first, in render order (tools,
 *      system, messages, then the automatic mark). For the first pair where a
 *      short (5m, or none) mark comes before a long (1h) one, the long one is
 *      dropped if it may be, else the short one, else the request is refused.
 *      A lifetime that is neither is not judged.
 *   3. More than four marks: the automatic mark is dropped, else the last
 *      derived mark; a request whose explicit marks alone exceed four is
 *      refused.
 *
 * Derived and automatic marks may be dropped; explicit ones never are.
 *
 * Before any rule, a mark at a breakpoint position (a tool, a system block, a
 * message's top-level block) or the top-level one must have a shape Anthropic
 * accepts (see checkShape()); a null mark is no mark.
 *
 * Marks are found by walking the whole request, not by trusting how they were
 * placed, so a mark arriving in replayed stored content or in a user
 * message's attributes is counted like the rest. Tool inputs and input
 * schemas are not walked: they are data, where a key named `cache_control` is
 * a field. Tool OUTPUT is data too: a mark inside a tool-result block is
 * stripped before this walk and reported as `tool_output` (see
 * stripToolOutputMarks()).
 *
 * `origins` names the derived marks; any other mark in the tools, system or
 * messages is explicit, and the top-level one is automatic.
 *
 * @throws PrismError code `canonical_json_unencodable`
 * @throws PrismError code `invalid_cache_control`
 * @throws PrismError code `cache_breakpoint_conflict`
 */
export function enforceCacheBreakpoints(body: JsonObject, placed: ReadonlyMap<JsonObject, CacheMarkOrigin>): DroppedCacheMark[] {
  // The encoder's own refusals come first, as they do for a request without
  // marks: a value that holds itself, or nests past the limit, is refused
  // here, before any walk below follows it.
  assertEncodable(body);
  const origins = new Map(placed);
  const stripped = stripToolOutputMarks(body, origins);
  const marks: Mark[] = [];
  const positions = blockPositions(body);
  // Iterative, in document order: replayed content is shaped by whoever
  // produced it (a server or MCP tool's output among it), and a recursive
  // walk let content nested deep enough exhaust the stack. The stack holds
  // one entry per LEVEL, with how far that level has been read, and never one
  // per value: a stored list of a million numbers costs nothing beside the
  // list. A mark is met after the subtrees of the keys before it.
  type Level = { readonly value: JsonValue[]; readonly keys: null; at: number; readonly place: Place } | { readonly value: JsonObject; readonly keys: readonly string[]; at: number; readonly place: Place };
  const levelOf = (value: JsonValue | undefined, place: Place): Level | null => {
    if (Array.isArray(value)) return { value, keys: null, at: 0, place };
    return isJsonObject(value) ? { value, keys: Object.keys(value), at: 0, place } : null;
  };
  for (const section of ['tools', 'system', 'messages'] as const) {
    const top = levelOf(body[section], { parent: null, key: section });
    const stack: Level[] = top === null ? [] : [top];
    while (stack.length > 0) {
      const level = stack[stack.length - 1]!;
      const { place } = level;
      const at = level.at;
      if (at >= (level.keys ?? level.value).length) { stack.pop(); continue; }
      level.at += 1;
      let key: string | number = at;
      let child: JsonValue | undefined;
      if (level.keys === null) {
        child = level.value[at];
      } else {
        const holder = level.value;
        key = level.keys[at]!;
        if (key === 'input' || key === 'input_schema') continue;
        child = holder[key];
        if (key === 'cache_control') {
          // A null mark is no mark. At a block position it is removed so that it
          // never reaches the wire as null; deeper, it is left as stored.
          if (child === null) { if (positions.has(holder)) positions.get(holder)!(); continue; }
          if (positions.has(holder)) checkShape(child);
          marks.push({ holder, origin: origins.get(holder) ?? 'explicit', rank: rankOf(child), place });
          continue;
        }
      }
      // Only a list or an object can hold a mark; any other value needs no entry.
      if (typeof child !== 'object' || child === null) continue;
      const next = levelOf(child, { parent: place, key: String(key) });
      if (next !== null) stack.push(next);
    }
  }
  if ('cache_control' in body) {
    checkShape(body.cache_control);
    marks.push({ holder: body, origin: 'automatic', rank: rankOf(body.cache_control), place: { parent: null, key: 'cache_control' } });
  }

  const dropped: DroppedCacheMark[] = [...stripped];
  const drop = (mark: Mark, reason: DroppedCacheMark['reason']): void => {
    marks.splice(marks.indexOf(mark), 1);
    delete mark.holder.cache_control;
    dropped.push({ origin: mark.origin as DroppedCacheMark['origin'], location: locationOf(mark.place), reason });
  };
  const droppable = (mark: Mark): boolean => mark.origin !== 'explicit';

  for (;;) {
    const automatic = marks.find((mark) => mark.origin === 'automatic');
    const landing = automatic === undefined ? undefined : marks.find((mark) => mark.holder === lastCacheableBlock(body.messages));
    if (automatic !== undefined && landing !== undefined && landing.rank !== automatic.rank) {
      drop(automatic, 'ttl_order');
      continue;
    }

    const pair = ttlInversion(marks);
    if (pair !== null) {
      const [short, long] = pair;
      if (droppable(long)) drop(long, 'ttl_order');
      else if (droppable(short)) drop(short, 'ttl_order');
      else throw PrismError.cacheBreakpointConflict('a cache mark with a 1h TTL follows one with a 5m TTL');
      continue;
    }

    if (marks.length > MAX_CACHE_BREAKPOINTS) {
      const next = automatic ?? marks.filter((mark) => mark.origin === 'derived').at(-1);
      if (next === undefined) throw PrismError.cacheBreakpointConflict(`the request carries more than ${MAX_CACHE_BREAKPOINTS} cache marks`);
      drop(next, 'breakpoint_limit');
      continue;
    }

    return dropped;
  }
}

/** A tool-result block: a client tool's (`tool_result`) or a server or MCP tool's (`*_tool_result`). */
function isToolResultBlock(block: JsonValue): block is JsonObject {
  return isJsonObject(block) && typeof block.type === 'string' && (block.type === 'tool_result' || block.type.endsWith('_tool_result'));
}

/**
 * Tool output is DATA (G-391.2). Every `cache_control` inside a tool-result
 * block of the messages is removed before the wire and reported as
 * `tool_output`, never counted and never a refusal: what a tool returned
 * cannot spend the caller's breakpoints or get a conversation refused. The
 * block's OWN mark is kept only when the cache API placed it (it is in
 * `origins`); one that arrived with stored content is stripped like the rest.
 *
 * The block is replaced in its content by a copy, deep below it, so a
 * caller's stored block is never written to; a kept origin moves to the copy.
 */
function stripToolOutputMarks(body: JsonObject, origins: Map<JsonObject, CacheMarkOrigin>): DroppedCacheMark[] {
  const stripped: DroppedCacheMark[] = [];
  // Both iterative: stored content nested deep must not exhaust the stack.
  // Children are pushed one at a time, never spread into one call: a spread
  // of a wide array (a tool returning ~150k items) exhausts the stack too.
  // Only a list or an object can hold a mark, so nothing else is pushed.
  const holdsMark = (value: JsonValue): boolean => {
    const stack: JsonValue[] = [value];
    while (stack.length > 0) {
      const current = stack.pop()!;
      if (Array.isArray(current)) {
        for (const item of current) if (typeof item === 'object' && item !== null) stack.push(item);
      } else if (isJsonObject(current)) {
        if (current.cache_control !== undefined && current.cache_control !== null) return true;
        for (const child of Object.values(current)) if (typeof child === 'object' && child !== null) stack.push(child);
      }
    }
    return false;
  };
  const clean = (value: JsonValue, location: string): JsonValue => {
    const root: { value: JsonValue } = { value: null };
    const stack: Array<[JsonValue, (copy: JsonValue) => void]> = [[value, (copy) => { root.value = copy; }]];
    while (stack.length > 0) {
      const [current, place] = stack.pop()!;
      if (Array.isArray(current)) {
        const items: JsonValue[] = new Array<JsonValue>(current.length).fill(null);
        place(items);
        for (const [index, item] of current.entries()) stack.push([item, (copy) => { items[index] = copy; }]);
      } else if (isJsonObject(current)) {
        const copy: JsonObject = {};
        place(copy);
        for (const [key, child] of Object.entries(current)) {
          if (key === 'cache_control') {
            if (child !== null) stripped.push({ origin: 'tool_output', location, reason: 'tool_output' });
            continue;
          }
          copy[key] = null;
          stack.push([child, (made) => { copy[key] = made; }]);
        }
      } else {
        place(current);
      }
    }
    return root.value;
  };
  for (const [index, item] of (Array.isArray(body.messages) ? body.messages : []).entries()) {
    const content = isJsonObject(item) ? item.content : undefined;
    if (!Array.isArray(content)) continue;
    for (const [at, block] of content.entries()) {
      if (!isToolResultBlock(block)) continue;
      const location = `messages.${index}.content.${at}`;
      const own = origins.has(block) && 'cache_control' in block;
      const stripOwn = 'cache_control' in block && !own;
      if (!stripOwn && !Object.entries(block).some(([key, child]) => key !== 'cache_control' && holdsMark(child))) continue;
      const copy: JsonObject = {};
      for (const [key, child] of Object.entries(block)) {
        if (key === 'cache_control' && own) { copy[key] = child; continue; }
        if (key === 'cache_control') { if (child !== null) stripped.push({ origin: 'tool_output', location, reason: 'tool_output' }); continue; }
        copy[key] = clean(child, location);
      }
      content[at] = copy;
      const origin = origins.get(block);
      if (origin !== undefined) origins.set(copy, origin);
    }
  }

  return stripped;
}

/** The first pair (a short mark, a later long one) in render order, or null. */
function ttlInversion(marks: readonly Mark[]): [Mark, Mark] | null {
  const short = marks.findIndex((mark) => mark.rank === 'short');
  if (short === -1) return null;
  const long = marks.slice(short + 1).find((mark) => mark.rank === 'long');

  return long === undefined ? null : [marks[short]!, long];
}

/** A mark's `ttl`, with none read as the 5m default. */
function ttlOf(control: JsonValue | undefined): JsonValue {
  return isJsonObject(control) && control.ttl !== undefined && control.ttl !== null ? control.ttl : '5m';
}

function rankOf(control: JsonValue | undefined): Rank {
  const ttl = ttlOf(control);

  return ttl === '5m' ? 'short' : ttl === '1h' ? 'long' : 'unknown';
}

/** The block the automatic mark lands on: the last block of the messages that can carry one. */
function lastCacheableBlock(messages: JsonValue | undefined): JsonObject | undefined {
  if (!Array.isArray(messages)) return undefined;
  for (let at = messages.length - 1; at >= 0; at -= 1) {
    const item = messages[at];
    if (!isJsonObject(item) || !Array.isArray(item.content)) continue;
    for (let index = item.content.length - 1; index >= 0; index -= 1) {
      const block = item.content[index];
      if (isJsonObject(block) && !UNCACHEABLE_TYPES.includes(String(block.type))) return block;
    }
  }

  return undefined;
}

/**
 * The objects at a breakpoint position (each tool, each system block, each
 * message's top-level content block), each with how to remove a null mark from
 * it without writing to a caller's stored block: a message's block is
 * replaced in its content by a copy without the key.
 */
function blockPositions(body: JsonObject): Map<JsonObject, () => void> {
  const found = new Map<JsonObject, () => void>();
  for (const section of [body.tools, body.system]) {
    for (const holder of Array.isArray(section) ? section.filter(isJsonObject) : []) found.set(holder, () => { delete holder.cache_control; });
  }
  for (const item of Array.isArray(body.messages) ? body.messages.filter(isJsonObject) : []) {
    const content = item.content;
    if (!Array.isArray(content)) continue;
    for (const block of content.filter(isJsonObject)) {
      found.set(block, () => {
        const { cache_control: _mark, ...rest } = block;
        content[content.indexOf(block)] = rest;
      });
    }
  }

  return found;
}

/**
 * Refuses, before anything is sent, a mark at a breakpoint position (or the
 * top-level one) that Anthropic would answer with a 400: anything but
 * `{type: 'ephemeral'}` with an optional `ttl` of `5m` or `1h`. Stricter than
 * the reference, which sends it; the same rule as the Python port.
 *
 * @throws PrismError code `invalid_cache_control`
 */
function checkShape(mark: JsonValue | undefined): void {
  if (
    !isJsonObject(mark)
    || mark.type !== 'ephemeral'
    || Object.keys(mark).some((key) => key !== 'type' && key !== 'ttl')
    || ('ttl' in mark && mark.ttl !== '5m' && mark.ttl !== '1h')
  ) {
    throw PrismError.invalidCacheControl();
  }
}
