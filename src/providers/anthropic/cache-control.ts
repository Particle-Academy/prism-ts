import type { JsonObject, JsonValue } from '../../json.js';
import { isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { phpTrim } from '../../internal/php-trim.js';
import { carryReplayOwner, logToolOutputMarks, replayOwnerOf, reportOnce, withoutCacheMarks } from '../../cache-marks.js';
import type { CacheMarkOrigin, DroppedBreakpoint, DroppedCacheMark, StrippedToolOutputMark } from '../../cache-marks.js';

/** Anthropic's limit on `cache_control` breakpoints in one request, the top-level automatic one included. */
export const MAX_CACHE_BREAKPOINTS = 4;

/**
 * Block types a breakpoint can never sit on. A mark meant for a message goes
 * on its final block that is none of these, as in the reference.
 */
export const UNCACHEABLE_TYPES: readonly string[] = ['thinking', 'redacted_thinking', 'fallback', 'connector_text'];

/** A mark's lifetime as the budget ranks it: 5m (or none) is short, 1h is long, anything else is not judged. */
type Rank = 'short' | 'long' | 'unknown';

// The mark vocabulary is shared by every provider (tool output is data on all
// of them); re-exported here for the Anthropic modules and earlier imports.
export type { CacheMarkOrigin, CacheMarkReport, DroppedBreakpoint, DroppedCacheMark, DroppedCacheMarkInput, StrippedToolOutputMark } from '../../cache-marks.js';
export { CACHE_MARK_DROPPED_WARNING, toolOutputLine, warnDroppedCacheMarks } from '../../cache-marks.js';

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
    carryReplayOwner(marked, block);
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
 * @throws PrismError code `invalid_cache_control`
 * @throws PrismError code `cache_breakpoint_conflict`
 */
export function enforceCacheBreakpoints(body: JsonObject, placed: ReadonlyMap<JsonObject, CacheMarkOrigin>): DroppedCacheMark[] {
  const origins = new Map(placed);
  const stripped = stripToolOutputMarks(body, origins);
  const marks: Mark[] = [];
  const positions = blockPositions(body);
  // Iterative, in document order: replayed content is shaped by whoever
  // produced it (a server or MCP tool's output among it), and a recursive
  // walk let content nested deep enough exhaust the stack. A mark is an
  // entry on the stack of its own, so it is met exactly where the recursive
  // walk met it: after the subtrees of the keys before it.
  type Visit = { mark: false; value: JsonValue | undefined; place: Place } | { mark: true; holder: JsonObject; control: JsonValue; place: Place };
  for (const section of ['tools', 'system', 'messages'] as const) {
    const stack: Visit[] = [{ mark: false, value: body[section], place: { parent: null, key: section } }];
    while (stack.length > 0) {
      const visit = stack.pop()!;
      if (visit.mark) {
        const { holder, control, place } = visit;
        // A null mark is no mark. At a block position it is removed so that it
        // never reaches the wire as null; deeper, it is left as stored.
        if (control === null) { if (positions.has(holder)) positions.get(holder)!(); continue; }
        if (positions.has(holder)) checkShape(control);
        marks.push({ holder, origin: origins.get(holder) ?? 'explicit', rank: rankOf(control), place });
        continue;
      }
      const { value, place } = visit;
      if (Array.isArray(value)) {
        for (let index = value.length - 1; index >= 0; index -= 1) stack.push({ mark: false, value: value[index], place: { parent: place, key: String(index) } });
        continue;
      }
      if (!isJsonObject(value)) continue;
      const children: Visit[] = [];
      for (const [key, child] of Object.entries(value)) {
        if (key === 'input' || key === 'input_schema') continue;
        children.push(key === 'cache_control' ? { mark: true, holder: value, control: child, place } : { mark: false, value: child, place: { parent: place, key } });
      }
      for (let index = children.length - 1; index >= 0; index -= 1) stack.push(children[index]!);
    }
  }
  if ('cache_control' in body) {
    checkShape(body.cache_control);
    marks.push({ holder: body, origin: 'automatic', rank: rankOf(body.cache_control), place: { parent: null, key: 'cache_control' } });
  }

  const dropped: DroppedCacheMark[] = [...stripped];
  const drop = (mark: Mark, reason: DroppedBreakpoint['reason']): void => {
    marks.splice(marks.indexOf(mark), 1);
    delete mark.holder.cache_control;
    dropped.push({ origin: mark.origin as DroppedBreakpoint['origin'], location: locationOf(mark.place), reason, step: 0 });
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

/**
 * A tool result, known by its position rather than by its type's name: a
 * block holding a top-level `tool_use_id` (it answers a call, whatever its
 * type), or one whose type is `tool_result` or ends in `_tool_result`.
 * Everything in one is tool output, so a stored block cannot pass a mark
 * through by naming its type something new.
 *
 * A tool CALL (a type of `tool_use` or ending in `_use`, as
 * `server_tool_use` and `mcp_tool_use`) is handled the same way, except
 * that its `input` value is sent exactly as stored (see isToolCallBlock()):
 * every other key of it is tool output.
 */
function isToolResultBlock(block: JsonValue): block is JsonObject {
  if (!isJsonObject(block)) return false;

  return isToolCallBlock(block) || answersACall(block);
}

/**
 * A block that answers a call: it holds a top-level `tool_use_id`, or its type
 * is `tool_result` or ends in `_tool_result`. Its own mark is tool output too.
 */
export function answersACall(block: JsonObject): boolean {
  if (Object.prototype.hasOwnProperty.call(block, 'tool_use_id')) return true;

  return typeof block.type === 'string' && (block.type === 'tool_result' || block.type.endsWith('_tool_result'));
}

/** A tool call: its type is `tool_use` or ends in `_use`. Only its `input` is exempt. */
function isToolCallBlock(block: JsonObject): boolean {
  return typeof block.type === 'string' && (block.type === 'tool_use' || block.type.endsWith('_use'));
}

/**
 * Tool output is DATA. Every `cache_control` inside a tool-result
 * block of the messages is removed before the wire and reported as
 * `tool_output`, never counted and never a refusal: what a tool returned
 * cannot spend the caller's breakpoints or get a conversation refused. The
 * block's OWN mark is kept only when the cache API placed it (it is in
 * `origins`); one that arrived with stored content is stripped like the rest.
 *
 * Every tool-result block is replaced in its content by a copy, deep below
 * it, read once in one walk (withoutCacheMarks()), so what is checked is what is sent and
 * a caller's stored block is never written to; a kept origin moves to the
 * copy. The marks are reported per block, naming its type and `tool_use_id`,
 * as particle-academy/prism names them.
 */
function stripToolOutputMarks(body: JsonObject, origins: Map<JsonObject, CacheMarkOrigin>): StrippedToolOutputMark[] {
  const stripped: StrippedToolOutputMark[] = [];
  for (const item of Array.isArray(body.messages) ? body.messages : []) {
    const content = isJsonObject(item) ? item.content : undefined;
    if (!Array.isArray(content)) continue;
    for (const [at, block] of content.entries()) {
      if (!isToolResultBlock(block)) continue;
      const own = origins.has(block) && 'cache_control' in block;
      const removed = { count: 0 };
      // The whole block in one walk, as PHP strips it: its values are counted
      // against one limit, and a value it shares between keys is copied once.
      const copy = withoutCacheMarks(block, removed, own, isToolCallBlock(block) ? 'input' : undefined) as JsonObject;
      content[at] = copy;
      const origin = origins.get(block);
      if (origin !== undefined) origins.set(copy, origin);
      const type = String(copy.type);
      // Under its tool_use_id, else its id, as particle-academy/prism names it.
      const id = idOf(copy.tool_use_id ?? copy.id);
      for (let mark = 0; mark < removed.count; mark += 1) stripped.push({ origin: 'tool_output', reason: 'tool_output', type, id, step: 0 });
      // The line is written where the marks are stripped, hook or not, as PHP
      // writes it: for a block replayed from a stored turn, once per turn,
      // type and id, however often the turn is sent (PHP's reportOnce).
      const owner = replayOwnerOf(block);
      if (owner === undefined) logToolOutputMarks(removed.count, type, id);
      else reportOnce(owner, removed.count, type, id);
    }
  }

  return stripped;
}

/** A block's `tool_use_id` as PHP's `(string)` writes a scalar one; anything else is empty. */
function idOf(id: JsonValue | undefined): string {
  if (typeof id === 'string') return id;
  if (typeof id === 'number') return String(id);
  if (typeof id === 'boolean') return id ? '1' : '';

  return '';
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
