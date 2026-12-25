import { PrismError } from './errors.js';
import type { JsonValue } from './json.js';
import type { Message } from './value-objects/messages/index.js';
import { ToolResultMessage } from './value-objects/messages/tool-result-message.js';
import { ToolResult } from './value-objects/tool-result.js';
import type { ToolResultValue } from './value-objects/tool-result.js';

/**
 * Where a cache mark came from, which decides whether it may be dropped:
 *
 *   - `explicit`: the caller placed it (a message's, system prompt's or tool's
 *     `cacheType`, or `tool_result_cache_type`). Never dropped: a request that
 *     cannot keep it is refused. A mark replayed stored content was stored
 *     with is not the caller's: it is removed before any mark is placed (an
 *     Anthropic block's own, see withoutOwnMark() in the Anthropic message
 *     map), or stripped and reported as tool output.
 *   - `derived`: placed from a message's or system prompt's cache hint
 *     (`withCacheHint`).
 *   - `automatic`: the request's top-level `cache_control`.
 *
 * Derived and automatic marks are dropped first, so that the caller's own
 * marks are what decide whether a request can be sent.
 */
export type CacheMarkOrigin = 'explicit' | 'derived' | 'automatic';

/** A breakpoint dropped to fit the provider's rules. */
export interface DroppedBreakpoint {
  readonly origin: 'derived' | 'automatic';
  /** Where the provider's request held it: `tools.2`, `system.0`, `messages.5.content.1`, `cache_control`. */
  readonly location: string;
  readonly reason: 'breakpoint_limit' | 'ttl_order';
  /**
   * Which request of the call it was dropped from: 0 for the first, then one
   * more for each later request. Always 0 here: this core makes one request
   * per call and runs no tools.
   */
  readonly step: number;
}

/**
 * A mark that arrived inside what a tool returned: data, stripped before the
 * wire on every provider and never counted against a breakpoint budget. One
 * per mark, however deep it was, naming the tool result it came out of.
 */
export interface StrippedToolOutputMark {
  readonly origin: 'tool_output';
  readonly reason: 'tool_output';
  /** `tool_result`, or a replayed Anthropic block's type (`web_search_tool_result`, `mcp_tool_result`, ...). */
  readonly type: string;
  /** The tool call id (a replayed block's `tool_use_id`). */
  readonly id: string;
  /** Which request of the call it was stripped from (see DroppedBreakpoint.step); always 0 here. */
  readonly step: number;
}

/** A mark dropped from the request, and why. Delivered marks always carry `step`. */
export type DroppedCacheMark = DroppedBreakpoint | StrippedToolOutputMark;

/**
 * A mark as a caller may hand one in (Provider.reportCacheMarksDropped(),
 * TextRequest.reportHeldCacheMarks()): `step` may be left out, and is then 0.
 */
export type DroppedCacheMarkInput =
  | (Omit<DroppedBreakpoint, 'step'> & { readonly step?: number })
  | (Omit<StrippedToolOutputMark, 'step'> & { readonly step?: number });

/** `marks` as they are delivered: each with its `step`, 0 when it had none. */
export function withSteps(marks: readonly DroppedCacheMarkInput[]): DroppedCacheMark[] {
  return marks.map((mark) => ({ ...mark, step: mark.step ?? 0 }) as DroppedCacheMark);
}

/**
 * Receives what a request dropped, only when something was, before the
 * request is sent: once per request with drops, with all of that request's
 * marks (its tool output's and its breakpoint budget's), each carrying its
 * `step`; never with an empty list. A report that throws stops the request:
 * nothing is sent, and the caller gets the error as thrown. Set on the
 * pending request (withOnCacheMarksDropped()) or as the provider's
 * `onCacheMarksDropped`; with neither, process warnings.
 */
export type CacheMarkReport = (dropped: readonly DroppedCacheMark[]) => void;

/** The process warning a dropped mark raises when the consumer set no report. */
export const CACHE_MARK_DROPPED_WARNING = 'PRISM_CACHE_MARK_DROPPED';

// Lone surrogates: a JS string can hold one, UTF-8 cannot. They stand where
// PHP holds an invalid UTF-8 byte, which its json_encode
// (JSON_INVALID_UTF8_SUBSTITUTE) writes as U+FFFD; so do these.
// Spelled as code points, never as the characters: U+2028 and U+2029 end a
// line in source, and U+FFFD reads as a mistake.
const REPLACEMENT = String.fromCharCode(0xfffd);
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;

/**
 * `value` as a JSON string for the log line, as particle-academy/prism's
 * ToolOutputMarks::quote() writes it: an invalid unit (a lone surrogate) as
 * U+FFFD, `"` and the backslash escaped, every LOG_ESCAPED codepoint as a
 * lowercase \uXXXX (no short forms: a tab is \u0009), and everything else
 * (slashes, other Unicode) as it is. Nothing a model or a tool chose can
 * break, forge or reorder the line it is written into.
 */
function jsonString(value: string): string {
  let out = '"';
  for (const char of value.replace(LONE_SURROGATE, REPLACEMENT)) {
    const codepoint = char.codePointAt(0)!;
    if (char === '"' || char === '\\') out += `\\${char}`;
    else if (LOG_ESCAPED.has(codepoint)) out += `\\u${codepoint.toString(16).padStart(4, '0')}`;
    else out += char;
  }

  return `${out}"`;
}

/**
 * Codepoints the line writes as a lowercase \uXXXX, because each can move the
 * cursor, reorder what a reader sees, or end a log record: C0, DEL, C1 (with
 * NEL and the 8-bit CSI), the Arabic letter mark, the LRM/RLM marks, the line
 * and paragraph separators, the bidi embeddings and overrides, the bidi
 * isolates and the byte order mark. particle-academy/prism's
 * ToolOutputMarks::LOG_ESCAPED, spelled out the same in every port.
 */
const LOG_ESCAPED: ReadonlySet<number> = new Set([
  ...codepoints(0x0000, 0x001f),
  0x007f,
  ...codepoints(0x0080, 0x009f),
  0x061c,
  0x200e, 0x200f,
  0x2028, 0x2029,
  ...codepoints(0x202a, 0x202e),
  ...codepoints(0x2066, 0x2069),
  0xfeff,
]);

function codepoints(from: number, to: number): number[] {
  return Array.from({ length: to - from + 1 }, (_, index) => from + index);
}

/**
 * The line written for a tool result's stripped marks, byte for byte the line
 * of particle-academy/prism (ToolOutputMarks::report()).
 */
export function toolOutputLine(count: number, type: string, id: string): string {
  return `Prism: dropped ${count} tool_output cache breakpoint(s) from ${jsonString(type)} ${jsonString(id)} (tool output is data and never places a breakpoint).`;
}

/** Emits a Prism process warning; silent where there is no `process` (a browser). */
function warn(line: string): void {
  const emit = (globalThis as { process?: { emitWarning?: (message: string, options: { type: string; code: string }) => void } }).process?.emitWarning;
  emit?.(line, { type: 'PrismWarning', code: CACHE_MARK_DROPPED_WARNING });
}

/**
 * The log line for a tool result's (or replayed block's) stripped marks, as a
 * process warning: written wherever they are stripped, whether or not the
 * consumer set a hook, as particle-academy/prism writes its log. None for none.
 */
export function logToolOutputMarks(count: number, type: string, id: string): void {
  if (count > 0) warn(toolOutputLine(count, type, id));
}

/**
 * The report used when the consumer set none: process warnings for the
 * breakpoints a budget dropped, one per origin, location and reason with a
 * count. Tool output's marks are not written here: their line is written
 * where they are stripped (logToolOutputMarks()), once per tool result.
 */
export const warnDroppedCacheMarks: CacheMarkReport = (dropped) => {
  const counts = new Map<string, number>();
  for (const mark of dropped) {
    if (mark.origin === 'tool_output') continue;
    const key = `origin=${mark.origin} location=${mark.location} reason=${mark.reason}`;
    counts.set(key, (counts.get(key) ?? 0) + 1);
  }
  for (const [key, count] of counts) warn(`Prism cache marks dropped: ${key} count=${count}`);
};

/**
 * How deep tool output may nest, in containers: 480 go, 481 are refused, as
 * particle-academy/prism refuses them (ToolOutputMarks::MAX_DEPTH).
 */
export const MAX_TOOL_OUTPUT_DEPTH = 480;

/**
 * How many values (containers and scalars, a shared one counted once per
 * place it appears) tool output may hold as JSON; more is refused before
 * anything is sent, as particle-academy/prism refuses it
 * (ToolOutputMarks::MAX_NODES). Output small in memory can be huge as JSON
 * when it holds the same value many times over.
 */
export const MAX_TOOL_OUTPUT_VALUES = 1_000_000;

/**
 * What JSON would send for `value`, one level: a `toJSON` result (asked for
 * once, as JSON.stringify asks), a boxed primitive's value, or the value itself.
 */
function asJson(value: unknown, key: string): unknown {
  if (typeof value !== 'object' || value === null) return value;
  const toJson = (value as { toJSON?: unknown }).toJSON;
  if (typeof toJson === 'function') return (toJson as (this: unknown, key: string) => unknown).call(value, key);
  if (value instanceof Number || value instanceof String || value instanceof Boolean) return value.valueOf();

  return value;
}

const isContainer = (value: unknown): value is object => typeof value === 'object' && value !== null;

/**
 * Whether `key` is the mark key in any ASCII case (`Cache_Control` too): a
 * decoder that matches keys without regard to case reads any of them as the
 * mark. A-Z alone is lower-cased, as the stored-key rule lowers it; a key
 * holding anything else is data.
 */
function isMarkKey(key: string): boolean {
  if (key.length !== 13) return false;
  let lowered = '';
  for (let at = 0; at < key.length; at += 1) {
    const code = key.charCodeAt(at);
    lowered += String.fromCharCode(code >= 0x41 && code <= 0x5a ? code + 0x20 : code);
  }

  return lowered === 'cache_control';
}

/** A value JSON leaves out of an object, and writes as null in an array. */
const isUnsendable = (value: unknown): boolean => value === undefined || typeof value === 'function' || typeof value === 'symbol';

/** A container being copied: its entries, read once, and what is known of it so far. */
interface Frame {
  readonly raw: object;
  readonly node: object;
  readonly entries: ReadonlyArray<readonly [string, unknown]>;
  readonly out: unknown[] | Record<string, unknown>;
  readonly key: string;
  readonly depth: number;
  /** The output's value count when this container was counted. */
  readonly counted: number;
  at: number;
  /** Containers from this one down its deepest branch, itself included. */
  height: number;
  /** cache_control keys removed below it, once per place each is sent. */
  marks: number;
}

/** A container already copied in this walk. */
interface Copied { readonly copy: unknown; readonly height: number; readonly marks: number; readonly size: number }

/** The intrinsic `length` of a typed array, which neither a subclass nor an own property can answer for. */
const typedArrayLength = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(Uint8Array.prototype) as object, 'length')!.get!;

/**
 * A container's entries, judged by size before any is read or allocated:
 * refused when its entries alone would take the count past the limit (each
 * is at least one value; a hole is sent as null).
 *
 * An array's `length` is read ONCE, and that one answer sizes everything: a
 * proxy cannot pass the check with one length and be copied with another. A
 * sparse array can claim a length of 2^32-1 while holding nothing. A typed
 * array is judged by its intrinsic length before its keys are listed (JSON
 * writes it as an object of its indexes), and an object by its key count
 * before a value is read. Each value is then read once, by the key listed,
 * as JSON reads it.
 */
/**
 * A list's `length`, read ONCE and coerced ONCE (Number()), refused unless it
 * is a whole number from 0 to 2^32-1, before anything is counted or
 * allocated. A proxy can answer anything for `length`, an object whose
 * valueOf() changes its answer on each coercion included, so the one number
 * this returns is the only one any caller loops on or sizes by.
 */
export function listLength(list: { readonly length: unknown }): number {
  const raw: unknown = list.length;
  const length = typeof raw === 'number' ? raw : typeof raw === 'symbol' || typeof raw === 'bigint' ? Number.NaN : Number(raw);
  if (!Number.isInteger(length) || length < 0 || length > 2 ** 32 - 1) throw PrismError.toolOutputLengthInvalid();

  return length;
}

function frameOf(raw: object, node: object, key: string, depth: number, values: number): Frame {
  const entries: Array<readonly [string, unknown]> = [];
  if (Array.isArray(node)) {
    const length = listLength(node);
    counted(values + length);
    for (let index = 0; index < length; index += 1) entries.push([String(index), node[index] as unknown]);

    return { raw, node, entries, out: new Array<unknown>(length).fill(null), key, depth, counted: values, at: 0, height: 1, marks: 0 };
  }
  if (ArrayBuffer.isView(node)) {
    let length = 0;
    try {
      length = typedArrayLength.call(node) as number;
    } catch {
      // A DataView: no indexes of its own.
    }
    counted(values + length);
  }
  const keys = Object.keys(node);
  counted(values + keys.length);
  for (const each of keys) entries.push([each, (node as Record<string, unknown>)[each]]);

  return { raw, node, entries, out: {}, key, depth, counted: values, at: 0, height: 1, marks: 0 };
}

function place(frame: Frame, key: string, value: unknown): void {
  if (Array.isArray(frame.out)) frame.out[Number(key)] = value;
  // Defined, not assigned: a key named `__proto__` stays a key.
  else Object.defineProperty(frame.out, key, { value, enumerable: true, writable: true, configurable: true });
}

/** `values`, refused past MAX_TOOL_OUTPUT_VALUES. */
function counted(values: number): number {
  if (values > MAX_TOOL_OUTPUT_VALUES) throw PrismError.toolOutputTooLarge(MAX_TOOL_OUTPUT_VALUES);

  return values;
}

/** A scalar as JSON sends it; a number JSON cannot write is refused, as PHP refuses it. */
function scalar(value: unknown): unknown {
  if (typeof value === 'number' && !Number.isFinite(value)) throw PrismError.toolOutputNotFinite();

  return value;
}

/**
 * A plain copy of `value`, as JSON would send it, without any `cache_control`
 * key at any depth; `removed.count` grows by one for each key removed in each
 * place it is sent (a null one too, as particle-academy/prism counts it).
 *
 * ONE pass, and it always copies: every value is read exactly once, here, and
 * the copy is what is sent. A check that read the output and an encode that
 * read it again could be told two different things (a getter, a proxy); the
 * copy has no getters left. The original is never written to.
 *
 * A container reached again in the same walk (shared by two references) is
 * not walked again: every reference gets its one stripped copy, its marks
 * and its values counted for each. Nothing is kept between walks, so every
 * read copies afresh. Iterative, linear in the containers and entries walked.
 *
 * The key in any ASCII case (`Cache_Control`, `CACHE_CONTROL`) is a mark too,
 * removed and counted like it.
 *
 * With `keepRootMark`, a `cache_control` on `value` itself is kept as it is,
 * neither walked nor counted (a mark the cache API placed on the block); only
 * that exact key, never another case of it.
 *
 * With `keepRootKey`, that key of `value` itself (a tool call's `input`) is
 * kept as it is, neither walked nor counted.
 *
 * @throws PrismError code `invalid_tool_output` when the output refers to
 *   itself or nests deeper than MAX_TOOL_OUTPUT_DEPTH, when it would be more
 *   than MAX_TOOL_OUTPUT_VALUES JSON values, or when it holds a number JSON
 *   cannot write (Infinity, NaN); each with particle-academy/prism's message.
 */
export function withoutCacheMarks(value: unknown, removed: { count: number }, keepRootMark = false, keepRootKey?: string): JsonValue {
  const rootNode = asJson(value, '');
  if (!isContainer(rootNode)) return scalar(rootNode) as JsonValue;

  const copied = new Map<object, Copied>();
  const onPath = new Set<object>();
  // Values JSON would write, a shared one once per place, as PHP counts them.
  let values = 1;
  const parents: Frame[] = [];
  const raw = isContainer(value) ? value : rootNode;
  onPath.add(raw);
  onPath.add(rootNode);
  let frame = frameOf(raw, rootNode, '', 1, values);

  for (;;) {
    if (frame.at < frame.entries.length) {
      const [key, child] = frame.entries[frame.at]!;
      frame.at += 1;
      const inObject = !Array.isArray(frame.out);
      if (inObject && keepRootKey !== undefined && parents.length === 0 && key === keepRootKey) {
        place(frame, key, child);
        continue;
      }
      if (inObject && isMarkKey(key)) {
        if (keepRootMark && parents.length === 0 && key === 'cache_control') place(frame, key, child);
        else frame.marks += 1;
        continue;
      }
      if (isContainer(child)) {
        const known = copied.get(child);
        if (known !== undefined) {
          if (frame.depth + known.height > MAX_TOOL_OUTPUT_DEPTH) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
          values = counted(values + known.size);
          place(frame, key, known.copy);
          frame.height = Math.max(frame.height, known.height + 1);
          frame.marks += known.marks;
          continue;
        }
        if (onPath.has(child)) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
      }
      const node = asJson(child, key);
      if (isUnsendable(node)) {
        // Left out of an object, as JSON leaves it; null in an array.
        if (inObject) continue;
        values = counted(values + 1);
        place(frame, key, null);
        continue;
      }
      values = counted(values + 1);
      if (!isContainer(node)) {
        place(frame, key, scalar(node));
        continue;
      }
      if (onPath.has(node) || frame.depth + 1 > MAX_TOOL_OUTPUT_DEPTH) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
      parents.push(frame);
      const childRaw = isContainer(child) ? child : node;
      onPath.add(childRaw);
      onPath.add(node);
      frame = frameOf(childRaw, node, key, frame.depth + 1, values);
      continue;
    }

    const done: Copied = { copy: frame.out, height: frame.height, marks: frame.marks, size: values - frame.counted + 1 };
    onPath.delete(frame.raw);
    onPath.delete(frame.node);
    copied.set(frame.raw, done);
    const parent = parents.pop();
    if (parent === undefined) {
      removed.count += done.marks;

      return done.copy as JsonValue;
    }
    place(parent, frame.key, done.copy);
    parent.height = Math.max(parent.height, done.height + 1);
    parent.marks += done.marks;
    frame = parent;
  }
}

/** Tool results whose line was written, so a conversation read many times writes each once. */
const logged = new WeakSet<object>();

/** Per owner, the places (type and id) whose line was written. */
const reported = new WeakMap<object, Set<string>>();

/** The stored turn each replayed block was made from, for one line per turn however often it is sent. */
const owners = new WeakMap<object, object>();

/** Records that `block`, a copy made for one send, was made from `owner`. */
export function replayedFrom(block: object, owner: object): void {
  owners.set(block, owners.get(owner) ?? owner);
}

/** `copy`, made from `block` for the same send, keeps `block`'s stored turn, if it has one. */
export function carryReplayOwner(copy: object, block: object): void {
  const owner = owners.get(block);
  if (owner !== undefined) owners.set(copy, owner);
}

/** The stored turn `block` was made from, if it is a replayed copy. */
export function replayOwnerOf(block: object): object | undefined {
  return owners.get(block);
}

/**
 * logToolOutputMarks(), once per owner, type and id however often it is sent:
 * a stored assistant turn is replayed on every step of a tool loop.
 * particle-academy/prism's ToolOutputMarks::reportOnce keys its line the same way.
 */
export function reportOnce(owner: object, count: number, type: string, id: string): void {
  if (count === 0) return;
  const place = `${type}\u0000${id}`;
  const seen = reported.get(owner) ?? new Set<string>();
  if (seen.has(place)) return;
  seen.add(place);
  reported.set(owner, seen);
  logToolOutputMarks(count, type, id);
}

/** A list's items, read once; anything but an array is no list. */
function listOf<T>(value: readonly T[]): readonly T[] {
  return Array.isArray(value) ? value : [];
}

/**
 * `value` with every array and plain object in it frozen, walked without
 * recursion (a shared value is frozen once). Only for the plain copies
 * withoutCacheMarks() makes.
 */
function deepFrozen<T>(value: T): T {
  const pending: unknown[] = [value];
  while (pending.length > 0) {
    const next = pending.pop();
    if (typeof next !== 'object' || next === null || Object.isFrozen(next)) continue;
    Object.freeze(next);
    for (const key of Object.keys(next)) pending.push((next as Record<string, unknown>)[key]);
  }
  return value;
}

/**
 * The messages with every `cache_control` taken out of each tool result,
 * and what was taken.
 *
 * Tool output is DATA on every provider: a mark inside what a tool
 * returned cannot place a breakpoint, spend the caller's budget or get a
 * conversation refused. Some providers send a tool's result as text and some
 * as it was returned (Chat Completions, Mistral, and every gateway speaking
 * their format, which may pass the mark on to a model that honours it), so it
 * is stripped here for all of them: a provider added later reads these
 * messages too.
 *
 * Every tool result message is rebuilt, as plain value objects holding plain
 * copies (withoutCacheMarks()): each list, tool result and output is read
 * once, and a provider maps only what was read. A string output is text, and
 * goes as it is. A tool result message keeps its options and hint (its own
 * `cacheType` is the caller's, placed through the cache API).
 *
 * `dropped` is complete for these messages, every time. With `log`, each
 * tool result's line is written once, however often a conversation holding
 * it is read (logToolOutputMarks()); PHP keys its log the same way.
 *
 * @throws PrismError code `invalid_tool_output` (see withoutCacheMarks())
 */
export function withoutToolOutputMarks(messages: readonly Message[], log = false): { messages: readonly Message[]; dropped: readonly StrippedToolOutputMark[] } {
  const dropped: StrippedToolOutputMark[] = [];
  const result = messages.map((message) => {
    if (message.type !== 'tool_result') return message;
    const read = message.toolResults;
    const count = listLength(read);
    const toolResults: ToolResult[] = [];
    for (let at = 0; at < count; at += 1) {
      const toolResult = read[at]!;
      const toolCallId = toolResult.toolCallId;
      const output: unknown = toolResult.result;
      const removed = { count: 0 };
      // The copy is the request's own: frozen, with the tool result holding
      // it, so nothing written into what a read hands out (a send shares its
      // read, a stream's until it is iterated) can reach the wire.
      const copied = deepFrozen(withoutCacheMarks(output, removed));
      toolResults.push(Object.freeze(new ToolResult(toolCallId, toolResult.toolName, toolResult.args, copied as ToolResultValue, toolResult.toolCallResultId, toolResult.artifacts)));
      if (removed.count === 0) continue;
      const id = String(toolCallId);
      for (let mark = 0; mark < removed.count; mark += 1) dropped.push({ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id, step: 0 });
      if (log && !logged.has(toolResult)) {
        logged.add(toolResult);
        logToolOutputMarks(removed.count, 'tool_result', id);
      }
    }
    // The message and its lists are frozen too: replacing a tool result in
    // the list, or the list itself, is the same write one level up.
    const fresh = new ToolResultMessage(Object.freeze(toolResults), Object.freeze([...listOf(message.toolApprovalResponses)]));

    // Options carried by the base class, so a subclass cannot stand in its own message.
    const carried = message instanceof ToolResultMessage ? ToolResultMessage.prototype.carryOptionsTo.call(message, fresh) as ToolResultMessage : fresh;
    Object.freeze(carried);
    return carried;
  });

  return { messages: result, dropped };
}
