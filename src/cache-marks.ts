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
 *     `cacheType`, `tool_result_cache_type`, or a mark already in replayed
 *     stored content). Never dropped: a request that cannot keep it is refused.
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
}

/** A mark dropped from the request, and why. */
export type DroppedCacheMark = DroppedBreakpoint | StrippedToolOutputMark;

/**
 * Receives what a request dropped, only when something was, before the
 * request is sent: the provider's `onCacheMarksDropped`, or process warnings
 * when none is set. A tool result's marks arrive once per tool result, the
 * first time its request's messages are read for sending; a breakpoint
 * budget's drops arrive when the body is built.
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
 * `value` as PHP's json_encode writes it with JSON_UNESCAPED_SLASHES |
 * JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE: slashes and Unicode
 * as they are, control characters escaped, U+2028 and U+2029 escaped, and an
 * invalid unit (a lone surrogate) as U+FFFD. Nothing a model or a tool chose
 * can break the line it is written into.
 */
function jsonString(value: string): string {
  let out = '';
  for (const char of JSON.stringify(value.replace(LONE_SURROGATE, REPLACEMENT))) {
    const codepoint = char.codePointAt(0)!;
    out += LOG_ESCAPED.has(codepoint) ? `\\u${codepoint.toString(16).padStart(4, '0')}` : char;
  }

  return out;
}

/**
 * Codepoints the line never writes raw, because each can move the cursor,
 * reorder what a reader sees, or end a log record: C0 (which JSON already
 * escapes), DEL, C1, the line and paragraph separators, the bidi marks,
 * embeddings, overrides and isolates, and the byte order mark. Spelled out
 * codepoint by codepoint, identically in every language's port.
 */
const LOG_ESCAPED: ReadonlySet<number> = new Set([
  ...codepoints(0x0000, 0x001f),
  0x007f,
  ...codepoints(0x0080, 0x009f),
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
 * How far values shared by several references may expand tool output beyond
 * what was walked, in values. A value referenced from two places is sent
 * twice; a few levels of that is exponential, and could not be encoded.
 */
export const MAX_TOOL_OUTPUT_EXPANSION = 1_000_000;

/**
 * What JSON would send for `value`, one level: a `toJSON` result (asked for
 * once), a boxed primitive's value, or the value itself.
 */
function asJson(value: unknown, key: string): unknown {
  if (typeof value !== 'object' || value === null) return value;
  const toJson = (value as { toJSON?: unknown }).toJSON;
  if (typeof toJson === 'function') return (toJson as (this: unknown, key: string) => unknown).call(value, key);
  if (value instanceof Number || value instanceof String || value instanceof Boolean) return value.valueOf();

  return value;
}

const isContainer = (value: unknown): value is object => typeof value === 'object' && value !== null;

/** A container being copied: its entries, read once, and what is known of it so far. */
interface Frame {
  readonly raw: object;
  readonly node: object;
  readonly entries: ReadonlyArray<readonly [string, unknown]>;
  readonly out: unknown[] | Record<string, unknown>;
  readonly key: string;
  readonly depth: number;
  at: number;
  /** Containers from this one down its deepest branch, itself included. */
  height: number;
  /** cache_control keys removed below it, once per place each is sent. */
  marks: number;
  /** Values JSON would send for it, itself included. */
  size: number;
}

/** A container already copied in this walk. */
interface Copied { readonly copy: unknown; readonly height: number; readonly marks: number; readonly size: number }

function frameOf(raw: object, node: object, key: string, depth: number): Frame {
  const entries: Array<readonly [string, unknown]> = [];
  if (Array.isArray(node)) {
    const length = node.length;
    for (let index = 0; index < length; index += 1) entries.push([String(index), node[index] as unknown]);

    return { raw, node, entries, out: new Array<unknown>(length).fill(null), key, depth, at: 0, height: 1, marks: 0, size: 1 };
  }

  return { raw, node, entries: Object.entries(node), out: {}, key, depth, at: 0, height: 1, marks: 0, size: 1 };
}

function place(frame: Frame, key: string, value: unknown): void {
  if (Array.isArray(frame.out)) frame.out[Number(key)] = value;
  // Defined, not assigned: a key named `__proto__` stays a key.
  else Object.defineProperty(frame.out, key, { value, enumerable: true, writable: true, configurable: true });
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
 * counted for each. Nothing is kept between walks, so every read copies
 * afresh. Iterative, linear in the containers and entries walked.
 *
 * @throws PrismError code `invalid_tool_output` when the output refers to
 *   itself, nests deeper than MAX_TOOL_OUTPUT_DEPTH, or would expand, through
 *   shared values, past MAX_TOOL_OUTPUT_EXPANSION values more than were walked.
 */
export function withoutCacheMarks(value: unknown, removed: { count: number }): JsonValue {
  const rootNode = asJson(value, '');
  if (!isContainer(rootNode)) return rootNode as JsonValue;

  const copied = new Map<object, Copied>();
  const onPath = new Set<object>();
  let walked = 0;
  const parents: Frame[] = [];
  const raw = isContainer(value) ? value : rootNode;
  onPath.add(raw);
  onPath.add(rootNode);
  let frame = frameOf(raw, rootNode, '', 1);

  for (;;) {
    if (frame.at < frame.entries.length) {
      const [key, child] = frame.entries[frame.at]!;
      frame.at += 1;
      walked += 1;
      if (!Array.isArray(frame.out) && key === 'cache_control') {
        frame.marks += 1;
        continue;
      }
      if (isContainer(child)) {
        const known = copied.get(child);
        if (known !== undefined) {
          if (frame.depth + known.height > MAX_TOOL_OUTPUT_DEPTH) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
          place(frame, key, known.copy);
          frame.height = Math.max(frame.height, known.height + 1);
          frame.marks += known.marks;
          frame.size += known.size;
          continue;
        }
        if (onPath.has(child)) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
      }
      const node = asJson(child, key);
      if (!isContainer(node)) {
        place(frame, key, node);
        frame.size += 1;
        continue;
      }
      if (onPath.has(node) || frame.depth + 1 > MAX_TOOL_OUTPUT_DEPTH) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
      parents.push(frame);
      const childRaw = isContainer(child) ? child : node;
      onPath.add(childRaw);
      onPath.add(node);
      frame = frameOf(childRaw, node, key, frame.depth + 1);
      continue;
    }

    const done: Copied = { copy: frame.out, height: frame.height, marks: frame.marks, size: frame.size };
    onPath.delete(frame.raw);
    onPath.delete(frame.node);
    copied.set(frame.raw, done);
    if (done.size > walked + MAX_TOOL_OUTPUT_EXPANSION) throw PrismError.invalidToolOutput(MAX_TOOL_OUTPUT_DEPTH);
    const parent = parents.pop();
    if (parent === undefined) {
      removed.count += done.marks;

      return done.copy as JsonValue;
    }
    place(parent, frame.key, done.copy);
    parent.height = Math.max(parent.height, done.height + 1);
    parent.marks += done.marks;
    parent.size += done.size;
    frame = parent;
  }
}

/** Tool results whose line was written, so a conversation read many times writes each once. */
const logged = new WeakSet<object>();

/**
 * The messages with every `cache_control` taken out of each tool result,
 * and what was taken.
 *
 * Tool output is DATA on every provider (G-391.2): a mark inside what a tool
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
    const count = read.length;
    const toolResults: ToolResult[] = [];
    for (let at = 0; at < count; at += 1) {
      const toolResult = read[at]!;
      const toolCallId = toolResult.toolCallId;
      const output: unknown = toolResult.result;
      const removed = { count: 0 };
      const copied = withoutCacheMarks(output, removed);
      toolResults.push(new ToolResult(toolCallId, toolResult.toolName, toolResult.args, copied as ToolResultValue, toolResult.toolCallResultId, toolResult.artifacts));
      if (removed.count === 0) continue;
      const id = String(toolCallId);
      for (let mark = 0; mark < removed.count; mark += 1) dropped.push({ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id });
      if (log && !logged.has(toolResult)) {
        logged.add(toolResult);
        logToolOutputMarks(removed.count, 'tool_result', id);
      }
    }
    const fresh = new ToolResultMessage(toolResults, message.toolApprovalResponses);

    // Options carried by the base class, so a subclass cannot stand in its own message.
    return message instanceof ToolResultMessage ? ToolResultMessage.prototype.carryOptionsTo.call(message, fresh) as ToolResultMessage : fresh;
  });

  return { messages: result, dropped };
}
