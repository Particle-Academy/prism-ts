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
const LINE_SEPARATOR = String.fromCharCode(0x2028);
const PARAGRAPH_SEPARATOR = String.fromCharCode(0x2029);
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/g;

/**
 * `value` as PHP's json_encode writes it with JSON_UNESCAPED_SLASHES |
 * JSON_UNESCAPED_UNICODE | JSON_INVALID_UTF8_SUBSTITUTE: slashes and Unicode
 * as they are, control characters escaped, U+2028 and U+2029 escaped, and an
 * invalid unit (a lone surrogate) as U+FFFD. Nothing a model or a tool chose
 * can break the line it is written into.
 */
function jsonString(value: string): string {
  return JSON.stringify(value.replace(LONE_SURROGATE, REPLACEMENT)).replaceAll(LINE_SEPARATOR, '\\u2028').replaceAll(PARAGRAPH_SEPARATOR, '\\u2029');
}

/**
 * The line written for a tool result's stripped marks, byte for byte the line
 * of particle-academy/prism (ToolOutputMarks::report()).
 */
export function toolOutputLine(count: number, type: string, id: string): string {
  return `Prism: dropped ${count} tool_output cache breakpoint(s) from ${jsonString(type)} ${jsonString(id)} (tool output is data and never places a breakpoint).`;
}

/**
 * The report used when the consumer set none: process warnings. A tool
 * result's marks are one line for the tool result, PHP's (toolOutputLine());
 * a breakpoint budget's, one per origin, location and reason with a count.
 * Never one per mark: how many marks a tool's output carries is the tool's
 * choice, and must not be how many lines it writes. Silent where there is no
 * `process` (a browser), as the other warnings of this package are.
 */
export const warnDroppedCacheMarks: CacheMarkReport = (dropped) => {
  const emit = (globalThis as { process?: { emitWarning?: (message: string, options: { type: string; code: string }) => void } }).process?.emitWarning;
  const lines = new Map<string, { count: number; line: (count: number) => string }>();
  for (const mark of dropped) {
    const group = mark.origin === 'tool_output'
      ? { key: `tool_output\u0000${mark.type}\u0000${mark.id}`, line: (count: number): string => toolOutputLine(count, mark.type, mark.id) }
      : { key: `origin=${mark.origin} location=${mark.location} reason=${mark.reason}`, line: (count: number): string => `Prism cache marks dropped: origin=${mark.origin} location=${mark.location} reason=${mark.reason} count=${count}` };
    const seen = lines.get(group.key);
    if (seen === undefined) lines.set(group.key, { count: 1, line: group.line });
    else seen.count += 1;
  }
  for (const { count, line } of lines.values()) {
    emit?.(line(count), { type: 'PrismWarning', code: CACHE_MARK_DROPPED_WARNING });
  }
};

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

/**
 * A plain copy of `value`, as JSON would send it, without any `cache_control`
 * key at any depth; `removed.count` grows by one for each key removed (a null
 * one too, as particle-academy/prism counts it).
 *
 * ONE pass, and it always copies: every value is read exactly once, here, and
 * the copy is what is sent. A check that read the output and an encode that
 * read it again could be told two different things (a getter, a proxy); the
 * copy has no getters left. The original is never written to. Iterative:
 * output nested deep, or made wide, must not exhaust the stack.
 */
export function withoutCacheMarks(value: unknown, removed: { count: number }): JsonValue {
  const root: { value: unknown } = { value: null };
  const stack: Array<[unknown, string, (copy: unknown) => void]> = [[value, '', (copy) => { root.value = copy; }]];
  while (stack.length > 0) {
    const [raw, key, place] = stack.pop()!;
    const current = asJson(raw, key);
    if (Array.isArray(current)) {
      const length = current.length;
      const items: unknown[] = new Array<unknown>(length).fill(null);
      place(items);
      for (let index = 0; index < length; index += 1) {
        const item: unknown = current[index];
        stack.push([item, String(index), (copy) => { items[index] = copy; }]);
      }
    } else if (typeof current === 'object' && current !== null) {
      const copy: Record<string, unknown> = {};
      place(copy);
      for (const [name, child] of Object.entries(current)) {
        if (name === 'cache_control') {
          removed.count += 1;
          continue;
        }
        // Defined, not assigned: a key named `__proto__` stays a key.
        Object.defineProperty(copy, name, { value: null, enumerable: true, writable: true, configurable: true });
        stack.push([child, name, (made) => { copy[name] = made; }]);
      }
    } else {
      place(current);
    }
  }

  return root.value as JsonValue;
}

/** Tool results already reported, so a conversation read many times reports each once. */
const reported = new WeakSet<object>();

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
 * `report`, when given, hears each tool result's marks once, however often a
 * conversation holding it is read; PHP keys its log the same way.
 */
export function withoutToolOutputMarks(messages: readonly Message[], report?: CacheMarkReport): { messages: readonly Message[]; dropped: readonly StrippedToolOutputMark[] } {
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
      const copied = typeof output === 'object' && output !== null ? withoutCacheMarks(output, removed) : output;
      toolResults.push(new ToolResult(toolCallId, toolResult.toolName, toolResult.args, copied as ToolResultValue, toolResult.toolCallResultId, toolResult.artifacts));
      if (removed.count === 0) continue;
      const id = String(toolCallId);
      const marks = Array.from({ length: removed.count }, (): StrippedToolOutputMark => ({ origin: 'tool_output', reason: 'tool_output', type: 'tool_result', id }));
      for (const mark of marks) dropped.push(mark);
      if (report !== undefined && !reported.has(toolResult)) {
        reported.add(toolResult);
        report(marks);
      }
    }
    const fresh = new ToolResultMessage(toolResults, message.toolApprovalResponses);

    // Options carried by the base class, so a subclass cannot stand in its own message.
    return message instanceof ToolResultMessage ? ToolResultMessage.prototype.carryOptionsTo.call(message, fresh) as ToolResultMessage : fresh;
  });

  return { messages: result, dropped };
}
