import type { JsonValue } from './json.js';
import { isJsonObject } from './json.js';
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

/**
 * A mark dropped from the request, and why. `tool_output` is a mark that
 * arrived inside what a tool returned: data, stripped before the wire on every
 * provider and never counted against a breakpoint budget.
 */
export interface DroppedCacheMark {
  readonly origin: Exclude<CacheMarkOrigin, 'explicit'> | 'tool_output';
  /**
   * Where it was. A breakpoint is named where the provider's request holds it
   * (`tools.2`, `system.0`, `messages.5.content.1`, `cache_control`). A mark
   * stripped from a tool result is named at that result in the request's
   * messages (`messages.2.tool_results.0`), and one stripped from replayed
   * stored tool output at the block that held it (`messages.1.content.1`),
   * however deep inside either it was.
   */
  readonly location: string;
  readonly reason: 'breakpoint_limit' | 'ttl_order' | 'tool_output';
}

/**
 * Receives what a request dropped, only when something was, before the
 * request is sent: the provider's `onCacheMarksDropped`, or process warnings
 * when none is set. Marks stripped from tool results and a breakpoint budget's
 * drops may arrive in separate calls.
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
    emit?.(`Prism cache marks dropped: ${key} count=${count}`, { type: 'PrismWarning', code: CACHE_MARK_DROPPED_WARNING });
  }
};

/**
 * Whether `value` holds a non-null `cache_control` anywhere inside it.
 *
 * Iterative, and children are pushed one at a time, never spread into one
 * call: output nested deep, or a list a tool made wide, must not exhaust the
 * stack.
 */
export function holdsCacheMark(value: JsonValue): boolean {
  const stack: JsonValue[] = [value];
  while (stack.length > 0) {
    const current = stack.pop()!;
    if (Array.isArray(current)) {
      for (const item of current) stack.push(item);
    } else if (isJsonObject(current)) {
      if (current.cache_control !== undefined && current.cache_control !== null) return true;
      for (const child of Object.values(current)) stack.push(child);
    }
  }

  return false;
}

/**
 * A deep copy of `value` without any `cache_control` key, in document order;
 * each non-null mark removed is recorded in `dropped` as `tool_output` at
 * `location`. The original is never written to. Iterative, as holdsCacheMark().
 */
export function withoutCacheMarks(value: JsonValue, location: string, dropped: DroppedCacheMark[]): JsonValue {
  const root: { value: JsonValue } = { value: null };
  const stack: Array<[JsonValue, (copy: JsonValue) => void]> = [[value, (copy) => { root.value = copy; }]];
  while (stack.length > 0) {
    const [current, place] = stack.pop()!;
    if (Array.isArray(current)) {
      const items: JsonValue[] = new Array<JsonValue>(current.length).fill(null);
      place(items);
      for (const [index, item] of current.entries()) stack.push([item, (copy) => { items[index] = copy; }]);
    } else if (isJsonObject(current)) {
      const copy: Record<string, JsonValue> = {};
      place(copy);
      for (const [key, child] of Object.entries(current)) {
        if (key === 'cache_control') {
          if (child !== null) dropped.push({ origin: 'tool_output', location, reason: 'tool_output' });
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
}

/**
 * The messages with every `cache_control` taken out of each tool result,
 * and what was taken.
 *
 * Tool output is DATA on every provider (G-391.2): a mark inside what a tool
 * returned cannot place a breakpoint, spend the caller's budget or get a
 * conversation refused. Some providers send a tool's result as text and some
 * as it was returned (Chat Completions, Mistral, and every gateway speaking
 * their format, which may pass the mark on to a model that honours it), so it
 * is stripped here, once, for all of them: a provider added later reads these
 * messages too.
 *
 * A message with nothing to strip is returned as it was, and so is the list
 * when no message changed. A changed tool result message is a copy carrying
 * the original's options and hint (its own `cacheType` is the caller's, placed
 * through the cache API, and kept); the caller's message is never written to.
 */
export function withoutToolOutputMarks(messages: readonly Message[]): { messages: readonly Message[]; dropped: readonly DroppedCacheMark[] } {
  const dropped: DroppedCacheMark[] = [];
  let changed = false;
  const result = messages.map((message, index) => {
    if (message.type !== 'tool_result') return message;
    if (!message.toolResults.some((toolResult) => holdsCacheMark(toolResult.result as JsonValue))) return message;
    changed = true;
    const toolResults = message.toolResults.map((toolResult, at) => {
      if (!holdsCacheMark(toolResult.result as JsonValue)) return toolResult;
      const stripped = withoutCacheMarks(toolResult.result as JsonValue, `messages.${index}.tool_results.${at}`, dropped) as ToolResultValue;

      return new ToolResult(toolResult.toolCallId, toolResult.toolName, toolResult.args, stripped, toolResult.toolCallResultId, toolResult.artifacts);
    });

    return message.carryOptionsTo(new ToolResultMessage(toolResults, message.toolApprovalResponses));
  });

  return { messages: changed ? result : messages, dropped };
}
