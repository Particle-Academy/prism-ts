import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';
import { ToolResultMessage } from './tool-result-message.js';
import type { Message } from './index.js';

/**
 * The messages with the results of each step in the order of the calls they
 * answer, read before any wire id is assigned.
 *
 * A step is one assistant message with tool calls, plus every tool-result
 * message after it up to the next assistant message with calls. Its results
 * are placed together, across all of those messages, and given back to them
 * in their places: each message keeps its own count of results. Results never
 * move across steps, and a step whose call ids are all distinct is never
 * reordered. Otherwise each result is placed by the step's only call with its
 * id; where its id repeats, among the calls with its id and its tool name (the
 * name the result carries), which the results naming that id and name fill in
 * their own order. A result cannot be placed when its id repeats and it
 * carries no name, when no call of the step has its id, or when more results
 * than calls name its id and name; then the whole step keeps its order.
 * Otherwise the results are sorted, stably, by the place of their calls.
 * Arguments are never read here. The wire ids then pair results with calls
 * strictly in order, and refuse any contradiction.
 *
 * The messages given are not changed: a tool-result message reordered is a
 * copy, its options carried over; every other message is the same object.
 */
export function withResultsInCallOrder(messages: readonly Message[]): Message[] {
  const out = [...messages];
  let calls: readonly ToolCall[] = [];
  let repeats = false;
  // The tool-result messages of the current step, by index.
  let step: number[] = [];
  const place = (): void => {
    if (!repeats || step.length === 0) return;
    const results: ToolResult[] = [];
    for (const index of step) for (const result of (messages[index] as ToolResultMessage).toolResults) results.push(result);
    const sorted = inCallOrder(results, calls);
    if (sorted === null) return;
    let next = 0;
    for (const index of step) {
      const message = messages[index] as ToolResultMessage;
      const own = sorted.slice(next, next + message.toolResults.length);
      next += own.length;
      if (own.every((result, at) => result === message.toolResults[at])) continue;
      out[index] = message.carryOptionsTo(new ToolResultMessage(own, message.toolApprovalResponses));
    }
  };
  for (const [index, message] of messages.entries()) {
    if (message.type === 'assistant') {
      if (message.toolCalls.length > 0) {
        place();
        step = [];
        calls = message.toolCalls;
        repeats = new Set(calls.map((call) => call.id)).size !== calls.length;
      }
      continue;
    }
    if (message.type === 'tool_result' && repeats) step.push(index);
  }
  place();

  return out;
}

/** `results` sorted by the place of their calls; null when one cannot be placed or nothing moves. */
function inCallOrder(results: readonly ToolResult[], calls: readonly ToolCall[]): ToolResult[] | null {
  // Per id, the places of its calls, and per id and tool name the same: built
  // once, so placing every result is linear in the step.
  const byId = new Map<string, number[]>();
  const byName = new Map<string, Map<string, number[]>>();
  for (const [place, call] of calls.entries()) {
    const own = byId.get(call.id);
    if (own === undefined) byId.set(call.id, [place]);
    else own.push(place);
    let names = byName.get(call.id);
    if (names === undefined) byName.set(call.id, (names = new Map()));
    const named = names.get(call.name);
    if (named === undefined) names.set(call.name, [place]);
    else named.push(place);
  }
  // Per group (one id with a single call, or one id and name), how many of
  // its calls the results before have filled.
  const filled = new Map<number[], number>();
  const places: number[] = [];
  for (const result of results) {
    const own = byId.get(result.toolCallId) ?? [];
    if (own.length > 1 && result.toolName === '') return null;
    const group = own.length === 1 ? own : (byName.get(result.toolCallId)?.get(result.toolName) ?? []);
    const nth = filled.get(group) ?? 0;
    const place = group[nth];
    if (place === undefined) return null;
    filled.set(group, nth + 1);
    places.push(place);
  }
  if (places.every((place, nth) => nth === 0 || places[nth - 1]! < place)) return null;

  // Stable: Array.prototype.sort is stable, and the places are distinct.
  return results.map((result, nth) => ({ result, place: places[nth]! })).sort((a, b) => a.place - b.place).map((entry) => entry.result);
}
