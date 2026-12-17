import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';
import { ToolResultMessage } from './tool-result-message.js';
import type { Message } from './index.js';

/**
 * The messages with the results of each step in the order of the calls they
 * answer, read before any wire id is assigned.
 *
 * A step is one assistant message's tool calls; its results are those of each
 * tool-result message after it, up to the next assistant message with calls.
 * Results never move across steps, and a step whose call ids are all distinct
 * is never reordered. Otherwise each result of a tool-result message is placed
 * by the step's only call with its id, or, where that id repeats in the step,
 * by the only call with that id and the result's tool name. If any result
 * cannot be placed (its id repeats and it has no name, or several calls with
 * its id share its name; no call of the step matches it; or its call is
 * already taken by another result), the whole message keeps its order, and the
 * wire ids pair it strictly in that order. Otherwise the results are sorted,
 * stably, by the place of their calls. Arguments are never read here.
 *
 * The messages given are not changed: a tool-result message reordered is a
 * copy, its options carried over; every other message is the same object.
 */
export function withResultsInCallOrder(messages: readonly Message[]): Message[] {
  const out = [...messages];
  let calls: readonly ToolCall[] = [];
  let repeats = false;
  for (const [index, message] of messages.entries()) {
    if (message.type === 'assistant') {
      if (message.toolCalls.length > 0) {
        calls = message.toolCalls;
        repeats = new Set(calls.map((call) => call.id)).size !== calls.length;
      }
      continue;
    }
    if (message.type !== 'tool_result' || !repeats) continue;
    const results = inCallOrder(message.toolResults, calls);
    if (results !== null) out[index] = message.carryOptionsTo(new ToolResultMessage(results, message.toolApprovalResponses));
  }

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
  const taken = new Set<number>();
  const places: number[] = [];
  for (const result of results) {
    const own = byId.get(result.toolCallId) ?? [];
    let place: number | undefined;
    if (own.length === 1) {
      place = own[0];
    } else if (own.length > 1 && result.toolName !== '') {
      const named = byName.get(result.toolCallId)?.get(result.toolName) ?? [];
      if (named.length === 1) place = named[0];
    }
    if (place === undefined || taken.has(place)) return null;
    taken.add(place);
    places.push(place);
  }
  if (places.every((place, nth) => nth === 0 || places[nth - 1]! < place)) return null;

  // Stable: Array.prototype.sort is stable, and the places are distinct.
  return results.map((result, nth) => ({ result, place: places[nth]! })).sort((a, b) => a.place - b.place).map((entry) => entry.result);
}
