import type { JsonValue } from '../../json.js';
import { isJsonObject, sortedJson } from '../../json.js';
import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';
import type { Message } from './index.js';
import { withoutEmptyCalls } from './empty-calls.js';

/** The calls made under one id since it was last free: how many, and what each one still without a result asked. */
interface OpenId { calls: number; waiting: (string | null)[] }

/**
 * The ids no new reply may use on a provider that pairs a result with its call
 * by the id alone (Chat Completions, Mistral): those the conversation, as it
 * was sent, holds open.
 *
 * An id is free when every call under it can be given a result of its own, one
 * to one, from the results that stand after that call. Once an id is free, its
 * calls so far are finished, and neither they nor their results count again.
 *
 * - One call under the id: the id alone decides, so any result is its result.
 * - Several: a result is given only to a call of the same tool with the same
 *   arguments. A result that carries no arguments fits none of them.
 *
 * Fitting is being equal, so calls that one result fits are fitted by the same
 * results. Whichever of those waiting it is given to, the same number is left:
 * giving each result to the first one that waits finds a full assignment
 * whenever there is one.
 *
 * A call that waits for a person has no result, so its id is open. A result
 * given to it closes the id and nothing else: it is never a yes. A result
 * whose call is not in the conversation holds nothing open.
 */
export function openCallIdsSent(messages: readonly Message[]): ReadonlySet<string> {
  const open = new Map<string, OpenId>();
  for (const message of withoutEmptyCalls(messages, true)) {
    if (message.type === 'assistant') {
      for (const call of message.toolCalls) {
        const held = open.get(call.id);
        if (held === undefined) open.set(call.id, { calls: 1, waiting: [askedBy(call)] });
        else { held.calls += 1; held.waiting.push(askedBy(call)); }
      }
    } else if (message.type === 'tool_result') {
      for (const result of message.toolResults) {
        const held = open.get(result.toolCallId);
        if (held === undefined) continue;
        const answered = answeredBy(result);
        const at = held.calls === 1 ? 0 : answered === null ? -1 : held.waiting.indexOf(answered);
        if (at === -1) continue;
        held.waiting.splice(at, 1);
        if (held.waiting.length === 0) open.delete(result.toolCallId);
      }
    }
  }

  return new Set(open.keys());
}

/**
 * The tool and the arguments of a call as it is sent, as one text, or null
 * when they cannot be read, or their text holds a whole number that is another
 * one once it is read (a result carries that other one, as a different call may).
 * No result fits it then.
 */
function askedBy(call: ToolCall): string | null {
  try {
    if (typeof call.arguments === 'string' && call.changedANumber()) return null;
    return fitting(call.name, call.withoutMalformedArguments().decodedArguments());
  } catch {
    return null;
  }
}

/** The tool and the arguments a result says it answers, as one text, or null when it carries no arguments. */
function answeredBy(result: ToolResult): string | null {
  // A value built outside the types may carry none.
  const args: unknown = result.args;
  try {
    return isJsonObject(args) ? fitting(result.toolName, args) : null;
  } catch {
    return null;
  }
}

/** Equal for the same tool with the same arguments, keys in any order. */
function fitting(name: string, args: JsonValue): string {
  return sortedJson([name, args]);
}
