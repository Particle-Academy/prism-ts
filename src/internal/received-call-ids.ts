import { PrismError } from '../errors.js';
import { isJsonObject } from '../json.js';
import { ErrorEvent } from '../streaming/events.js';
import type { StreamFailureUsage } from '../value-objects/stream-failure-usage.js';
import type { ToolCall } from '../value-objects/tool-call.js';
import { callsOf, resultsOf } from '../value-objects/messages/empty-calls.js';
import type { Message } from '../value-objects/messages/index.js';
import { isEmptyId } from '../value-objects/messages/tool-call-ids.js';

/** What a received id repeats: another id of the same response, or an id of the history it may not use. */
export type RepeatedId = 'response' | 'history';

/**
 * What a received id that is not empty repeats, or null when none does.
 * `history` is the ids of the history a new call may not use: every id on
 * Anthropic, those of responsesHistoryIds() on OpenAI Responses, the open ones
 * (openCallIdsSent()) on Chat Completions and Mistral. Such a call could not be told apart from the other;
 * it is refused when it is received, never given another id. An
 * empty id is no id, and is left to the route (which mints one where it does).
 * When ids repeat both ways, the response is what is reported.
 */
export function repeatedReceivedIds(ids: readonly string[], history: Iterable<string>): RepeatedId | null {
  const given = ids.filter((id) => !isEmptyId(id));
  if (new Set(given).size < given.length) return 'response';
  const held = new Set(history);
  return given.some((id) => held.has(id)) ? 'history' : null;
}

/** Whether a received Responses call has an empty call_id, or neither a call_id nor an item id: no result could be paired with it. */
export function hasNoId(call: ToolCall): boolean {
  return isEmptyId(call.resultId ?? call.id);
}

/** The refusal of a received id that repeats (repeatedReceivedIds()): code `duplicate_tool_call_id`. */
export function repeatedIdError(repeated: RepeatedId): PrismError {
  return repeated === 'response' ? PrismError.sharedToolCallId() : PrismError.reusedToolCallId();
}

/**
 * Refuses a received id that repeats (repeatedReceivedIds()).
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
export function refuseRepeatedReceivedIds(ids: readonly string[], history: Iterable<string>): void {
  const repeated = repeatedReceivedIds(ids, history);
  if (repeated !== null) throw repeatedIdError(repeated);
}

/** The event a stream reports, with no call, when a received id repeats (repeatedReceivedIds()). */
export function repeatedIdEvent(repeated: RepeatedId, failureUsage: StreamFailureUsage | null): ErrorEvent {
  const error = repeatedIdError(repeated);
  return new ErrorEvent(error.code, error.message, undefined, undefined, false, failureUsage);
}

/**
 * What the ids of these Responses calls repeat, or null. A call has up to two:
 * its item id and its call_id, held as `id` and `resultId`. An app may keep
 * either, so each is compared with both ids of every other call of the reply
 * and with every id the history holds, whichever of the two it was there. One
 * value for both ids of the same call repeats nothing. A streamed call is
 * given, stored and answered under its call_id alone, so its item id, which
 * the app does not get as the call's id, is not compared.
 */
export function repeatedResponsesIds(calls: readonly ToolCall[], messages: readonly Message[]): RepeatedId | null {
  const own = calls.flatMap((call) => [...new Set([call.id, call.resultId ?? call.id])]);

  return repeatedReceivedIds(own, responsesHistoryIds(messages));
}

/**
 * Every id an OpenAI Responses request's history holds: item ids and call_ids,
 * of its calls, its stored items and its results. A result counts also when
 * only the server holds its call (`previous_response_id`): the app knows that
 * call by its id, and may have approved it.
 */
function responsesHistoryIds(messages: readonly Message[]): string[] {
  const ids: string[] = [];
  for (const message of messages) {
    for (const call of callsOf(message)) ids.push(call.id, call.resultId ?? call.id);
    const content: unknown = isJsonObject(message) && message.type === 'assistant' ? message.additionalContent : null;
    const stored = isJsonObject(content) ? content.output_items : null;
    for (const item of Array.isArray(stored) ? stored : []) {
      if (!isJsonObject(item) || item.type !== 'function_call') continue;
      for (const id of [item.call_id, item.id]) if (typeof id === 'string') ids.push(id);
    }
    for (const result of resultsOf(message)) ids.push(result.toolCallId, result.toolCallResultId ?? result.toolCallId);
  }

  return ids;
}
