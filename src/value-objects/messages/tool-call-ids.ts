import { PrismError } from '../../errors.js';
import type { Message } from './index.js';

/**
 * Refuse a conversation in which a tool call's or tool result's id is not a
 * string, or its result id is neither a non-empty string nor null, or that
 * has a call or result with no usable id. An empty id is no id: a call or
 * result under one could not be told from another. Its id is the usable one,
 * or, on a wire that pairs by result id (`resultIds`, OpenAI Responses: the
 * call_id), its result id when its id is empty. The types say string, but a
 * value built from JSON or plain JavaScript can carry null, a number or an
 * object there, and such an id could pair a result with a call it does not
 * answer (null matching null) or be sent under a different id than the caller
 * meant. An id holding a lone surrogate is refused too: it is no
 * Unicode text, and decoders that replace it (with U+FFFD) read two different
 * such ids as one. Checked before anything is mapped; the error names no ids.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
export function refuseInvalidToolCallIds(messages: readonly Message[], options: { resultIds?: boolean } = {}): void {
  const present = (value: unknown): boolean => isWellFormedId(value) && value !== '';
  const optional = (value: unknown): boolean => value === null || present(value);
  const usable = (id: unknown, resultId: unknown): boolean => isWellFormedId(id) && optional(resultId)
    && (id !== '' || (options.resultIds === true && resultId !== null));
  for (const message of messages) {
    if (message.type === 'assistant') {
      for (const call of message.toolCalls as readonly unknown[]) {
        const { id, resultId } = (call ?? {}) as { id?: unknown; resultId?: unknown };
        if (!usable(id, resultId)) throw PrismError.invalidToolCallId();
      }
    } else if (message.type === 'tool_result') {
      for (const result of message.toolResults as readonly unknown[]) {
        const { toolCallId, toolCallResultId } = (result ?? {}) as { toolCallId?: unknown; toolCallResultId?: unknown };
        if (!usable(toolCallId, toolCallResultId)) throw PrismError.invalidToolCallId();
      }
    }
  }
}

/** A lone surrogate: a high one not followed by a low one, or a low one not preceded by a high one. */
const LONE_SURROGATE = /[\uD800-\uDBFF](?![\uDC00-\uDFFF])|(?<![\uD800-\uDBFF])[\uDC00-\uDFFF]/u;

/**
 * Whether `value` is a string that is well-formed Unicode (no lone surrogate),
 * what String.prototype.isWellFormed() answers, checked by pattern so the
 * compile target need not include it.
 */
export function isWellFormedId(value: unknown): value is string {
  return typeof value === 'string' && !LONE_SURROGATE.test(value);
}

/**
 * Refuses one received response whose tool calls repeat an id: the model's
 * call id (on Responses the call_id, the result id; elsewhere the id). Two
 * calls the model sent under one id cannot each be answered by it, so none of
 * them is handed on to run. Renaming repeated ids is for replaying stored
 * history across steps only; it never makes a fresh response runnable.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
export function refuseRepeatedReceivedIds(calls: readonly { id: string; resultId: string | null }[]): void {
  const seen = new Set<string>();
  for (const call of calls) {
    const id = call.resultId ?? call.id;
    if (seen.has(id)) throw PrismError.duplicateToolCallId();
    seen.add(id);
  }
}
