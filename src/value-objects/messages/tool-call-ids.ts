import { PrismError } from '../../errors.js';
import type { Message } from './index.js';

/**
 * Refuse a conversation in which a tool call's or tool result's id is not a
 * non-empty string, or its result id is neither a non-empty string nor null.
 * An empty id is no id: a call or result under one could not be told from
 * another, so it is refused on every id a call or result carries. The types
 * say string, but a value built from JSON or plain JavaScript can carry null,
 * a number or an object there, and such an id could pair a result with a call it does
 * not answer (null matching null) or be sent under a different id than the
 * caller meant. An id holding a lone surrogate is refused too: it is no
 * Unicode text, and decoders that replace it (with U+FFFD) read two different
 * such ids as one. Checked before anything is mapped; the error names no ids.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
export function refuseInvalidToolCallIds(messages: readonly Message[]): void {
  const present = (value: unknown): boolean => isWellFormedId(value) && value !== '';
  const optional = (value: unknown): boolean => value === null || present(value);
  for (const message of messages) {
    if (message.type === 'assistant') {
      for (const call of message.toolCalls as readonly unknown[]) {
        const { id, resultId } = (call ?? {}) as { id?: unknown; resultId?: unknown };
        if (!present(id) || !optional(resultId)) throw PrismError.invalidToolCallId();
      }
    } else if (message.type === 'tool_result') {
      for (const result of message.toolResults as readonly unknown[]) {
        const { toolCallId, toolCallResultId } = (result ?? {}) as { toolCallId?: unknown; toolCallResultId?: unknown };
        if (!present(toolCallId) || !optional(toolCallResultId)) throw PrismError.invalidToolCallId();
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
