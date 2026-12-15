import { PrismError } from '../../errors.js';
import type { Message } from './index.js';

/**
 * Refuse a conversation in which a tool call's or tool result's id is not a
 * string, or its result id is neither a string nor null. A tool call's result
 * id must also not be empty: it is the id its result is sent under, and an
 * empty one is refused on the result side too. The types say so,
 * but a value built from JSON or plain JavaScript can carry null, a number
 * or an object there, and such an id could pair a result with a call it does
 * not answer (null matching null) or be sent under a different id than the
 * caller meant. Checked before anything is mapped; the error names no ids.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
export function refuseInvalidToolCallIds(messages: readonly Message[]): void {
  const optional = (value: unknown): boolean => value === null || typeof value === 'string';
  for (const message of messages) {
    if (message.type === 'assistant') {
      for (const call of message.toolCalls as readonly unknown[]) {
        const { id, resultId } = (call ?? {}) as { id?: unknown; resultId?: unknown };
        if (typeof id !== 'string' || !optional(resultId) || resultId === '') throw PrismError.invalidToolCallId();
      }
    } else if (message.type === 'tool_result') {
      for (const result of message.toolResults as readonly unknown[]) {
        const { toolCallId, toolCallResultId } = (result ?? {}) as { toolCallId?: unknown; toolCallResultId?: unknown };
        if (typeof toolCallId !== 'string' || !optional(toolCallResultId)) throw PrismError.invalidToolCallId();
      }
    }
  }
}
