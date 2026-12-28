import { PrismError } from '../../errors.js';
import type { Message } from './index.js';

/**
 * The key a wire format pairs a tool result with its call by:
 *
 * - `id`: the call's id (Anthropic tool_use_id, Chat Completions and Mistral
 *   tool_call_id).
 * - `call_id`: OpenAI Responses, a call's result id, or its id when it has none.
 *
 * A wire format that pairs results by tool NAME (as some local servers'
 * native formats do) is none of these: its mapper must pair by the name and
 * add a key here for it, since an id says nothing on such a wire.
 */
export type PairingKey = 'id' | 'call_id';

/**
 * The pairing keys of each built-in provider's wire formats. A provider
 * registered here must be classified before it ships (a test checks the
 * registry against this).
 *
 * @internal
 */
export const PAIRING_KEYS: Readonly<Record<string, readonly PairingKey[]>> = {
  anthropic: ['id'],
  mistral: ['id'],
  openai: ['call_id', 'id'],
};

/**
 * The key a provider pairs a tool result with its call by: the tool NAME, the
 * tool call ID, or (OpenAI Responses) the CALL_ID, as the reference names them.
 */
export const TOOL_RESULT_PAIRING = Object.freeze({ BY_NAME: 'name', BY_ID: 'id', BY_CALL_ID: 'call_id' } as const);

/** One of the {@link TOOL_RESULT_PAIRING} values. */
export type ToolResultPairing = (typeof TOOL_RESULT_PAIRING)[keyof typeof TOOL_RESULT_PAIRING];

/**
 * Refuse a conversation in which a tool call's or tool result's id is not a
 * string, or its result id is neither a string nor null. A tool call's result
 * id must also not be empty: it is the id its result is sent under, and an
 * empty one is refused on the result side too. The types say so,
 * but a value built from JSON or plain JavaScript can carry null, a number
 * or an object there, and such an id could pair a result with a call it does
 * not answer (null matching null) or be sent under a different id than the
 * caller meant. An id holding a lone surrogate is refused too: it is no
 * Unicode text, and decoders that replace it (with U+FFFD) read two different
 * such ids as one. Checked before anything is mapped; the error names no ids.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
export function refuseInvalidToolCallIds(messages: readonly Message[]): void {
  const optional = (value: unknown): boolean => value === null || isWellFormedId(value);
  for (const message of messages) {
    if (message.type === 'assistant') {
      for (const call of message.toolCalls as readonly unknown[]) {
        const { id, resultId } = (call ?? {}) as { id?: unknown; resultId?: unknown };
        if (!isWellFormedId(id) || !optional(resultId) || resultId === '') throw PrismError.invalidToolCallId();
      }
    } else if (message.type === 'tool_result') {
      for (const result of message.toolResults as readonly unknown[]) {
        const { toolCallId, toolCallResultId } = (result ?? {}) as { toolCallId?: unknown; toolCallResultId?: unknown };
        if (!isWellFormedId(toolCallId) || !optional(toolCallResultId)) throw PrismError.invalidToolCallId();
      }
    }
  }
}

/**
 * The codepoints an id may be made of and still be EMPTY: the ASCII
 * whitespace and controls U+0000 and U+0009..U+000D, every space separator,
 * the line and paragraph separators, U+0085, and the zero-width characters
 * U+200B..U+200D and U+FEFF. Spelled out as data, identically in every
 * language of the ecosystem: each language's own "whitespace" (trim(),
 * strip(), \s) disagrees with the others'. They decide only whether an id
 * is empty: an id with any other codepoint is compared exactly as given,
 * never trimmed, since trimming would rename an id the provider sent.
 */
export const INVISIBLE_ID_CODEPOINTS: readonly number[] = Object.freeze([
  0x0000, 0x0009, 0x000A, 0x000B, 0x000C, 0x000D, 0x0020, 0x0085, 0x00A0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009,
  0x200A, 0x200B, 0x200C, 0x200D, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF,
]);

const INVISIBLE_ID_SET: ReadonlySet<number> = new Set(INVISIBLE_ID_CODEPOINTS);

/** Whether an id is empty: it has no codepoint outside INVISIBLE_ID_CODEPOINTS ('' included). */
export function isEmptyId(value: string): boolean {
  for (const character of value) {
    if (!INVISIBLE_ID_SET.has(character.codePointAt(0)!)) return false;
  }

  return true;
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
