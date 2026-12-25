import { randomBytes } from 'node:crypto';
import type { Message } from '../value-objects/messages/index.js';
import { isEmptyId } from '../value-objects/messages/tool-call-ids.js';

/**
 * The form a minted id takes: `call_hex` is "call_" and 32 lowercase hex
 * digits (128 bits); `mistral` is 9 letters and digits, the only form Mistral
 * accepts back (about 53.6 bits). Either is distinct from every other id of
 * the response and of the request's history, so its entropy is never what
 * keeps two ids apart.
 */
export type CallIdForm = 'call_hex' | 'mistral';

/** A secure random source: `size` bytes. */
export type RandomSource = (size: number) => Uint8Array;

const ALPHANUMERIC = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789';
/** The largest multiple of the alphabet's size a byte can hold: bytes at or above it are drawn again. */
const UNBIASED_BELOW = 256 - (256 % ALPHANUMERIC.length);

/**
 * The ids of one response's tool calls as they are received on a Chat
 * Completions format: an id that is empty, absent or made only of invisible
 * codepoints is given one in `form`, from a secure random source, drawn again
 * until it is distinct from every other id of the response and from every id
 * in `history`. Any other id is kept exactly as sent. Only a received response
 * mints; replay never does.
 */
export function receivedCallIds(ids: readonly string[], form: CallIdForm, history: Iterable<string> = [], random: RandomSource = randomBytes): string[] {
  const taken = new Set([...history, ...ids.filter((id) => !isEmptyId(id))]);

  return ids.map((id) => {
    if (!isEmptyId(id)) return id;
    let minted: string;
    do minted = form === 'mistral' ? alphanumeric(9, random) : `call_${Buffer.from(random(16)).toString('hex')}`; while (taken.has(minted));
    taken.add(minted);

    return minted;
  });
}

/** Every tool call id and tool result id in a request's messages. */
export function historyCallIds(messages: readonly Message[]): string[] {
  return messages.flatMap((message) => {
    if (message.type === 'assistant') return message.toolCalls.map((call) => call.id);
    if (message.type === 'tool_result') return message.toolResults.map((result) => result.toolCallId);

    return [];
  });
}

/** `length` characters of ALPHANUMERIC, each from one byte below UNBIASED_BELOW: no modulo bias. */
function alphanumeric(length: number, random: RandomSource): string {
  let out = '';
  while (out.length < length) {
    for (const byte of random(length)) {
      if (byte >= UNBIASED_BELOW) continue;
      out += ALPHANUMERIC[byte % ALPHANUMERIC.length]!;
      if (out.length === length) break;
    }
  }

  return out;
}
