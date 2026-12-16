import { PrismError } from '../../errors.js';
import type { Message, SystemMessage } from './index.js';

/**
 * The fields a message's additional attributes may never set: the ones every
 * provider's request reads its structure from (a message's role and content,
 * an item's type, and the fields that carry tool calls and pair results with
 * them, in any of the shapes the mappers send). Attributes are spread beside
 * these fields, so one of them would turn a user turn into an assistant turn
 * with tool calls, or a tool result, that the pairing checks never saw.
 */
const RESERVED = new Set([
  'role',
  'content',
  'type',
  'tool_calls',
  'tool_call_id',
  'tool_use_id',
  'call_id',
  'function',
  'arguments',
  'input',
  'output',
]);

/**
 * Refuses anything but a system message in the system-prompt slot. That slot
 * is mapped ahead of the conversation and outside its checks, so a user,
 * assistant or tool-result message there (only reachable past the types)
 * could carry attributes or tool calls no pairing check ever saw.
 *
 * @throws PrismError code `unknown_message_type`
 */
export function refuseNonSystemPrompts(systemPrompts: readonly SystemMessage[]): void {
  for (const prompt of systemPrompts as readonly { type?: unknown }[]) {
    if (prompt?.type !== 'system') throw PrismError.unknownMessageType(`${typeof prompt?.type === 'string' ? `a ${prompt.type}` : 'a non-system'} message among the system prompts; pass it in the message list`);
  }
}

/**
 * Refuses a message whose additional attributes set a reserved field, before
 * anything is mapped or sent. The error names no field or value.
 *
 * @throws PrismError code `reserved_message_attribute`
 */
export function refuseReservedAttributes(messages: readonly Message[]): void {
  for (const message of messages) {
    if (message.type !== 'user') continue;
    if (Object.keys(message.additionalAttributes).some((key) => RESERVED.has(key))) throw PrismError.reservedMessageAttribute();
  }
}
