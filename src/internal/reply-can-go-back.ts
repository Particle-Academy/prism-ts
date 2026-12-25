import { PrismError } from '../errors.js';
import type { JsonObject, JsonValue } from '../json.js';
import { ErrorEvent } from '../streaming/events.js';
import type { Message } from '../value-objects/messages/index.js';
import { AssistantMessage } from '../value-objects/messages/assistant-message.js';
import { ToolResultMessage } from '../value-objects/messages/tool-result-message.js';
import type { StreamFailureUsage } from '../value-objects/stream-failure-usage.js';
import type { ToolCall } from '../value-objects/tool-call.js';
import { ToolResult } from '../value-objects/tool-result.js';

/**
 * Refuses a reply that could not be sent back: its turn, as an app stores it,
 * with a result for every call, is mapped by the function that maps every
 * request (`mapMessages`). What that refuses is refused here, before the app
 * gets a call from the reply, so no tool runs in a conversation that cannot
 * go on. `stored` is the reply's additional content that a request reads.
 *
 * @throws PrismError with the code mapMessages gives
 */
export function refuseUnsendableReply(mapMessages: (messages: readonly Message[]) => JsonValue[], text: string, toolCalls: readonly ToolCall[], stored: JsonObject): void {
  const turn: Message[] = [new AssistantMessage(text, toolCalls, stored)];
  if (toolCalls.length > 0) turn.push(new ToolResultMessage(toolCalls.map((call) => new ToolResult(call.id, call.name, {}, '', call.resultId))));
  try {
    mapMessages(turn);
  } catch (error) {
    // An error of another kind means the reply holds what no check expected: refused by name too.
    throw error instanceof PrismError && error.code !== 'unreplayable_stored_content' ? error : PrismError.unsendableReply();
  }
}

/**
 * The event a stream reports instead, with no call, when its calls could not be
 * sent back, or null. A stream gives an app no stored content, only its calls.
 */
export function unsendableReplyEvent(mapMessages: (messages: readonly Message[]) => JsonValue[], toolCalls: readonly ToolCall[], failureUsage: StreamFailureUsage | null): ErrorEvent | null {
  try {
    refuseUnsendableReply(mapMessages, '', toolCalls, {});
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return new ErrorEvent(error.code, error.message, undefined, undefined, false, failureUsage);
  }

  return null;
}
