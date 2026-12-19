import type { JsonObject } from '../../json.js';
import type { Message, SystemMessage } from './index.js';
import { attributesToSend, refuseNonSystemPrompts, refuseReservedAttributes } from './message-attributes.js';
import { refuseInvalidToolCallIds } from './tool-call-ids.js';
import { replayableMessages } from './replayable-messages.js';

/**
 * Builds a chat-completions request's messages (Mistral, OpenAI Chat
 * Completions), then checks the pairing on the messages BUILT, the request
 * actually sent, rather than on the conversation it was built from.
 *
 * A call whose arguments could not be parsed is sent with empty arguments only
 * once a result answers it (see replayableMessages()). On these wires a tool
 * message answers a call by its `tool_call_id` alone, so the built request
 * must show it: the call is the only one with its id in its assistant
 * message, and a tool message naming that id follows it before any later
 * assistant message holding the id. A request where it does not is refused,
 * whatever the conversation said.
 *
 * Ids are compared as they are serialised in the request, and an id that is
 * not a string is refused before anything is built, as on every provider.
 *
 * `mapMessage` is handed a user message's attributes as they were checked
 * (see refuseReservedAttributes()); it sends those, never the message's own.
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function buildIdKeyedMessages(
  messages: readonly Message[],
  systemPrompts: readonly SystemMessage[],
  mapMessage: (message: Message, attributes: Readonly<JsonObject>) => JsonObject[],
): JsonObject[] {
  refuseNonSystemPrompts(systemPrompts);
  const attributes = refuseReservedAttributes(messages);
  refuseInvalidToolCallIds(messages);
  const built: JsonObject[] = systemPrompts.flatMap((prompt) => mapMessage(prompt, {}));
  const standIns: { message: JsonObject; call: JsonObject; source: Message & { type: 'assistant' }; at: number }[] = [];

  for (const [index, message] of replayableMessages(messages).entries()) {
    const mapped = mapMessage(message, attributesToSend(attributes, message));
    // One at a time: a tool result message maps to one item per result.
    for (const item of mapped) built.push(item);
    const source = messages[index];
    if (source?.type !== 'assistant') continue;
    const sent = mapped[0]?.tool_calls;
    if (!Array.isArray(sent)) continue;
    source.toolCalls.forEach((call, at) => {
      const wire = sent[at];
      if (call.hasMalformedArguments() && wire !== null && typeof wire === 'object' && !Array.isArray(wire)) standIns.push({ message: mapped[0]!, call: wire, source, at });
    });
  }

  for (const { message, call, source, at } of standIns) {
    if (answeredOnWire(built, message, call)) continue;
    // Reading the arguments throws the precise refusal.
    source.toolCalls[at]!.parsedArguments();
  }

  return built;
}

/** Whether a tool message answers `call` (sent in `message`) on an id-keyed wire. */
function answeredOnWire(built: readonly JsonObject[], message: JsonObject, call: JsonObject): boolean {
  // Ids as the request serialises them: distinct values that serialise alike
  // (null and NaN, two equal objects) are one id on the wire.
  const wire = (value: unknown): string | undefined => JSON.stringify(value);
  const id = wire(call.id);
  const named = (candidate: JsonObject): boolean => Array.isArray(candidate.tool_calls)
    && candidate.tool_calls.some((other) => other !== null && typeof other === 'object' && !Array.isArray(other) && wire(other.id) === id);
  const calls = message.tool_calls as JsonObject[];
  if (id === undefined || calls.filter((other) => wire(other.id) === id).length !== 1) return false;

  for (let index = built.indexOf(message) + 1; index < built.length; index += 1) {
    const next = built[index]!;
    if (next.role === 'tool' && wire(next.tool_call_id) === id) return true;
    if (next.role === 'assistant' && named(next)) return false;
  }

  return false;
}
