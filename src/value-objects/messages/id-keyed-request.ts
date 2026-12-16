import type { JsonObject } from '../../json.js';
import type { Message, SystemMessage } from './index.js';
import { refuseReservedAttributes } from './message-attributes.js';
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
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function buildIdKeyedMessages(
  messages: readonly Message[],
  systemPrompts: readonly SystemMessage[],
  mapMessage: (message: Message) => JsonObject[],
): JsonObject[] {
  refuseReservedAttributes(messages);
  const built: JsonObject[] = systemPrompts.flatMap(mapMessage);
  const standIns: { message: JsonObject; call: JsonObject; source: Message & { type: 'assistant' }; at: number }[] = [];

  for (const [index, message] of replayableMessages(messages).entries()) {
    const mapped = mapMessage(message);
    built.push(...mapped);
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
  const named = (candidate: JsonObject): boolean => Array.isArray(candidate.tool_calls)
    && candidate.tool_calls.some((other) => other !== null && typeof other === 'object' && !Array.isArray(other) && other.id === call.id);
  const calls = message.tool_calls as JsonObject[];
  if (calls.filter((other) => other.id === call.id).length !== 1) return false;

  for (let index = built.indexOf(message) + 1; index < built.length; index += 1) {
    const next = built[index]!;
    if (next.role === 'tool' && next.tool_call_id === call.id) return true;
    if (next.role === 'assistant' && named(next)) return false;
  }

  return false;
}
