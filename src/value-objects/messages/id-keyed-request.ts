import { isJsonObject, type JsonObject } from '../../json.js';
import type { Message, SystemMessage } from './index.js';
import { refuseNonSystemPrompts, refuseReservedAttributes } from './message-attributes.js';
import { refuseInvalidToolCallIds } from './tool-call-ids.js';
import { replayableMessages } from './replayable-messages.js';
import { withoutEmptyCalls } from './empty-calls.js';
import { withApprovedCallsAnswered } from './approved-without-result.js';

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
 * An id may repeat, and a result may name no call: a stored conversation goes
 * out as it is. A new reply that uses an open id again is refused when it
 * arrives (see openCallIdsSent()).
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function buildIdKeyedMessages(
  given: readonly Message[],
  systemPrompts: readonly SystemMessage[],
  mapMessage: (message: Message) => JsonObject[],
): JsonObject[] {
  const stored = withoutEmptyCalls(given, true);
  refuseNonSystemPrompts(systemPrompts);
  refuseReservedAttributes(stored);
  refuseInvalidToolCallIds(stored);
  const messages = withApprovedCallsAnswered(stored);
  const built: JsonObject[] = systemPrompts.flatMap(mapMessage);
  const standIns: { call: JsonObject; source: Message & { type: 'assistant' }; at: number }[] = [];

  for (const [index, message] of replayableMessages(messages).entries()) {
    const mapped = mapMessage(message);
    // One at a time: a tool result message maps to one item per result.
    for (const item of mapped) built.push(item);
    const source = messages[index];
    if (source?.type !== 'assistant') continue;
    const sent = mapped[0]?.tool_calls;
    if (!Array.isArray(sent)) continue;
    source.toolCalls.forEach((call, at) => {
      const wire = sent[at];
      if (call.hasMalformedArguments() && wire !== null && typeof wire === 'object' && !Array.isArray(wire)) standIns.push({ call: wire, source, at });
    });
  }

  if (standIns.length === 0) return built;
  const answered = answeredOnWire(built);
  for (const { call, source, at } of standIns) {
    if (answered.has(call)) continue;
    // Reading the arguments throws the precise refusal.
    source.toolCalls[at]!.decodedArguments();
  }

  return built;
}

/**
 * The calls a tool message answers on an id-keyed wire, whatever it says: each
 * the only one with its id in its message, and that id next in a tool message,
 * not in a later assistant message. Read from the last message to the first,
 * so each call is looked up once.
 */
function answeredOnWire(built: readonly JsonObject[]): ReadonlySet<JsonObject> {
  // Ids as the request serialises them: distinct values that serialise alike
  // (null and NaN, two equal objects) are one id on the wire.
  const wire = (value: unknown): string | undefined => JSON.stringify(value);
  const answered = new Set<JsonObject>();
  const next = new Map<string | undefined, boolean>();

  for (let index = built.length - 1; index >= 0; index -= 1) {
    const message = built[index]!;
    if (message.role === 'tool') next.set(wire(message.tool_call_id), true);
    if (message.role !== 'assistant' || !Array.isArray(message.tool_calls)) continue;
    const calls = message.tool_calls.filter(isJsonObject).map((call) => ({ call, id: wire(call.id) }));
    const times = new Map<string | undefined, number>();
    for (const { id } of calls) times.set(id, (times.get(id) ?? 0) + 1);
    for (const { call, id } of calls) if (id !== undefined && times.get(id) === 1 && next.get(id) === true) answered.add(call);
    for (const { id } of calls) next.set(id, false);
  }

  return answered;
}
