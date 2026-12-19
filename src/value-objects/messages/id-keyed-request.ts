import type { JsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import type { Message, SystemMessage } from './index.js';
import { refuseNonSystemPrompts, refuseReservedAttributes } from './message-attributes.js';
import { refuseInvalidToolCallIds } from './tool-call-ids.js';
import { replayableMessages } from './replayable-messages.js';
import { withResultsInCallOrder } from './result-order.js';
import { withWireIds } from './wire-ids.js';
import type { WireIdForm } from './wire-ids.js';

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
 * Every call is sent under a wire id no earlier one used (see withWireIds()),
 * so ids repeated across turns or within one turn are told apart.
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `malformed_tool_call_arguments`
 * @throws PrismError code `duplicate_tool_call_id`
 * @throws PrismError code `unreplayable_stored_content`
 */
export function buildIdKeyedMessages(
  given: readonly Message[],
  systemPrompts: readonly SystemMessage[],
  mapMessage: (message: Message) => JsonObject[],
  form: WireIdForm = 'default',
): JsonObject[] {
  refuseNonSystemPrompts(systemPrompts);
  refuseReservedAttributes(given);
  refuseInvalidToolCallIds(given);
  // Each step's results in call order where the tool name says which call
  // each answers (see withResultsInCallOrder()), then every call and result
  // under its wire ids, renamed in `form`; a request with no repeats is the
  // same messages.
  const unanswered = { found: false };
  const messages = withWireIds(withResultsInCallOrder(given), { form, unanswered });
  const built: JsonObject[] = systemPrompts.flatMap(mapMessage);
  const standIns: { message: JsonObject; call: JsonObject; source: Message & { type: 'assistant' }; at: number }[] = [];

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
      if (call.hasMalformedArguments() && wire !== null && typeof wire === 'object' && !Array.isArray(wire)) standIns.push({ message: mapped[0]!, call: wire, source, at });
    });
  }

  for (const { message, call, source, at } of standIns) {
    if (answeredOnWire(built, message, call)) continue;
    // Reading the arguments throws the precise refusal.
    source.toolCalls[at]!.parsedArguments();
  }

  refuseRepeatedIds(built);
  // A call no result answers, or a result that names no call: the turn is
  // not complete, so it cannot be sent.
  if (unanswered.found) throw PrismError.unreplayableStoredContent();

  return built;
}

/**
 * The backstop on the request BUILT: two tool calls, or two tool messages,
 * sent under one non-empty id are refused, naming neither. Every id has its
 * wire id by now (see withWireIds()), so a request reaches this only when
 * something outside that rule repeats an id. An empty id is no id, as in the
 * reference, and is not counted.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseRepeatedIds(built: readonly JsonObject[]): void {
  const calls = new Set<string>();
  const results = new Set<string>();
  const once = (seen: Set<string>, id: unknown): void => {
    if (typeof id !== 'string' || id === '') return;
    if (seen.has(id)) throw PrismError.duplicateToolCallId();
    seen.add(id);
  };
  for (const message of built) {
    if (Array.isArray(message.tool_calls)) {
      for (const call of message.tool_calls) if (call !== null && typeof call === 'object' && !Array.isArray(call)) once(calls, call.id);
    }
    if (message.role === 'tool') once(results, message.tool_call_id);
  }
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
