import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, isJsonObject } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolCall } from '../../../value-objects/tool-call.js';
import type { ToolResult, ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { replayableItems } from '../replay.js';
import { isWellFormedId, refuseInvalidToolCallIds } from '../../../value-objects/messages/tool-call-ids.js';
import { refuseAmbiguousStoredContent, refuseNonSystemPrompts, refuseReservedAttributes, refuseUnreadableStoredContentBesideUnusableCalls } from '../../../value-objects/messages/message-attributes.js';
import { ToolCall as ToolCallValue, requestArgumentsText } from '../../../value-objects/tool-call.js';
import { withResultsInCallOrder } from '../../../value-objects/messages/result-order.js';
import { wireIdOf, withWireIds } from '../../../value-objects/messages/wire-ids.js';
import type { StoredWireIds } from '../../../value-objects/messages/wire-ids.js';

/**
 * Map messages onto the Responses API's flat `input` array.
 *
 * Three things about this mapping are easy to get subtly wrong:
 *
 *   1. System prompts are PREPENDED to the message list rather than carried in
 *      a field of their own, and a system message maps to a BARE STRING content
 *      while a user message maps to a parts ARRAY. Two roles, two shapes, one
 *      payload.
 *   2. An assistant message's tool calls do not stay attached to it. Each one
 *      becomes its own top-level `function_call` item whose `arguments` is a
 *      JSON STRING — a JSON document nested inside a JSON document.
 *   3. A tool result is keyed by the RESULT id, not by the id of the call that
 *      produced it.
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `unreplayable_stored_content`
 * @throws PrismError code `duplicate_tool_call_id`
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function mapMessages(
  given: readonly Message[],
  systemPrompts: readonly SystemMessage[] = [],
  options: { continuesResponse?: boolean } = {},
): JsonValue[] {
  refuseNonSystemPrompts(systemPrompts);
  refuseReservedAttributes(given);
  refuseInvalidToolCallIds(given, { resultIds: true });
  refuseUnreadableStoredContentBesideUnusableCalls(given, 'output_items');
  // Each step's results in call order where the tool name says which call
  // each answers (see withResultsInCallOrder()), then every call and result
  // under its wire ids; the checks below are the
  // backstop, and a request with no repeats is the same messages.
  const unanswered: { found: boolean; repeated?: boolean } = { found: false };
  // The call_ids stored function_calls anywhere in the request claim, and
  // each message's calls as given, by the message they were sent as.
  const claimed = claimedCallIds(given);
  const messages = withWireIds(withResultsInCallOrder(given), { resultIds: true, stored: storedWireIds, runs: true, reasoningIds: true, unanswered, continuesResponse: options.continuesResponse === true });
  const originals = new Map<Message, readonly ToolCall[]>();
  messages.forEach((message, index) => { const before = given[index]; if (message.type === 'assistant' && before?.type === 'assistant') originals.set(message, before.toolCalls); });
  refuseSharedToolCallIds(messages);
  const items: JsonValue[] = [];
  const emitted: Emitted[] = [];
  const outputs: { item: JsonObject; toolResult: ToolResult; step: readonly Emitted[] }[] = [];
  // A step is the calls a run of assistant messages sends, up to the result
  // that ends it: each result is resolved against its own step only.
  let stepStart = 0;
  let afterResults = false;

  for (const message of [...systemPrompts, ...messages]) {
    switch (message.type) {
      case 'system':
        items.push({ role: 'system', content: message.content });
        break;
      case 'user':
        items.push({
          role: 'user',
          content: [
            { type: 'input_text', text: message.text() },
            ...message.images().map(mapImage),
            ...message.documents().map(mapDocument),
          ],
          // Spread at ITEM level: siblings of `role` and `content`, not nested.
          ...message.additionalAttributes,
        });
        break;
      case 'assistant': {
        const before = emitted.length;
        mapAssistantMessage(message, items, emitted, originals.get(message) ?? [], claimed);
        if (emitted.length > before && afterResults) {
          stepStart = before;
          afterResults = false;
        }
        break;
      }
      case 'tool_result':
        mapToolResultMessage(message, items, outputs, emitted.slice(stepStart));
        if (message.toolResults.length > 0) afterResults = true;
        break;
      default:
        throw PrismError.unknownMessageType(describeMessage(message));
    }
  }

  for (const { item, toolResult, step } of outputs) item.call_id = resolveResultCallId(toolResult, step);
  // Leading results continuing a stored response under one call_id: the
  // continuation is not complete as given (see withWireIds()).
  if (unanswered.repeated === true) throw PrismError.unreplayableStoredContent();
  refuseDuplicateCallIds(items);
  replayMalformedOnlyWhenAnswered(items, emitted, outputs.map(({ item }) => item));
  // A stored function_call no call holds and no result answers: a call the
  // host never saw and never answered.
  if (unanswered.found) throw PrismError.unreplayableStoredContent();

  return items;
}

/**
 * A function_call whose arguments could not be parsed (a call's, or a stored
 * item's) cannot go back as written. Once a function_call_output is sent
 * under its call_id after it, the error is on record and it is sent with no
 * arguments; otherwise it is refused. What answers it is decided on the wire: the
 * call_id its output is sent under, never a field the request does not carry.
 *
 * @throws PrismError code `malformed_tool_call_arguments`
 */
function replayMalformedOnlyWhenAnswered(items: readonly JsonValue[], emitted: readonly Emitted[], outputs: readonly JsonObject[]): void {
  for (const entry of emitted) {
    if (entry.malformed === null) continue;
    // An output answers a function_call only when it follows it.
    const at = items.indexOf(entry.item);
    if (outputs.some((output) => output.call_id === entry.wire && items.indexOf(output) > at)) continue;
    // Reading the arguments throws the precise refusal (not JSON, not an object, ...).
    entry.malformed.parsedArguments();
    throw PrismError.malformedToolCallArguments(entry.malformed.name);
  }
}

/**
 * Two tool calls of the request sharing a non-empty id once every id has its
 * wire id (see withWireIds()). A result names its call by that id, so with two
 * such calls nothing on the wire can say which one a result answers: refused.
 * A request with repeats reaches this only when something outside that rule
 * repeats an id. An empty id is no id, and is left to the checks below.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseSharedToolCallIds(messages: readonly Message[]): void {
  const seen = new Set<string>();
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    for (const toolCall of message.toolCalls) {
      if (toolCall.id === '') continue;
      if (seen.has(toolCall.id)) throw PrismError.duplicateToolCallId();
      seen.add(toolCall.id);
    }
  }
}

/**
 * Two function_call items sharing a call_id, or two function_call_output
 * items sharing one, leave calls and results ambiguous: one call's own id can
 * equal another call's result id, stored items can repeat a call_id, and two
 * results can answer the same call. Checked on the request built, after
 * every id was given its wire id, as the backstop; refused before anything is
 * sent, naming neither the ids nor the arguments.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseDuplicateCallIds(items: readonly JsonValue[]): void {
  for (const [type, key] of [['function_call', 'call_id'], ['function_call_output', 'call_id'], ['function_call', 'id'], ['reasoning', 'id']] as const) {
    const seen = new Set<JsonValue | undefined>();
    for (const item of items) {
      if (!isJsonObject(item) || item.type !== type) continue;
      // An item id is optional on input; only an id that is a non-empty string can repeat.
      if (key === 'id' && (typeof item.id !== 'string' || item.id === '')) continue;
      if (seen.has(item[key])) throw PrismError.duplicateToolCallId();
      seen.add(item[key]);
    }
  }
}

/**
 * A function_call the request carries: whether it holds one of the request's
 * calls, the id of that call (null when it holds none), its call_id, and, when
 * its arguments could not be parsed (and are sent as {} only if answered), the
 * tool name.
 */
interface Emitted { item: JsonObject; holds: boolean; callId: string | null; wire: JsonValue; malformed: ToolCall | null }

/** The call these arguments make when they could not be parsed, else null. */
function malformedCall(name: unknown, args: unknown): ToolCall | null {
  const call = new ToolCallValue('', typeof name === 'string' ? name : '', ToolCallValue.storableArguments(args));

  return call.hasMalformedArguments() ? call : null;
}

/**
 * The call_id a tool result is sent with, checked against the function_calls
 * of this request so a result is never delivered as another call's output.
 *
 * With a result id: when a call in the request has the id the result names,
 * that call must be sent under the result id, and no call with a different id
 * may be sent under it; and a stored item holding no call may be answered
 * under it only by a result naming no call. When no call has that id, the
 * result pairs by its result id (call_id): sent under it, as the output of
 * the call sent under it, or, when there is none, as given (a results-only
 * request that answers calls the server already holds).
 *
 * Without a result id, the result is resolved THROUGH ITS CALL: the one
 * function_call in this request that is the call whose id the result names,
 * and it takes that function_call's call_id, however the call was sent
 * (appended, or held by a stored item). Several calls, or an id that is
 * another function_call's call_id, is refused. A result naming no call is
 * sent under its own id, as a results-only request answers a call the server
 * holds; with no id at all it is refused as invalid.
 *
 * A call_id that is not a non-empty string is refused either way.
 *
 * @throws PrismError code `unresolved_tool_result`
 * @throws PrismError code `invalid_tool_call_id`
 */
function resolveResultCallId(toolResult: ToolResult, emitted: readonly Emitted[]): JsonValue {
  // Only a function_call that holds a call is named by a call id.
  // An empty id is no id: it names no call.
  const named = toolResult.toolCallId === '' ? [] : emitted.filter((entry) => entry.holds && entry.callId === toolResult.toolCallId);
  const rid = toolResult.toolCallResultId;
  if (rid !== null) {
    if (rid === '') throw PrismError.unresolvedToolResult();
    if (named.length > 0 && !named.some((entry) => entry.wire === rid)) throw PrismError.unresolvedToolResult();
    // A result naming a call by its id is never sent under another call's
    // call_id; one naming no call pairs by its call_id. A stored item holding
    // no call is answered only by a result naming no call.
    if (named.length > 0 && emitted.some((entry) => entry.wire === rid && entry.holds && entry.callId !== toolResult.toolCallId)) throw PrismError.unresolvedToolResult();
    if (named.length > 0 && emitted.some((entry) => entry.wire === rid && !entry.holds)) throw PrismError.unresolvedToolResult();
    return rid;
  }
  if (named.length === 0) {
    // Naming no call: sent under its own id, unless it is no id, or the
    // call_id of a call or of more than one stored item.
    if (toolResult.toolCallId === '') throw PrismError.invalidToolCallId();
    const sharing = emitted.filter((entry) => entry.wire === toolResult.toolCallId);
    if (sharing.some((entry) => entry.holds) || sharing.length > 1) throw PrismError.unresolvedToolResult();
    return toolResult.toolCallId;
  }
  const call = named[0];
  if (named.length !== 1 || call === undefined) throw PrismError.unresolvedToolResult();
  if (emitted.some((entry) => entry !== call && entry.wire === toolResult.toolCallId)) throw PrismError.unresolvedToolResult();
  if (typeof call.wire !== 'string' || call.wire === '') throw PrismError.unresolvedToolResult();
  return call.wire;
}

/** A call's raw arguments as text: the string as given, or an object's JSON text (null when it has none). */
function rawText(args: unknown): string | null {
  if (typeof args === 'string') return args;
  try {
    return JSON.stringify(args) ?? null;
  } catch {
    return null;
  }
}

/**
 * Whether a replayed function_call is this call: the same tool name and
 * canonical arguments; for arguments that cannot be read, the
 * identical record (the same name and raw text). The call's
 * own arguments are read as the mapper sends them, so an unanswered call with
 * unusable arguments still fails with `malformed_tool_call_arguments`.
 */
function isSameCall(item: JsonObject, toolCall: ToolCall, storedMalformed: ToolCall | null): boolean {
  // Arguments that cannot be parsed are no arguments: such a call is held
  // only by the provider's identical record of it, an item with its tool
  // name and the very same raw argument text (the ids were matched by the
  // caller), and such an item holds no other call. A {} placeholder is no
  // record.
  if (toolCall.hasMalformedArguments() || storedMalformed !== null) {
    if (!toolCall.hasMalformedArguments() || storedMalformed === null) return false;
    const text = rawText(storedMalformed.arguments);
    return item.name === toolCall.name && text !== null && text === rawText(toolCall.arguments);
  }
  if (item.name !== toolCall.name) return false;
  // By the canonical key of each (see canonicalKey()).
  const expected = toolCall.argumentsKey();
  if (typeof item.arguments !== 'string' || expected === null) return false;
  return new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).argumentsKey() === expected;
}

function mapAssistantMessage(message: AssistantMessage, items: JsonValue[], emitted: Emitted[], originals: readonly ToolCall[], claimed: { callIds: ReadonlySet<string>; itemIds: ReadonlySet<string> }): void {
  const replay = message.additionalContent.output_items;
  if (Array.isArray(replay) && replay.length > 0) {
    const { replayed, malformedStored, held, unclaimed } = readStoredCalls(replay, message.toolCalls);
    // One at a time: spreading a stored list (any length) into one call throws past ~150k.
    for (const item of replayed) items.push(item);
    for (const item of unclaimed) emitted.push({ item, holds: false, callId: null, wire: item.call_id ?? null, malformed: malformedStored.get(item) ?? null });
    for (const [at, item] of held) emitted.push({ item, holds: true, callId: message.toolCalls[at]!.id, wire: item.call_id ?? null, malformed: malformedStored.get(item) ?? null });
    for (const [at, toolCall] of message.toolCalls.entries()) {
      if (held.has(at)) continue;
      // Appended after what the provider stored: with arguments that cannot
      // be used, refused when a stored function_call anywhere in the request
      // claims its call_id or its item id (no record of it vouches for it;
      // nor can a stored list holding a value that is not an object, see
      // refuseUnreadableStoredContentBesideUnusableCalls()); otherwise sent
      // with "{}", as with no stored items, and only once answered.
      const original = originals[at] ?? toolCall;
      const isClaimed = claimed.callIds.has(callIdOf(original)) || (original.providerItemId !== null && claimed.itemIds.has(original.providerItemId));
      if (toolCall.hasMalformedArguments() && isClaimed) {
        toolCall.parsedArguments();
        throw PrismError.malformedToolCallArguments(toolCall.name);
      }
      const item = functionCallItem(toolCall);
      items.push(item);
      emitted.push({ item, holds: true, callId: toolCall.id, wire: callIdOf(toolCall), malformed: toolCall.hasMalformedArguments() ? toolCall : null });
    }
    return;
  }
  if (message.toolCalls.length > 0) {
    for (const [reasoningId, toolCalls] of groupByReasoningId(message.toolCalls)) {
      const first = toolCalls[0];

      if (reasoningId !== '' && first !== undefined) {
        items.push({
          type: 'reasoning',
          id: first.reasoningId,
          summary: first.reasoningSummary,
        });
      }

      for (const toolCall of toolCalls) {
        const item = functionCallItem(toolCall);
        items.push(item);
        emitted.push({ item, holds: true, callId: toolCall.id, wire: callIdOf(toolCall), malformed: toolCall.hasMalformedArguments() ? toolCall : null });
      }
    }
  }

  // An assistant turn that carried only tool calls contributes NO assistant
  // item: an empty `output_text` part is rejected by the API.
  if (message.content !== '') {
    items.push({
      role: 'assistant',
      content: [{ type: 'output_text', text: message.content }],
    });
  }
}

/**
 * The ids a message's stored output items send (see withWireIds()). A
 * function_call holding a call is sent under that call's wire ids: its item
 * id and its call_id are each renamed as the call's id or result id they
 * equal, or, when they equal neither, as ids of that call. Every id a
 * function_call holding no call sends, and a reasoning item's id, joins the
 * request's ids by the same rule, in stored order.
 *
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `unreplayable_stored_content`
 */
function storedWireIds(message: AssistantMessage): StoredWireIds | null {
  const replay = message.additionalContent.output_items;
  if (!Array.isArray(replay) || replay.length === 0) return null;
  const { stored, replayed, held, unclaimed, malformedStored } = readStoredCalls(replay, message.toolCalls);
  const sentIds = (item: JsonObject): string[] => [item.id, item.call_id].filter((id): id is string => typeof id === 'string' && id !== '');
  const heldIds = new Map<number, string[]>();
  const position = new Map(replayed.map((item, at): [JsonObject, number] => [item, at]));
  const reasoning = replayed.filter((item) => item.type === 'reasoning' && typeof item.id === 'string' && item.id !== '');
  for (const [at, item] of held) heldIds.set(at, sentIds(item));

  return {
    conflict: conflictOf(unclaimed, message.toolCalls, malformedStored),
    held: heldIds,
    // A result answers a stored function_call by its call_id.
    heldAt: new Map([...held].map(([at, item]): [number, number] => [at, position.get(item)!])),
    unheld: [
      // The call each states, as stored: a result found for it must not contradict it.
      ...unclaimed.map((item) => ({ ids: sentIds(item), key: typeof item.call_id === 'string' && item.call_id !== '' ? item.call_id : null, at: position.get(item)!, states: statedCall(item, malformedStored) })),
      // A stored reasoning item's id joins the request's ids like a call's.
      ...reasoning.map((item) => ({ ids: [item.id as string], key: null, at: position.get(item)! })),
    ],
    rewrite: (wires, unheld) => {
      const renamed = new Map<JsonValue, JsonObject>();
      const copyOf = (item: JsonObject, rename: (id: string) => string): void => {
        const original = stored[position.get(item)!]!;
        const copy: JsonObject = {};
        for (const [key, value] of Object.entries(original)) {
          // Defined, not assigned: a key named `__proto__` stays a key.
          const sent = (key === 'id' || key === 'call_id') && typeof value === 'string' && value !== '' ? rename(value) : value;
          Object.defineProperty(copy, key, { value: sent, enumerable: true, writable: true, configurable: true });
        }
        renamed.set(original, copy);
      };
      for (const [at, item] of held) copyOf(item, (id) => wireIdOf(message.toolCalls[at]!, wires[at]!, id));
      unclaimed.forEach((item, at) => copyOf(item, (id) => unheld[at]!.get(id) ?? id));
      reasoning.forEach((item, at) => copyOf(item, (id) => unheld[unclaimed.length + at]!.get(id) ?? id));

      return { ...message.additionalContent, output_items: replay.map((item) => renamed.get(item) ?? item) };
    },
  };
}

/**
 * Whether stored function_calls holding no call restate a call of their
 * message without being it (see StoredWireIds.conflict): `identity` when the
 * item's id is a call's item id and its call_id is not that call's call_id
 * (whatever the arguments); else, under a call's call_id, `name` when no
 * call sent under that call_id has the item's name, else `arguments` when
 * none of those with its name has its arguments. Where the item's arguments
 * or such a call's cannot be used, those two compare nothing and the item is
 * left to the malformed-argument checks.
 */
function conflictOf(items: readonly JsonObject[], toolCalls: readonly ToolCall[], malformedStored: ReadonlyMap<JsonObject, ToolCall>): 'name' | 'identity' | 'arguments' | null {
  for (const item of items) {
    if (typeof item.id === 'string' && item.id !== '' && toolCalls.some((call) => call.providerItemId !== null && call.providerItemId === item.id && callIdOf(call) !== item.call_id)) return 'identity';
  }
  let found: 'arguments' | null = null;
  for (const item of items) {
    const sharing = toolCalls.filter((call) => callIdOf(call) === item.call_id);
    if (sharing.length === 0 || malformedStored.has(item) || sharing.some((call) => call.hasMalformedArguments())) continue;
    const named = sharing.filter((call) => call.name === item.name);
    if (named.length === 0) return 'name';
    if (!named.some((call) => isSameCall(item, call, null))) found = 'arguments';
  }
  return found;
}

/**
 * What the stored function_calls of every assistant message claim, as given:
 * their call_ids and their item ids.
 */
function claimedCallIds(messages: readonly Message[]): { callIds: Set<string>; itemIds: Set<string> } {
  const claimed = { callIds: new Set<string>(), itemIds: new Set<string>() };
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    const items = message.additionalContent.output_items;
    if (!Array.isArray(items)) continue;
    for (const item of items) {
      if (!isJsonObject(item) || item.type !== 'function_call') continue;
      if (typeof item.call_id === 'string') claimed.callIds.add(item.call_id);
      if (typeof item.id === 'string' && item.id !== '') claimed.itemIds.add(item.id);
    }
  }
  return claimed;
}

/** The call a replayed function_call states: its name and its arguments as stored. */
function statedCall(item: JsonObject, malformedStored: ReadonlyMap<JsonObject, ToolCall>): ToolCall {
  return malformedStored.get(item) ?? new ToolCallValue('', typeof item.name === 'string' ? item.name : '', ToolCallValue.storableArguments(item.arguments));
}

/**
 * A message's stored output items as they are replayed, and which of them
 * holds each of its calls.
 *
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `unreplayable_stored_content`
 */
function readStoredCalls(replay: readonly JsonValue[], toolCalls: readonly ToolCall[]): {
  stored: JsonObject[];
  replayed: JsonObject[];
  malformedStored: Map<JsonObject, ToolCall>;
  held: Map<number, JsonObject>;
  unclaimed: JsonObject[];
} {
  // Arguments that cannot be parsed go out as {} (once answered: see
  // replayMalformedOnlyWhenAnswered()). An item id that is not a non-empty
  // string is no item id (a compatible server may omit or null them), so it
  // is left out, as for a call this package sends itself.
  const malformedStored = new Map<JsonObject, ToolCall>();
  const stored = replayableItems(replay);
  refuseAmbiguousStoredContent(stored);
  const replayed = stored.map((item) => {
    if (item.type !== 'function_call') return item;
    // A function_call is sent and answered under its call_id, so a stored
    // one without a non-empty, well-formed string call_id (absent, null, "",
    // a number, a lone surrogate) cannot be sent or paired as stored: refused
    // rather than guessed at. So is a string item id holding a lone surrogate.
    if (!isWellFormedId(item.call_id) || item.call_id === '') throw PrismError.invalidToolCallId();
    if (typeof item.id === 'string' && !isWellFormedId(item.id)) throw PrismError.invalidToolCallId();
    // One with no name, or a name that is not a string, records no call that
    // can be read back.
    if (typeof item.name !== 'string' || item.name === '') throw PrismError.unreplayableStoredContent();
    const { id, ...rest } = item;
    const malformed = malformedCall(item.name, item.arguments);
    const out: JsonObject = {
      ...(typeof id === 'string' && id !== '' ? item : rest),
      arguments: malformed === null ? new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).replayableArgumentsText() : '{}',
    };
    if (malformed !== null) malformedStored.set(out, malformed);
    return out;
  });
  // The items are replayed as stored, but they need not hold every call of
  // the turn. Each call not among them goes after them, so every
  // function_call_output that follows has its function_call.
  // A stored function_call holds a call only when it IS that call: the same
  // name and the same canonical arguments (as replayed), so a stored item
  // never stands in for a different call. Among those, a call with a result
  // id is held by the item whose call_id is that result id, and never by the
  // item id. A call with no result id (OpenAI stream and Chat Completions
  // calls) is held, among the items no call with a result id holds, first
  // by one whose call_id is the call's id (the stream builds the id from
  // call_id), and failing that by one whose id is the call's id. Each pass
  // runs over every call before the next starts. A non-string or empty
  // item id was dropped above, so it holds no call by id. Each stored item holds
  // one call at most. A stored item that shares an id with a call but is not
  // that call holds nothing: the call is appended, and is sent under a wire
  // id of its own (see withWireIds()).
  const unclaimed = replayed.filter((item) => item.type === 'function_call');
  const held = new Map<number, JsonObject>();
  const claim = (at: number, toolCall: ToolCall, matches: (item: (typeof unclaimed)[number]) => boolean): void => {
    // Only an item with a usable call_id can stand for a call on the wire.
    const found = unclaimed.findIndex((item) => typeof item.call_id === 'string' && item.call_id !== '' && matches(item) && isSameCall(item, toolCall, malformedStored.get(item) ?? null));
    if (found === -1) return;
    held.set(at, unclaimed.splice(found, 1)[0]!);
  };
  toolCalls.forEach((toolCall, at) => { if (toolCall.resultId !== null) claim(at, toolCall, (item) => item.call_id === toolCall.resultId); });
  toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null) claim(at, toolCall, (item) => item.call_id === toolCall.id); });
  toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null && !held.has(at)) claim(at, toolCall, (item) => item.id === toolCall.id); });

  return { stored, replayed, malformedStored, held, unclaimed };
}

/**
 * A function_call for a call this package sends itself. A call with no result
 * id (OpenAI stream and Chat Completions calls) carries no item id: its id is
 * a call_id, not a Responses item id, so it goes out as `call_id` only, and
 * `id` is left out, as an input item allows. An empty id is no item id either
 * (a compatible server may omit item ids).
 */
function functionCallItem(toolCall: ToolCall): JsonObject {
  return {
    ...(toolCall.providerItemId !== null && toolCall.providerItemId !== '' ? { id: toolCall.providerItemId } : {}),
    call_id: callIdOf(toolCall),
    type: 'function_call',
    name: toolCall.name,
    // Arguments that cannot be parsed go out as {} once answered; otherwise
    // the request is refused (replayMalformedOnlyWhenAnswered()).
    arguments: toolCall.hasMalformedArguments() ? '{}' : toolCall[requestArgumentsText](),
  };
}

/** Results are placed now; each one's call_id is resolved against the calls of its own step. */
function mapToolResultMessage(message: ToolResultMessage, items: JsonValue[], outputs: { item: JsonObject; toolResult: ToolResult; step: readonly Emitted[] }[], step: readonly Emitted[]): void {
  for (const toolResult of message.toolResults) {
    const item: JsonObject = {
      type: 'function_call_output',
      call_id: null,
      output: stringifyToolOutput(toolResult.result),
    };
    items.push(item);
    outputs.push({ item, toolResult, step });
  }
}

/**
 * The call_id a function_call is sent with: the call's result id, or, when it
 * has none (OpenAI stream and Chat Completions calls), its own id (G-432). A
 * result with no result id is resolved through its call (see
 * resolveResultCallId()), so a call and its result pair whether or not a
 * result id exists. The PHP reference sends null here.
 */
function callIdOf(toolCall: ToolCall): string {
  return toolCall.resultId ?? toolCall.id;
}

/** Calls that share a reasoning id travel together, behind one reasoning item. */
function groupByReasoningId(toolCalls: readonly ToolCall[]): Map<string, ToolCall[]> {
  const groups = new Map<string, ToolCall[]>();

  for (const toolCall of toolCalls) {
    const key = toolCall.reasoningId ?? '';
    const group = groups.get(key);

    if (group === undefined) {
      groups.set(key, [toolCall]);
    } else {
      group.push(toolCall);
    }
  }

  return groups;
}

/**
 * A string result is passed through UNTOUCHED — re-encoding it would wrap it in
 * quotes the model then has to see through. Only structured results are encoded.
 */
function stringifyToolOutput(result: ToolResultValue): string {
  if (typeof result === 'string') {
    return result;
  }

  if (result === null) {
    return '';
  }

  if (Array.isArray(result) || isJsonObject(result)) {
    return canonicalJson(result);
  }

  return String(result);
}

/** Name whatever arrived, so the failure says which value it choked on. */
function describeMessage(message: unknown): string {
  const type: unknown = isJsonObject(message) ? message.type : undefined;

  return typeof type === 'string' ? type : String(type);
}
