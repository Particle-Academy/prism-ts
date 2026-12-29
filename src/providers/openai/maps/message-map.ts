import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, hasRepeatedKey, isJsonObject, sameExactJson, sameJsonValue, storedList } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolCall } from '../../../value-objects/tool-call.js';
import type { ToolResult, ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { replayableItems } from '../replay.js';
import { isWellFormedId, refuseInvalidToolCallIds } from '../../../value-objects/messages/tool-call-ids.js';
import { refuseAmbiguousStoredContent, refuseNonSystemPrompts, refuseReservedAttributes } from '../../../value-objects/messages/message-attributes.js';
import { ToolCall as ToolCallValue, escapeControlCharactersInStrings } from '../../../value-objects/tool-call.js';
import { withoutEmptyCalls } from '../../../value-objects/messages/empty-calls.js';
import { withApprovedCallsAnswered } from '../../../value-objects/messages/approved-without-result.js';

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
 * @throws PrismError code `unresolved_tool_result`
 *
 * `continuesStoredResponse` says the request continues a stored response
 * (`previous_response_id`), so a result may answer a call that response
 * holds and this request does not carry.
 */
export function mapMessages(
  given: readonly Message[],
  systemPrompts: readonly SystemMessage[] = [],
  continuesStoredResponse = false,
): JsonValue[] {
  const stored = withoutEmptyCalls(given);
  refuseNonSystemPrompts(systemPrompts);
  refuseReservedAttributes(stored);
  refuseInvalidToolCallIds(stored);
  // A stored response the server holds may have the result.
  const messages = continuesStoredResponse ? stored : withApprovedCallsAnswered(stored);
  refuseInvalidStoredCallIds(messages);
  refuseSharedToolCallIds(messages);
  const items: JsonValue[] = [];
  const emitted: Emitted[] = [];
  const outputs: { item: JsonObject; toolResult: ToolResult; after: number }[] = [];
  const requestIds = idsOfRequest(messages);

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
      case 'assistant':
        mapAssistantMessage(message, items, emitted, requestIds);
        break;
      case 'tool_result':
        mapToolResultMessage(message, items, outputs, emitted.length);
        break;
      default:
        throw PrismError.unknownMessageType(describeMessage(message));
    }
  }

  // Calls sent under one id are refused as such before any result is resolved.
  refuseDuplicateCallIds(items.filter((item) => isJsonObject(item) && item.type === 'function_call'));
  const lookup = lookupOf(emitted);
  for (const { item, toolResult, after } of outputs) item.call_id = resolveResultCallId(toolResult, lookup, after, continuesStoredResponse);
  refuseDuplicateCallIds(items.filter((item) => isJsonObject(item) && item.type === 'function_call_output'));
  replayMalformedOnlyWhenAnswered(items, emitted, outputs.map(({ item }) => item));

  return items;
}

/**
 * A function_call whose arguments could not be parsed (a call's, or a stored
 * item's) cannot go back as written. Once a function_call_output is sent
 * under its call_id after it, whatever that says, it is sent with no
 * arguments; otherwise it is refused. What answers it is decided on the wire:
 * the call_id its output is sent under, never a field the request does not
 * carry.
 *
 * @throws PrismError code `malformed_tool_call_arguments`
 */
function replayMalformedOnlyWhenAnswered(items: readonly JsonValue[], emitted: readonly Emitted[], outputs: readonly JsonObject[]): void {
  if (!emitted.some((entry) => entry.malformed !== null)) return;
  const places = new Map<JsonValue, number>();
  for (const [at, item] of items.entries()) if (!places.has(item)) places.set(item, at);
  const outputsByCallId = groupBy(outputs, (output) => output.call_id ?? null);
  for (const entry of emitted) {
    if (entry.malformed === null) continue;
    // An output answers a function_call only when it follows it.
    const at = places.get(entry.item) ?? -1;
    if ((outputsByCallId.get(entry.wire) ?? []).some((output) => (places.get(output) ?? -1) > at)) continue;
    // Reading the arguments throws the precise refusal (not JSON, not an object, ...).
    entry.malformed.decodedArguments();
    throw PrismError.malformedToolCallArguments(entry.malformed.name);
  }
}

/**
 * Two tool calls of the request sharing a non-empty id. A result names its
 * call by that id, so with two such calls nothing on the wire can say which
 * one a result answers, whatever result ids they carry: refused, as Anthropic
 * refuses two tool_use blocks with one id. An empty id is no id, and is left
 * to the checks below.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseSharedToolCallIds(messages: readonly Message[]): void {
  const seen = new Set<string>();
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    // Within a step, results pair by call_id (the result id, or the id when
    // there is none), so two calls with one such key cannot be told apart
    // either.
    const keys = new Set<string>();
    for (const toolCall of message.toolCalls) {
      const key = callIdOf(toolCall);
      if (key === '') continue;
      if (keys.has(key)) throw PrismError.duplicateToolCallId();
      keys.add(key);
    }
    for (const toolCall of message.toolCalls) {
      if (toolCall.id === '') continue;
      if (seen.has(toolCall.id)) throw PrismError.duplicateToolCallId();
      seen.add(toolCall.id);
    }
    // Nor may two stored function_calls of the step share a call_id. Checked
    // here, before any turn is mapped, so a repeated id is refused as such
    // whatever else the request holds; stored content that cannot be read is
    // left to the mapping, which refuses it. The mapping checks again on the
    // copy it sends.
    let stored: JsonValue[] | undefined;
    try {
      stored = storedList(message.additionalContent.output_items);
    } catch {
      continue;
    }
    if (stored !== undefined && repeatsStoredCallId(stored)) throw PrismError.duplicateToolCallId();
  }
}

/**
 * A stored function_call is sent and answered under its call_id, so one whose
 * string call_id or string item id holds a lone surrogate
 * can be neither sent nor paired as stored. Refused across the request before
 * any other pairing check, as the calls' and results' own ids are. Stored
 * content that cannot be read is left to the mapping, which refuses it.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
function refuseInvalidStoredCallIds(messages: readonly Message[]): void {
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    let stored: JsonValue[] | undefined;
    try {
      stored = storedList(message.additionalContent.output_items);
    } catch {
      continue;
    }
    for (const item of stored ?? []) {
      if (!isJsonObject(item) || item.type !== 'function_call') continue;
      // A string call_id that is not well-formed. A call_id that is
      // not a string at all is left to the mapping, which reads the item's
      // keys first (a lookalike key names no call_id the checks could read).
      if (typeof item.call_id === 'string' && !isWellFormedId(item.call_id)) throw PrismError.invalidToolCallId();
      if (typeof item.id === 'string' && !isWellFormedId(item.id)) throw PrismError.invalidToolCallId();
    }
  }
}

/** Whether two stored function_calls carry one non-empty call_id. */
function repeatsStoredCallId(items: readonly JsonValue[]): boolean {
  const ids = items.flatMap((item) => (isJsonObject(item) && item.type === 'function_call' && typeof item.call_id === 'string' && item.call_id !== '' ? [item.call_id] : []));
  return new Set(ids).size < ids.length;
}

/**
 * Two function_call items sharing a call_id, or two function_call_output
 * items sharing one, leave calls and results ambiguous: one call's own id can
 * equal another call's result id, stored items can repeat a call_id, and two
 * results can answer the same call. Refused across the whole request before
 * it is built, naming neither the ids nor the arguments.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseDuplicateCallIds(items: readonly JsonValue[]): void {
  for (const [type, key] of [['function_call', 'call_id'], ['function_call_output', 'call_id'], ['function_call', 'id']] as const) {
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
 * The stored output items an assistant turn may hold, from the documented
 * Responses output item union (https://developers.openai.com/api/reference/resources/responses,
 * read 2026-12-19; the OpenAPI `OutputItem` schema, and `ResponseOutputItem`
 * in openai (Python) 3.74.0 and openai (Node) 7.79.0, which leaves out
 * configuration_update): those this package replays (message, reasoning,
 * function_call), and what the provider ran or supplied itself, which is not
 * replayed. Items the CLIENT runs or answers (function_call_output,
 * computer_call, local_shell_call, a shell_call in a local environment,
 * apply_patch_call, custom_tool_call, their outputs, mcp_approval_response)
 * are calls or results this package does not hold, and are refused. A
 * shell_call is run by the provider when its environment is a container
 * reference (openai 7.79.0 resources/responses/responses.d.mts:4878,
 * `ResponseFunctionShellToolCall.environment`: `ResponseLocalEnvironment |
 * ResponseContainerReference | null`), and then so is its shell_call_output.
 */
const STORED_ITEM_TYPES: readonly string[] = [
  'message', 'reasoning', 'function_call',
  'web_search_call', 'file_search_call', 'code_interpreter_call', 'image_generation_call', 'mcp_call', 'mcp_list_tools',
  'mcp_approval_request', 'clock_call', 'clock_call_output', 'reasoning_deadline', 'current_time_reminder',
  'additional_tools', 'compaction', 'program', 'program_output', 'configuration_update',
];

/** Documented items the server or the client may run: provider-run only when they say `execution: 'server'`. */
const EXECUTED_ITEM_TYPES: readonly string[] = [
  'tool_search_call', 'tool_search_output', 'video_metadata_call', 'video_metadata_call_output', 'video_read_call', 'video_read_call_output',
];

/** A shell_call run in a container the provider hosts. */
function isHostedShellCall(item: JsonValue): item is JsonObject {
  return isJsonObject(item) && item.type === 'shell_call' && isJsonObject(item.environment) && item.environment.type === 'container_reference'
    && typeof item.call_id === 'string' && item.call_id !== '';
}

/**
 * Whether every stored item is one an assistant turn may hold: a documented
 * kind this package replays or the provider ran, and a shell_call_output only
 * for a hosted shell_call of the same call_id in the same turn.
 */
function areStoredItems(items: readonly JsonValue[]): boolean {
  const hosted = new Set(items.filter(isHostedShellCall).map((item) => item.call_id));
  return items.every((item) => {
    if (!isJsonObject(item) || typeof item.type !== 'string') return false;
    if (item.type === 'shell_call') return isHostedShellCall(item);
    if (item.type === 'shell_call_output') return typeof item.call_id === 'string' && hosted.has(item.call_id);
    return STORED_ITEM_TYPES.includes(item.type) || (EXECUTED_ITEM_TYPES.includes(item.type) && item.execution === 'server');
  });
}

/**
 * A function_call the request carries: whether it holds one of the request's
 * calls, the id of that call (null when it holds none), its call_id, and, when
 * its arguments could not be parsed (and are sent as {} only if answered), the
 * tool name.
 */
interface Emitted { item: JsonObject; holds: boolean; callId: string | null; wire: JsonValue; malformed: ToolCall | null }

/**
 * The function_calls of a request by the call each holds, by the call_id each
 * is sent under, and by place, each list in the order sent: a provider chooses
 * how many calls a turn makes, so no result looks through all of them.
 */
interface Lookup { byCallId: ReadonlyMap<string, Emitted[]>; byWire: ReadonlyMap<JsonValue, Emitted[]>; places: ReadonlyMap<Emitted, number> }

function lookupOf(emitted: readonly Emitted[]): Lookup {
  const holding = emitted.filter((entry): entry is Emitted & { callId: string } => entry.holds && entry.callId !== null);

  return {
    byCallId: groupBy(holding, (entry) => entry.callId),
    byWire: groupBy(emitted, (entry) => entry.wire),
    places: new Map(emitted.map((entry, at) => [entry, at])),
  };
}

function groupBy<Key, Item>(items: readonly Item[], keyOf: (item: Item) => Key): Map<Key, Item[]> {
  const groups = new Map<Key, Item[]>();
  for (const item of items) {
    const group = groups.get(keyOf(item));
    if (group === undefined) groups.set(keyOf(item), [item]);
    else group.push(item);
  }

  return groups;
}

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
 * that call must be sent under the result id; and no call with a different id
 * may be sent under it. When no call has that id and none is sent under the
 * result id, the result is passed through as given only in a request that
 * continues a stored response (`continuesStoredResponse`), whose calls the
 * server holds; otherwise it answers no call, and is refused.
 *
 * Without a result id, the result is resolved THROUGH ITS CALL: the one
 * function_call in this request that is the call whose id the result names,
 * and it takes that function_call's call_id, however the call was sent
 * (appended, or held by a stored item). No call, several calls, or an id that
 * is another function_call's call_id is refused. The result's own id is never
 * sent as a call_id.
 *
 * A call_id that is not a non-empty string is refused either way.
 *
 * Results pair by call_id (the result id, else the id). A result whose id is
 * empty names the calls whose id is empty too: it is sent under its result id only when that is the call_id of one
 * of them, never under the call_id of a call with an id. Servers that omit the
 * function_call item id give such calls. Whether one is sent after the result
 * is decided by its call_id alone, since an empty id says nothing about order;
 * without a result id, it must name the one call with an empty id.
 *
 * A result answers only a function_call sent before it: one it would pair
 * with that is sent after it (the first `after` function_calls sent are
 * those before it) is refused, as is passing it through under a call_id a
 * later function_call is sent under.
 *
 * @throws PrismError code `unresolved_tool_result`
 */
function resolveResultCallId(toolResult: ToolResult, lookup: Lookup, after: number, continuesStoredResponse: boolean): JsonValue {
  // Only a function_call that holds a call is named by a call id; a stored
  // item holding no call is never a result's call, whatever its marker.
  const named = lookup.byCallId.get(toolResult.toolCallId) ?? [];
  const isNamed = (entry: Emitted): boolean => entry.holds && entry.callId === toolResult.toolCallId;
  const rid = toolResult.toolCallResultId;
  const underRid = rid === null ? [] : lookup.byWire.get(rid) ?? [];
  // Each list is in the order sent, so its last entry says whether any is later.
  const endsLater = (entries: readonly Emitted[]): boolean => entries.length > 0 && lookup.places.get(entries.at(-1)!)! >= after;
  if ((rid === null || toolResult.toolCallId !== '') && endsLater(named)) throw PrismError.unresolvedToolResult();
  if (endsLater(underRid)) throw PrismError.unresolvedToolResult();
  if (rid !== null) {
    if (rid === '') throw PrismError.unresolvedToolResult();
    if (named.length > 0 && !underRid.some(isNamed)) throw PrismError.unresolvedToolResult();
    if (underRid.some((entry) => !isNamed(entry))) throw PrismError.unresolvedToolResult();
    if (named.length === 0 && underRid.length === 0 && !continuesStoredResponse) throw PrismError.unresolvedToolResult();
    return rid;
  }
  const call = named[0];
  if (named.length !== 1 || call === undefined) throw PrismError.unresolvedToolResult();
  if ((lookup.byWire.get(toolResult.toolCallId) ?? []).some((entry) => entry !== call)) throw PrismError.unresolvedToolResult();
  if (typeof call.wire !== 'string' || call.wire === '') throw PrismError.unresolvedToolResult();
  return call.wire;
}

/**
 * Whether a replayed function_call is this call: the same name and the same
 * canonical arguments, keys in any order (the arguments are still sent as
 * stored). Arguments that cannot be read never match. The call's
 * own arguments are read as the mapper sends them, so an unanswered call with
 * unusable arguments still fails with `malformed_tool_call_arguments`.
 */
function isSameCall(item: JsonObject, toolCall: ToolCall, storedMalformed: boolean): boolean {
  if (item.name !== toolCall.name) return false;
  // Arguments that cannot be parsed match only arguments that cannot either:
  // both go out as {} once answered, or are refused.
  if (toolCall.hasMalformedArguments() || storedMalformed) return toolCall.hasMalformedArguments() && storedMalformed;
  const expected = toolCall.decodedArguments();
  canonicalJson(expected);
  try {
    if (typeof item.arguments !== 'string') return false;
    if (!sameJsonValue(new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).decodedArguments(), expected)) return false;
    // When the call's arguments are text too, every number must be the same
    // exact value as written, not only the same double: the stored text is
    // what is sent. Each text is compared as it is read (raw control
    // characters in its strings escaped, as the call's decode does). A call
    // held as an object has only doubles to compare.
    return typeof toolCall.arguments !== 'string' || sameExactJson(escapeControlCharactersInStrings(item.arguments), escapeControlCharactersInStrings(toolCall.arguments)) !== false;
  } catch {
    return false;
  }
}

/** The item ids every stored item of the request carries (with how many carry each), and the calls of the request by id and by result id. */
interface RequestIds { itemIds: ReadonlyMap<string, number>; callsById: ReadonlyMap<string, ToolCall[]>; callsByResultId: ReadonlyMap<string | null, ToolCall[]> }

function idsOfRequest(messages: readonly Message[]): RequestIds {
  const itemIds = new Map<string, number>();
  const calls: ToolCall[] = [];
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    for (const call of message.toolCalls) calls.push(call);
    let stored: JsonValue[] | undefined;
    try {
      stored = storedList(message.additionalContent.output_items);
    } catch {
      continue;
    }
    for (const item of stored ?? []) if (isJsonObject(item) && typeof item.id === 'string' && item.id !== '') itemIds.set(item.id, (itemIds.get(item.id) ?? 0) + 1);
  }
  return { itemIds, callsById: groupBy(calls, (call) => call.id), callsByResultId: groupBy(calls, (call) => call.resultId) };
}

function mapAssistantMessage(message: AssistantMessage, items: JsonValue[], emitted: Emitted[], requestIds: RequestIds): void {
  // Read once, as plain data, before any check reads it (storedList()).
  const replay = storedList(message.additionalContent.output_items);
  if (replay !== undefined && replay.length > 0) {
    // Arguments that cannot be parsed go out as {} (once answered: see
    // replayMalformedOnlyWhenAnswered()). An item id that is not a non-empty
    // string is no item id (a compatible server may omit or null them), so it
    // is left out, as for a call this package sends itself.
    const malformedStored = new Map<JsonObject, ToolCall>();
    // Only what the provider writes in a turn may be there: an assistant
    // message, reasoning, the turn's own function calls, and a provider-run
    // tool call, which is not replayed. Anything else (a client
    // function_call_output, a call of another kind the client runs, a value
    // that is not an item) is refused, never dropped or sent unchecked.
    if (!areStoredItems(replay)) throw PrismError.unreplayableStoredContent();
    // Within one step no call_id may repeat, stored or not: two stored
    // function_calls under one call_id are refused as one id, before any is
    // matched to a call.
    if (repeatsStoredCallId(replay)) throw PrismError.duplicateToolCallId();
    // Every stored item is checked, whether or not it is sent.
    refuseAmbiguousStoredContent(replay.filter(isJsonObject));
    const stored = replayableItems(replay);
    refuseAmbiguousStoredContent(stored);
    const replayed = stored.map((item) => {
      // An item id that is not a string, or is empty, is never sent, on any
      // item type: the item is sent without it.
      if (item.type !== 'function_call') {
        if (!('id' in item) || (typeof item.id === 'string' && item.id !== '')) return item;
        const { id: _dropped, ...kept } = item;
        return kept;
      }
      // A function_call is sent and answered under its call_id, so a stored
      // one without a well-formed string call_id (absent, null, a number, a
      // lone surrogate) cannot be sent or paired as stored: refused rather than
      // guessed at. So is a string item id holding a lone surrogate.
      if (!isWellFormedId(item.call_id)) throw PrismError.invalidToolCallId();
      if (typeof item.id === 'string' && !isWellFormedId(item.id)) throw PrismError.invalidToolCallId();
      // Arguments text naming a key twice reads one way to this package and
      // possibly another to the provider, so the call checked might not be
      // the call sent: refused, never re-encoded (sent text stays as stored).
      if (typeof item.arguments === 'string' && hasRepeatedKey(item.arguments)) throw PrismError.unreplayableStoredContent();
      const { id, ...rest } = item;
      const malformed = malformedCall(item.name, item.arguments);
      const out: JsonObject = {
        ...(typeof id === 'string' && id !== '' ? item : rest),
        arguments: malformed === null ? new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).replayableArgumentsText() : '{}',
      };
      if (malformed !== null) malformedStored.set(out, malformed);
      return out;
    });
    // One at a time: spreading a stored list (any length) into one call throws past ~150k.
    for (const item of replayed) items.push(item);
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
    // that call holds nothing: the call is appended, and the duplicate check
    // below then decides whether the request can be sent.
    const unclaimed = replayed.filter((item) => item.type === 'function_call');
    const held = new Map<number, JsonObject>();
    const claim = (at: number, toolCall: ToolCall, matches: (item: (typeof unclaimed)[number]) => boolean): void => {
      // Only an item with a usable call_id can stand for a call on the wire.
      const found = unclaimed.findIndex((item) => typeof item.call_id === 'string' && item.call_id !== '' && matches(item) && isSameCall(item, toolCall, malformedStored.has(item)));
      if (found === -1) return;
      held.set(at, unclaimed.splice(found, 1)[0]!);
    };
    // A call with a result id is its provider item, so a stored item carrying
    // an item id holds it only when that id is the call's id. A call whose id
    // is empty or is its result id names no provider item: an item holds it
    // under any item id that is not another call's id or result id in the
    // request, and not the item id another stored item of the request carries
    // (of any type, sent or not), so no two items of the request carry one
    // item id.
    const storedItemIds = requestIds.itemIds;
    const itemIdHolds = (item: (typeof unclaimed)[number], toolCall: ToolCall): boolean => {
      if (typeof item.id !== 'string' || item.id === '' || item.id === toolCall.id) return true;
      if (toolCall.id !== '' && toolCall.id !== toolCall.resultId) return false;
      if ((storedItemIds.get(item.id) ?? 0) > 1) return false;
      const isAnother = (other: ToolCall): boolean => other !== toolCall;
      return !(requestIds.callsById.get(item.id) ?? []).some(isAnother) && !(requestIds.callsByResultId.get(item.id) ?? []).some(isAnother);
    };
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId !== null) claim(at, toolCall, (item) => item.call_id === toolCall.resultId && itemIdHolds(item, toolCall)); });
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null) claim(at, toolCall, (item) => item.call_id === toolCall.id); });
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null && !held.has(at)) claim(at, toolCall, (item) => item.id === toolCall.id); });
    // A stored function_call that holds none of the turn's calls would send a
    // call the turn never made: refused, answered or not.
    if (unclaimed.length > 0) throw PrismError.unreplayableStoredContent();
    for (const [at, item] of held) emitted.push({ item, holds: true, callId: message.toolCalls[at]!.id, wire: item.call_id ?? null, malformed: malformedStored.get(item) ?? null });
    for (const [at, toolCall] of message.toolCalls.entries()) {
      if (held.has(at)) continue;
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
 * A function_call for a call this package sends itself. A call with no result
 * id (OpenAI stream and Chat Completions calls), or whose id is its result id,
 * carries no item id: its id is a call_id, not a Responses item id, so it goes
 * out as `call_id` only, and `id` is left out, as an input item allows. An
 * empty id is no item id either (a compatible server may omit item ids).
 */
function functionCallItem(toolCall: ToolCall): JsonObject {
  return {
    ...(toolCall.resultId !== null && toolCall.id !== toolCall.resultId && toolCall.id !== '' ? { id: toolCall.id } : {}),
    call_id: callIdOf(toolCall),
    type: 'function_call',
    name: toolCall.name,
    // Arguments that cannot be parsed go out as {} once answered; otherwise
    // the request is refused (replayMalformedOnlyWhenAnswered()).
    arguments: toolCall.hasMalformedArguments() ? '{}' : toolCall.encodedArgumentsText(),
  };
}

/** Results are placed now; each one's call_id is resolved once every call of the request is known. */
function mapToolResultMessage(message: ToolResultMessage, items: JsonValue[], outputs: { item: JsonObject; toolResult: ToolResult; after: number }[], after: number): void {
  for (const toolResult of message.toolResults) {
    const item: JsonObject = {
      type: 'function_call_output',
      call_id: null,
      output: stringifyToolOutput(toolResult.result),
    };
    items.push(item);
    outputs.push({ item, toolResult, after });
  }
}

/**
 * The call_id a function_call is sent with: the call's result id, or, when it
 * has none (OpenAI stream and Chat Completions calls), its own id. A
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
    // A reasoning id a host built as anything but a string names no reasoning item.
    const key = typeof toolCall.reasoningId === 'string' ? toolCall.reasoningId : '';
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
