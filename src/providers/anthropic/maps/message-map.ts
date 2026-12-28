import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, isJsonObject, sameJsonValue, storedList } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { withResultsBesideTheirCalls } from './results-beside-calls.js';
import { droppedBeforeFallback, holdsFallback, isProviderRun, replayContentBlocks, withObjectInput } from '../replay.js';
import { replayableMessages } from '../../../value-objects/messages/replayable-messages.js';
import { isWellFormedId, refuseInvalidToolCallIds } from '../../../value-objects/messages/tool-call-ids.js';
import { asciiLowerCase, isPrintableAscii, refuseAmbiguousStoredContent, refuseNonSystemPrompts, refuseReservedAttributes } from '../../../value-objects/messages/message-attributes.js';
import { ToolCall } from '../../../value-objects/tool-call.js';
import { withoutEmptyCalls } from '../../../value-objects/messages/empty-calls.js';
import { withApprovedCallsAnswered } from '../../../value-objects/messages/approved-without-result.js';
import { MessageOptions } from '../../../value-objects/messages/message-options.js';
import { CacheStability } from '../../../enums.js';
import type { CacheMarkOrigin } from '../cache-control.js';
import { UNCACHEABLE_TYPES, cacheControlOf, hintCacheControl, markFinalBlock } from '../cache-control.js';

/** How a request's messages are mapped beyond the messages themselves. */
export interface MessageMapOptions {
  /**
   * Whether the model takes a system message in the message list. Without it a
   * system message there is refused, as it always was.
   */
  readonly systemInMessages?: boolean;
  /** The request's `tool_result_cache_type`: a mark on the last tool result, as in the reference. */
  readonly toolResultCacheType?: JsonValue | undefined;
}

/** The mark a message asks for; a message given as a plain object holds no options and asks for none. */
const markOf = (message: Message): JsonObject | null => (message instanceof MessageOptions ? cacheControlOf(message) : null);

/** A message's cache hint; none for a message given as a plain object. */
const stabilityOf = (message: Message): CacheStability | null => (message instanceof MessageOptions ? message.cacheStability() : null);

/** The messages mapped, and the marks placed on them that may be dropped. */
export interface MappedMessages {
  readonly items: JsonObject[];
  readonly origins: Map<JsonObject, CacheMarkOrigin>;
}

/**
 * Map messages onto Anthropic's `messages` array.
 *
 * Anthropic differs from the Responses API in four ways that are easy to get
 * subtly wrong:
 *
 *   1. System prompts do NOT go in the message list. They are a top-level
 *      `system` field, which is why {@link mapSystem} exists separately — a
 *      system message pushed into `messages` is rejected outright.
 *   2. Tool calls stay ATTACHED to the assistant turn as `tool_use` content
 *      blocks. They do not become top-level items the way `function_call` does.
 *   3. A tool result is a USER turn containing `tool_result` blocks, keyed by
 *      `tool_use_id` — the id of the CALL, not of the result. That is the
 *      opposite of the Responses API, where the result id is the key.
 *   4. Turns must alternate. Consecutive tool results therefore travel as
 *      blocks inside ONE user turn rather than as several user turns, directly
 *      after the calls they answer (withResultsBesideTheirCalls()).
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `unreplayable_stored_content`
 * @throws PrismError code `unresolved_tool_result`
 */
export function mapMessages(messages: readonly Message[], options: MessageMapOptions = {}): JsonValue[] {
  return mapMessagesWithMarks(messages, options).items;
}

/**
 * {@link mapMessages}, with the cache marks the messages ask for placed and the
 * derived ones named, for the request's breakpoint check.
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `misplaced_system_message`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `unreplayable_stored_content`
 * @throws PrismError code `unresolved_tool_result`
 */
export function mapMessagesWithMarks(given: readonly Message[], options: MessageMapOptions = {}): MappedMessages {
  const stored = withoutEmptyCalls(given);
  refuseReservedAttributes(stored);
  refuseInvalidToolCallIds(stored);
  const messages = withResultsBesideTheirCalls(withApprovedCallsAnswered(stored));
  const items: JsonObject[] = [];
  const replayable = replayableMessages(messages);
  // The blocks each message put in the request, by its position.
  const contributed = new Map<number, JsonValue[]>();
  // Every system item this map built; any other is refused.
  const systemItems = new Set<JsonObject>();

  // Every tool_use sent with input {} in place of input that could not be
  // sent, with the call (or stored input) it stands in for.
  const standIns = new Map<JsonObject, ToolCall>();

  // Every call id the request's turns make: a stored tool_use no call holds
  // may not reuse one.
  const callIds = new Set(replayable.flatMap((message) => (message.type === 'assistant' ? Array.from(message.toolCalls, (call) => call.id) : [])));

  const answered = answeredInTheirSteps(replayable);

  for (const [index, message] of replayable.entries()) {
    const before = items.length;
    switch (message.type) {
      case 'system': {
        // A system message in the list is sent as a mid-conversation system
        // message only where the model takes one; elsewhere it is refused, as
        // it always was. Demoting it to a user turn would change what the
        // model was told.
        if (options.systemInMessages !== true) throw PrismError.unknownMessageType('a system message in the message list; pass it as a system prompt');
        const item = mapSystemInConversation(message);
        systemItems.add(item);
        items.push(item);
        break;
      }
      case 'user':
        items.push({
          role: 'user',
          content: [
            { type: 'text', text: message.text() },
            ...message.images().map(mapImage),
            ...message.documents().map(mapDocument),
          ],
          ...message.additionalAttributes,
        });
        break;
      case 'assistant':
        mapAssistantMessage(message, items, messages[index]?.type === 'assistant' ? messages[index].toolCalls : [], standIns, { answered: answered[index]!, callIds });
        break;
      case 'tool_result':
        contributed.set(index, mapToolResultMessage(message, items));
        break;
      default:
        throw PrismError.unknownMessageType(describeMessage(message));
    }
    const added = items[before];
    if (message.type !== 'tool_result' && items.length > before && added !== undefined && Array.isArray(added.content)) contributed.set(index, added.content);
  }

  refuseDuplicateIds(items);
  // Before the step check: a system message in the wrong place also parts a result from its call, and its place is what the app has to correct.
  refuseMisplacedSystemMessages(items, systemItems);
  refuseResultsOutsideTheirStep(items);
  refuseUnansweredStandIns(items, standIns);
  refuseResultsAnsweringNoEarlierCall(items);

  return { items, origins: placeMarks(messages, items, contributed, options) };
}

/**
 * A system message in the message list, as Anthropic takes it: its text as one
 * block, and `clear_at` when its `clearAt` provider option asks for it (shown
 * for one turn, then kept in the transcript cleared). Refused, as in the
 * reference, when empty, when it asks for a cache mark (no mark is ever placed
 * on one: a cleared one cannot carry one, and its cache hint only ends a
 * stable prefix), or when `clearAt` is anything but `next_user_message`.
 *
 * @throws PrismError code `invalid_system_message`
 */
function mapSystemInConversation(message: SystemMessage): JsonObject {
  if (message.content === '') throw PrismError.invalidSystemMessage('it is empty');
  if (markOf(message) !== null) throw PrismError.invalidSystemMessage('a system message in the list carries no cache mark');
  const clearAt = message instanceof MessageOptions ? message.providerOptions('clearAt') : undefined;
  if (clearAt !== undefined && clearAt !== null && clearAt !== CLEAR_AT) throw PrismError.invalidSystemMessage(`clearAt must be ${CLEAR_AT}`);

  return {
    role: 'system',
    content: [{ type: 'text', text: message.content }],
    ...(clearAt === CLEAR_AT ? { clear_at: CLEAR_AT } : {}),
  };
}

/** The one `clear_at` Anthropic takes. */
const CLEAR_AT = 'next_user_message';

/** The beta a system message with `clear_at` needs. */
export const CLEAR_AT_BETA = 'mid-conversation-system-clear-at-2026-08-21';

/**
 * The placement rule for a system message in the message list, checked on the
 * request BUILT: it follows a user message (or an assistant turn ending in
 * server tool use), and is the last message or is followed by an assistant
 * turn. Anthropic answers any other placement with a 400. A system item this
 * map did not build from a system message (none can be built today: every
 * field that sets a role is refused before mapping) is refused too, as is any
 * role but the three this map sends.
 *
 * @throws PrismError code `misplaced_system_message`
 * @throws PrismError code `unknown_message_type`
 */
function refuseMisplacedSystemMessages(items: readonly JsonObject[], systemItems: ReadonlySet<JsonObject>): void {
  for (const [at, item] of items.entries()) {
    if (item.role !== 'system') {
      if (item.role !== 'user' && item.role !== 'assistant') throw PrismError.unknownMessageType('a message with a role this provider is not sent');
      continue;
    }
    if (!systemItems.has(item)) throw PrismError.unknownMessageType('a system message that was not given as one');
    const previous = items[at - 1];
    const next = items[at + 1];
    const follows = previous !== undefined && (previous.role === 'user' || endsInServerToolUse(previous));
    if (!follows || (next !== undefined && next.role !== 'assistant')) throw PrismError.misplacedSystemMessage();
  }
}

function endsInServerToolUse(item: JsonObject): boolean {
  if (item.role !== 'assistant' || !Array.isArray(item.content)) return false;
  const last = item.content.at(-1);

  return isJsonObject(last) && last.type === 'server_tool_use';
}

/**
 * The cache marks a request's messages ask for, placed on the request built,
 * after every pairing check has run on it (the checks find blocks by
 * identity, and a marked block is a copy):
 *
 *   - a message's own `cacheType` (and `cacheTtl`), on its final block that can
 *     carry one; a tool result's on its last result, as in the reference;
 *   - `tool_result_cache_type`, on the last block of the last user turn that
 *     opens with a tool result, as in the reference;
 *   - one DERIVED mark from the messages' cache hints: on the last stable
 *     message before the first volatile one, unless the block already carries
 *     a mark. It is placed alongside the caller's own marks rather than
 *     skipped, and is dropped first when the request has too many.
 *
 * A system message in the list carries no mark here.
 *
 * Returns the marks placed here: the derived ones, and the explicit ones the
 * cache API placed (so a tool-result block's own mark is known to be the
 * caller's, not tool output's).
 */
function placeMarks(
  messages: readonly Message[],
  items: readonly JsonObject[],
  contributed: ReadonlyMap<number, JsonValue[]>,
  options: MessageMapOptions,
): Map<JsonObject, CacheMarkOrigin> {
  const origins = new Map<JsonObject, CacheMarkOrigin>();
  const contentOf = (blocks: readonly JsonValue[]): JsonValue[] | undefined => {
    const item = items.find((candidate) => Array.isArray(candidate.content) && blocks.some((block) => (candidate.content as JsonValue[]).includes(block)));
    return item === undefined ? undefined : item.content as JsonValue[];
  };
  // Marking replaces a block with a copy, so a later mark on the same message
  // looks for the copy.
  const marked = new Map<JsonValue, JsonObject>();
  const latest = (block: JsonValue): JsonValue => {
    let now = block;
    for (let next = marked.get(now); next !== undefined; next = marked.get(now)) now = next;
    return now;
  };
  const current = (blocks: readonly JsonValue[]): JsonValue[] => blocks.map(latest);
  const mark = (blocks: readonly JsonValue[], control: JsonObject): JsonObject | null => {
    const now = current(blocks);
    const content = contentOf(now);
    if (content === undefined) return null;
    const copy = markFinalBlock(content, control, now);
    const replaced = now.find((block) => !content.includes(block));
    if (copy !== null && replaced !== undefined) marked.set(replaced, copy);
    return copy;
  };

  for (const [index, message] of messages.entries()) {
    if (message.type === 'system') continue;
    const blocks = contributed.get(index);
    const control = markOf(message);
    if (blocks !== undefined && control !== null) {
      // Recorded as placed through the cache API: on a tool-result block, the
      // one place a mark is told apart from one inside tool output.
      const copy = mark(message.type === 'tool_result' ? blocks.slice(-1) : blocks, control);
      if (copy !== null) origins.set(copy, 'explicit');
    }
  }

  const toolResultType = options.toolResultCacheType;
  if (toolResultType !== undefined && toolResultType !== null) {
    const last = [...items].reverse().find((item) => item.role === 'user' && Array.isArray(item.content) && isJsonObject(item.content[0]) && item.content[0].type === 'tool_result');
    const content = last?.content as JsonValue[] | undefined;
    const final = content?.at(-1);
    if (content !== undefined && isJsonObject(final)) {
      const copy: JsonObject = { ...final, cache_control: { type: toolResultType } };
      content[content.length - 1] = copy;
      marked.set(final, copy);
      origins.set(copy, 'explicit');
    }
  }

  const derived = derivedBreakpoint(messages, contributed);
  if (derived !== null) {
    const blocks = current(contributed.get(derived.index) ?? []);
    const target = [...blocks].reverse().find((block) => isJsonObject(block) && !UNCACHEABLE_TYPES.includes(String(block.type)));
    if (isJsonObject(target) && !('cache_control' in target)) {
      const copy = mark(contributed.get(derived.index) ?? [], derived.control);
      if (copy !== null) origins.set(copy, 'derived');
    }
  }

  return origins;
}

/**
 * The one breakpoint the messages' cache hints derive, as in the reference: on
 * the last STABLE message that put content in the request before the first
 * VOLATILE one. Nothing when a volatile message comes first, since there is no
 * stable prefix to cache. A system message in the list is never the target.
 */
function derivedBreakpoint(messages: readonly Message[], contributed: ReadonlyMap<number, JsonValue[]>): { index: number; control: JsonObject } | null {
  let found: number | null = null;
  for (const [index, message] of messages.entries()) {
    const stability = stabilityOf(message);
    if (stability === CacheStability.Volatile) break;
    if (stability === CacheStability.Stable && message.type !== 'system' && (contributed.get(index)?.length ?? 0) > 0) found = index;
  }
  if (found === null) return null;
  const ttl = messages[found]!.cacheTtl();

  return { index: found, control: hintCacheControl(ttl) };
}

/**
 * A tool_result answers the tool_use its `tool_use_id` names, so on the
 * request BUILT every tool_result must name, by its id, a tool_use sent
 * before it. One that names no call, or only a call sent after it, is refused.
 *
 * @throws PrismError code `unresolved_tool_result`
 */
function refuseResultsAnsweringNoEarlierCall(items: readonly JsonObject[]): void {
  const sent = new Set<string>();
  for (const item of items) {
    const blocks = Array.isArray(item.content) ? item.content.filter(isJsonObject) : [];
    for (const block of blocks) {
      if (item.role === 'assistant' && block.type === 'tool_use' && typeof block.id === 'string') sent.add(block.id);
      if (item.role === 'user' && block.type === 'tool_result' && (typeof block.tool_use_id !== 'string' || !sent.has(block.tool_use_id))) throw PrismError.unresolvedToolResult();
    }
  }
}

/**
 * A tool_result answers a tool_use of its own step, on the request BUILT: a
 * step is the assistant turns that call tools up to the first tool_result
 * after them (a text-only assistant turn starts no step), and its results
 * come before any other user content. A tool_result naming a call of an
 * earlier step, or arriving after user content, answers nothing, and is
 * refused.
 *
 * @throws PrismError code `unresolved_tool_result`
 */
function refuseResultsOutsideTheirStep(items: readonly JsonObject[]): void {
  let calls = new Set<JsonValue | undefined>();
  let answered = false;
  for (const item of items) {
    const blocks = Array.isArray(item.content) ? item.content.filter(isJsonObject) : [];
    if (item.role === 'assistant') {
      const uses = blocks.filter((block) => block.type === 'tool_use');
      if (answered && uses.length > 0) { calls = new Set(); answered = false; }
      for (const block of uses) calls.add(block.id);
      continue;
    }
    for (const block of blocks) {
      if (block.type !== 'tool_result') { calls = new Set(); continue; }
      if (!calls.has(block.tool_use_id)) throw PrismError.unresolvedToolResult();
      answered = true;
    }
  }
}

/**
 * The pairing checked on the request BUILT, as Anthropic will pair it: a
 * tool_use sent with input {} in place of input that could not be sent must
 * be answered by a tool_result naming its id in a later user message, before
 * any later tool_use with that id. The answer is sent as it is, whatever it
 * says. Otherwise the request is refused, whatever the conversation said.
 *
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function refuseUnansweredStandIns(items: readonly JsonObject[], standIns: ReadonlyMap<JsonObject, ToolCall>): void {
  const blocksOf = (item: JsonObject | undefined): JsonObject[] => (item !== undefined && Array.isArray(item.content) ? item.content.filter(isJsonObject) : []);
  // From the last item to the first, so each stand-in is looked up once: per
  // id, whether what comes next with it is a result (true) or another tool_use.
  const answered = new Set<JsonObject>();
  const next = new Map<JsonValue | undefined, boolean>();
  for (let index = items.length - 1; index >= 0; index -= 1) {
    const blocks = blocksOf(items[index]);
    for (const block of blocks) if (standIns.has(block) && next.get(block.id) === true) answered.add(block);
    for (const block of blocks) if (block.type === 'tool_use') next.set(block.id, false);
    if (items[index]!.role !== 'user') continue;
    for (const block of blocks) if (block.type === 'tool_result') next.set(block.tool_use_id, true);
  }
  for (const [block, source] of standIns) {
    if (answered.has(block)) continue;
    // Reading the arguments throws the precise refusal.
    source.decodedArguments();
    throw PrismError.malformedToolCallArguments(source.name);
  }
}

/**
 * Two tool_use blocks sharing an id, or two tool_result blocks sharing a
 * tool_use_id, leave calls and results ambiguous. Refused across the whole
 * request before it is built, naming neither the ids nor the input.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseDuplicateIds(items: readonly JsonObject[]): void {
  const blocks = items.flatMap((item) => (Array.isArray(item.content) ? item.content.filter(isJsonObject) : []));
  for (const [type, key] of [['tool_use', 'id'], ['tool_result', 'tool_use_id']] as const) {
    const seen = new Set<JsonValue | undefined>();
    for (const block of blocks) {
      if (block.type !== type) continue;
      if (seen.has(block[key])) throw PrismError.duplicateToolCallId();
      seen.add(block[key]);
    }
  }
}

/**
 * A replayed stored tool_use as it can be sent. Its input, when it could not be
 * sent back as written, is replayed as {}, and the block is then a stand-in:
 * sent only if the request built answers it (refuseUnansweredStandIns()), as
 * an answered call with unusable arguments is.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
function replayableToolUse(block: JsonObject): JsonObject {
  if (block.type !== 'tool_use') return block;
  // A replayed tool_use is answered under its id, so one whose id is not a
  // non-empty, well-formed string could be neither sent nor paired as stored.
  if (!isWellFormedId(block.id) || block.id === '') throw PrismError.invalidToolCallId();
  const stored = new ToolCall('', '', ToolCall.storableArguments(block.input));
  return stored.hasMalformedArguments() ? { ...block, input: {} } : block;
}

/**
 * The block types Anthropic writes in an assistant turn, as documented: every
 * member of the Messages API response content union, GA and beta
 * (https://platform.claude.com/docs/en/api/messages and
 * https://platform.claude.com/docs/en/api/beta/messages, read 2026-12-19; the
 * same unions as `ContentBlock` and `BetaContentBlock` in @anthropic-ai/sdk
 * 1.23.0, published 2026-12-18), plus `connector_text`, which the PHP
 * reference's fallback echo rules replay (`ContentBlocks::forReplay()` and
 * `DROPPED_BEFORE_FALLBACK` in src/Providers/Anthropic/Support/ContentBlocks.php).
 * A type not on this list is one the API may document later: it is sent as
 * stored unless it, or anything inside it, could carry a client call or
 * result (isToolShaped()).
 */
const ASSISTANT_BLOCK_TYPES: readonly string[] = [
  'text', 'thinking', 'redacted_thinking', 'tool_use',
  'server_tool_use', 'web_search_tool_result', 'web_fetch_tool_result', 'advisor_tool_result',
  'code_execution_tool_result', 'bash_code_execution_tool_result', 'text_editor_code_execution_tool_result',
  'tool_search_tool_result', 'mcp_tool_use', 'mcp_tool_result', 'mcp_tool_listing',
  'container_upload', 'compaction', 'fallback', 'connector_text',
];

/** Blocks a client or a user turn writes, never an assistant turn: a client tool result, and user content. */
const NOT_ASSISTANT_BLOCK_TYPES: readonly string[] = ['tool_result', 'image', 'document', 'search_result'];

/** Type names that, folded (ASCII lower case, letters and digits only), name a tool call or result. */
const TOOL_TYPE_STEMS: readonly string[] = ['tooluse', 'toolresult', 'toolcall', 'functioncall'];

/**
 * Whether a block of a type not documented here could carry a client call or
 * result, at any depth: it, or any object inside it, names a tool result
 * (`tool_use_id`), or carries an id with a name or an input (as a call does),
 * keys compared by ASCII lower case; or has a type that, folded, names a tool
 * use, a tool result, a tool call or a function call; or has a key or a type
 * that is not printable ASCII. The block is a plain copy (readOnce()), walked without recursion.
 */
function isToolShaped(block: JsonObject): boolean {
  // One frame per open list or object, each member read by its index, so
  // width costs nothing per member.
  interface Frame { container: JsonObject | JsonValue[]; keys: readonly string[] | null; next: number; parent: Frame | null }
  const open = (value: JsonValue, parent: Frame | null): Frame | null => {
    if (Array.isArray(value)) return { container: value, keys: null, next: 0, parent };
    if (!isJsonObject(value)) return null;
    return { container: value, keys: Object.keys(value), next: 0, parent };
  };
  const shaped = (value: JsonObject, keys: readonly string[]): boolean => {
    const forms = new Set<string>();
    for (const key of keys) {
      // A key, or a type, that is not printable ASCII names nothing this
      // walk can read safely: the block is held to be tool-shaped.
      if (!isPrintableAscii(key)) return true;
      const form = asciiLowerCase(key);
      forms.add(form);
      const member = value[key];
      if (form === 'type' && typeof member === 'string') {
        if (!isPrintableAscii(member)) return true;
        const folded = asciiLowerCase(member).replace(/[^a-z0-9]/g, '');
        if (TOOL_TYPE_STEMS.some((stem) => folded.includes(stem))) return true;
      }
    }
    return forms.has('tool_use_id') || (forms.has('id') && (forms.has('name') || forms.has('input')));
  };
  let frame = open(block, null);
  if (frame !== null && frame.keys !== null && shaped(block, frame.keys)) return true;
  while (frame !== null) {
    const length = frame.keys === null ? (frame.container as JsonValue[]).length : frame.keys.length;
    if (frame.next >= length) {
      frame = frame.parent;
      continue;
    }
    const at = frame.next;
    frame.next += 1;
    const member = frame.keys === null ? (frame.container as JsonValue[])[at]! : (frame.container as JsonObject)[frame.keys[at]!]!;
    const child = open(member, frame);
    if (child === null) continue;
    if (child.keys !== null && shaped(member as JsonObject, child.keys)) return true;
    frame = child;
  }
  return false;
}

/**
 * Stored blocks are sent in place of the turn's own text and tool calls, so
 * they must belong to it: every block is an object whose type is one plain
 * lower-case name; never a block a client or a user turn writes; a type not
 * documented here only when it could not carry a client call or result; and
 * every tool_use, wherever it sits, is one of the turn's calls (the same id,
 * name and canonical input), each call held once, or one no call holds that
 * a tool result of its own step answers by its id, an id no call of the
 * request makes. An empty list input reads as {}, as the replay sends it
 * (withObjectInput()). Anything else is refused, never dropped or sent.
 *
 * @throws PrismError code `unreplayable_stored_content`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `duplicate_tool_call_id` for one no call holds that
 *   reuses the id of a call another turn makes
 */
function refuseForeignBlocks(blocks: readonly JsonValue[], toolCalls: readonly ToolCall[], step: Step): void {
  const ids = new Set<JsonValue | undefined>(Array.from(toolCalls, (toolCall) => toolCall.id));
  const unclaimed = byId(toolCalls);
  const dropped = blocks.every(isJsonObject) ? droppedBeforeFallback(blocks) : new Set<number>();
  for (const [index, block] of blocks.entries()) {
    if (!isJsonObject(block) || typeof block.type !== 'string' || !/^[a-z][a-z0-9_]*$/.test(block.type)) throw PrismError.unreplayableStoredContent();
    // A block the fallback echo rules drop belongs to a model that declined
    // the turn: it is never sent, and is not refused by kind. It may not reuse
    // a call id of the step, since that call would then be one the declined
    // model made.
    if (dropped.has(index)) {
      if (block.type === 'tool_use' && !isWellFormedId(block.id)) throw PrismError.invalidToolCallId();
      if (ids.has(block.id)) throw PrismError.unreplayableStoredContent();
      continue;
    }
    if (NOT_ASSISTANT_BLOCK_TYPES.includes(block.type)) throw PrismError.unreplayableStoredContent();
    // A tool the provider ran is sent as stored, empty input as {}
    // (withObjectInput()): other input that is not an object would go back as
    // input no one gave, so it is refused.
    if (isProviderRun(block) && 'input' in block && !isJsonObject(withObjectInput(block).input)) throw PrismError.malformedToolCallArguments(typeof block.name === 'string' ? block.name : '');
    if (!ASSISTANT_BLOCK_TYPES.includes(block.type) && isToolShaped(block)) throw PrismError.unreplayableStoredContent();
    if (block.type !== 'tool_use') continue;
    const stored = withObjectInput(block);
    const sent = replayableToolUse(stored);
    const sharing = unclaimed.get(sent.id) ?? [];
    const found = sharing.findIndex((toolCall) => sent.name === toolCall.name && sameInput(sent.input, inputOf(toolCall)));
    if (found !== -1) { sharing.splice(found, 1); continue; }
    // No call holds it: sent only when its own step answers it, under an id
    // no call of the request makes.
    // One reusing the id of a call another turn makes repeats that id; one
    // with this turn's call id but not that call is not the turn's.
    if (typeof sent.id !== 'string' || ids.has(sent.id)) throw PrismError.unreplayableStoredContent();
    if (step.callIds.has(sent.id)) throw PrismError.duplicateToolCallId();
    if (!step.answered.has(sent.id)) throw PrismError.unreplayableStoredContent();
    // Its input must be sendable as stored: with no call behind it there is no
    // call input to stand in for one that is not.
    if (sent !== stored) throw PrismError.unreplayableStoredContent();
  }
}

/** Calls or blocks by their id, each list in their order. */
function byId<Item extends { readonly id?: JsonValue }>(items: readonly Item[]): Map<JsonValue | undefined, Item[]> {
  const groups = new Map<JsonValue | undefined, Item[]>();
  for (const item of items) {
    const group = groups.get(item.id);
    if (group === undefined) groups.set(item.id, [item]);
    else group.push(item);
  }

  return groups;
}

/** What an assistant turn's step says about its stored tool_use blocks. */
interface Step {
  /** The ids the tool results of the turn's own step answer. */
  readonly answered: ReadonlySet<string>;
  /** Every call id the request's turns make. */
  readonly callIds: ReadonlySet<string>;
}

/** A call's input as it is sent, or null when it has none that can be sent (never matched here). */
function inputOf(toolCall: ToolCall): JsonObject | null {
  try {
    return toolCall.decodedArguments();
  } catch {
    return null;
  }
}

/** Whether a stored tool_use input is this call's input, canonically, keys in any order. Input that cannot be encoded never matches. */
function sameInput(stored: JsonValue | undefined, input: JsonObject | null): boolean {
  try {
    return stored !== undefined && input !== null && sameJsonValue(stored, input);
  } catch {
    return false;
  }
}

/**
 * The top-level `system` field, or null when there is nothing to say.
 *
 * Several system prompts join with a blank line between them, the bytes this
 * port has always sent. When any prompt asks for a cache mark (`cacheType`,
 * `cacheTtl`) they go as an array of text blocks instead, one per prompt, as
 * in the reference, so that the mark sits on that prompt's block and the
 * prompts after it stay outside the cached prefix. Empty prompts are left out
 * either way: an empty text block is refused by Anthropic.
 */
export function mapSystem(systemPrompts: readonly SystemMessage[]): string | JsonObject[] | null {
  return mapSystemWithMarks(systemPrompts).system;
}

/**
 * {@link mapSystem}, with the system prompts' cache hints applied: one DERIVED
 * mark on the last stable prompt before the first volatile one, as for
 * messages, unless that prompt carries its own mark. A derived mark sends the
 * prompts as blocks too.
 *
 * @throws PrismError code `unknown_message_type`
 */
export function mapSystemWithMarks(systemPrompts: readonly SystemMessage[]): { system: string | JsonObject[] | null; origins: Map<JsonObject, CacheMarkOrigin> } {
  refuseNonSystemPrompts(systemPrompts);
  const origins = new Map<JsonObject, CacheMarkOrigin>();
  const prompts = systemPrompts.filter((prompt) => prompt.content !== '');

  if (prompts.length === 0) return { system: null, origins };

  let derived: SystemMessage | null = null;
  for (const prompt of prompts) {
    const stability = stabilityOf(prompt);
    if (stability === CacheStability.Volatile) break;
    if (stability === CacheStability.Stable) derived = prompt;
  }
  if (derived !== null && markOf(derived) !== null) derived = null;

  if (derived === null && !prompts.some((prompt) => markOf(prompt) !== null)) {
    return { system: prompts.map((prompt) => prompt.content).join('\n\n'), origins };
  }

  const system = prompts.map((prompt) => {
    if (prompt === derived) {
      const block: JsonObject = { type: 'text', text: prompt.content, cache_control: hintCacheControl(prompt.cacheTtl()) };
      origins.set(block, 'derived');
      return block;
    }
    const control = markOf(prompt);
    return control === null ? { type: 'text', text: prompt.content } : { type: 'text', text: prompt.content, cache_control: control };
  });

  return { system, origins };
}

/**
 * For each turn, the ids the tool results of its own step answer: those of the
 * first turn after it that is not an assistant turn, when that turn is a tool
 * result. Read once, from the last turn to the first.
 */
function answeredInTheirSteps(messages: readonly Message[]): readonly ReadonlySet<string>[] {
  const answered: ReadonlySet<string>[] = [];
  let next: ReadonlySet<string> = new Set();
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]!;
    answered.push(next);
    if (message.type !== 'assistant') next = new Set(message.type === 'tool_result' ? message.toolResults.map((result) => result.toolCallId) : []);
  }

  return answered.reverse();
}

function mapAssistantMessage(
  message: AssistantMessage,
  items: JsonObject[],
  sources: readonly ToolCall[],
  standIns: Map<JsonObject, ToolCall>,
  step: Step,
): void {
  // The call each of the message's calls stands for, as given (before an
  // answered call's unusable arguments were replaced by none).
  const standIn = (block: JsonObject, at: number): void => {
    const source = sources[at];
    if (source !== undefined && source.hasMalformedArguments()) standIns.set(block, source);
  };
  // Read once, as plain data, before any check reads it (storedList()).
  const replay = storedList(message.additionalContent.content_blocks);
  if (replay !== undefined) {
    // A stored tool_use input that could not be sent as written (one a call's
    // arguments would refuse) is replayed as {}, the same replay every other
    // path sends for an answered call with unusable arguments, and is sent
    // only if the request built answers it.
    refuseForeignBlocks(replay, message.toolCalls, step);
    // Every stored block is checked, whether or not it is sent.
    refuseAmbiguousStoredContent(replay.filter(isJsonObject));
    const stored = replayContentBlocks(replay);
    refuseRoleKeys(stored);
    const content: JsonValue[] = stored.map((block) => {
      const sent = replayableToolUse(block);
      if (sent !== block && isJsonObject(sent) && isJsonObject(block)) standIns.set(sent, new ToolCall('', typeof block.name === 'string' ? block.name : '', ToolCall.storableArguments(block.input)));
      return sent;
    });
    // The blocks are replayed as stored, but they need not hold the turn's
    // tool calls: parse-response stores a tool_use only after a fallback block, and blocks
    // ahead of a fallback block are not replayed. Every call not already a
    // replayed tool_use is appended after the stored blocks, so the next
    // tool_result has its tool_use.
    // A replayed tool_use holds a call only when it IS that call: the same id,
    // the same name and the same canonical input, so a stored block never
    // stands in for a different call. Each block holds one call at most. A
    // block that shares an id with a call but is not that call holds nothing:
    // the call is appended, and the duplicate check then decides whether the
    // request can be sent.
    //
    // In a reply that switched models partway, a call is replayed only where a
    // stored tool_use after the last fallback block places it. A turn whose
    // calls stand beside the blocks, with no tool_use among them, does not say
    // which calls the serving model made, and is refused.
    const placedOnly = holdsFallback(replay);
    const unclaimed = byId(content.filter(isJsonObject).filter((entry) => entry.type === 'tool_use'));
    for (const [at, toolCall] of message.toolCalls.entries()) {
      const input = toolCall.parsedArguments();
      const sharing = unclaimed.get(toolCall.id) ?? [];
      const found = sharing.findIndex((block) => block.name === toolCall.name && sameInput(block.input, input));
      if (found !== -1) { standIn(sharing.splice(found, 1)[0]!, at); continue; }
      if (placedOnly) throw PrismError.unplacedFallbackCall();
      const block: JsonObject = { type: 'tool_use', id: toolCall.id, name: toolCall.name, input };
      standIn(block, at);
      content.push(block);
    }
    if (content.length > 0) items.push({ role: 'assistant', content });
    return;
  }
  const content: JsonValue[] = [];
  const { thinking, thinking_signature: signature } = message.additionalContent;

  // The thinking block goes back FIRST, with its signature. Anthropic requires
  // it on a tool-use turn with thinking on, and refuses a thinking block that
  // has no signature, so without both it is left out.
  const thinkingBlocks = storedList(message.additionalContent.thinking_blocks);
  if (thinkingBlocks !== undefined) {
    // Replayed as stored, so only what may be there: thinking and
    // redacted_thinking blocks. Anything else (a tool_use, a tool_result)
    // would reach the provider without any check.
    if (!thinkingBlocks.every((block) => isJsonObject(block) && (block.type === 'thinking' || block.type === 'redacted_thinking'))) throw PrismError.unreplayableStoredContent();
    refuseAmbiguousStoredContent(thinkingBlocks.filter(isJsonObject));
    refuseRoleKeys(thinkingBlocks.filter(isJsonObject));
    // One at a time: spreading stored blocks (any number) into one call throws past ~150k.
    for (const block of thinkingBlocks) content.push(block);
  } else if (typeof thinking === 'string' && typeof signature === 'string') {
    content.push({ type: 'thinking', thinking, signature });
  }

  // Text first. Anthropic reads content blocks in order, and a tool_use ahead
  // of the reasoning that led to it reads as a model that decided first and
  // explained afterwards.
  if (message.content !== '') {
    content.push({ type: 'text', text: message.content });
  }

  for (const [at, toolCall] of message.toolCalls.entries()) {
    const block: JsonObject = {
      type: 'tool_use',
      // The CALL id. Anthropic echoes it back on the matching tool_result, and
      // a mismatch here is rejected rather than ignored.
      id: toolCall.id,
      name: toolCall.name,
      // An OBJECT, not a JSON string. The Responses API takes a document nested
      // inside a document; Anthropic takes the arguments themselves.
      input: toolCall.parsedArguments(),
    };
    standIn(block, at);
    content.push(block);
  }

  // An assistant turn with neither text nor tool calls contributes nothing —
  // Anthropic rejects an empty content array.
  if (content.length > 0) {
    items.push({ role: 'assistant', content });
  }
}

/**
 * Tool results become blocks in ONE user turn.
 *
 * Appended to the previous turn when that turn is already a user turn, because
 * Anthropic requires roles to alternate and two user turns in a row is a 400.
 */
function mapToolResultMessage(message: ToolResultMessage, items: JsonObject[]): JsonValue[] {
  const blocks: JsonValue[] = message.toolResults.map((toolResult) => ({
    type: 'tool_result',
    tool_use_id: toolResult.toolCallId,
    content: stringifyToolOutput(toolResult.result),
  }));

  if (blocks.length === 0) {
    return blocks;
  }

  const previous = items[items.length - 1];

  if (previous !== undefined && previous.role === 'user' && Array.isArray(previous.content)) {
    previous.content = [...previous.content, ...blocks];

    return blocks;
  }

  items.push({ role: 'user', content: blocks });

  return blocks;
}

/**
 * A stored Anthropic block never carries a `role`: roles belong to messages,
 * and a block holding one is no block Anthropic sent. Refused, so that stored
 * content cannot read as a message (a system one included) to anything
 * reading the request.
 *
 * @throws PrismError code `unreplayable_stored_content`
 */
function refuseRoleKeys(blocks: readonly JsonObject[]): void {
  if (blocks.some((block) => Object.hasOwn(block, 'role'))) throw PrismError.unreplayableStoredContent();
}

/** A tool's return value as text. Objects are canonicalised, not inspected. */
function stringifyToolOutput(result: ToolResultValue): string {
  return typeof result === 'string' ? result : canonicalJson(result as JsonValue);
}

function describeMessage(message: unknown): string {
  return isJsonObject(message) && typeof message.type === 'string' ? message.type : typeof message;
}
