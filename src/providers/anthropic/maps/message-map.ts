import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, canonicalKey, isJsonObject } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { replayContentBlocks } from '../replay.js';
import { replayableMessages } from '../../../value-objects/messages/replayable-messages.js';
import { isWellFormedId, refuseInvalidToolCallIds } from '../../../value-objects/messages/tool-call-ids.js';
import { refuseAmbiguousStoredContent, refuseNonSystemPrompts, refuseReservedAttributes, refuseUnreadableStoredContentBesideUnusableCalls } from '../../../value-objects/messages/message-attributes.js';
import { ToolCall, changesANumber, requestArguments } from '../../../value-objects/tool-call.js';
import { withResultsInCallOrder } from '../../../value-objects/messages/result-order.js';
import { withWireIds } from '../../../value-objects/messages/wire-ids.js';
import type { StoredWireIds, UnheldContent } from '../../../value-objects/messages/wire-ids.js';
import { replayedFrom } from '../../../cache-marks.js';
import { CacheStability } from '../../../enums.js';
import type { CacheMarkOrigin } from '../cache-control.js';
import { UNCACHEABLE_TYPES, answersACall, cacheControlOf, hintCacheControl, markFinalBlock } from '../cache-control.js';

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
 *      blocks inside ONE user turn rather than as several user turns.
 *
 * @throws PrismError code `unknown_message_type`
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `reserved_message_attribute`
 * @throws PrismError code `unreplayable_stored_content`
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
 * @throws PrismError code `duplicate_tool_call_id`
 */
export function mapMessagesWithMarks(given: readonly Message[], options: MessageMapOptions = {}): MappedMessages {
  refuseReservedAttributes(given);
  refuseInvalidToolCallIds(given);
  refuseUnreadableStoredContentBesideUnusableCalls(given, 'content_blocks');
  // Each step's results in call order where the tool name says which call
  // each answers (see withResultsInCallOrder()), then every call and result
  // under its wire ids; the duplicate check below is
  // the backstop, and a request with no repeats is the same messages.
  const unanswered = { found: false };
  // The ids stored tool_use blocks anywhere in the request claim, as given.
  const claimed = claimedIds(given);
  const messages = withWireIds(withResultsInCallOrder(given), { stored: storedWireIds, unanswered });
  const items: JsonObject[] = [];
  const replayable = replayableMessages(messages);
  // The blocks each message put in the request, by its position.
  const contributed = new Map<number, JsonValue[]>();
  // Every system item this map built; any other is refused.
  const systemItems = new Set<JsonObject>();

  // Every tool_use sent with input {} in place of input that could not be
  // sent, with the call (or stored input) it stands in for.
  const standIns = new Map<JsonObject, ToolCall>();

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
        mapAssistantMessage(message, items, messages[index]?.type === 'assistant' ? messages[index].toolCalls : [], standIns, given[index]?.type === 'assistant' ? given[index].toolCalls : [], claimed);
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
  refuseUnansweredStandIns(items, standIns);
  // A stored tool_use no call holds and no result answers: a call the host
  // never saw and never answered.
  if (unanswered.found) throw PrismError.unreplayableStoredContent();
  refuseMisplacedSystemMessages(items, systemItems);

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
  if (cacheControlOf(message) !== null) throw PrismError.invalidSystemMessage('a system message in the list carries no cache mark');
  const clearAt = message.providerOptions('clearAt');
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
    const control = cacheControlOf(message);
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
    const stability = message.cacheStability();
    if (stability === CacheStability.Volatile) break;
    if (stability === CacheStability.Stable && message.type !== 'system' && (contributed.get(index)?.length ?? 0) > 0) found = index;
  }
  if (found === null) return null;
  const ttl = messages[found]!.cacheTtl();

  return { index: found, control: hintCacheControl(ttl) };
}

/**
 * The pairing checked on the request BUILT, as Anthropic will pair it: a
 * tool_use sent with input {} in place of input that could not be sent must
 * be answered by a tool_result naming its id in a later user message, before
 * any later tool_use with that id. Otherwise the request is refused, whatever
 * the conversation said.
 *
 * @throws PrismError code `malformed_tool_call_arguments`
 */
export function refuseUnansweredStandIns(items: readonly JsonObject[], standIns: ReadonlyMap<JsonObject, ToolCall>): void {
  const blocksOf = (item: JsonObject | undefined): JsonObject[] => (item !== undefined && Array.isArray(item.content) ? item.content.filter(isJsonObject) : []);
  for (const [block, source] of standIns) {
    const at = items.findIndex((item) => blocksOf(item).includes(block));
    let answered = false;
    for (let index = at + 1; index < items.length && !answered; index += 1) {
      const item = items[index]!;
      const blocks = blocksOf(item);
      if (item.role === 'user' && blocks.some((other) => other.type === 'tool_result' && other.tool_use_id === block.id)) answered = true;
      else if (blocks.some((other) => other.type === 'tool_use' && other.id === block.id)) break;
    }
    if (at === -1 || !answered) {
      // Reading the arguments throws the precise refusal.
      source.parsedArguments();
      throw PrismError.malformedToolCallArguments(source.name);
    }
  }
}

/**
 * Two tool uses sharing an id (a `tool_use`, or a server tool use, a type
 * ending in `_tool_use`), or two tool results sharing a tool_use_id (a
 * `tool_result`, or a type ending in `_tool_result`), leave calls and results
 * ambiguous, as does a result naming a use of the other kind (a tool_result
 * answers only a tool_use, a server result only a server tool use). Checked on every id-bearing block of the request BUILT, after
 * every id was given its wire id (see withWireIds()), so a request reaches it
 * only when something outside that rule repeats an id. Refused before
 * anything is sent, naming neither the ids nor the input.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseDuplicateIds(items: readonly JsonObject[]): void {
  const blocks = items.flatMap((item) => (Array.isArray(item.content) ? item.content.filter(isJsonObject) : []));
  // Per id, whether its use is a server one.
  const uses = new Map<JsonValue | undefined, boolean>();
  const results: JsonObject[] = [];
  const seen = new Set<JsonValue | undefined>();
  for (const block of blocks) {
    if (block.type === 'tool_use' || (isServerToolUse(block) && typeof block.id === 'string')) {
      if (uses.has(block.id)) throw PrismError.duplicateToolCallId();
      uses.set(block.id, block.type !== 'tool_use');
    } else if (block.type === 'tool_result' || (isServerToolResult(block) && typeof block.tool_use_id === 'string')) {
      if (seen.has(block.tool_use_id)) throw PrismError.duplicateToolCallId();
      seen.add(block.tool_use_id);
      results.push(block);
    }
  }
  // A tool_result answers only a tool_use, and a server result only a
  // server tool use: one whose id names a use of the other kind is refused.
  for (const block of results) {
    const server = uses.get(block.tool_use_id);
    if (server !== undefined && server !== (block.type !== 'tool_result')) throw PrismError.duplicateToolCallId();
  }
}

/**
 * A replayed stored tool_use as it can be sent. Its input, when it could not be
 * sent back as written, is replayed as {}, and the block is then a stand-in:
 * sent only if the request built answers it (refuseUnansweredStandIns()), as
 * an answered call with unusable arguments is. A stored tool_result is sent
 * as it is, and needs a `tool_use_id` as a tool_use needs an `id`; a server
 * tool use (a type ending in `_tool_use`) needs an `id` too, and every use a
 * string `name`.
 *
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `unreplayable_stored_content`
 */
function replayableToolUse(block: JsonObject): JsonObject {
  // A result block, a server one included, is sent under the id of the use it answers.
  if ((block.type === 'tool_result' || isServerToolResult(block)) && (!isWellFormedId(block.tool_use_id) || block.tool_use_id === '')) throw PrismError.invalidToolCallId();
  // A server tool use is sent under its id, and a server result follows it by that id.
  if (isServerToolUse(block) && (!isWellFormedId(block.id) || block.id === '')) throw PrismError.invalidToolCallId();
  // A server tool use names the tool it ran: one with no name, an empty name or a name
  // that is not a string, records no call that can be read back.
  if (isServerToolUse(block) && (typeof block.name !== 'string' || block.name === '')) throw PrismError.unreplayableStoredContent();
  if (block.type !== 'tool_use') return block;
  // A replayed tool_use is answered under its id, so one whose id is not a
  // non-empty, well-formed string could be neither sent nor paired as stored.
  if (!isWellFormedId(block.id) || block.id === '') throw PrismError.invalidToolCallId();
  // Nor is one with no name, an empty name or a name that is not a string, a call.
  if (typeof block.name !== 'string' || block.name === '') throw PrismError.unreplayableStoredContent();
  const stored = new ToolCall('', '', ToolCall.storableArguments(block.input));
  return stored.hasMalformedArguments() ? { ...block, input: {} } : block;
}

/**
 * The ids a message's replayed content blocks send (see withWireIds()). A
 * tool_use holding a call (the same id, name and input, as
 * mapAssistantMessage() decides it) is sent under that call's wire id. Every
 * other tool_use, and every server tool use (a type ending in `_tool_use`),
 * is content holding no call: its id is renamed by the same rule, and a
 * server tool result (a type ending in `_tool_result`) is sent under the
 * wire id of the nearest server tool use before it in the turn with its
 * `tool_use_id`.
 *
 * @throws PrismError code `invalid_tool_call_id`
 */
function storedWireIds(message: AssistantMessage): StoredWireIds | null {
  const replay = message.additionalContent.content_blocks;
  if (!Array.isArray(replay)) return null;
  const stored = replayContentBlocks(replay);
  // Content a lenient decoder could read differently is refused before any
  // id it holds is read.
  refuseAmbiguousStoredContent(stored);
  refuseRoleKeys(stored);
  const unclaimed = stored.flatMap((block, at) => {
    const sent = replayableToolUse(block);
    return block.type === 'tool_use' ? [{ at, sent, usable: sent === block }] : [];
  });
  const held = new Map<number, number>();
  for (const [at, toolCall] of message.toolCalls.entries()) {
    // A call with unusable arguments is held only by the identical record
    // of it (see isIdenticalRecord()); any other call by a usable block with
    // its id and input.
    const malformed = toolCall.hasMalformedArguments();
    const input = malformed ? null : sentInput(toolCall);
    if (!malformed && input === null) continue;
    const found = unclaimed.findIndex(({ at: place, sent, usable }) => (malformed
      ? !usable && isIdenticalRecord(stored[place]!, toolCall)
      : usable && sent.id === toolCall.id && sent.name === toolCall.name && sameInput(sent.input, toolCall)));
    if (found !== -1) held.set(at, unclaimed.splice(found, 1)[0]!.at);
  }
  const heldBlocks = new Set(held.values());

  // Content holding no call, in stored order, by the block it is.
  const unheld: { at: number; content: UnheldContent }[] = [];
  for (const [at, block] of stored.entries()) {
    if (heldBlocks.has(at)) continue;
    if (block.type === 'tool_use') {
      // The call the block states, as stored: a result found for it must not contradict it.
      const states = new ToolCall('', typeof block.name === 'string' ? block.name : '', ToolCall.storableArguments(block.input));
      unheld.push({ at, content: { ids: [String(block.id)], key: String(block.id), at, states } });
    } else if (isServerToolUse(block) && typeof block.id === 'string' && block.id !== '') {
      unheld.push({ at, content: { ids: [block.id], key: null, at } });
    }
  }

  return {
    conflict: conflictOf(stored.flatMap((block, at) => (block.type === 'tool_use' && !heldBlocks.has(at) ? [block] : [])), message.toolCalls),
    // A held block's id is its call's id: nothing else to send for it.
    held: new Map([...held.keys()].map((at): [number, readonly string[]] => [at, []])),
    heldAt: held,
    unheld: unheld.map(({ content }) => content),
    rewrite: (wires, renamed) => {
      const blocks: JsonValue[] = [...stored];
      const withKey = (block: JsonObject, key: string, value: JsonValue): JsonObject => {
        const copy: JsonObject = {};
        for (const [name, inner] of Object.entries(block)) {
          // Defined, not assigned: a key named `__proto__` stays a key.
          Object.defineProperty(copy, name, { value: name === key ? value : inner, enumerable: true, writable: true, configurable: true });
        }
        return copy;
      };
      for (const [at, index] of held) blocks[index] = withKey(stored[index]!, 'id', wires[at]!.id);
      // A server tool result follows the nearest server tool use before it with its id.
      const servers = new Map<string, string>();
      const byBlock = new Map(unheld.map(({ at }, position) => [at, renamed[position]!]));
      for (const [index, block] of stored.entries()) {
        const ids = byBlock.get(index);
        if (ids !== undefined) {
          const sent = ids.get(String(block.id)) ?? String(block.id);
          if (isServerToolUse(block)) servers.set(String(block.id), sent);
          if (sent !== block.id) blocks[index] = withKey(block, 'id', sent);
        } else if (isServerToolResult(block) && typeof block.tool_use_id === 'string') {
          const sent = servers.get(block.tool_use_id);
          if (sent !== undefined && sent !== block.tool_use_id) blocks[index] = withKey(block, 'tool_use_id', sent);
        }
      }

      return { ...message.additionalContent, content_blocks: blocks };
    },
  };
}

/** A server tool use: a type ending in `_tool_use` other than the client `tool_use`. */
function isServerToolUse(block: JsonObject): boolean {
  return typeof block.type === 'string' && block.type !== 'tool_use' && block.type.endsWith('_tool_use');
}

/** A server tool result: a type ending in `_tool_result` other than the client `tool_result`. */
function isServerToolResult(block: JsonObject): boolean {
  return typeof block.type === 'string' && block.type !== 'tool_result' && block.type.endsWith('_tool_result');
}

/**
 * A call's input as its tool_use is sent: none for arguments that cannot be
 * sent (they go as {} once answered, and are refused otherwise, later), and
 * null when they are refused outright.
 */
function sentInput(toolCall: ToolCall): JsonObject | null {
  try {
    return toolCall.hasMalformedArguments() ? {} : toolCall[requestArguments]();
  } catch {
    return null;
  }
}

/**
 * Whether a stored tool_use block whose input could not be used is the
 * provider's own record of `toolCall`, a call whose arguments could not be
 * used: its id, its tool name and its raw input are the call's own, the
 * same string or the same JSON text. Nothing else ties such a call to a
 * stored block, a {} placeholder included.
 */
function isIdenticalRecord(block: JsonObject, toolCall: ToolCall): boolean {
  return block.id === toolCall.id && block.name === toolCall.name && sameRawText(block.input, toolCall.arguments);
}

/**
 * Whether stored tool_use blocks holding no call restate a call of their
 * message under its id without being it (see StoredWireIds.conflict): `name`
 * when no call with the block's id has its name, else `arguments` when none
 * of those with its name has its input. Where the block's input or such a
 * call's arguments cannot be used, the arguments are not compared and the
 * block is left to the malformed-argument checks.
 */
function conflictOf(blocks: readonly JsonObject[], toolCalls: readonly ToolCall[]): 'name' | 'arguments' | null {
  let found: 'arguments' | null = null;
  for (const block of blocks) {
    const sharing = toolCalls.filter((call) => call.id === block.id);
    if (sharing.length === 0) continue;
    if (sharing.some((call) => call.hasMalformedArguments()) || new ToolCall('', '', ToolCall.storableArguments(block.input)).hasMalformedArguments()) continue;
    const named = sharing.filter((call) => call.name === block.name);
    if (named.length === 0) return 'name';
    if (!named.some((call) => sameInput(block.input, call))) found = 'arguments';
  }
  return found;
}

/** The ids the stored tool_use blocks of every assistant message claim, as given. */
function claimedIds(messages: readonly Message[]): Set<string> {
  const claimed = new Set<string>();
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    const blocks = message.additionalContent.content_blocks;
    if (!Array.isArray(blocks)) continue;
    for (const block of blocks) if (isJsonObject(block) && block.type === 'tool_use' && typeof block.id === 'string') claimed.add(block.id);
  }
  return claimed;
}

/** Whether two raw argument values are the same text: the same string, or objects whose JSON text is the same. */
function sameRawText(stored: unknown, given: unknown): boolean {
  if (typeof stored === 'string' || typeof given === 'string') return stored === given;
  try {
    const text = JSON.stringify(stored);
    return text !== undefined && text === JSON.stringify(given);
  } catch {
    return false;
  }
}

/**
 * A call's arguments as the object Anthropic takes. Arguments whose text
 * holds an integer a decoded value cannot carry exactly would go out as
 * another number, so the call is refused instead.
 *
 * @throws PrismError code `unsafe_integer`
 */
function anthropicInput(toolCall: ToolCall): JsonObject {
  if (toolCall[changesANumber]()) throw PrismError.unsafeInteger(toolCall.name);

  return toolCall[requestArguments]();
}

/**
 * Whether a stored tool_use input is this call's arguments, by their
 * canonical key (see canonicalKey()). Input that cannot be encoded, and
 * arguments that cannot be used, never match.
 */
function sameInput(stored: JsonValue | undefined, call: ToolCall): boolean {
  const own = call.hasMalformedArguments() ? canonicalKey({}) : call.argumentsKey();
  try {
    return stored !== undefined && own !== null && canonicalKey(stored) === own;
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
    const stability = prompt.cacheStability();
    if (stability === CacheStability.Volatile) break;
    if (stability === CacheStability.Stable) derived = prompt;
  }
  if (derived !== null && cacheControlOf(derived) !== null) derived = null;

  if (derived === null && !prompts.some((prompt) => cacheControlOf(prompt) !== null)) {
    return { system: prompts.map((prompt) => prompt.content).join('\n\n'), origins };
  }

  const system = prompts.map((prompt) => {
    if (prompt === derived) {
      const block: JsonObject = { type: 'text', text: prompt.content, cache_control: hintCacheControl(prompt.cacheTtl()) };
      origins.set(block, 'derived');
      return block;
    }
    const control = cacheControlOf(prompt);
    return control === null ? { type: 'text', text: prompt.content } : { type: 'text', text: prompt.content, cache_control: control };
  });

  return { system, origins };
}

function mapAssistantMessage(
  message: AssistantMessage,
  items: JsonObject[],
  sources: readonly ToolCall[],
  standIns: Map<JsonObject, ToolCall>,
  originals: readonly ToolCall[],
  claimed: ReadonlySet<string>,
): void {
  // The call each of the message's calls stands for, as given (before an
  // answered call's unusable arguments were replaced by none).
  const standIn = (block: JsonObject, at: number): void => {
    const source = sources[at];
    if (source !== undefined && source.hasMalformedArguments()) standIns.set(block, source);
  };
  const replay = message.additionalContent.content_blocks;
  if (Array.isArray(replay)) {
    // A stored tool_use input that could not be sent as written (one a call's
    // arguments would refuse) is replayed as {}, the same replay every other
    // path sends for an answered call with unusable arguments, and is sent
    // only if the request built answers it.
    const stored = replayContentBlocks(replay);
    refuseAmbiguousStoredContent(stored);
    refuseRoleKeys(stored);
    // Stored tool_use blocks whose input could not be used, each with the
    // block as stored: such a block holds only the call it is the identical
    // record of.
    const unusable = new Map<JsonValue, JsonObject>();
    const content: JsonValue[] = stored.map(withoutOwnMark).map((block) => {
      const sent = replayableToolUse(block);
      if (sent !== block && isJsonObject(sent) && isJsonObject(block)) {
        standIns.set(sent, new ToolCall('', typeof block.name === 'string' ? block.name : '', ToolCall.storableArguments(block.input)));
        unusable.set(sent, block);
      }
      // Made from the stored turn: its tool output's line is written once per
      // turn, however often the turn is sent.
      if (isJsonObject(sent)) replayedFrom(sent, message);
      return sent;
    });
    // The blocks are replayed as stored, but they need not hold the turn's
    // tool calls: parse-response stores them without tool_use, and blocks
    // ahead of a fallback block are not replayed. Every call not already a
    // replayed tool_use is appended after the stored blocks, so the next
    // tool_result has its tool_use.
    // A replayed tool_use holds a call only when it IS that call: the same id,
    // the same name and the same canonical input, so a stored block
    // never stands in for a different call. Each block holds one call at
    // most. A block that shares an id with a call but is not that call holds
    // nothing: the call is appended, under a wire id of its own (see
    // withWireIds()). Arguments that cannot be used are no arguments: a call
    // whose arguments could not be used is held only by the provider's
    // identical record of it (its id, its tool name and the very same raw
    // input; see isIdenticalRecord()), and a block whose input could not be
    // used holds no other call. An appended call whose arguments cannot be
    // used is refused when a stored block anywhere in the request claims its
    // id (no record of it vouches for it; nor can a stored list holding a
    // value that is not an object, see
    // refuseUnreadableStoredContentBesideUnusableCalls()); otherwise it is
    // sent with {}, as
    // with no stored content, and only once answered (see
    // refuseUnansweredStandIns()).
    const unclaimed = content.filter(isJsonObject).filter((entry) => entry.type === 'tool_use');
    for (const [at, toolCall] of message.toolCalls.entries()) {
      const input = toolCall[requestArguments]();
      const source = sources[at];
      const malformed = source?.hasMalformedArguments() === true;
      const found = unclaimed.findIndex((block) => {
        const record = unusable.get(block);
        if (malformed || record !== undefined) return malformed && record !== undefined && isIdenticalRecord(record, source!);
        return block.id === toolCall.id && block.name === toolCall.name && sameInput(block.input, toolCall);
      });
      if (found !== -1) { standIn(unclaimed.splice(found, 1)[0]!, at); continue; }
      if (source !== undefined && source.hasMalformedArguments() && claimed.has(originals[at]?.id ?? source.id)) {
        // Reading the arguments throws the precise refusal.
        source.parsedArguments();
        throw PrismError.malformedToolCallArguments(source.name);
      }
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
  // has no signature, so without both it is left out (G-57).
  if (Array.isArray(message.additionalContent.thinking_blocks)) {
    // Replayed as stored, so only what may be there: thinking and
    // redacted_thinking blocks. Anything else (a tool_use, a tool_result)
    // would reach the provider without any check.
    const thinking = message.additionalContent.thinking_blocks;
    if (!thinking.every((block) => isJsonObject(block) && (block.type === 'thinking' || block.type === 'redacted_thinking'))) throw PrismError.unreplayableStoredContent();
    refuseAmbiguousStoredContent(thinking.filter(isJsonObject));
    refuseRoleKeys(thinking.filter(isJsonObject));
    // One at a time: spreading stored blocks (any number) into one call throws past ~150k.
    for (const block of thinking) content.push(withoutOwnMark(block));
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
      input: anthropicInput(toolCall),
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

/**
 * A replayed block without the `cache_control` it was stored with. A replayed
 * reply is the provider's content: its own marks never carry the host's
 * caching intent, so they go before the caller's `cacheType` is placed. ONLY
 * that key goes; every other field, a thinking block's signature among them,
 * stays as stored, key order included, as Anthropic refuses altered thinking.
 *
 * A block that answers a call (see answersACall()) keeps
 * it here: its own mark is tool output, stripped and reported with the rest.
 */
function withoutOwnMark<T extends JsonValue>(block: T): T {
  if (!isJsonObject(block) || !Object.prototype.hasOwnProperty.call(block, 'cache_control')) return block;
  if (answersACall(block)) return block;
  const copy: JsonObject = {};
  for (const [key, value] of Object.entries(block)) {
    // Defined, not assigned: a key named `__proto__` stays a key.
    if (key !== 'cache_control') Object.defineProperty(copy, key, { value, enumerable: true, writable: true, configurable: true });
  }

  return copy as T;
}
