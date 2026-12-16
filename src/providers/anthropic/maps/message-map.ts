import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, isJsonObject } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { replayContentBlocks } from '../replay.js';
import { replayableMessages } from '../../../value-objects/messages/replayable-messages.js';
import { refuseInvalidToolCallIds } from '../../../value-objects/messages/tool-call-ids.js';
import { refuseNonSystemPrompts, refuseReservedAttributes } from '../../../value-objects/messages/message-attributes.js';
import { ToolCall } from '../../../value-objects/tool-call.js';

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
 */
export function mapMessages(messages: readonly Message[]): JsonValue[] {
  refuseReservedAttributes(messages);
  refuseInvalidToolCallIds(messages);
  const items: JsonObject[] = [];
  const replayable = replayableMessages(messages);
  // The ids the tool results after each message name: what a stored tool_use
  // there is answered by on the wire, where a tool_result carries only its
  // tool_use_id. (Two tool_use blocks with one id are refused below, so the
  // nearest such block is the only one.)
  const answeredAfter: Set<string>[] = [];
  const named = new Set<string>();
  for (let index = replayable.length - 1; index >= 0; index -= 1) {
    answeredAfter[index] = new Set(named);
    const message = replayable[index];
    if (message?.type === 'tool_result') for (const result of message.toolResults) named.add(result.toolCallId);
  }

  // Every tool_use sent with input {} in place of input that could not be
  // sent, with the call (or stored input) it stands in for.
  const standIns = new Map<JsonObject, ToolCall>();

  for (const [index, message] of replayable.entries()) {
    switch (message.type) {
      case 'system':
        // Reaching here means a system message was passed as a MESSAGE rather
        // than a system prompt. Anthropic has no system role, and silently
        // demoting it to a user turn would change what the model was told.
        throw PrismError.unknownMessageType('a system message in the message list; pass it as a system prompt');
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
        mapAssistantMessage(message, items, answeredAfter[index] ?? new Set(), messages[index]?.type === 'assistant' ? messages[index].toolCalls : [], standIns);
        break;
      case 'tool_result':
        mapToolResultMessage(message, items);
        break;
      default:
        throw PrismError.unknownMessageType(describeMessage(message));
    }
  }

  refuseDuplicateIds(items);
  refuseUnansweredStandIns(items, standIns);

  return items;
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
function refuseUnansweredStandIns(items: readonly JsonObject[], standIns: ReadonlyMap<JsonObject, ToolCall>): void {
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
 * sent back as written, is replayed as {} only once a tool result answers it
 * on the wire (a later tool_result naming its id), as an answered call with
 * unusable arguments is; unanswered, it is refused, as such a call is.
 *
 * @throws PrismError code `invalid_tool_call_id`
 * @throws PrismError code `malformed_tool_call_arguments`
 */
function replayableToolUse(block: JsonObject, answered: ReadonlySet<string>): JsonObject {
  if (block.type !== 'tool_use') return block;
  // A replayed tool_use is answered under its id, so one whose id is not a
  // non-empty string could be neither sent nor paired as stored.
  if (typeof block.id !== 'string' || block.id === '') throw PrismError.invalidToolCallId();
  const stored = new ToolCall('', '', ToolCall.storableArguments(block.input));
  if (!stored.hasMalformedArguments()) return block;
  if (!answered.has(block.id)) throw PrismError.malformedToolCallArguments(typeof block.name === 'string' ? block.name : '');
  return { ...block, input: {} };
}

/** Whether a stored tool_use input is this call's input, canonically. Input that cannot be encoded never matches. */
function sameInput(stored: JsonValue | undefined, input: JsonObject): boolean {
  try {
    return stored !== undefined && canonicalJson(stored) === canonicalJson(input);
  } catch {
    return false;
  }
}

/**
 * The top-level `system` field, or null when there is nothing to say.
 *
 * Several system prompts join with a blank line between them. Anthropic accepts
 * an array of blocks here too, but a joined string is what the reference sends
 * and the bytes are the contract.
 */
export function mapSystem(systemPrompts: readonly SystemMessage[]): string | null {
  refuseNonSystemPrompts(systemPrompts);
  const parts = systemPrompts.map((prompt) => prompt.content).filter((content) => content !== '');

  return parts.length > 0 ? parts.join('\n\n') : null;
}

function mapAssistantMessage(
  message: AssistantMessage,
  items: JsonObject[],
  answered: ReadonlySet<string>,
  sources: readonly ToolCall[],
  standIns: Map<JsonObject, ToolCall>,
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
    // arguments would refuse) is replayed as {} once answered on the wire, the
    // same replay every other path sends for an answered call with unusable
    // arguments; unanswered, it is refused.
    const content: JsonValue[] = replayContentBlocks(replay).map((block) => {
      const sent = replayableToolUse(block, answered);
      if (sent !== block && isJsonObject(sent) && isJsonObject(block)) standIns.set(sent, new ToolCall('', typeof block.name === 'string' ? block.name : '', ToolCall.storableArguments(block.input)));
      return sent;
    });
    // The blocks are replayed as stored, but they need not hold the turn's
    // tool calls: parse-response stores them without tool_use, and blocks
    // ahead of a fallback block are not replayed. Every call not already a
    // replayed tool_use is appended after the stored blocks, so the next
    // tool_result has its tool_use (G-416).
    // A replayed tool_use holds a call only when it IS that call: the same id,
    // the same name and the same canonical input, so a stored block never
    // stands in for a different call. Each block holds one call at most. A
    // block that shares an id with a call but is not that call holds nothing:
    // the call is appended, and the duplicate check then decides whether the
    // request can be sent.
    const unclaimed = content.filter(isJsonObject).filter((entry) => entry.type === 'tool_use');
    for (const [at, toolCall] of message.toolCalls.entries()) {
      const input = toolCall.parsedArguments();
      const found = unclaimed.findIndex((block) => block.id === toolCall.id && block.name === toolCall.name && sameInput(block.input, input));
      if (found !== -1) { standIn(unclaimed.splice(found, 1)[0]!, at); continue; }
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
    content.push(...message.additionalContent.thinking_blocks);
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
function mapToolResultMessage(message: ToolResultMessage, items: JsonObject[]): void {
  const blocks: JsonValue[] = message.toolResults.map((toolResult) => ({
    type: 'tool_result',
    tool_use_id: toolResult.toolCallId,
    content: stringifyToolOutput(toolResult.result),
  }));

  if (blocks.length === 0) {
    return;
  }

  const previous = items[items.length - 1];

  if (previous !== undefined && previous.role === 'user' && Array.isArray(previous.content)) {
    previous.content = [...previous.content, ...blocks];

    return;
  }

  items.push({ role: 'user', content: blocks });
}

/** A tool's return value as text. Objects are canonicalised, not inspected. */
function stringifyToolOutput(result: ToolResultValue): string {
  return typeof result === 'string' ? result : canonicalJson(result as JsonValue);
}

function describeMessage(message: unknown): string {
  return isJsonObject(message) && typeof message.type === 'string' ? message.type : typeof message;
}
