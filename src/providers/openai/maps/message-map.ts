import type { JsonObject, JsonValue } from '../../../json.js';
import { canonicalJson, isJsonObject } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import type { AssistantMessage, Message, SystemMessage, ToolResultMessage } from '../../../value-objects/messages/index.js';
import type { ToolCall } from '../../../value-objects/tool-call.js';
import type { ToolResult, ToolResultValue } from '../../../value-objects/tool-result.js';
import { mapDocument, mapImage } from './media-map.js';
import { replayableItems } from '../replay.js';
import { replayableMessages } from '../../../value-objects/messages/replayable-messages.js';
import { ToolCall as ToolCallValue } from '../../../value-objects/tool-call.js';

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
 */
export function mapMessages(
  messages: readonly Message[],
  systemPrompts: readonly SystemMessage[] = [],
): JsonValue[] {
  const items: JsonValue[] = [];

  for (const message of [...systemPrompts, ...replayableMessages(messages)]) {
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
        mapAssistantMessage(message, items);
        break;
      case 'tool_result':
        mapToolResultMessage(message, items);
        break;
      default:
        throw PrismError.unknownMessageType(describeMessage(message));
    }
  }

  refuseDuplicateCallIds(items);

  return items;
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
  for (const type of ['function_call', 'function_call_output']) {
    const seen = new Set<JsonValue | undefined>();
    for (const item of items) {
      if (!isJsonObject(item) || item.type !== type) continue;
      if (seen.has(item.call_id)) throw PrismError.duplicateToolCallId();
      seen.add(item.call_id);
    }
  }
}

/**
 * Whether a replayed function_call is this call: the same name and the same
 * canonical arguments. Arguments that cannot be read never match. The call's
 * own arguments are read as the mapper sends them, so an unanswered call with
 * unusable arguments still fails with `malformed_tool_call_arguments`.
 */
function isSameCall(item: JsonObject, toolCall: ToolCall): boolean {
  if (item.name !== toolCall.name) return false;
  const expected = canonicalJson(toolCall.parsedArguments());
  try {
    if (typeof item.arguments !== 'string') return false;
    return canonicalJson(new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).parsedArguments()) === expected;
  } catch {
    return false;
  }
}

function mapAssistantMessage(message: AssistantMessage, items: JsonValue[]): void {
  const replay = message.additionalContent.output_items;
  if (Array.isArray(replay) && replay.length > 0) {
    // The same replay every other path sends for unusable arguments.
    const replayed = replayableItems(replay).map((item) => (
      item.type === 'function_call'
        ? { ...item, arguments: new ToolCallValue('', '', ToolCallValue.storableArguments(item.arguments)).replayableArgumentsText() }
        : item
    ));
    items.push(...replayed);
    // The items are replayed as stored, but they need not hold every call of
    // the turn. Each call not among them goes after them, so every
    // function_call_output that follows has its function_call (G-416).
    // A stored function_call holds a call only when it IS that call: the same
    // name and the same canonical arguments (as replayed), so a stored item
    // never stands in for a different call. Among those, a call with a result
    // id is held by the item whose call_id is that result id, and never by the
    // item id. A call with no result id (OpenAI stream and Chat Completions
    // calls) is held, among the items no call with a result id holds, first
    // by one whose call_id is the call's id (the stream builds the id from
    // call_id), and failing that by one whose id is the call's id. Each pass
    // runs over every call before the next starts, and each stored item holds
    // one call at most. A stored item that shares an id with a call but is not
    // that call holds nothing: the call is appended, and the duplicate check
    // below then decides whether the request can be sent.
    const unclaimed = replayed.filter((item) => item.type === 'function_call');
    const held = new Set<number>();
    const claim = (at: number, toolCall: ToolCall, matches: (item: (typeof unclaimed)[number]) => boolean): void => {
      const found = unclaimed.findIndex((item) => matches(item) && isSameCall(item, toolCall));
      if (found === -1) return;
      unclaimed.splice(found, 1);
      held.add(at);
    };
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId !== null) claim(at, toolCall, (item) => item.call_id === toolCall.resultId); });
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null) claim(at, toolCall, (item) => item.call_id === toolCall.id); });
    message.toolCalls.forEach((toolCall, at) => { if (toolCall.resultId === null && !held.has(at)) claim(at, toolCall, (item) => item.id === toolCall.id); });
    for (const [at, toolCall] of message.toolCalls.entries()) {
      if (held.has(at)) continue;
      items.push({
        id: toolCall.id,
        call_id: callIdOf(toolCall),
        type: 'function_call',
        name: toolCall.name,
        arguments: canonicalJson(toolCall.parsedArguments()),
      });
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
        items.push({
          id: toolCall.id,
          call_id: callIdOf(toolCall),
          type: 'function_call',
          name: toolCall.name,
          arguments: canonicalJson(toolCall.parsedArguments()),
        });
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

function mapToolResultMessage(message: ToolResultMessage, items: JsonValue[]): void {
  for (const toolResult of message.toolResults) {
    items.push({
      type: 'function_call_output',
      call_id: resultCallIdOf(toolResult),
      output: stringifyToolOutput(toolResult.result),
    });
  }
}

/**
 * The call_id a function_call is sent with: the call's result id, or, when it
 * has none (OpenAI stream and Chat Completions calls), its own id (G-432).
 * resultCallIdOf() falls back the same way, so a call and its result pair
 * whether or not a result id exists. The PHP reference sends null here.
 */
function callIdOf(toolCall: ToolCall): string {
  return toolCall.resultId ?? toolCall.id;
}

/** The call_id a function_call_output is sent with; see callIdOf(). */
function resultCallIdOf(toolResult: ToolResult): string {
  return toolResult.toolCallResultId ?? toolResult.toolCallId;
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
