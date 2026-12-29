import { isJsonObject } from '../../json.js';
import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';
import { AssistantMessage } from './assistant-message.js';
import type { Message } from './index.js';
import { withOptionsOf } from './message-options.js';
import { ToolResultMessage } from './tool-result-message.js';

const isNone = (value: unknown): boolean => value === undefined || value === null || value === '';

/**
 * The calls a stored message holds. A stored message may be anything: what is
 * no list holds no calls, and an entry that is no object is skipped. This
 * refuses nothing; whether the message can be sent is decided where it is mapped.
 */
export const callsOf = (message: Message): readonly ToolCall[] => (isJsonObject(message) && message.type === 'assistant' && Array.isArray(message.toolCalls) ? message.toolCalls.filter((call): boolean => isJsonObject(call)) : []);
/** The results a stored message holds, read as callsOf() reads calls. */
export const resultsOf = (message: Message): readonly ToolResult[] => (isJsonObject(message) && message.type === 'tool_result' && Array.isArray(message.toolResults) ? message.toolResults.filter((result): boolean => isJsonObject(result)) : []);

/** The ids of a call or a result: its id, where a missing one is an empty one, and its result id when it has one. */
const idsOf = (id: unknown, resultId: unknown): unknown[] => (isNone(resultId) ? [id ?? ''] : [id ?? '', resultId]);
const idsOfCall = (call: ToolCall): unknown[] => idsOf(call.id, call.resultId);
const idsOfResult = (result: ToolResult): unknown[] => idsOf(result.toolCallId, result.toolCallResultId);

/** Whether a stored call names no tool and holds no arguments, whatever its id. Arguments that cannot be read are arguments. */
function saysNothing({ name, arguments: args }: { name: unknown; arguments: unknown }): boolean {
  return isNone(name) && (isNone(args) || args === '{}' || (isJsonObject(args) && Object.keys(args).length === 0));
}

/**
 * The conversation as it is sent, without stored calls that have no name and
 * no arguments, and without their results. A call that shares an id with another call, or
 * with a result that names a tool, stays; and when a result would be left
 * without its call, nothing is left out. The messages given are not changed.
 * With `dropEmptyTurns` a turn that held nothing else is left out, for a wire
 * that would send it empty.
 */
export function withoutEmptyCalls(messages: readonly Message[], dropEmptyTurns = false): readonly Message[] {
  const calls = messages.flatMap(callsOf);
  const results = messages.flatMap(resultsOf);
  const taken = new Set([...calls.filter((call) => !saysNothing(call)).flatMap(idsOfCall), ...results.filter((result) => !isNone(result.toolName)).flatMap(idsOfResult)]);
  const goes = (call: ToolCall): boolean => saysNothing(call) && !idsOfCall(call).some((id) => taken.has(id));
  const gone = new Set(calls.filter(goes).flatMap(idsOfCall));
  // No id of a call that goes is taken, so neither is any id of a result that goes with it.
  const goesToo = (result: ToolResult): boolean => isNone(result.toolName) && idsOfResult(result).every((id) => gone.has(id));
  if (gone.size === 0 || results.some((result) => !goesToo(result) && idsOfResult(result).some((id) => gone.has(id)))) return messages;

  return messages.flatMap((message): Message[] => {
    if (callsOf(message).some(goes) && message.type === 'assistant') {
      const kept = message.toolCalls.filter((call) => !isJsonObject(call) || !goes(call));
      return dropEmptyTurns && kept.length === 0 && message.content === '' ? [] : [withOptionsOf(message, new AssistantMessage(message.content, kept, message.additionalContent, message.toolApprovalRequests))];
    }
    if (resultsOf(message).some(goesToo) && message.type === 'tool_result') {
      const kept = message.toolResults.filter((result) => !isJsonObject(result) || !goesToo(result));
      return kept.length === 0 ? [] : [withOptionsOf(message, new ToolResultMessage(kept, message.toolApprovalResponses))];
    }
    return [message];
  });
}
