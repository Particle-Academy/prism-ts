import { isJsonObject, type JsonObject } from '../../json.js';
import type { ToolCall } from '../tool-call.js';
import { ToolResult } from '../tool-result.js';
import { callsOf, resultsOf } from './empty-calls.js';
import type { Message } from './index.js';
import { withOptionsOf } from './message-options.js';
import { isEmptyId } from './tool-call-ids.js';
import { ToolResultMessage } from './tool-result-message.js';

/** What an approved call without a stored result is sent with. Never stored. */
export const NO_STORED_RESULT = 'Tool call has no stored result, it may have run';

/**
 * The conversation as it is sent: an approved call that has no result, with a
 * later turn behind the approval, gets one that says so. Otherwise the call
 * would go out with no result at all.
 *
 * Only a call whose stored approval request (`approval_id`, `tool_call_id`)
 * has a stored answer with `approved: true` and none that is anything else. A
 * yes counts only when every request with its `approval_id` names one and the
 * same call: otherwise it could be for another call. A no counts for all of
 * them, and for a call of an earlier turn too: not for one of a later turn,
 * because some servers use a finished id again.
 * Every other call goes out as it is stored: one whose arguments cannot be
 * read, and one whose id another call has too. This runs no tool and is no
 * permission to run one. The messages given are not changed.
 */
export function withApprovedCallsAnswered(messages: readonly Message[]): readonly Message[] {
  const answers = approvalAnswers(messages);
  if (answers.size === 0) return messages;
  /** The ids of the calls each approval id was asked for. */
  const asked = new Map<unknown, Set<unknown>>();
  const calls = new Map<string, number>();
  const answeredAt = new Map<string | null, number>();
  let lastTurn = -1;
  for (const [index, message] of messages.entries()) {
    if (message.type === 'assistant') for (const { approval_id: id, tool_call_id: callId } of objectsOf(message.toolApprovalRequests)) asked.set(id, (asked.get(id) ?? new Set()).add(callId));
    for (const call of callsOf(message)) for (const id of idsOf(call)) calls.set(id, (calls.get(id) ?? 0) + 1);
    for (const result of resultsOf(message)) answeredAt.set(result.toolCallId, index).set(result.toolCallResultId, index);
    if (message.type === 'assistant' || message.type === 'user') lastTurn = index;
  }

  // The results made, by the message they go into or directly after.
  const into = new Map<number, ToolResult[]>();
  const after = new Map<number, ToolResult[]>();
  // The results that come next with only assistant turns between.
  let next = -1;
  // The calls a no was given for, in this turn or a later one.
  const denied = new Set<unknown>();
  for (let index = messages.length - 1; index >= 0; index -= 1) {
    const message = messages[index]!;
    if (message.type !== 'assistant') { next = message.type === 'tool_result' ? index : -1; continue; }
    const allowed = new Set<unknown>();
    for (const { approval_id: id, tool_call_id: callId } of objectsOf(message.toolApprovalRequests)) {
      const answer = answers.get(id);
      if (answer?.yes === false) denied.add(callId);
      else if (answer !== undefined && asked.get(id)?.size === 1 && answer.at > index && answer.at < lastTurn) allowed.add(callId);
    }
    const made = callsOf(message).filter((call) => allowed.has(call.id) && !isEmptyId(call.id) && idsOf(call).every((id) => !denied.has(id) && calls.get(id) === 1 && !answeredAt.has(id)) && !call.hasMalformedArguments()).map((call) => new ToolResult(call.id, call.name, {}, NO_STORED_RESULT, call.resultId));
    if (made.length === 0) continue;
    // Beside the results of the same turn's other calls, or directly after the turn.
    const beside = next !== -1 && callsOf(message).some((call) => answeredAt.get(call.id) === next);
    if (!beside) { after.set(index, made); continue; }
    const own = into.get(next) ?? [];
    for (const result of made) own.push(result);
    into.set(next, own);
  }

  return messages.flatMap((message, index): Message[] => {
    const own = into.get(index);
    const made = after.get(index);
    const sent = own !== undefined && message.type === 'tool_result' ? withOptionsOf(message, new ToolResultMessage([...message.toolResults, ...own], message.toolApprovalResponses)) : message;

    return made === undefined ? [sent] : [sent, new ToolResultMessage(made)];
  });
}

/** Approval records are carried as the app stored them: what is no list of objects says nothing. */
const objectsOf = (records: unknown): readonly JsonObject[] => (Array.isArray(records) ? records.filter(isJsonObject) : []);

const idsOf = (call: ToolCall): readonly string[] => [...new Set([call.id, call.resultId ?? call.id])];

/** Per approval id: whether every answer stored for it is a yes, and where the last one stands. */
function approvalAnswers(messages: readonly Message[]): ReadonlyMap<unknown, { yes: boolean; at: number }> {
  const answers = new Map<unknown, { yes: boolean; at: number }>();
  for (const [at, message] of messages.entries()) {
    if (message.type !== 'tool_result') continue;
    for (const { approval_id: id, approved } of objectsOf(message.toolApprovalResponses)) {
      if (typeof id === 'string' && id !== '') answers.set(id, { yes: approved === true && answers.get(id)?.yes !== false, at });
    }
  }

  return answers;
}
