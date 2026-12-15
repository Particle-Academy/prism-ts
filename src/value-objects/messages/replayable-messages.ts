import { AssistantMessage } from './assistant-message.js';
import type { Message } from './index.js';
import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';

/**
 * The conversation as a provider can be sent it.
 *
 * A tool call whose arguments could not be parsed cannot go back as written,
 * and a provider requires the call beside its result. Once a later message
 * answers the call, the error is on record and the call is sent with no
 * arguments. A call nobody answered is left alone, so that mapping it still
 * fails with `malformed_tool_call_arguments`.
 *
 * Which call a result answers is decided per turn, so that an answer to one
 * call never marks another answered, and ids that repeat across turns (a
 * server that numbers each turn's calls from `call_0`, or omits ids) still
 * pair turn by turn:
 *
 *   - A result belongs to the NEAREST assistant message before it that holds
 *     a call with the id it names; with a result id, the nearest one holding
 *     a call with that id and that result id is preferred.
 *   - In that message, it answers the one call whose id and result id equal
 *     its own; failing that, the only call with its id, when their result ids
 *     do not disagree (one of them has none, or they are equal).
 *   - Otherwise it is ambiguous (several calls there share the id and no
 *     result id tells them apart) and answers nothing.
 *
 * Each result answers at most one call.
 */
export function replayableMessages(messages: readonly Message[]): Message[] {
  const replayable = [...messages];
  const answered = new Set<ToolCall>();

  for (const [position, message] of messages.entries()) {
    if (message.type !== 'tool_result') continue;
    for (const result of message.toolResults) {
      const call = answeredCall(messages, position, result);
      if (call !== null) answered.add(call);
    }
  }

  if (answered.size === 0) return replayable;

  for (const [index, message] of replayable.entries()) {
    if (message.type !== 'assistant') continue;

    const toolCalls = message.toolCalls.map((call) => (answered.has(call) ? call.withoutMalformedArguments() : call));

    if (toolCalls.some((call, position) => call !== message.toolCalls[position])) {
      replayable[index] = new AssistantMessage(message.content, toolCalls, message.additionalContent, message.toolApprovalRequests);
    }
  }

  return replayable;
}

/** The one call `result` (at `position`) answers, or null when it answers none. */
function answeredCall(messages: readonly Message[], position: number, result: ToolResult): ToolCall | null {
  const rid = result.toolCallResultId;
  let owner: AssistantMessage | null = null;

  for (let index = position - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.type !== 'assistant') continue;
    const named = message.toolCalls.filter((call) => call.id === result.toolCallId);
    if (named.length === 0) continue;
    if (rid !== null && named.some((call) => call.resultId === rid)) { owner = message; break; }
    owner ??= message;
    if (rid === null) break;
  }

  if (owner === null) return null;

  const named = owner.toolCalls.filter((call) => call.id === result.toolCallId);
  const exact = rid === null ? [] : named.filter((call) => call.resultId === rid);
  if (exact.length === 1) return exact[0]!;
  if (exact.length > 1) return null;

  const only = named[0];
  if (named.length !== 1 || only === undefined) return null;

  return rid === null || only.resultId === null ? only : null;
}
