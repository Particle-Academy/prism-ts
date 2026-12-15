import { AssistantMessage } from './assistant-message.js';
import type { Message } from './index.js';
import type { ToolCall } from '../tool-call.js';

/**
 * The conversation as a provider can be sent it.
 *
 * A tool call whose arguments could not be parsed cannot go back as written,
 * and a provider requires the call beside its result. Once a later message
 * answers the call, the error is on record and the call is sent with no
 * arguments. A call nobody answered is left alone, so that mapping it still
 * fails with `malformed_tool_call_arguments`.
 *
 * A result answers a call when it names the call's id and, when both carry a
 * result id, the result ids are equal: calls may share an id (an empty one,
 * above all), and an answer to one must never mark another answered. When
 * several calls share the id, only an equal result id answers one of them;
 * a call with no result id among them is never marked answered by it.
 */
export function replayableMessages(messages: readonly Message[]): Message[] {
  const replayable = [...messages];
  const answered: { toolCallId: string; resultId: string | null }[] = [];
  const callsWithId = new Map<string, number>();
  for (const message of replayable) {
    if (message.type !== 'assistant') continue;
    for (const call of message.toolCalls) callsWithId.set(call.id, (callsWithId.get(call.id) ?? 0) + 1);
  }
  const answers = (call: ToolCall): boolean => answered.some((result) => {
    if (result.toolCallId !== call.id) return false;
    if (result.resultId !== null && call.resultId !== null) return result.resultId === call.resultId;
    return callsWithId.get(call.id) === 1;
  });

  for (let index = replayable.length - 1; index >= 0; index -= 1) {
    const message = replayable[index];

    if (message?.type === 'tool_result') {
      for (const result of message.toolResults) answered.push({ toolCallId: result.toolCallId, resultId: result.toolCallResultId });
      continue;
    }

    if (message?.type !== 'assistant' || answered.length === 0) continue;

    const toolCalls = message.toolCalls.map((call) => (answers(call) ? call.withoutMalformedArguments() : call));

    if (toolCalls.some((call, position) => call !== message.toolCalls[position])) {
      replayable[index] = new AssistantMessage(message.content, toolCalls, message.additionalContent, message.toolApprovalRequests);
    }
  }

  return replayable;
}
