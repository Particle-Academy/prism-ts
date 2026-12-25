import { withApprovedCallsAnswered } from '../value-objects/messages/approved-without-result.js';
import { withoutEmptyCalls } from '../value-objects/messages/empty-calls.js';
import type { Message } from '../value-objects/messages/index.js';

const WAY_OUT = 'This conversation holds a tool call without a result. Store a result for it, or remove the call, then send again.';

/**
 * A provider's refusal, with what the app can do about it when the provider
 * answered 400 and a call that was sent has no result. Names no id and no
 * tool. Providers do not all say which part of a request they refused, so
 * this says what is there, not that it is the reason.
 */
export function withWayOut(failure: string, status: number, messages: readonly Message[]): string {
  if (status !== 400 || !holdsAnOpenCall(withApprovedCallsAnswered(withoutEmptyCalls(messages)))) return failure;

  return `${failure}${/[.!?]$/.test(failure) ? '' : '.'} ${WAY_OUT}`;
}

/** Whether a call has no result, by its id or its result id. One id may be used by several calls: each needs a result of its own. */
function holdsAnOpenCall(messages: readonly Message[]): boolean {
  const results = messages.flatMap((message) => (message.type === 'tool_result' ? message.toolResults : []));
  const byResultId = new Set(results.map((result) => result.toolCallResultId));
  const left = new Map<string, number>();
  for (const { toolCallId } of results) left.set(toolCallId, (left.get(toolCallId) ?? 0) + 1);

  return messages.some((message) => message.type === 'assistant' && message.toolCalls.some((call) => {
    if (call.resultId !== null && byResultId.has(call.resultId)) return false;
    const count = left.get(call.id) ?? 0;
    left.set(call.id, count - 1);

    return count < 1;
  }));
}
