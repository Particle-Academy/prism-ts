import { AssistantMessage } from './assistant-message.js';
import type { Message } from './index.js';
import type { ToolCall } from '../tool-call.js';
import type { ToolResult } from '../tool-result.js';

/**
 * The conversation as a provider that pairs a result with its call BY ID
 * ALONE can be sent it: Anthropic (`tool_use.id` / `tool_result.tool_use_id`),
 * Mistral and OpenAI Chat Completions (`tool_calls[].id` / `tool_call_id`).
 * None of them carries a result id on the wire, so a result id never decides
 * anything here. OpenAI Responses pairs on `call_id` and decides for itself,
 * from the request it builds.
 *
 * A tool call whose arguments could not be parsed cannot go back as written,
 * and a provider requires the call beside its result. Once a result answers
 * the call on the wire, the error is on record and the call is sent with no
 * arguments. A call no result answers is left alone, so that mapping it still
 * fails with `malformed_tool_call_arguments`.
 *
 * A result answers a call the way the provider will pair them: it belongs to
 * the NEAREST assistant message before it holding a call with the id it
 * names, and answers that call only when it is the one call there with that
 * id. Several calls there sharing the id cannot be told apart on the wire, so
 * it answers none. Ids that repeat across turns (a server numbering each
 * turn's calls from `call_0`, or omitting ids) still pair turn by turn.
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
      replayable[index] = message.carryOptionsTo(new AssistantMessage(message.content, toolCalls, message.additionalContent, message.toolApprovalRequests));
    }
  }

  return replayable;
}

/** The one call `result` (at `position`) answers on an id-keyed wire, or null when it answers none. */
function answeredCall(messages: readonly Message[], position: number, result: ToolResult): ToolCall | null {
  for (let index = position - 1; index >= 0; index -= 1) {
    const message = messages[index];
    if (message?.type !== 'assistant') continue;
    const named = message.toolCalls.filter((call) => call.id === result.toolCallId);
    if (named.length === 0) continue;

    return named.length === 1 ? named[0]! : null;
  }

  return null;
}
