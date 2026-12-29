import { AssistantMessage } from './assistant-message.js';
import type { Message } from './index.js';
import { withOptionsOf } from './message-options.js';
import type { ToolCall } from '../tool-call.js';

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
 * the call on the wire, whatever it says, the call is sent with no
 * arguments. A call no result answers is left alone, so that mapping it still
 * fails with `malformed_tool_call_arguments`.
 *
 * A result answers a call the way the provider will pair them: it belongs to
 * the NEAREST assistant message before it holding a call with the id it
 * names, and answers that call only when it is the one call there with that
 * id. Several calls there sharing the id cannot be told apart on the wire, so
 * it answers none. An empty id is compared like any other (see
 * refuseInvalidToolCallIds()).
 */
export function replayableMessages(messages: readonly Message[]): Message[] {
  const replayable = [...messages];
  const answered = new Set<ToolCall>();

  // Per id, the one call of the nearest assistant message so far that holds
  // it, or null when that message holds several. One pass: a provider chooses
  // how many calls a turn makes.
  const nearest = new Map<string, ToolCall | null>();

  for (const message of messages) {
    if (message.type === 'assistant') {
      const own = new Map<string, ToolCall | null>();
      for (const call of message.toolCalls) own.set(call.id, own.has(call.id) ? null : call);
      for (const [id, call] of own) nearest.set(id, call);
    } else if (message.type === 'tool_result') {
      for (const { toolCallId } of message.toolResults) {
        const call = nearest.get(toolCallId) ?? null;
        if (call !== null) answered.add(call);
      }
    }
  }

  if (answered.size === 0) return replayable;

  for (const [index, message] of replayable.entries()) {
    if (message.type !== 'assistant') continue;

    const toolCalls = message.toolCalls.map((call) => (answered.has(call) ? call.withoutMalformedArguments() : call));

    if (toolCalls.some((call, position) => call !== message.toolCalls[position])) {
      replayable[index] = withOptionsOf(message, new AssistantMessage(message.content, toolCalls, message.additionalContent, message.toolApprovalRequests));
    }
  }

  return replayable;
}
