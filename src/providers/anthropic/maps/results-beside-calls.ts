import { callsOf, resultsOf } from '../../../value-objects/messages/empty-calls.js';
import type { Message } from '../../../value-objects/messages/index.js';
import { withOptionsOf } from '../../../value-objects/messages/message-options.js';
import { ToolResultMessage } from '../../../value-objects/messages/tool-result-message.js';

/** How many of `ids` are each id. */
function count(ids: readonly string[]): ReadonlyMap<string, number> {
  const counts = new Map<string, number>();
  for (const id of ids) counts.set(id, (counts.get(id) ?? 0) + 1);

  return counts;
}

/**
 * The conversation with each result that comes after a user message put
 * directly after the calls of its turn, before that user message: Anthropic
 * reads a tool result only there.
 *
 * A result moves only across user messages, which keep their content and
 * order, never past an assistant or a system message, and only when it is the one result
 * for the one call with its id in the conversation. Any other result stays
 * where it is, for the pairing checks to judge. The messages given are not
 * changed.
 */
export function withResultsBesideTheirCalls(messages: readonly Message[]): readonly Message[] {
  const calls = count(messages.flatMap(callsOf).map((call) => call.id));
  const results = count(messages.flatMap(resultsOf).map((result) => result.toolCallId));
  const placed: Message[] = [];
  // The calls of the last assistant message, and what came after its own results.
  let asked: ReadonlySet<string> = new Set();
  let after: Message[] = [];
  const close = (): void => {
    for (const message of after) placed.push(message);
    after = [];
  };

  for (const message of messages) {
    if (message.type === 'assistant') {
      close();
      placed.push(message);
      asked = new Set(callsOf(message).map((call) => call.id));
    } else if (message.type === 'tool_result' && after.length === 0) {
      placed.push(message);
    } else if (message.type === 'tool_result') {
      const moved = resultsOf(message).filter(({ toolCallId: id }) => asked.has(id) && calls.get(id) === 1 && results.get(id) === 1);
      if (moved.length === 0) {
        after.push(message);
        continue;
      }
      placed.push(withOptionsOf(message, new ToolResultMessage(moved)));
      const went = new Set(moved);
      if (moved.length < message.toolResults.length) after.push(withOptionsOf(message, new ToolResultMessage(message.toolResults.filter((result) => !went.has(result)), message.toolApprovalResponses)));
    } else if (message.type === 'system') {
      // Not a user message: no later result moves across it.
      close();
      placed.push(message);
      asked = new Set();
    } else {
      after.push(message);
    }
  }
  close();

  return placed;
}
