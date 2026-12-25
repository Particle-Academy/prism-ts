import type { Message } from '../../../value-objects/messages/index.js';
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
 * order, never past an assistant message, and only when it is the one result
 * for the one call with its id in the conversation. Any other result stays
 * where it is, for the pairing checks to judge. The messages given are not
 * changed.
 */
export function withResultsBesideTheirCalls(messages: readonly Message[]): readonly Message[] {
  const calls = count(messages.flatMap((message) => (message.type === 'assistant' ? message.toolCalls.map((call) => call.id) : [])));
  const results = count(messages.flatMap((message) => (message.type === 'tool_result' ? message.toolResults.map((result) => result.toolCallId) : [])));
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
      asked = new Set(message.toolCalls.map((call) => call.id));
    } else if (message.type === 'tool_result' && after.length === 0) {
      placed.push(message);
    } else if (message.type === 'tool_result') {
      const moves = message.toolResults.map(({ toolCallId: id }) => asked.has(id) && calls.get(id) === 1 && results.get(id) === 1);
      const moved = message.toolResults.filter((_result, at) => moves[at]);
      if (moved.length === 0) {
        after.push(message);
        continue;
      }
      placed.push(new ToolResultMessage(moved));
      if (moved.length < message.toolResults.length) after.push(new ToolResultMessage(message.toolResults.filter((_result, at) => !moves[at]), message.toolApprovalResponses));
    } else {
      after.push(message);
    }
  }
  close();

  return placed;
}
