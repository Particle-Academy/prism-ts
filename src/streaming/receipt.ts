import { PrismError } from '../errors.js';
import { ErrorEvent, ToolCallEvent } from './events.js';
import type { StreamEvent } from './events.js';

/**
 * A provider's stream with each received tool call checked before it is
 * handed on: a call repeating an id an earlier call of the response used (the
 * model's call id: on Responses the call_id, elsewhere the id), or whose
 * arguments hold an integer they cannot carry exactly, is never emitted.
 * The stream then ends with the refusal as an ErrorEvent (not recoverable).
 * Events already emitted, an earlier call's included, stay emitted.
 */
const RECEIPT_REFUSALS: ReadonlySet<string> = new Set(['malformed_tool_call_arguments', 'unreplayable_stored_content']);

export async function* checkedAtReceipt(events: AsyncGenerator<StreamEvent>): AsyncGenerator<StreamEvent> {
  const seen = new Set<string>();
  for await (const event of events) {
    if (event instanceof ToolCallEvent) {
      const refusal = refusalOf(event, seen);
      if (refusal !== null) {
        yield new ErrorEvent(refusal.code, refusal.message, undefined, undefined, false);
        return;
      }
    }
    yield event;
    // A provider's stream refusing a call it received (its parts disagree)
    // ends there too.
    if (event instanceof ErrorEvent && event.recoverable === false && RECEIPT_REFUSALS.has(event.code)) return;
  }
}

function refusalOf(event: ToolCallEvent, seen: Set<string>): PrismError | null {
  const call = event.toolCall;
  const id = call.resultId ?? call.id;
  if (seen.has(id)) return PrismError.duplicateToolCallId();
  seen.add(id);
  try {
    call.parsedArguments();
  } catch (error) {
    if (error instanceof PrismError && error.code === 'unsafe_integer') return error;
  }

  return null;
}
