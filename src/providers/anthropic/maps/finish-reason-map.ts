import type { JsonObject } from '../../../json.js';
import { FinishReason } from '../../../enums.js';
import { givesNoReason } from '../../../internal/cut-off-arguments.js';
import { readString } from '../../../internal/filters.js';

/**
 * Map Anthropic's `stop_reason` onto the shared enum.
 *
 * `end_turn` and `stop_sequence` both mean the model chose to stop, so both
 * collapse to Stop — the distinction is about HOW it stopped, which the raw
 * payload still carries for anyone who needs it.
 *
 * An unrecognised reason becomes Unknown rather than Stop. Guessing Stop would
 * present a truncated or refused generation as a complete one.
 */
export function mapFinishReason(data: JsonObject): FinishReason {
  switch (readString(data.stop_reason, '')) {
    case 'end_turn':
    case 'stop_sequence':
      return FinishReason.Stop;
    case 'tool_use':
      return FinishReason.ToolCalls;
    case 'max_tokens':
      return FinishReason.Length;
    case 'pause_turn':
      return FinishReason.Pause;
    case 'refusal':
      return FinishReason.Refusal;
    default:
      return FinishReason.Unknown;
  }
}

/**
 * Whether a stop reason says the message is complete, so that a last call with
 * empty input takes none. One that gives no reason counts as complete
 * (givesNoReason()). Every other reason, one not known here included,
 * says the message may have been cut off.
 */
export function isCompleteStop(reason: unknown): boolean {
  return givesNoReason(reason) || reason === 'end_turn' || reason === 'stop_sequence' || reason === 'tool_use';
}
