import type { StreamFailureUsage } from '../value-objects/stream-failure-usage.js';
import type { ToolCall } from '../value-objects/tool-call.js';
import { ErrorEvent } from '../streaming/events.js';
import { PrismError } from '../errors.js';

/**
 * Refuses received calls when one holds a whole number that is not as the
 * model wrote it: no tool may run on another number.
 *
 * @throws PrismError code `unsafe_integer`
 */
export function refuseChangedNumbers(calls: readonly ToolCall[]): void {
  const changed = calls.find((call) => call.changedANumber());
  if (changed !== undefined) throw PrismError.unsafeInteger(changed.name);
}

/** The event a stream reports instead, with no call, or null when every number is as written. */
export function changedNumberEvent(calls: readonly ToolCall[], failureUsage: StreamFailureUsage | null): ErrorEvent | null {
  const changed = calls.find((call) => call.changedANumber());
  if (changed === undefined) return null;
  const error = PrismError.unsafeInteger(changed.name);

  return new ErrorEvent(error.code, error.message, undefined, undefined, false, failureUsage);
}
