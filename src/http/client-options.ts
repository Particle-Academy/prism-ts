import { PrismError } from '../errors.js';
import { timeoutSeconds } from './deadline.js';

/**
 * Per-request client options have a deliberately narrow contract: `timeout`
 * and `read_timeout` (finite, non-negative seconds) and `signal` (an
 * AbortSignal, for caller cancellation). They cannot replace a guarded
 * destination, headers, redirect policy or cap. Any other key, a key that is
 * a symbol, options that are not a plain object, or a signal that is not an
 * AbortSignal, is refused before anything is sent.
 *
 * The values are read once and copied, so what was checked is what is used.
 *
 * @throws PrismError code `unsupported_client_option`
 * @throws RangeError when a timeout is not finite non-negative seconds
 */
export function checkedClientOptions(options: unknown): Readonly<Record<string, unknown>> {
  if (options === null || typeof options !== 'object' || Array.isArray(options)) throw PrismError.unsupportedClientOption();
  const prototype: unknown = Object.getPrototypeOf(options);
  if (prototype !== Object.prototype && prototype !== null) throw PrismError.unsupportedClientOption();

  const checked: Record<string, unknown> = {};
  for (const key of Reflect.ownKeys(options)) {
    if (key !== 'timeout' && key !== 'read_timeout' && key !== 'signal') throw PrismError.unsupportedClientOption();
    // An option set to undefined, or a null signal, counts as not given.
    const value = (options as Record<string, unknown>)[key];
    if (value !== undefined && !(key === 'signal' && value === null)) checked[key] = value;
  }
  if ('signal' in checked && !(checked.signal instanceof AbortSignal)) throw PrismError.unsupportedClientOption();
  if ('timeout' in checked) timeoutSeconds(checked.timeout);
  if ('read_timeout' in checked) timeoutSeconds(checked.read_timeout);

  return Object.freeze(checked);
}
