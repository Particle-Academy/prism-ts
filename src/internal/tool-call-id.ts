import { getRandomValues } from 'node:crypto';
import { PrismError } from '../errors.js';

/** Crockford's base 32, as a ULID is written. */
const ALPHABET = '0123456789ABCDEFGHJKMNPQRSTVWXYZ';

let lastTime = -1;
const lastRandom = new Uint8Array(16);

/**
 * A ULID: 10 characters of the time in milliseconds, then 16 of randomness,
 * in Crockford's base 32. Within one millisecond the randomness of the last
 * one is incremented, so ids made in order sort in order.
 */
export function ulid(now: number = Date.now()): string {
  if (now === lastTime) {
    // Add one to the 80 random bits, held as sixteen 5-bit digits.
    let at = lastRandom.length - 1;
    while (at >= 0 && lastRandom[at] === 31) {
      lastRandom[at] = 0;
      at -= 1;
    }
    if (at >= 0) lastRandom[at]! += 1;
  } else {
    lastTime = now;
    getRandomValues(lastRandom);
    for (let at = 0; at < lastRandom.length; at += 1) lastRandom[at]! &= 31;
  }
  let time = '';
  let rest = Math.max(0, Math.floor(now));
  for (let at = 0; at < 10; at += 1) {
    time = ALPHABET[rest % 32]! + time;
    rest = Math.floor(rest / 32);
  }
  let random = '';
  for (const digit of lastRandom) random += ALPHABET[digit]!;

  return time + random;
}

/** An event id: `<prefix>_` and a ULID. */
export function eventId(prefix = 'evt'): string {
  return `${prefix}_${ulid()}`;
}

/** Whether `id` is nine characters of `[a-zA-Z0-9]`, the form Mistral's tool call ids take. */
export function isMistralToolCallId(id: string): boolean {
  if (id.length !== 9) return false;
  for (const char of id) {
    const code = char.charCodeAt(0);
    const digit = code >= 48 && code <= 57;
    const upper = code >= 65 && code <= 90;
    const lower = code >= 97 && code <= 122;
    if (!digit && !upper && !lower) return false;
  }

  return true;
}

/**
 * A tool call id read off a provider response: the provider's own when it
 * sent one, and otherwise a fresh one, `<provider>_` and a ULID (from
 * `fallback`, when given), which must satisfy `accepts`. It is random, never
 * derived from the call's place, and is kept like any provider id.
 *
 * @throws PrismError code `provider_response_error` when the id made does not
 *   satisfy `accepts`
 */
export function resolveToolCallId(
  id: string | null | undefined,
  provider: string,
  fallback?: () => string,
  accepts: (id: string) => boolean = (made) => made !== '',
): string {
  if (typeof id === 'string' && id !== '') return id;
  const made = fallback === undefined ? eventId(provider) : fallback();
  if (made === '' || !accepts(made)) throw PrismError.providerResponseError('The generated streaming tool-call ID does not match the declared format.');

  return made;
}

/** A Mistral tool call id: the provider's, or the last nine characters of a fresh event id. */
export function resolveMistralToolCallId(id: string | null | undefined): string {
  return resolveToolCallId(id, 'mistral', () => eventId('mistral').slice(-9), isMistralToolCallId);
}
