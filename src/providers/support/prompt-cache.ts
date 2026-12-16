import type { JsonValue } from '../../json.js';
import { PrismError } from '../../errors.js';
import { isWellFormedId } from '../../value-objects/messages/tool-call-ids.js';

/** The retentions OpenAI takes for `prompt_cache_retention`. */
const RETENTIONS = ['in_memory', '24h'];

/** The longest `prompt_cache_key` the providers take, in characters. */
const MAX_KEY_LENGTH = 64;

interface CarriesProviderOptions {
  providerOptions(path: string): JsonValue | undefined;
}

/**
 * The request's `prompt_cache_key` provider option, checked before anything is
 * sent: a string of 1 to 64 characters (code points), well-formed Unicode.
 * Null when unset. OpenAI and Mistral route requests sharing the key to the
 * same cache; a key is a routing hint, never a secret, and should not be one.
 *
 * @throws PrismError code `invalid_provider_option`
 */
export function promptCacheKey(request: CarriesProviderOptions): string | null {
  const key = request.providerOptions('prompt_cache_key');
  if (key === undefined || key === null) return null;
  if (typeof key !== 'string' || !isWellFormedId(key) || key === '' || [...key].length > MAX_KEY_LENGTH) {
    throw PrismError.invalidProviderOption('prompt_cache_key', `a string of 1 to ${MAX_KEY_LENGTH} characters`);
  }

  return key;
}

/**
 * The request's `prompt_cache_retention` provider option (OpenAI), checked
 * before anything is sent: `in_memory` or `24h`. Null when unset.
 *
 * @throws PrismError code `invalid_provider_option`
 */
export function promptCacheRetention(request: CarriesProviderOptions): string | null {
  const retention = request.providerOptions('prompt_cache_retention');
  if (retention === undefined || retention === null) return null;
  if (typeof retention !== 'string' || !RETENTIONS.includes(retention)) {
    throw PrismError.invalidProviderOption('prompt_cache_retention', RETENTIONS.join(' or '));
  }

  return retention;
}
