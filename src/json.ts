/**
 * Canonical JSON — the ONE serialization used both for the HTTP request body
 * and for conformance comparison.
 *
 * Canonical form:
 *   - UTF-8, no insignificant whitespace
 *   - forward slashes NOT escaped
 *   - non-ASCII NOT escaped
 *   - object keys in insertion order, never sorted
 *
 * `JSON.stringify` already satisfies all four when called with no replacer and
 * no space argument, so the encoder is deliberately thin. What it adds is a
 * guard: `JSON.stringify` SILENTLY DROPS object properties whose value is
 * `undefined` and silently rewrites `undefined` array elements to `null`. In
 * this port `null` and absent are different — `max_output_tokens` is emitted as
 * an explicit `null` when unset — so a stray `undefined` is a bug, not a
 * shorthand for "omit this". The encoder refuses to encode one.
 */

import { types } from 'node:util';
import { PrismError } from './errors.js';

export type JsonPrimitive = string | number | boolean | null;
export type JsonValue = JsonPrimitive | JsonValue[] | JsonObject;

export interface JsonObject {
  [key: string]: JsonValue;
}

export function isJsonObject(value: unknown): value is JsonObject {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/**
 * Encode a value to its canonical JSON string.
 *
 * @throws PrismError code `canonical_json_unencodable` when the value contains
 *   `undefined`, a function or a symbol anywhere inside it — every one of which
 *   `JSON.stringify` would drop or rewrite without complaint — or any object
 *   that is not plain data: an object whose prototype is neither
 *   `Object.prototype` nor `null`, an array whose prototype is not
 *   `Array.prototype`, an object with an accessor (getter or setter)
 *   property, or anything with a `toJSON` method, own or inherited. Such a
 *   value can encode as something other than the own data every check before
 *   the encoder reads, so it is refused rather than sent.
 */
export function canonicalJson(value: JsonValue): string {
  assertEncodable(value, '$');

  return JSON.stringify(value);
}

function assertEncodable(value: unknown, path: string): void {
  if (value === undefined || typeof value === 'function' || typeof value === 'symbol') {
    throw PrismError.canonicalJsonUnencodable(path, value);
  }

  if (typeof value !== 'object' || value === null) return;

  // A proxy can answer the encoder differently from every check before it,
  // whatever its prototype and descriptors report.
  if (types.isProxy(value)) throw PrismError.canonicalJsonUnencodable(path, value);

  const prototype: unknown = Object.getPrototypeOf(value);
  const list = Array.isArray(value);
  const plain = list ? prototype === Array.prototype : prototype === Object.prototype || prototype === null;
  if (!plain || typeof (value as { toJSON?: unknown }).toJSON === 'function') {
    throw PrismError.canonicalJsonUnencodable(path, value);
  }

  // One descriptor at a time: an accessor can answer the encoder differently
  // from the checks before it, and a hole would be written as null.
  if (list) {
    for (let index = 0; index < value.length; index++) {
      const descriptor = Object.getOwnPropertyDescriptor(value, index);
      if (descriptor === undefined || !('value' in descriptor)) throw PrismError.canonicalJsonUnencodable(`${path}[${index}]`, undefined);
      assertEncodable(descriptor.value, `${path}[${index}]`);
    }

    return;
  }

  // Object.keys walks own enumerable string keys in insertion order, the keys
  // the encoder writes. The one exception is array-index-like keys ("0", "1",
  // …), which every JS engine hoists to the front; no key in this port's
  // payloads is one.
  for (const key of Object.keys(value)) {
    const descriptor = Object.getOwnPropertyDescriptor(value, key);
    if (descriptor === undefined || !('value' in descriptor)) throw PrismError.canonicalJsonUnencodable(`${path}.${key}`, undefined);
    assertEncodable(descriptor.value, `${path}.${key}`);
  }
}

/**
 * Read a dotted path out of a JSON object.
 *
 * Used only for provider options, where the reference reaches for Laravel's
 * `data_get`. This is deliberately NOT a `data_get` clone: no wildcards, no
 * `{first}` / `{last}`, no collection support. Missing paths return `undefined`.
 */
export function getByPath(source: JsonObject, path: string): JsonValue | undefined {
  let current: JsonValue | undefined = source;

  for (const segment of path.split('.')) {
    if (Array.isArray(current)) {
      const index = Number.parseInt(segment, 10);
      current = Number.isInteger(index) ? current[index] : undefined;

      continue;
    }

    if (!isJsonObject(current)) {
      return undefined;
    }

    current = current[segment];
  }

  return current;
}
