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
 *   `JSON.stringify` would drop or rewrite without complaint.
 */
export function canonicalJson(value: JsonValue): string {
  assertEncodable(value, '$');

  return JSON.stringify(value);
}

function assertEncodable(value: unknown, path: string): void {
  if (value === undefined || typeof value === 'function' || typeof value === 'symbol') {
    throw PrismError.canonicalJsonUnencodable(path, value);
  }

  if (Array.isArray(value)) {
    value.forEach((item, index) => {
      assertEncodable(item, `${path}[${index}]`);
    });

    return;
  }

  if (isJsonObject(value)) {
    // Object.entries walks own enumerable string keys in insertion order. The
    // one exception is array-index-like keys ("0", "1", …), which every JS
    // engine hoists to the front; no key in this port's payloads is one.
    for (const [key, item] of Object.entries(value)) {
      assertEncodable(item, `${path}.${key}`);
    }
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

/**
 * The canonical comparison key of a JSON value: two values with one key are
 * the same arguments, wherever they came from and however they were spelled.
 * Stable, and shared: every check that asks whether two sets of arguments
 * are the same reads this key (and nothing else does).
 *
 *   - Object keys are sorted by Unicode code point, so key order never matters.
 *   - A number written as an integer literal is that exact integer, at any
 *     size: 9007199254740993 and 9007199254740992 differ.
 *   - Any other number is the double it denotes; a whole double within
 *     ±2^53 inclusive is that integer (1.0 is 1, 1e2 is 100, -0 is 0), and
 *     any other double stays a fraction, unequal to every integer
 *     (9007199254740994.0 is not 9007199254740994).
 *   - A JavaScript number is a double, so the same rule applies to it: one
 *     past ±2^53 is never taken for an integer its digits might spell.
 *
 * A number with no finite value (a literal past the double range, NaN,
 * Infinity) has no key: the key refuses it, and it equals nothing.
 *
 * Reading text keeps each number's literal (see canonicalKeyOfText()); a value
 * already decoded has lost it, which is why the text is read when there is one.
 *
 * @throws PrismError code `canonical_json_unencodable` for a value with no key
 */
export function canonicalKey(value: unknown): string {
  return keyOf(value);
}

/**
 * The canonical comparison key of JSON text (see canonicalKey()), reading each
 * number from its literal, or null when the text is not JSON.
 *
 * @throws PrismError code `canonical_json_unencodable` for a value with no key
 */
export function canonicalKeyOfText(text: string): string | null {
  let decoded: unknown;
  try {
    decoded = JSON.parse(text, (_key, value: unknown, context?: { source?: string }) => (
      typeof value === 'number' && typeof context?.source === 'string' ? new NumberLiteral(context.source) : value
    ));
  } catch {
    return null;
  }

  return keyOf(decoded);
}

/** A number as written in JSON text. */
class NumberLiteral {
  constructor(readonly source: string) {}
}

const TWO_TO_THE_53 = 2 ** 53;

function keyOf(value: unknown): string {
  if (value instanceof NumberLiteral) {
    return /^-?(?:0|[1-9][0-9]*)$/.test(value.source) ? `i${BigInt(value.source).toString()}` : numberKey(Number(value.source));
  }
  if (typeof value === 'number') return numberKey(value);
  if (typeof value === 'string') return JSON.stringify(value);
  if (value === null || value === true || value === false) return String(value);
  if (Array.isArray(value)) return `[${value.map(keyOf).join(',')}]`;
  if (typeof value === 'object') {
    const names = Object.keys(value).sort(byCodePoint);
    return `{${names.map((name) => `${JSON.stringify(name)}:${keyOf((value as Record<string, unknown>)[name])}`).join(',')}}`;
  }

  // undefined, a function, a symbol or a bigint is no JSON value.
  throw PrismError.canonicalJsonUnencodable('$', value);
}

function numberKey(number: number): string {
  // A literal too large for a double (1e400), or no number at all, has no
  // value to compare: it equals nothing, so it has no key.
  if (!Number.isFinite(number)) throw PrismError.canonicalJsonUnencodable('$', number);
  if (Number.isInteger(number) && Math.abs(number) <= TWO_TO_THE_53) return `i${BigInt(number).toString()}`;

  return `f${String(number)}`;
}

/** Orders strings by Unicode code point (UTF-16 code units order astral characters differently). */
function byCodePoint(a: string, b: string): number {
  const left = Array.from(a);
  const right = Array.from(b);
  for (let at = 0; at < Math.min(left.length, right.length); at += 1) {
    const difference = left[at]!.codePointAt(0)! - right[at]!.codePointAt(0)!;
    if (difference !== 0) return difference;
  }

  return left.length - right.length;
}

/**
 * JSON text encoded again by this package, each number written as its
 * literal in `text` and everything else as canonicalJson() writes it, or null
 * when the text is not JSON. The text is parsed first, so only a value the
 * parser accepted is written, and only by this encoder: no byte of `text` is
 * copied but a number literal the parser read as one.
 */
export function exactJson(text: string): string | null {
  let decoded: unknown;
  try {
    decoded = decodeWithLiterals(text);
  } catch {
    return null;
  }

  return encodeExact(decoded);
}

/**
 * Whether JSON text holds a number whose value is a whole number that its
 * double does not equal exactly, however it is spelled (9007199254740993,
 * 99999999999999999999, 9007199254740993.0, 9.007199254740993e15, 1.5e300):
 * read as a number, it would change. A value with a fraction (0.1) is not a
 * whole number, and is not judged. False when the text is not JSON.
 */
export function holdsInexactWholeNumber(text: string): boolean {
  let decoded: unknown;
  try {
    decoded = decodeWithLiterals(text);
  } catch {
    return false;
  }

  return someLiteral(decoded, (literal) => !wholeNumberIsExact(literal.source));
}

/** Whether a decoded value holds a whole number outside the safe integer range. */
export function holdsUnsafeInteger(value: unknown): boolean {
  if (typeof value === 'number') return Number.isInteger(value) && !Number.isSafeInteger(value);
  if (value === null || typeof value !== 'object') return false;

  return Object.values(value).some(holdsUnsafeInteger);
}

function decodeWithLiterals(text: string): unknown {
  return JSON.parse(text, (_key, value: unknown, context?: { source?: string }) => {
    if (typeof value !== 'number') return value;
    // Without the literal (an engine that does not pass it), the number is
    // only its double: kept as that, so a whole one past 2^53 is no integer.
    return typeof context?.source === 'string' ? new NumberLiteral(context.source) : value;
  });
}

function someLiteral(value: unknown, test: (literal: NumberLiteral) => boolean): boolean {
  if (value instanceof NumberLiteral) return test(value);
  if (value === null || typeof value !== 'object') return false;

  return Object.values(value).some((item) => someLiteral(item, test));
}

function encodeExact(value: unknown): string {
  if (value instanceof NumberLiteral) return value.source;
  if (Array.isArray(value)) return `[${value.map(encodeExact).join(',')}]`;
  if (value !== null && typeof value === 'object') {
    return `{${Object.entries(value).map(([key, item]) => `${JSON.stringify(key)}:${encodeExact(item)}`).join(',')}}`;
  }

  return JSON.stringify(value);
}

/**
 * Whether a JSON number literal whose value is a whole number is exactly its
 * double. A literal whose value has a fraction is not judged (true); one past
 * the double range is no value at all, and is judged elsewhere (true).
 */
function wholeNumberIsExact(source: string): boolean {
  const match = /^(-?)([0-9]+)(?:\.([0-9]+))?(?:[eE]([+-]?[0-9]+))?$/.exec(source);
  if (match === null) return true;
  const double = Number(source);
  // Past the double range (judged as unusable elsewhere), or no number.
  if (!Number.isFinite(double)) return true;
  const [, sign, whole, fraction = '', exponentText = '0'] = match;
  const digits = BigInt(whole! + fraction);
  if (digits === 0n) return true;
  const shift = Number(exponentText) - fraction.length;
  let exact: bigint;
  if (shift >= 0) {
    // Finite, so the value is below 2^1024 and the shift is bounded.
    exact = digits * 10n ** BigInt(shift);
  } else {
    // A whole value needs every digit past the point to be zero; past 400
    // places no finite literal of this length is whole unless it is zero.
    if (-shift > 1100) return true;
    const divisor = 10n ** BigInt(-shift);
    if (digits % divisor !== 0n) return true;
    exact = digits / divisor;
  }

  return BigInt(double) === (sign === '-' ? -exact : exact);
}
