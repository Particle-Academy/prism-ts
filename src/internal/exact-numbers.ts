import type { JsonValue } from '../json.js';
import { exactDecimal, sameJsonValue } from '../json.js';

/** The first whole number after which a number may be another one than was written. */
const FIRST_UNSAFE = 2 ** 53;

/** Whether text can hold a number that large: one of 16 digits, or with an exponent. */
const MAY_BE_LARGE = /\d[\d.]{15}|\d[eE]/;

/**
 * Whether a JSON number token is a whole number JavaScript does not hold and
 * write back exactly. Compared by value: `1e20` and its digits are one number.
 */
function changesOnRead(token: string): boolean {
  const written = exactDecimal(token);
  // A negative power of ten is left only where the number has decimals.
  if (written === '0' || written.includes('e-')) return false;
  const value = Number(token);
  if (Math.abs(value) < FIRST_UNSAFE) return false;

  return !Number.isFinite(value) || exactDecimal(BigInt(value).toString()) !== written || exactDecimal(String(value)) !== written;
}

/** Whether JSON text holds a whole number that changes on reading. Only number tokens outside strings are read. */
export function textChangesANumber(text: string): boolean {
  if (!MAY_BE_LARGE.test(text)) return false;
  let inString = false;
  for (let at = 0; at < text.length; at += 1) {
    const char = text[at]!;
    if (inString) {
      if (char === '\\') at += 1;
      else if (char === '"') inString = false;
      continue;
    }
    if (char === '"') { inString = true; continue; }
    if (char !== '-' && (char < '0' || char > '9')) continue;
    let end = at + 1;
    while (end < text.length && /[0-9.eE+-]/.test(text[end]!)) end += 1;
    if (changesOnRead(text.slice(at, end))) return true;
    at = end - 1;
  }

  return false;
}

/** The lists and objects readJson() found a large whole number in, and whether all of them are as written. */
const readAsWritten = new WeakMap<object, boolean>();

/** `JSON.parse`, which also remembers where large whole numbers are as they were written (valueChangedANumber()). */
export function readJson(text: string): unknown {
  const read: unknown = JSON.parse(text);
  if (!valueChangedANumber(read as JsonValue)) return read;

  return JSON.parse(text, function (this: object, _key: string, value: unknown, context?: { source?: string }) {
    if (typeof value === 'number' && Math.abs(value) >= FIRST_UNSAFE) {
      const asWritten = typeof context?.source === 'string' && !changesOnRead(context.source);
      readAsWritten.set(this, asWritten && readAsWritten.get(this) !== false);
    }

    return value;
  });
}

/** A reply's body, read again from its text when it holds a large number and the text holds the same value. */
export function replyBody(response: { body: unknown; rawBody: string }): unknown {
  if (!valueChangedANumber(response.body as JsonValue)) return response.body;
  try {
    const read = readJson(response.rawBody);

    return sameJsonValue(read as JsonValue, response.body as JsonValue) ? read : response.body;
  } catch {
    return response.body;
  }
}

/**
 * Whether a received value holds a large whole number that is not known to be
 * as it was written. Walked without recursion, so depth costs no stack.
 */
export function valueChangedANumber(value: JsonValue): boolean {
  const open: JsonValue[] = [value];
  while (open.length > 0) {
    const item = open.pop()!;
    if (typeof item !== 'object' || item === null) continue;
    for (const key of Object.keys(item)) {
      const member = (item as Record<string, JsonValue>)[key]!;
      if (typeof member === 'number') {
        if (Number.isInteger(member) && Math.abs(member) >= FIRST_UNSAFE && readAsWritten.get(item) !== true) return true;
      } else if (typeof member === 'object') {
        open.push(member);
      }
    }
  }

  return false;
}
