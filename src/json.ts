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
 *   `JSON.stringify` would drop or rewrite without complaint.
 */
export function canonicalJson(value: JsonValue): string {
  assertEncodable(value);

  return JSON.stringify(value);
}

/**
 * How deep a JSON value may nest, lists and objects each counting one level.
 * No payload or stored provider content comes near it; past it, encoding and
 * the checks that walk a value would cost stack, so such a value is refused
 * with a code (canonicalJson(), readOnce()).
 */
export const MAX_JSON_DEPTH = 1000;

/**
 * Walked without recursion, one frame per open list or object, each member
 * read by its index: depth costs no stack, and width costs nothing per
 * member. A refusal's path is built from the open frames only when refusing.
 *
 * @throws PrismError code `canonical_json_unencodable`
 */
export function assertEncodable(value: unknown): void {
  interface Frame { container: object; keys: readonly string[] | null; length: number; next: number; depth: number; parent: Frame | null; key: string | number }
  const unencodable = (item: unknown): boolean => item === undefined || typeof item === 'function' || typeof item === 'symbol';
  const step = (key: string | number): string => (typeof key === 'number' ? `[${key}]` : `.${key}`);
  const pathOf = (frame: Frame, key: string | number): string => {
    const parts: string[] = [step(key)];
    for (let at: Frame = frame; at.parent !== null; at = at.parent) parts.push(step(at.key));
    return `$${parts.reverse().join('')}`;
  };
  const open = (item: unknown, depth: number, parent: Frame | null, key: string | number): Frame | null => {
    const list = Array.isArray(item);
    if (!list && !isJsonObject(item)) return null;
    if (depth >= MAX_JSON_DEPTH) throw PrismError.canonicalJsonTooDeep(MAX_JSON_DEPTH);
    // Object.keys walks own enumerable string keys in insertion order. The
    // one exception is array-index-like keys ("0", "1", ...), which every JS
    // engine hoists to the front; no key in this port's payloads is one.
    const keys = list ? null : Object.keys(item as JsonObject);
    return { container: item as object, keys, length: keys === null ? (item as unknown[]).length : keys.length, next: 0, depth, parent, key };
  };

  if (unencodable(value)) throw PrismError.canonicalJsonUnencodable('$', value);
  let frame = open(value, 0, null, '');
  while (frame !== null) {
    if (frame.next >= frame.length) {
      frame = frame.parent;
      continue;
    }
    const at = frame.next;
    frame.next += 1;
    const key: string | number = frame.keys === null ? at : frame.keys[at]!;
    // A hole in a list reads as undefined, which JSON.stringify would rewrite.
    const item: unknown = frame.keys === null ? (frame.container as unknown[])[at] : (frame.container as Record<string, unknown>)[key];
    if (unencodable(item)) throw PrismError.canonicalJsonUnencodable(pathOf(frame, key), item);
    frame = open(item, frame.depth + 1, frame, key) ?? frame;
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
 * Whether JSON text names one key twice in an object, at any depth, keys
 * compared once their escapes are decoded. Such text reads one way to a
 * parser that keeps the first value and another to one that keeps the last.
 * Text that is not JSON has no repeated key here; it is judged elsewhere.
 * Scanned without recursion, so depth costs no stack.
 */
export function hasRepeatedKey(text: string): boolean {
  try {
    JSON.parse(text);
  } catch {
    return false;
  }
  // The text is valid JSON, so a scan only needs the structure: each open
  // object's keys so far, and whether the next string in it is a key.
  const open: (Set<string> | null)[] = [];
  let expectKey = false;
  for (let at = 0; at < text.length; at++) {
    const char = text[at]!;
    if (char === '"') {
      const start = at++;
      while (text[at] !== '"') at += text[at] === '\\' ? 2 : 1;
      const top = open[open.length - 1];
      if (expectKey && top instanceof Set) {
        const key = JSON.parse(text.slice(start, at + 1)) as string;
        if (top.has(key)) return true;
        top.add(key);
        expectKey = false;
      }
    } else if (char === '{') {
      open.push(new Set());
      expectKey = true;
    } else if (char === '[') {
      open.push(null);
    } else if (char === '}' || char === ']') {
      open.pop();
    } else if (char === ',') {
      expectKey = open[open.length - 1] instanceof Set;
    }
  }
  return false;
}

/**
 * Stored provider content read once, as plain data: a fresh copy built from
 * one read of each own data property. Every check and every copy made after
 * this reads that one reading, so a value that could read differently later
 * (a proxy, an accessor, a value that is not plain data, a value that holds
 * itself) is refused here, before any check reads it, and nothing is sent.
 * Walked without recursion, so depth costs no stack; a value merely shared is
 * copied where it appears.
 *
 * @throws PrismError code `unreplayable_stored_content`
 */
export function readOnce(value: JsonValue): JsonValue {
  interface Node { source: object; copy: JsonObject | JsonValue[]; depth: number }
  const nodes: Node[] = [];
  const onPath = new Set<object>();
  const read = (raw: unknown, depth: number): { value: JsonValue; node: number | null } => {
    if (raw === undefined || typeof raw === 'function' || typeof raw === 'symbol' || typeof raw === 'bigint') throw PrismError.unreplayableStoredContent();
    if (typeof raw === 'number' && !Number.isFinite(raw)) throw PrismError.unreplayableStoredContent();
    if (typeof raw !== 'object' || raw === null) return { value: raw as JsonValue, node: null };
    if (types.isProxy(raw) || onPath.has(raw)) throw PrismError.unreplayableStoredContent();
    const prototype: unknown = Object.getPrototypeOf(raw);
    const list = Array.isArray(raw);
    const plain = list ? prototype === Array.prototype : prototype === Object.prototype || prototype === null;
    if (!plain || typeof (raw as { toJSON?: unknown }).toJSON === 'function') throw PrismError.unreplayableStoredContent();
    // Deeper than any provider writes: refused before any check walks it.
    if (depth >= MAX_JSON_DEPTH) throw PrismError.unreplayableStoredContent();
    const copy: JsonObject | JsonValue[] = list ? [] : {};
    nodes.push({ source: raw, copy, depth });
    return { value: copy, node: nodes.length - 1 };
  };
  const top = read(value, 0);
  if (top.node === null) return top.value;
  // Depth first, each object on the path while its members are read, so a
  // value that holds itself is seen.
  const stack: { node: number; exit: boolean }[] = [{ node: top.node, exit: false }];
  while (stack.length > 0) {
    const { node: at, exit } = stack.pop()!;
    const { source, copy, depth } = nodes[at]!;
    if (exit) {
      onPath.delete(source);
      continue;
    }
    onPath.add(source);
    stack.push({ node: at, exit: true });
    const list = Array.isArray(source);
    // An index loop for a list, so a long one costs no list of its keys.
    const keys = list ? null : Object.keys(source);
    const count = list ? source.length : keys!.length;
    const children: number[] = [];
    for (let position = 0; position < count; position++) {
      const key: string | number = list ? position : keys![position]!;
      const descriptor = Object.getOwnPropertyDescriptor(source, key);
      if (descriptor === undefined || !('value' in descriptor)) throw PrismError.unreplayableStoredContent();
      const member = read(descriptor.value, depth + 1);
      if (Array.isArray(copy)) copy.push(member.value);
      else Object.defineProperty(copy, key, { value: member.value, writable: true, enumerable: true, configurable: true });
      if (member.node !== null) children.push(member.node);
    }
    for (let index = children.length - 1; index >= 0; index--) stack.push({ node: children[index]!, exit: false });
  }
  return top.value;
}

/** A stored provider list read once (readOnce()), or undefined when the field holds no list. */
export function storedList(value: unknown): JsonValue[] | undefined {
  if (!Array.isArray(value)) return undefined;
  return readOnce(value as JsonValue) as JsonValue[];
}

/**
 * Whether two JSON values are the same value: equal once each is encoded with
 * the keys of every object in sorted order, so key order never decides it.
 * List order does. Either value failing canonicalJson() throws, as it would.
 */
export function sameJsonValue(left: JsonValue, right: JsonValue): boolean {
  // Checked once each, not again at every level.
  canonicalJson(left);
  canonicalJson(right);

  return sortedJson(left) === sortedJson(right);
}

/** A JSON value as text with the keys of every object in sorted order: equal texts are the same value. */
export function sortedJson(value: JsonValue): string {
  return canonicalJson(sortedKeys(value));
}

function sortedKeys(value: JsonValue): JsonValue {
  if (Array.isArray(value)) return value.map(sortedKeys);
  if (isJsonObject(value)) {
    // Object.fromEntries defines each key as an own data property, `__proto__` included.
    return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortedKeys(value[key]!)]));
  }
  return value;
}

/**
 * Whether two JSON texts are the same value with every number compared by
 * its exact decimal value, as written (so `1.0`, `1e0` and `1` are one value,
 * and two integers past double precision are two). Keys compare in any order.
 * Null when either text is not JSON, or when the runtime does not expose the
 * text of a number to a JSON.parse reviver: there is then no exact value to
 * compare.
 */
export function sameExactJson(left: string, right: string): boolean | null {
  const a = exactJson(left);
  const b = exactJson(right);
  if (a === null || b === null) return null;
  return sameJsonValue(a, b);
}

/** A JSON text's value with every number and string as marked text, the number as its exact decimal; null as sameExactJson() says. */
export function exactJson(text: string): JsonValue | null {
  let unavailable = false;
  let parsed: JsonValue;
  try {
    parsed = JSON.parse(text, (_key: string, value: unknown, context?: { source?: string }) => {
      if (typeof value === 'number') {
        if (typeof context?.source !== 'string') { unavailable = true; return value; }
        return `n:${exactDecimal(context.source)}`;
      }
      return typeof value === 'string' ? `s:${value}` : value;
    }) as JsonValue;
  } catch {
    return null;
  }
  return unavailable ? null : parsed;
}

/** A JSON number token as one exact decimal: its significant digits and power of ten. */
export function exactDecimal(token: string): string {
  const match = /^(-?)(\d+)(?:\.(\d+))?(?:[eE]([+-]?\d+))?$/.exec(token);
  if (match === null) return `?${token}`;
  const [, sign, whole, fraction = '', power = '0'] = match;
  let digits = (whole! + fraction).replace(/^0+/, '');
  if (digits === '') return '0';
  let exponent = BigInt(power!) - BigInt(fraction.length);
  // Counted from the end: a search for them would scan every run of zeros.
  let trailing = 0;
  while (digits[digits.length - 1 - trailing] === '0') trailing += 1;
  digits = digits.slice(0, digits.length - trailing);
  exponent += BigInt(trailing);
  return `${sign}${digits}e${exponent}`;
}
