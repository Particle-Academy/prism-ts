import { isJsonObject, type JsonObject, type JsonValue } from '../json.js';
import { listAt, readArray } from './filters.js';
import { chatMessageHidesAField, respells } from './hidden-fields.js';

const isThere = (value: JsonValue | undefined): boolean => value !== undefined && value !== null;

/** Whether a piece of a call can be read: its index is a whole number from 0 that is exact, its id a text and its function an object, where they are there. */
const isReadable = ({ index, id, function: fn }: JsonObject): boolean => (!isThere(index) || (Number.isSafeInteger(index) && Number(index) >= 0))
  && (!isThere(id) || typeof id === 'string') && (!isThere(fn) || isJsonObject(fn));

/**
 * What is read of one chunk of a chat-format stream: the choice with index 0,
 * or without an index, and its delta. A choice with another whole number is
 * another reply's. Null when the chunk may hold a piece of a call that cannot
 * be read: the stream then fails, because the call would reach the app
 * without that piece.
 */
export function readChunk(chunk: JsonObject): { choice: JsonObject | null; delta: JsonObject } | null {
  const choices = listAt(chunk.choices);
  if (choices === null || respells(chunk, ['choices']) || !choices.every(isJsonObject)) return null;
  if (choices.some((choice) => respells(choice, ['index']) || (isThere(choice.index) && !Number.isInteger(choice.index)))) return null;
  const [choice, another] = choices.filter(({ index }) => !isThere(index) || index === 0);
  if (another !== undefined) return null;
  if (choice === undefined) return { choice: null, delta: {} };
  if (respells(choice, ['delta'])) return null;
  // Some servers write an empty object as an empty list.
  const delta = !isThere(choice.delta) || (Array.isArray(choice.delta) && choice.delta.length === 0) ? {} : choice.delta;
  if (!isJsonObject(delta) || chatMessageHidesAField(delta)) return null;
  if (!readArray(delta.tool_calls).filter(isJsonObject).every(isReadable)) return null;

  return { choice, delta };
}
