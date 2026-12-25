import type { JsonObject } from '../json.js';
import { ToolCall } from '../value-objects/tool-call.js';
import { isEmptyId } from '../value-objects/messages/tool-call-ids.js';
import { readObject, readString } from './filters.js';

interface StreamedCall { readonly order: number; readonly index: number | null; id: string; name: string; args: string }
interface Piece { readonly index: number | null; readonly id: string; readonly name: string; readonly args: JsonObject[string] | undefined }

/**
 * The tool calls of a chat-format stream, joined from their pieces.
 *
 * A piece is joined to a call only when exactly one call can be meant: the
 * call its index names, or, with no index, the call whose id it carries. A
 * piece with neither, alone in its chunk, continues the last call, if the
 * last chunk was for that call alone. After a chunk that opened several calls,
 * such a piece could be for any of them, whatever its name or its place, until
 * a chunk opens one call. A piece for a call continues it only without an id or
 * with the call's own id. Anything else fails the stream: joining it would run
 * a call on the arguments of another.
 *
 * A new call also fails the stream when it could be an open one, sent again
 * with an index that one lacks, or without one it has, or, where neither has
 * an index, with an id that one lacks, or without one it has: it would run on
 * half of its arguments. Two different indexes are two calls.
 */
export class StreamedCalls {
  /** In the order they started. */
  readonly #calls: StreamedCall[] = [];

  /** The calls by their index, and the first call with each id. */
  readonly #byIndex = new Map<number, StreamedCall>();
  readonly #byId = new Map<string, StreamedCall>();

  /** How many calls there are of each marking and name (markOf()). */
  readonly #marked = new Map<string, number>();

  /** The call the last piece was for. */
  #last: StreamedCall | undefined;

  /** How many calls the last chunk that opened any opened. */
  #opened = 0;

  /** How many calls the last chunk that held pieces was for. */
  #touched = 0;

  /** Joins the pieces of one chunk. False when one fits no one call: the stream then fails, with no call. */
  addChunk(raw: readonly JsonObject[]): boolean {
    if (raw.length === 0) return true;
    const pieces = raw.map(readPiece);
    if (this.#opened > 1 && pieces.some(isUnmarked)) return false;
    const joined = new Set<StreamedCall>();
    let opened = 0;

    for (const piece of pieces) {
      const known = this.#known(piece, pieces.length === 1);
      if (known === undefined && !this.#opens(piece)) return false;
      if (known === undefined && this.#mayBeSplit(piece)) return false;
      if (known !== undefined && !continues(piece, known, joined.has(known))) return false;

      const call = known ?? { order: this.#calls.length, index: piece.index, id: '', name: '', args: '' };
      if (known === undefined) {
        this.#calls.push(call);
        if (call.index !== null) this.#byIndex.set(call.index, call);
        opened += 1;
      } else {
        this.#count(call, -1);
      }
      // The first id is the call's.
      if (isEmptyId(call.id) && piece.id !== '') {
        call.id = piece.id;
        const first = this.#byId.get(call.id);
        if (first === undefined || call.order < first.order) this.#byId.set(call.id, call);
      }
      call.name ||= piece.name;
      this.#count(call, 1);
      call.args = ToolCall.appendArgumentFragment(call.args, piece.args);
      this.#last = call;
      joined.add(call);
    }
    if (opened > 0) this.#opened = opened;
    this.#touched = joined.size;

    return true;
  }

  /** The call a piece is for, or undefined when it names none that is open. */
  #known(piece: Piece, alone: boolean): StreamedCall | undefined {
    if (piece.index !== null) return this.#byIndex.get(piece.index);
    if (!isEmptyId(piece.id)) return this.#byId.get(piece.id);

    return alone && this.#touched === 1 ? this.#last : undefined;
  }

  #count(call: StreamedCall, by: 1 | -1): void {
    for (const key of [markOf(call), `${markOf(call)} ${call.name}`]) this.#marked.set(key, (this.#marked.get(key) ?? 0) + by);
  }

  /**
   * Whether a piece that opens a call could be for an open call: one of the
   * two has an index where the other has none, or, neither having an index,
   * one has an id where the other has none, and the names do not tell them
   * apart.
   */
  #mayBeSplit(piece: Piece): boolean {
    const others = piece.index !== null ? ['id', 'none'] : ['index', isEmptyId(piece.id) ? 'id' : 'none'];

    // Each count's key: the marking alone counts every call of it, with a name those of that name.
    return others.some((mark) => (piece.name === '' ? [mark] : [`${mark} `, `${mark} ${piece.name}`]).some((key) => (this.#marked.get(key) ?? 0) > 0));
  }

  /** Whether a piece for no open call opens one. The first piece always does: a call that never gets a name is refused as one. */
  #opens(piece: Piece): boolean {
    return piece.index !== null || piece.name !== '' || this.#calls.length === 0;
  }

  all(): readonly Readonly<StreamedCall>[] {
    return this.#calls;
  }
}

/** Whether a piece can be for this call. `joined`: an earlier piece of its chunk was. */
function continues(piece: Piece, call: StreamedCall, joined: boolean): boolean {
  // An id other than the call's, with a name or without, and also when the
  // call has none yet, belongs to another call: taking it would join one
  // call's pieces under another call's id.
  if (!isEmptyId(piece.id) && piece.id !== call.id) return false;
  if (piece.name === '') return true;
  if (joined) return false;

  return call.name === '' || piece.name === call.name;
}

/** What marks a call: its index, or without one its id, or neither. */
const markOf = (call: StreamedCall): string => (call.index !== null ? 'index' : isEmptyId(call.id) ? 'none' : 'id');

/** A piece with neither an index nor an id. */
function isUnmarked(piece: Piece): boolean {
  return piece.index === null && isEmptyId(piece.id);
}

function readPiece(raw: JsonObject): Piece {
  const fn = readObject(raw.function) ?? {};

  return {
    index: typeof raw.index === 'number' && Number.isFinite(raw.index) ? raw.index : null,
    id: readString(raw.id, ''),
    name: readString(fn.name, ''),
    args: fn.arguments,
  };
}
