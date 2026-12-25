import { exactJson, hasRepeatedKey, isJsonObject, sortedJson, type JsonObject, type JsonValue } from '../../json.js';
import { ToolCall } from '../../value-objects/tool-call.js';

/**
 * The calls of one OpenAI Responses stream, and their arguments.
 *
 * The API opens a call, sends its arguments in pieces, and then whole: in
 * arguments.done, in the finished item and in the completed response. Any of
 * those three finishes the call, whether or not it holds arguments. Joined
 * pieces are the arguments, and a whole form can only confirm them: one that
 * is missing, null or empty says nothing, and one that differs means the
 * stream does not say what the call was, so it gives no call. With no piece,
 * the whole form is the arguments, and all whole forms agree.
 *
 * An item opened or finished again at its place with identical content is the
 * same call; one told again there with other content fails the stream. A
 * call opened again after it finished is told again: its pieces then start
 * anew, and must join to the same arguments.
 *
 * Everything is kept as it came and judged once, at the end, because a stream
 * releases no call before its response is complete.
 */
export class StreamedCalls {
  readonly #opened: Item[] = [];
  readonly #finished: Item[] = [];
  /** What the opened and the finished items at each place in the output hold. */
  readonly #openedAt = new Map<number, Place>();
  readonly #finishedAt = new Map<number, Place>();
  readonly #otherIds = new Set<string>();
  readonly #parts: Part[] = [];
  /** How often each call was told again after it finished, by its item id and by its place. */
  readonly #retold = new Map<string | number, number>();
  #conflict = false;
  /** The calls that calls() dropped, where they are, and their call_ids; null when it dropped none. */
  #dropped: { calls: readonly StreamedCall[]; places: Places; callIds: ReadonlySet<string> } | null = null;

  /** Records one event of the stream. True for a finished item that only repeats one already recorded. */
  record(payload: JsonObject): boolean {
    const index = typeof payload.output_index === 'number' ? payload.output_index : null;
    if (payload.type === 'response.output_item.added' || payload.type === 'response.output_item.done') {
      if (!isJsonObject(payload.item)) return false;
      const item = itemOf(payload.item, index, text(payload.item_id));
      if (payload.item.type !== 'function_call') { if (item.id !== '') this.#otherIds.add(item.id); return false; }
      const finished = payload.type === 'response.output_item.done';
      const content = contentOf(item.raw);
      const before = index === null ? undefined : (finished ? this.#finishedAt : this.#openedAt).get(index);
      const repeats = content !== null && before?.contents.has(content) === true;
      if (finished) {
        if (repeats) return true;
        if (sharesId(before, item)) this.#conflict = true;
        this.#finished.push(item);
        if (index !== null) placeAt(this.#finishedAt, index, item, content);
      } else if (!repeats) {
        if (sharesId(before, item)) this.#conflict = true;
        this.#opened.push(item);
        if (index !== null) placeAt(this.#openedAt, index, item, content);
      } else if (index !== null && sharesId(this.#finishedAt.get(index), item)) {
        for (const key of [item.id, item.index]) if (key !== '' && key !== null) this.#retold.set(key, (this.#retold.get(key) ?? 0) + 1);
      }
    } else if (payload.type === 'response.function_call_arguments.delta' || payload.type === 'response.function_call_arguments.done') {
      const whole = payload.type === 'response.function_call_arguments.done';
      const value = whole ? payload.arguments : payload.delta;
      if (!whole && !says(value)) return false;
      const id = text(payload.item_id);
      const telling = this.#retold.get(id) ?? (index === null ? undefined : this.#retold.get(index)) ?? 0;
      this.#parts.push({ whole, value, id, callId: text(payload.call_id), index, telling });
    }

    return false;
  }

  /**
   * Every call the stream named, once the response is complete: the finished
   * items in their order, then the calls that have none. A call has one item
   * of each kind at most, so two items of one kind are two calls, also under
   * one id. `source` is the item to read the call from. The completed response
   * may list a call under ids the stream did not name: then its name and
   * arguments tell which call it is, and the call keeps the ids it had. A call
   * may also be opened under other ids than it is finished under: its place in
   * the output tells, or, when neither item has one, the arguments the stream
   * sent for the opened one; it keeps the ids it was finished under. Null
   * when an item is a call the stream named elsewhere, with another name or
   * call_id, when one was opened or finished twice at its place with different
   * content, when the response lists a call the stream did not give and leaves
   * out one that it gave, or when one call was only opened and another only
   * finished, which may be one call, and the response does not list both.
   *
   * With `stopped`, the model declined or came to the token limit: a call it
   * only opened, which no finished item and not the response holds, is dropped,
   * and so is what the stream says of its arguments, unless they may be those
   * of a call that is given (argumentsOf()).
   */
  calls(completed: JsonObject | null, stopped = false): StreamedCall[] | null {
    if (this.#conflict) return null;
    const calls = new Calls();
    for (const item of this.#finished) calls.add(item, 'finished');
    const opened = calls.attach(this.#opened, 'opened');
    if (opened.some((item) => calls.contradicts(item))) return null;
    // An opened call no finished item stands for, before the response's own items are placed.
    const alone = calls.attachByPlace(opened, (item, call) => this.#sentAs(item, call.finished));
    if (alone === null) return null;
    for (const item of alone) calls.add(item, 'opened');
    const others = calls.attach(functionCalls(completed), 'completed');
    if (others.some((item) => calls.contradicts(item))) return null;
    const isUnlisted = (call: StreamedCall): boolean => call.completed === undefined;
    const left = others.length > 0 && calls.list.some(isUnlisted) ? this.#attachByContent(calls.list, others) : others;
    if (stopped) {
      const begun = calls.list.filter((call) => !call.finished && isUnlisted(call));
      if (begun.length > 0) this.#dropped = { calls: begun, places: placesOf(begun), callIds: new Set(begun.map((call) => call.callId)) };
      calls.list = calls.list.filter((call) => call.finished || !isUnlisted(call));
    }
    if (left.length > 0 && calls.list.some(isUnlisted)) return null;
    for (const item of left) calls.add(item, 'completed');
    const [unfinished, unopened] = [calls.list.filter((call) => call.opened && !call.finished), calls.list.filter((call) => call.finished && !call.opened)];
    if (unfinished.length > 0 && unopened.length > 0 && [...unfinished, ...unopened].some(isUnlisted)) return null;
    return calls.list;
  }

  /** Whether the stream sent arguments under the opened item's id, in pieces or whole, and all are those the finished item holds. */
  #sentAs(opened: Item, finished: Item | undefined): boolean {
    const sent = this.#parts.filter(({ id, value }) => id !== '' && id === opened.id && says(value));
    if (sent.some(({ whole, value }) => !whole && typeof value !== 'string')) return false;
    const pieces = sent.filter(({ whole }) => !whole).map(({ value }) => value);
    const forms = [...(pieces.length === 0 ? [] : [pieces.join('')]), ...sent.filter(({ whole }) => whole).map(({ value }) => value)];
    return forms.length > 0 && says(finished?.form) && allSameArguments([finished?.form, ...forms]);
  }

  /** Gives each listed item to a call of `list` that is not listed yet and has its name and its arguments, as an app reads them; returns the items left. */
  #attachByContent(list: readonly StreamedCall[], items: readonly Item[]): Item[] {
    const given = this.#formsOf(list)?.given;
    if (given === undefined) return [...items];
    const waiting = new Map<string, number[]>();
    for (const [at, call] of list.entries()) {
      if (call.completed === undefined) listAt(waiting, readAs(itemsOf(call).find((item) => item.name !== '')?.name ?? '', given[at]![0]), at);
    }
    for (const calls of waiting.values()) calls.reverse();

    return items.filter((item) => {
      const at = waiting.get(readAs(item.name, item.form))?.pop();
      if (at !== undefined) list[at]!.completed = item;
      return at === undefined;
    });
  }

  /**
   * The arguments of each of `calls`, or null when the stream does not say what
   * they are, left a call unfinished, or sent arguments for a dropped call that
   * may be those of one of `calls`. Pieces that cannot be told apart
   * (#sharedWithoutAPlace()) are not used: those calls have their whole form.
   */
  argumentsOf(calls: readonly StreamedCall[]): unknown[] | null {
    const forms = this.#formsOf(calls);
    if (forms === null) return null;
    const { given, closed, byIndex } = forms;
    for (const [at, call] of calls.entries()) {
      if (!closed[at] || !allSameArguments(given[at]!)) return null;
      // Found by the index alone: only a finished form of the call confirms it.
      if (byIndex.has(at) && !says(call.finished?.form) && !says(call.completed?.form)) return null;
    }
    return given.map(([first]) => first);
  }

  /** What the stream says the arguments of each of `calls` are, its joined pieces first; whether something finished the call; and the calls whose pieces only their index names. Null when a piece is for none of them. */
  #formsOf(calls: readonly StreamedCall[]): { given: unknown[][]; closed: boolean[]; byIndex: ReadonlySet<number> } | null {
    const pieces = calls.map(() => new Map<number, string>());
    const wholes: unknown[][] = calls.map((call) => [call.finished?.form, call.completed?.form].filter(says));
    const closed = calls.map((call) => call.finished !== undefined || call.completed !== undefined);
    const byIndex = new Set<number>();
    const places = placesOf(calls);
    const shared = this.#sharedWithoutAPlace(calls, places);
    const lost: Part[] = [];
    const standing = new Set(calls.flatMap(({ opened, finished }) => [opened?.index, finished?.index]));
    for (const part of this.#parts) {
      if (this.#dropped !== null) {
        const isLost = this.#isOf(part, this.#dropped.places, places);
        if (this.#pointsToBoth(part, isLost, places, standing)) return null;
        if (isLost) { lost.push(part); continue; }
      }
      if (part.index === null && shared.has(part.id) && (part.whole || typeof part.value === 'string')) {
        if (part.callId !== '' && !places.callIds.get(part.id)!.has(part.callId)) return null;
        continue;
      }
      const found = this.#callOf(part, calls, places);
      if (found === null) {
        // A closing event that holds no arguments says nothing about a call nobody named.
        if (part.whole && !says(part.value)) continue;
        return null;
      }
      // Its call has no place, and another call stands at the one it names: it points to two calls.
      const { opened, finished } = calls[found.call]!;
      const unplaced = !found.byIndex && (opened?.index ?? null) === null && (finished?.index ?? null) === null;
      if (unplaced && part.index !== null && says(part.value) && (standing.has(part.index) || this.#dropped?.places.byIndex.has(part.index) === true)) return null;
      if (found.byIndex) byIndex.add(found.call);
      if (part.whole) {
        closed[found.call] = true;
        if (says(part.value)) wholes[found.call]!.push(part.value);
      } else if (typeof part.value !== 'string') return null;
      else if (!shared.has(part.id)) pieces[found.call]!.set(part.telling, (pieces[found.call]!.get(part.telling) ?? '') + part.value);
    }

    const given = calls.map((call, at) => {
      const start = says(call.opened?.form) ? call.opened?.form : undefined;
      const forms = [...pieces[at]!.values(), ...wholes[at]!];
      // Empty arguments in the opened item stand only while nothing else gives any.
      if (start !== undefined && (forms.length === 0 || !isEmptyObject(start))) forms.push(start);
      return forms;
    });
    const bare = calls.filter((call, at) => call.opened === undefined && given[at]!.length === 0);
    return this.#mayBeOf(lost, bare) ? null : { given, closed, byIndex };
  }

  /**
   * Whether a piece or a whole form that is, or could be, for a dropped call
   * points to a given one too. One that is for a dropped call does by an output
   * index where a given call stands and the dropped one does not, or by a
   * call_id no dropped call has. One that holds something does by an item id
   * both have, when neither its output index nor its call_id tells them apart.
   */
  #pointsToBoth(part: Part, isLost: boolean, given: Places, standing: ReadonlySet<number | null | undefined>): boolean {
    const { places, callIds } = this.#dropped!;
    const at = keyOf(part.id, part.index);
    if (isLost) return (part.index !== null && standing.has(part.index) && !places.byItemIdAndIndex.has(at)) || (part.callId !== '' && !callIds.has(part.callId));
    const [lostIds, givenIds] = [places.callIds.get(part.id), given.callIds.get(part.id)];
    if (lostIds === undefined || givenIds === undefined || !says(part.value)) return false;

    return places.byItemIdAndIndex.has(at) === given.byItemIdAndIndex.has(at) && (part.callId === '' || lostIds.has(part.callId) === givenIds.has(part.callId));
  }

  /**
   * Whether a dropped call had arguments, in `lost` or in its opened item, and
   * may be one of `bare`, the given calls that nothing opened and that have
   * none: not both have an output index, and their names do not differ.
   */
  #mayBeOf(lost: readonly Part[], bare: readonly StreamedCall[]): boolean {
    if (this.#dropped === null || bare.length === 0) return false;
    const { calls, places } = this.#dropped;
    const forms = new Map<string | number, { pieces: string; some: boolean }>();
    for (const { id, index, whole, value } of lost) {
      const key = places.byItemId.has(id) ? id : index!;
      const { pieces, some } = forms.get(key) ?? { pieces: '', some: false };
      const joins = !whole && typeof value === 'string';
      forms.set(key, { pieces: joins ? pieces + value : pieces, some: some || (!joins && isSome(value)) });
    }
    const told = new Set([...forms].filter(([, { pieces, some }]) => some || isSome(pieces)).map(([key]) => key));
    const namesOf = (given: readonly StreamedCall[]): Set<string> => new Set(given.map((call) => itemsOf(call).find((item) => item.name !== '')?.name ?? ''));
    const [names, unplaced] = [namesOf(bare), namesOf(bare.filter((call) => (call.finished?.index ?? null) === null))];

    return calls.flatMap(({ opened }) => opened ?? []).some(({ id, index, name, form }) => {
      const near = index === null ? names : unplaced;
      return (isSome(form) || told.has(id) || (index !== null && told.has(index))) && (near.has(name) || near.has('') || (name === '' && near.size > 0));
    });
  }

  /**
   * The item ids that several calls share and that a piece names without an
   * index, so nothing says which of the calls the piece is for. Only when every
   * call of the stream has its arguments whole in its finished item or in the
   * completed response. A whole form that means no arguments does not count:
   * pieces could contradict it.
   */
  #sharedWithoutAPlace(calls: readonly StreamedCall[], places: Places): ReadonlySet<string> {
    const whole = (form: unknown): boolean => says(form) && !meansNone(form);
    if (!calls.every((call) => whole(call.finished?.form) || whole(call.completed?.form))) return new Set();

    return new Set(this.#parts.filter((part) => part.index === null && (places.byItemId.get(part.id) ?? []).length > 1).map((part) => part.id));
  }

  /** Whether a piece or a whole form is for one of the dropped calls and for none of the others. */
  #isOf(part: Part, dropped: Places, others: Places): boolean {
    const at = keyOf(part.id, part.index);
    if (dropped.byItemId.has(part.id)) return !others.byItemId.has(part.id) || (dropped.byItemIdAndIndex.has(at) && !others.byItemIdAndIndex.has(at));

    return part.index !== null && !others.byItemId.has(part.id) && !this.#otherIds.has(part.id) && dropped.byIndex.has(part.index) && !others.byIndex.has(part.index);
  }

  /** The one call a piece or a whole form is for: by its item id, and by its place too when several calls share that id; or by an output index that can mean one call only. */
  #callOf(part: Part, calls: readonly StreamedCall[], places: Places): { call: number; byIndex: boolean } | null {
    const known = part.id === '' ? [] : places.byItemId.get(part.id) ?? [];
    const byIndex = known.length === 0;
    if (byIndex && (part.index === null || this.#otherIds.has(part.id))) return null;
    const found = byIndex ? places.byIndex.get(part.index!) ?? [] : known.length === 1 ? known : part.index === null ? [] : places.byItemIdAndIndex.get(keyOf(part.id, part.index)) ?? [];
    if (found.length !== 1) return null;
    if (part.callId !== '' && !itemsOf(calls[found[0]!]!).some((item) => item.callId === part.callId)) return null;
    // An item id at an index where its call is not: the stream names two places.
    if (!byIndex && part.index !== null && !isAt(calls[found[0]!]!, part.index)) return null;
    return { call: found[0]!, byIndex };
  }
}

interface Item { raw: JsonObject; id: string; callId: string; name: string; index: number | null; form: unknown }
interface Items { opened?: Item; finished?: Item; completed?: Item }
interface Part { whole: boolean; value: unknown; id: string; callId: string; index: number | null; telling: number }

/** `itemId`: the first item id the stream gave the call, '' for none. `joined`: opened under other ids than finished; `itemId` and `callId` are then those of the finished item, and the opened one's `callId` when that has none. */
export interface StreamedCall extends Items { source: JsonObject; itemId: string; callId: string; index: number | null; joined?: true }

/** The items of a call in the order the stream sends them. */
const itemsOf = (call: Items): Item[] => [call.opened, call.finished, call.completed].filter((item) => item !== undefined);

/** Whether the stream placed the call at `index`, or gave it no place at all. Its place in the completed response counts only when it has no other. */
function isAt(call: StreamedCall, index: number): boolean {
  const places = [call.opened, call.finished].map((item) => item?.index ?? null).filter((place) => place !== null);
  return places.length > 0 ? places.includes(index) : call.completed === undefined || call.completed.index === index || call.opened !== undefined || call.finished !== undefined;
}

/**
 * The last of the calls in the output, which are given in the order they
 * arrived. At one place the list of the completed response decides. When the
 * call that arrived last has no place, it is the last.
 */
export function lastCallOf(calls: readonly StreamedCall[]): StreamedCall | undefined {
  const placeOf = (call: StreamedCall): number | null => call.finished?.index ?? call.opened?.index ?? call.completed?.index ?? null;
  let last = calls.at(-1);
  if (last === undefined || placeOf(last) === null) return last;
  for (const call of calls) {
    const [place, latest] = [placeOf(call) ?? -1, placeOf(last) ?? -1];
    if (place > latest || (place === latest && (call.completed?.index ?? -1) > (last.completed?.index ?? -1))) last = call;
  }

  return last;
}

/** Whether the status of a response or an item is completed. None counts as completed. */
export const isCompleted = (status: unknown): boolean => (status ?? 'completed') === 'completed';

/** Whether the finished item of the call and its item in the completed response are completed. Otherwise it is no call to run, whatever its arguments read as. */
export const isCompletedCall = (call: StreamedCall): boolean => [call.finished, call.completed].every((item) => isCompleted(item?.raw.status));

function callOf(item: Item, items: Items): StreamedCall {
  return { ...items, source: item.raw, itemId: text(item.raw.id), callId: item.callId, index: item.index };
}

/** What the items told under one item id say: their call_ids and names, without the missing ones. */
interface Told { callIds: Set<string>; names: Set<string> }

/** Calls in their order; those before "from" have an item of the kind by now. */
interface Waiting { calls: number[]; from: number }

/**
 * The calls of a stream, in order, found by the ids their items carry.
 *
 * An item goes to the first call that it is and that has no item of its kind
 * yet: for every item of the call the same name, and the same call_id, or the
 * same item id where one of the two has no call_id. A missing name or id is
 * not another one. No item is compared with a call: a call stands under keys
 * (waitingKeys()) that an item asks for (askedKeys()) exactly when it is that
 * call, so the work grows with the items alone.
 */
class Calls {
  list: StreamedCall[] = [];
  /** By item id, and by item id and place: what every item placed so far says. */
  readonly #told = new Map<string, Told>();
  /** By call_id: the names given with it. */
  readonly #names = new Map<string, Set<string>>();

  add(item: Item, kind: keyof Items): void {
    this.list.push(callOf(item, { [kind]: item }));
    this.#tell(item);
  }

  /** Gives each item to the first call it is that has none of its kind yet; returns the items left. */
  attach(items: readonly Item[], kind: 'opened' | 'completed'): Item[] {
    // The keys of a call change only when it gets an item, and then it waits no more.
    const waiting = new Map<string, Waiting>();
    for (const [at, call] of this.list.entries()) {
      if (call[kind] !== undefined) continue;
      for (const key of call.joined ? new Set(itemsOf(call).flatMap((item) => waitingKeys([item]))) : waitingKeys(itemsOf(call))) {
        const under = waiting.get(key);
        if (under === undefined) waiting.set(key, { calls: [at], from: 0 });
        else under.calls.push(at);
      }
    }

    return items.filter((item) => {
      let first: number | undefined;
      for (const key of askedKeys(item)) {
        const under = waiting.get(key);
        if (under === undefined) continue;
        while (under.from < under.calls.length && this.list[under.calls[under.from]!]![kind] !== undefined) under.from += 1;
        const at = under.calls[under.from];
        if (at !== undefined && (first === undefined || at < first)) first = at;
      }
      if (first === undefined) return true;
      const call = this.list[first]!;
      call[kind] = item;
      const id = text(item.raw.id);
      call.itemId = kind === 'opened' ? id || call.itemId : call.itemId || id;
      call.callId ||= item.callId;
      this.#tell(item);
      return false;
    });
  }

  /**
   * Gives each opened item to the finished one at its place in the output that
   * nothing opened; returns the items at places without one. Null when such a
   * place does not hold exactly one of each, or they have different names.
   * Items without a place are taken as at one, but there only an item that
   * `fits` the finished one goes to it; another is returned.
   */
  attachByPlace(items: readonly Item[], fits: (item: Item, call: StreamedCall) => boolean): Item[] | null {
    const unopened = new Map<number | null, StreamedCall[]>();
    for (const call of this.list) if (call.opened === undefined) listAt(unopened, call.index, call);
    const left: Item[] = [];
    for (const item of items) {
      const calls = unopened.get(item.index);
      if (calls === undefined) { left.push(item); continue; }
      // Taken from the list, so that a second item at this place finds none.
      const call = calls.pop();
      const name = call?.finished?.name ?? '';
      if (call === undefined || calls.length > 0 || (item.name !== '' && name !== '' && item.name !== name)) return null;
      if (item.index === null && !fits(item, call)) { left.push(item); continue; }
      call.opened = item;
      call.joined = true;
      call.callId ||= item.callId;
      this.#tell(item);
    }
    return left;
  }

  /** Whether `item` names a call by its item id or its call_id, and then says another name or call_id for it. One item id at two places is two calls that share it, not one call. */
  contradicts(item: Item): boolean {
    const places = item.id === '' ? [] : item.index === null ? [keyOf(item.id)] : [keyOf(item.id, item.index), keyOf(item.id, null)];

    return places.map((key) => this.#told.get(key)).some((told) => told !== undefined && (holdsAnother(told.callIds, item.callId) || holdsAnother(told.names, item.name)))
      || (item.callId !== '' && holdsAnother(this.#names.get(item.callId) ?? new Set(), item.name));
  }

  #tell(item: Item): void {
    if (item.id !== '') {
      for (const key of [keyOf(item.id), keyOf(item.id, item.index)]) {
        let told = this.#told.get(key);
        if (told === undefined) this.#told.set(key, told = { callIds: new Set(), names: new Set() });
        if (item.callId !== '') told.callIds.add(item.callId);
        if (item.name !== '') told.names.add(item.name);
      }
    }
    if (item.callId === '' || item.name === '') return;
    const names = this.#names.get(item.callId);
    if (names === undefined) this.#names.set(item.callId, new Set([item.name]));
    else names.add(item.name);
  }
}

/** Whether a set of values holds one that differs from `value`; a missing value differs from none. */
const holdsAnother = (values: ReadonlySet<string>, value: string): boolean => value !== '' && values.size > (values.has(value) ? 1 : 0);

/** Keys as text, each part told apart from every other. */
const keyOf = (...parts: readonly (string | number | null)[]): string => JSON.stringify(parts);

/** The one id these items share, or null when they have several, or one has none. */
function sharedId(items: readonly Item[]): string | null {
  const id = items[0]?.id ?? '';

  return id !== '' && items.every((item) => item.id === id) ? id : null;
}

/**
 * The keys a call with these items stands under. An item without a call_id is
 * the call when every item of the call has its item id. An item with one is
 * the call when every item of the call has that call_id, or has none but its
 * item id. Each key stands with the call's name, '' for none, and with null
 * for an item that has no name and so fits any.
 */
function waitingKeys(items: readonly Item[]): string[] {
  const callId = items.find((item) => item.callId !== '')?.callId ?? '';
  const name = items.find((item) => item.name !== '')?.name ?? '';
  const id = sharedId(items);
  const unnumbered = items.filter((item) => item.callId === '');
  const theirId = sharedId(unnumbered);

  return [name, null].flatMap((named) => [
    ...(id === null ? [] : [keyOf('item', id, named)]),
    ...(unnumbered.length === 0 ? [keyOf('call', callId, null, named)] : theirId === null ? [] : [keyOf('call', callId, theirId, named)]),
  ]);
}

/** The keys to look under for the calls that `item` is (waitingKeys()). A call without a name fits any. */
function askedKeys(item: Item): string[] {
  return (item.name === '' ? [null] : [item.name, '']).flatMap((named) => {
    if (item.callId === '') return item.id === '' ? [] : [keyOf('item', item.id, named)];
    return [keyOf('call', item.callId, null, named), ...(item.id === '' ? [] : [keyOf('call', item.callId, item.id, named), keyOf('call', '', item.id, named)])];
  });
}

/** Where to find a call: the calls an item of which has an item id, those the stream opened or finished under it at an output index, the call_ids of the calls under it, and the calls at an output index. */
interface Places { byItemId: Map<string, number[]>; byItemIdAndIndex: Map<string, number[]>; callIds: Map<string, Set<string>>; byIndex: Map<number, number[]> }

function placesOf(calls: readonly StreamedCall[]): Places {
  const places: Places = { byItemId: new Map(), byItemIdAndIndex: new Map(), callIds: new Map(), byIndex: new Map() };
  for (const [at, call] of calls.entries()) {
    const indexes = new Set([call.opened?.index ?? null, call.finished?.index ?? null].filter((index) => index !== null));
    for (const id of new Set(itemsOf(call).map((item) => item.id))) {
      if (id === '') continue;
      listAt(places.byItemId, id, at);
      for (const index of indexes) listAt(places.byItemIdAndIndex, keyOf(id, index), at);
      const callIds = places.callIds.get(id);
      if (callIds === undefined) places.callIds.set(id, new Set([call.callId]));
      else callIds.add(call.callId);
    }
    if (call.index !== null) listAt(places.byIndex, call.index, at);
  }
  return places;
}

function listAt<K, V>(lists: Map<K, V[]>, key: K, value: V): void {
  const list = lists.get(key);
  if (list === undefined) lists.set(key, [value]);
  else list.push(value);
}

/** What the items at one place in the output hold: their whole content as text, their item ids and their call_ids. */
interface Place { contents: Set<string>; ids: Set<string>; callIds: Set<string> }

function placeAt(places: Map<number, Place>, index: number, item: Item, content: string | null): void {
  let place = places.get(index);
  if (place === undefined) places.set(index, place = { contents: new Set(), ids: new Set(), callIds: new Set() });
  if (content !== null) place.contents.add(content);
  if (item.id !== '') place.ids.add(item.id);
  if (item.callId !== '') place.callIds.add(item.callId);
}

const text = (value: unknown): string => (typeof value === 'string' ? value : '');
const itemOf = (raw: JsonObject, index: number | null, otherId = ''): Item => ({ raw, id: text(raw.id) || otherId, callId: text(raw.call_id), name: text(raw.name), index, form: raw.arguments });

/** Whether a form says anything: missing, null and empty text do not. */
const says = (form: unknown): boolean => form !== undefined && form !== null && form !== '';

/** Whether parsedArguments() reads a whole form as no arguments. */
function meansNone(form: unknown): boolean {
  const call = new ToolCall('', '', ToolCall.storableArguments(form));

  return !call.hasMalformedArguments() && Object.keys(call.decodedArguments()).length === 0;
}

/** Whether a form holds arguments other than none. */
const isSome = (form: unknown): boolean => says(form) && !meansNone(form);

/** A call's name and the value its arguments are read as, as text. Arguments that cannot be read stand as they came. */
function readAs(name: string, form: unknown): string {
  const call = new ToolCall('', name, ToolCall.storableArguments(form));
  const unreadable = call.hasMalformedArguments();
  const value = unreadable ? call.arguments : call.decodedArguments();

  return keyOf(name, unreadable ? 1 : 0, contentOf(value));
}

const isEmptyObject = (form: unknown): boolean => form === '{}' || (isJsonObject(form) && Object.keys(form).length === 0);

/** The completed response's function calls; an item's output index is its place in the output. */
function functionCalls(completed: JsonObject | null): Item[] {
  const output = completed !== null && Array.isArray(completed.output) ? completed.output : [];
  return output.flatMap((raw, index) => (isJsonObject(raw) && raw.type === 'function_call' ? [itemOf(raw, index)] : []));
}

/** A value's whole content as text, equal for equal content; null when it cannot be written, and then it equals none. */
function contentOf(value: JsonValue): string | null {
  try {
    return sortedJson(value);
  } catch {
    return null;
  }
}

/** Whether an item at a place has this item's item id or call_id. */
const sharesId = (place: Place | undefined, item: Item): boolean => place !== undefined && ((item.id !== '' && place.ids.has(item.id)) || (item.callId !== '' && place.callIds.has(item.callId)));

/**
 * Whether every form says what the first one says: equal bytes, or two texts
 * that decode to the same value. Text that cannot be decoded, or that names a
 * key twice, is only equal to itself. The first form is decoded once, however
 * many follow it.
 */
function allSameArguments(forms: readonly unknown[]): boolean {
  const [first] = forms;
  const exact = (form: string): string | null => {
    const value = hasRepeatedKey(form) ? null : exactJson(form);
    return value === null ? null : sortedJson(value);
  };
  const decoded = (form: unknown): string => sortedJson((typeof form === 'string' ? JSON.parse(form) : form) as JsonValue);
  let firstExact: string | null | undefined;
  let firstDecoded: string | undefined;

  return forms.every((form) => {
    if (form === first) return true;
    try {
      if (typeof first === 'string' && typeof form === 'string') {
        if (firstExact === undefined) firstExact = exact(first);
        return firstExact !== null && firstExact === exact(form);
      }
      firstDecoded ??= decoded(first);
      return firstDecoded === decoded(form);
    } catch {
      return false;
    }
  });
}
