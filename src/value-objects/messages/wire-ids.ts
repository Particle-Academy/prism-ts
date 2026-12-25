import { createHash } from 'node:crypto';
import type { JsonObject } from '../../json.js';
import { canonicalKey } from '../../json.js';
import { PrismError } from '../../errors.js';
import { replayedFrom } from '../../cache-marks.js';
import { ToolCall } from '../tool-call.js';
import { ToolResult } from '../tool-result.js';
import { AssistantMessage } from './assistant-message.js';
import { ToolResultMessage } from './tool-result-message.js';
import type { Message } from './index.js';

/**
 * The ids a request sends for its tool calls, made unique on the wire.
 *
 * A provider pairs a result with its call by id, so two calls of one request
 * sent under one id cannot be told apart. Servers that number each turn's
 * calls from the same start (`0`, `call_0`), a model emitting two calls with
 * one id in a single step, and a host repeating a call all produce such
 * repeats. The messages are rewritten for the wire only, before a map runs;
 * what is stored keeps its ids.
 *
 * The rule, shared with the harness request view and pinned in the parity
 * corpus (tools/harness-wire-ids):
 *
 *   - One USED set per request, filled oldest message first with every id the
 *     request emits: call ids, result ids, and on OpenAI Responses item ids
 *     and call ids, replayed provider content included.
 *   - The first occurrence of an id is sent as it is. A later one in USED is
 *     sent under the first candidate not in USED, for n = 1, 2, ... (see
 *     {@link wireCandidate}); the chosen id joins USED. Within an assistant
 *     message, what the provider stored comes first, in stored order: its
 *     blocks holding calls (taken by those calls in message order) and its
 *     content holding no call (server tool uses included), so the first to
 *     occur keeps an id they share; the calls it does not hold, appended
 *     after it, come last, in message order.
 *   - A result pairs only with the LATEST assistant message that has tool
 *     calls before it (on OpenAI Responses, the latest run of calls no result
 *     came between, whatever assistant messages did), and takes its call's
 *     wire ids. Replayed content holding no call counts as a call of its
 *     message, answered under its wire ids. Results naming one id answer
 *     that id's calls there strictly in message order. For an id called k
 *     times there with r results, 0 < r < k or r > k is refused; r = 0 is
 *     sent. When k > 1, a result whose own name or arguments are not those of
 *     the call it takes in order is refused.
 *   - A result naming no call of that message is sent under its own id, which
 *     joins USED; it is refused when its id is already in USED.
 *
 * A wire id depends only on earlier messages, so request k is sent again
 * unchanged inside request k+1, and a request with no repeats is returned as
 * the same message objects.
 */

/** How a renamed id is spelled: the shared form, or Mistral's nine characters. */
export type WireIdForm = 'default' | 'mistral';

/**
 * A call's ids as the request sends them: its id, its result id, and any other
 * id the stored content holding it sends for it (an OpenAI item's call_id the
 * call does not carry), each by the id it was stored under.
 */
export interface WireCall {
  readonly id: string;
  readonly resultId: string | null;
  readonly held: ReadonlyMap<string, string>;
}

/**
 * Replayed provider content that holds none of the message's calls: the ids
 * it sends, in order, and the id a result names it by (null when no result
 * answers it, as for a server tool use).
 */
export interface UnheldContent {
  readonly ids: readonly string[];
  readonly key: string | null;
  /** Its position in the stored content. */
  readonly at: number;
  /**
   * The call the content states, as stored (its name and its arguments as
   * written): a result it is found for must not contradict it. None for
   * content stating no call (a server tool use, a reasoning item).
   */
  readonly states?: ToolCall;
}

/**
 * What an assistant message's replayed provider content emits, as one map
 * reads it: for content holding a call, by the call's position, the ids it
 * sends that are neither the call's id nor its result id (`held`; every held
 * call has an entry); the content holding no call, in stored order
 * (`unheld`); and how to rewrite the content once every id has its wire id.
 */
export interface StoredWireIds {
  readonly held: ReadonlyMap<number, readonly string[]>;
  /** By the call's position, the position in the stored content of what holds it. */
  readonly heldAt: ReadonlyMap<number, number>;
  readonly unheld: readonly UnheldContent[];
  /**
   * Whether content holding no call states one under the id (on Responses,
   * the call_id) of a call of its message without being that call: `name`
   * when no call with that id has its tool name, `arguments` when those that
   * do have other arguments; on Responses, `identity` for an item under a
   * call's item id with another call_id. Null (or absent) for none.
   */
  readonly conflict?: 'name' | 'identity' | 'arguments' | null;
  rewrite(wires: readonly WireCall[], unheld: readonly ReadonlyMap<string, string>[]): Readonly<JsonObject>;
}

/** `id` as the call `wire` holds it is sent: its wire id when it is one of the call's ids, else as it is. */
export function wireIdOf(call: ToolCall, wire: WireCall, id: string): string {
  if (id === call.id) return wire.id;
  if (call.resultId !== null && id === call.resultId) return wire.resultId ?? id;
  return wire.held.get(id) ?? id;
}

export interface WireIdOptions {
  /** How a renamed id is spelled. */
  readonly form?: WireIdForm;
  /**
   * Whether the wire carries a call's result id (OpenAI Responses' call_id).
   * Where it does not, result ids are left as they are and never join USED.
   */
  readonly resultIds?: boolean;
  /** The map's reading of an assistant message's replayed content, or null for none. */
  readonly stored?: (message: AssistantMessage) => StoredWireIds | null;
  /**
   * Set when replayed content carries a call that no tool call of its
   * message holds and no result answers: the map refuses the request with
   * `unreplayable_stored_content` once its own checks have run. `repeated`
   * marks leading results continuing a stored response that share a call_id:
   * not two answers to one call of the body (there is none), but a
   * continuation that is not complete as given, refused as such before the
   * map's duplicate checks.
   */
  readonly unanswered?: { found: boolean; repeated?: boolean };
  /**
   * Whether results ahead of every assistant message may answer calls of a
   * stored response the request continues (OpenAI Responses with
   * previous_response_id): such a result whose ids name no call of the
   * request is then sent rather than flagged in `unanswered`.
   */
  readonly continuesResponse?: boolean;
  /**
   * Whether a turn is a run of calls that only a result ends (OpenAI
   * Responses, as the reference reads it), rather than one assistant message.
   */
  readonly runs?: boolean;
  /**
   * Whether the request builds a reasoning item, under the calls' reasoning
   * id, for calls with no stored content (OpenAI Responses): that id then
   * joins USED like a call's.
   */
  readonly reasoningIds?: boolean;
}

/**
 * The messages with every tool call and result under its wire ids.
 *
 * @throws PrismError code `duplicate_tool_call_id` when a result cannot be
 *   paired with one call, naming no ids.
 */
export function withWireIds(messages: readonly Message[], options: WireIdOptions = {}): Message[] {
  const form = options.form ?? 'default';
  const resultIds = options.resultIds === true;
  const used = new Set<string>();
  // Per id, the n its last candidate took: USED only grows, so every earlier
  // candidate is still taken, and the search resumes there. Without it, an id
  // repeated k times costs k^2 hashes.
  const tried = new Map<string, number>();
  const out = [...messages];
  let latest: Latest | null = null;
  // Each assistant message's replayed content, read once.
  const readings = new Map<AssistantMessage, StoredWireIds | null>();
  const storedOf = (message: AssistantMessage): StoredWireIds | null => {
    if (!readings.has(message)) readings.set(message, options.stored?.(message) ?? null);
    return readings.get(message)!;
  };
  // The ids (and on Responses the call_ids) more than one call, or stored
  // content stating one, of the whole request carries: a result for such a
  // call or content must not contradict it.
  const repeated = repeatedCallIds(messages, resultIds, storedOf);
  // Stored content restating a call of its message under that call's id,
  // but not as that call, is refused before any result is paired: another
  // tool name as stored content, the same name with other arguments as a
  // call id two calls share. The name decides first, over the whole request.
  const conflicts = messages.flatMap((message) => (message.type === 'assistant' ? [storedOf(message)?.conflict ?? null] : []));
  if (conflicts.includes('name') || conflicts.includes('identity')) throw PrismError.unreplayableStoredContent();
  if (conflicts.includes('arguments')) throw PrismError.duplicateToolCallId();

  const reserve = (id: string): void => {
    if (id === '') return;
    if (used.has(id)) throw PrismError.duplicateToolCallId();
    used.add(id);
  };
  const assign = (id: string): string => {
    // An empty id is no id: never in USED, never renamed.
    if (id === '') return id;
    let chosen = id;
    let n = tried.get(id) ?? 0;
    while (used.has(chosen)) {
      n += 1;
      chosen = wireCandidate(id, n, form);
    }
    if (n > 0) tried.set(id, n);
    used.add(chosen);
    return chosen;
  };

  // Whether the calls seen last have had no result since (Responses only).
  let inRun = false;
  // Every id a call, or stored content, of the request carries (a leading
  // result continuing a stored response shares none of them), and those of
  // the messages so far: a result naming none of these answers no call of
  // its own step or an earlier one.
  const known = knownIds(messages, storedOf);
  const seen = new Set<string>();
  let seenAssistant = false;

  for (const [index, message] of messages.entries()) {
    if (message.type === 'assistant') {
      seenAssistant = true;
      for (const id of knownIds([message], storedOf)) seen.add(id);
      const stored = storedOf(message);
      const held = stored?.held ?? new Map<number, readonly string[]>();
      const wires: WireCall[] = [];
      const wireOf = (call: ToolCall, at: number): void => {
        const id = assign(call.id);
        const resultId = !resultIds || call.resultId === null ? call.resultId : call.resultId === call.id ? id : assign(call.resultId);
        const extras = new Map<string, string>();
        for (const other of held.get(at) ?? []) {
          if (other !== call.id && other !== call.resultId && !extras.has(other)) extras.set(other, assign(other));
        }
        wires[at] = { id, resultId, held: extras };
      };
      // What the provider stored keeps its ids ahead of what is appended, in
      // stored order, so the first to occur keeps an id content holding no
      // call shares with a call it holds. The blocks holding calls are taken
      // by those calls in message order: the first such block by the first
      // held call, and so on. The calls it does not hold come last, in
      // message order.
      const storedOrder: { at: number; call: boolean; content: number }[] = [];
      for (const at of held.keys()) storedOrder.push({ at: stored?.heldAt.get(at) ?? -1, call: true, content: -1 });
      (stored?.unheld ?? []).forEach((content, nth) => storedOrder.push({ at: content.at, call: false, content: nth }));
      // Positions are distinct in one stored content.
      storedOrder.sort((a, b) => a.at - b.at);
      const heldCalls = [...held.keys()].sort((a, b) => a - b);
      let nextHeld = 0;
      const unheld: Map<string, string>[] = (stored?.unheld ?? []).map(() => new Map<string, string>());
      for (const entry of storedOrder) {
        if (entry.call) {
          const at = heldCalls[nextHeld++]!;
          wireOf(message.toolCalls[at]!, at);
          continue;
        }
        const renamed = unheld[entry.content]!;
        for (const id of stored!.unheld[entry.content]!.ids) if (id !== '' && !renamed.has(id)) renamed.set(id, assign(id));
      }
      // A reasoning item the request builds for its calls (OpenAI Responses,
      // with no stored content) is sent under an id of its own, which joins
      // USED, ahead of the first of its calls.
      const reasoning = new Map<string, string>();
      message.toolCalls.forEach((call, at) => {
        if (held.has(at)) return;
        if (options.reasoningIds === true && stored === null && call.reasoningId !== null && call.reasoningId !== '' && !reasoning.has(call.reasoningId)) {
          reasoning.set(call.reasoningId, assign(call.reasoningId));
        }
        wireOf(call, at);
      });
      const reasoningOf = (call: ToolCall): string | null => (call.reasoningId === null ? null : reasoning.get(call.reasoningId) ?? call.reasoningId);

      const changed = wires.some((wire, at) => wire.id !== message.toolCalls[at]!.id || wire.resultId !== message.toolCalls[at]!.resultId
        || reasoningOf(message.toolCalls[at]!) !== message.toolCalls[at]!.reasoningId
        || [...wire.held].some(([original, sent]) => original !== sent))
        || unheld.some((renamed) => [...renamed].some(([original, sent]) => original !== sent));
      if (changed && stored !== null) {
        const calls = message.toolCalls.map((call, at) => {
          const wire = wires[at]!;
          return wire.id === call.id && wire.resultId === call.resultId
            ? call
            : new ToolCall(wire.id, call.name, call.arguments, wire.resultId, call.reasoningId, call.reasoningSummary, renamedItemId(call, wire.id));
        });
        const sent = message.carryOptionsTo(new AssistantMessage(message.content, calls, stored.rewrite(wires, unheld), message.toolApprovalRequests));
        // Its replayed content is still reported as the stored turn's.
        replayedFrom(sent, message);
        out[index] = sent;
      } else if (changed) {
        const calls = message.toolCalls.map((call, at) => {
          const wire = wires[at]!;
          return wire.id === call.id && wire.resultId === call.resultId && reasoningOf(call) === call.reasoningId
            ? call
            : new ToolCall(wire.id, call.name, call.arguments, wire.resultId, reasoningOf(call), call.reasoningSummary, renamedItemId(call, wire.id));
        });
        const sent = message.carryOptionsTo(new AssistantMessage(message.content, calls, message.additionalContent, message.toolApprovalRequests));
        replayedFrom(sent, message);
        out[index] = sent;
      }

      const entries: Entry[] = message.toolCalls.map((call, at): Entry => ({ key: call.id, call, wire: wires[at]!, ids: null }));
      (stored?.unheld ?? []).forEach((content, at) => {
        if (content.key !== null && content.key !== '') entries.push({ key: content.key, call: null, wire: null, ids: unheld[at]!, states: content.states ?? null, repeats: content.states !== undefined && unheldIdsOf(content, resultIds).some((id) => repeated.has(id)) });
      });
      if (entries.length === 0) continue;

      const continues: boolean = options.runs === true && inRun && latest !== null;
      if (!continues) refuseUnpaired(latest, options.unanswered);
      latest = continues ? latest! : { byKey: new Map(), byResultId: new Map(), sharing: new Map(), answeredCalls: new Set(), answeredStored: new Set(), stored: new Set(), answered: new Map() };
      for (const entry of entries) {
        const list = latest.byKey.get(entry.key);
        if (list === undefined) latest.byKey.set(entry.key, [entry]);
        else list.push(entry);
        if (entry.call === null) latest.stored.add(entry.key);
        const resultId = entry.call?.resultId ?? null;
        if (resultIds && resultId !== null && resultId !== '' && !latest.byResultId.has(resultId)) latest.byResultId.set(resultId, entry.key);
        if (resultIds && resultId !== null && resultId !== '' && entry.call !== null) {
          const sharing = latest.sharing.get(resultId);
          if (sharing === undefined) latest.sharing.set(resultId, [entry.call]);
          else sharing.push(entry.call);
        }
      }
      inRun = options.runs === true;
    } else if (message.type === 'user') {
      // A user message ends the turn: a result after it answers no call
      // before it (a late answer), whether or not that call was answered.
      refuseUnpaired(latest, options.unanswered);
      latest = null;
      inRun = false;
    } else if (message.type === 'tool_result') {
      const results = message.toolResults.map((result) => {
        // A result with an empty id names no call by it: left as it is, for
        // the map's own pairing to decide, unless on Responses it carries a
        // call_id, which it pairs by.
        if (result.toolCallId === '' && !(resultIds && result.toolCallResultId !== null && result.toolCallResultId !== '')) return result;
        const entry = pairedCall(latest, result, resultIds, repeated);
        if (entry === null) {
          // Names no call of the message it answers: sent under its own id,
          // unless an id it names was already sent, when it could answer
          // either. Only the id the wire carries joins USED.
          const sent = resultIds ? result.toolCallResultId ?? result.toolCallId : result.toolCallId;
          const names = (ids: ReadonlySet<string>): boolean => ids.has(result.toolCallId) || (resultIds && result.toolCallResultId !== null && ids.has(result.toolCallResultId));
          // A request continuing a stored response may open with results
          // answering that response's calls, which the body does not carry:
          // each under a call_id of its own, shared with no call of the body.
          if (!seenAssistant && resultIds && options.continuesResponse === true && !names(known)) {
            if (used.has(sent)) {
              flag(options.unanswered);
              if (options.unanswered !== undefined) options.unanswered.repeated = true;
            } else used.add(sent);
            return result;
          }
          if (used.has(result.toolCallId)) throw PrismError.duplicateToolCallId();
          reserve(sent);
          // One naming no call of its own step or an earlier one (none at
          // all, or only a later step's) answers nothing: refused once every
          // other check has run.
          if (!names(seen)) flag(options.unanswered);
          return result;
        }
        let toolCallId: string;
        let rid: string | null;
        if (entry.call === null || entry.wire === null) {
          // Replayed content holding no call: its ids as that content is sent.
          const ids = entry.ids!;
          toolCallId = ids.get(result.toolCallId) ?? result.toolCallId;
          rid = resultIds && result.toolCallResultId !== null ? ids.get(result.toolCallResultId) ?? result.toolCallResultId : result.toolCallResultId;
        } else {
          const { call, wire } = entry;
          toolCallId = result.toolCallId === call.id ? wire.id : result.toolCallId;
          // A result id is renamed only when it is one of its call's ids; any
          // other is left as it is, for the map's own pairing check to refuse.
          rid = resultIds && result.toolCallResultId !== null ? wireIdOf(call, wire, result.toolCallResultId) : result.toolCallResultId;
        }
        return toolCallId === result.toolCallId && rid === result.toolCallResultId
          ? result
          : new ToolResult(toolCallId, result.toolName, result.args, result.result, rid, result.artifacts);
      });
      if (results.some((result, at) => result !== message.toolResults[at])) {
        out[index] = message.carryOptionsTo(new ToolResultMessage(results, message.toolApprovalResponses));
      }
      if (message.toolResults.length > 0) inRun = false;
    }
  }

  refuseUnpaired(latest, options.unanswered);

  return out;
}

/**
 * Something a result may answer: one of the message's calls, or replayed
 * content holding no call (`call` null, with its wire ids by stored id), by
 * the id a result names it by.
 */
interface Entry {
  readonly key: string;
  readonly call: ToolCall | null;
  readonly wire: WireCall | null;
  readonly ids: ReadonlyMap<string, string> | null;
  /** For content holding no call, the call it states (see UnheldContent). */
  readonly states?: ToolCall | null;
  /** For content holding no call, whether an id it is counted under repeats in the request (see repeatedCallIds()). */
  readonly repeats?: boolean;
}

/**
 * The calls of the latest turn by the id a result names them by (and, on
 * Responses, a call_id to that id), the ids of its replayed content holding
 * no call, and how many results each id has had.
 */
interface Latest {
  readonly byKey: Map<string, Entry[]>;
  readonly byResultId: Map<string, string>;
  /** On Responses, per call_id, the calls of the turn sent under it, in order. */
  readonly sharing: Map<string, ToolCall[]>;
  /** The calls a result has answered, whichever way it found them. */
  readonly answeredCalls: Set<ToolCall>;
  /** The replayed content holding no call that a result answered. */
  readonly answeredStored: Set<Entry>;
  readonly stored: Set<string>;
  readonly answered: Map<string, number>;
}

/**
 * The one place a result is paired with a call: the next unanswered call of
 * the latest turn with the id the result names, strictly in message order;
 * on Responses, failing that (or for a result with an empty id), the call
 * sent under its result id (call_id); failing a call, replayed content
 * holding no call that the result names (by its id, or on Responses by its
 * result id). Content holding no call takes no result when a call shares its
 * id. Null when the turn has nothing it names.
 *
 * @throws PrismError code `duplicate_tool_call_id` when everything it names
 *   is already answered, or when several calls share its id (or, on
 *   Responses, its call_id) and its own id, name or arguments are not those
 *   of the call it takes in order.
 */
function pairedCall(latest: Latest | null, result: ToolResult, resultIds: boolean, repeated: ReadonlySet<string> = new Set()): Entry | null {
  if (latest === null) return null;
  const rid = result.toolCallResultId;
  const byCallId = resultIds && rid !== null && rid !== '';
  // Where several calls of the turn share one call_id, a result carrying it
  // finds the first of them no result has answered, and one whose own id
  // names neither of that call's ids (its id, its call_id), or whose name or
  // arguments are not its, contradicts it. An empty id names nothing.
  const sharing = byCallId ? latest.sharing.get(rid!) : undefined;
  if (sharing !== undefined && sharing.length > 1) {
    const found = sharing.find((call) => !latest.answeredCalls.has(call));
    const ownId = result.toolCallId;
    if (found !== undefined && ((ownId !== '' && ownId !== found.id && ownId !== found.resultId) || contradicts(result, found))) throw PrismError.duplicateToolCallId();
  }
  // An empty id is no id: such a result names its call by its call_id alone.
  if (result.toolCallId === '' && sharing !== undefined) return answeredByCallId(latest, sharing, result, repeated);
  let key = result.toolCallId;
  let named = key === '' ? [] : latest.byKey.get(key) ?? [];
  // On Responses a result pairs by its call_id: one whose id names no call of
  // the turn answers the call sent under that call_id, unless its own tool
  // name says it answers another.
  const byResultId = resultIds && rid !== null ? latest.byResultId.get(rid) : undefined;
  const viaResultId = named.length === 0 && byResultId !== undefined;
  if (viaResultId && byResultId !== undefined) {
    // Calls with no id of their own are found by their call_id alone.
    if (byResultId === '' && sharing !== undefined) return answeredByCallId(latest, sharing, result, repeated);
    key = byResultId;
    named = latest.byKey.get(key) ?? [];
  } else if (named.length === 0 && resultIds && rid !== null && latest.stored.has(rid)) {
    key = rid;
    named = (latest.byKey.get(key) ?? []).filter((entry) => entry.call === null);
  }
  if (named.length === 0) return null;
  // Replayed content holding no call that shares an id with a call of its
  // message takes no result: a result naming the id answers the calls, and
  // one past them is refused below. (On Responses, a stored item sharing a
  // call's call_id lends it nothing either: the map refuses a result id that
  // is not its call's own.)
  if (named.some((entry) => entry.call !== null)) named = named.filter((entry) => entry.call !== null);
  const taken = latest.answered.get(key) ?? 0;
  if (taken >= named.length) throw PrismError.duplicateToolCallId();
  const chosen = named[taken]!;
  const stated = chosen.call ?? chosen.states ?? null;
  // Where an id is shared (in its turn, or anywhere in the request), a
  // result must not contradict the call it takes. Only the arguments of a
  // call whose ids appear once in the whole request are never compared;
  // found only by its call_id, a result naming another tool does not answer it.
  const shared = named.length > 1 || (chosen.call !== null ? repeatsIn(repeated, chosen.call, resultIds) : chosen.repeats === true);
  if (shared && stated !== null && contradicts(result, stated)) throw PrismError.duplicateToolCallId();
  if (viaResultId && stated !== null && namesOtherTool(result, stated)) throw PrismError.duplicateToolCallId();
  latest.answered.set(key, taken + 1);
  if (chosen.call !== null) latest.answeredCalls.add(chosen.call);
  else latest.answeredStored.add(chosen);
  return chosen;
}

/**
 * The call a Responses result found by its call_id alone answers: the first
 * of the calls sent under it that no result has answered, in order. A
 * result naming another tool contradicts it, and, where several share the
 * call_id, so do arguments that are not the call's.
 *
 * @throws PrismError code `duplicate_tool_call_id` when every such call is
 *   answered, when the result contradicts the call, or when the call has an
 *   id whose results are not yet up to it (they take its calls in order)
 */
function answeredByCallId(latest: Latest, sharing: readonly ToolCall[], result: ToolResult, repeated: ReadonlySet<string>): Entry {
  const found = sharing.find((call) => !latest.answeredCalls.has(call));
  if (found === undefined || namesOtherTool(result, found) || ((sharing.length > 1 || repeatsIn(repeated, found, true)) && contradicts(result, found))) throw PrismError.duplicateToolCallId();
  const calls = (latest.byKey.get(found.id) ?? []).filter((entry) => entry.call !== null);
  const entry = calls.find((candidate) => candidate.call === found)!;
  if (found.id !== '') {
    const taken = latest.answered.get(found.id) ?? 0;
    if (calls[taken] !== entry) throw PrismError.duplicateToolCallId();
    latest.answered.set(found.id, taken + 1);
  }
  latest.answeredCalls.add(found);
  return entry;
}

/**
 * The ids (and, with `resultIds`, call_ids, kept apart) more than one tool
 * call of the request carries, counting replayed content that holds no call
 * but states one (a stored tool_use block, a stored function_call item) as
 * a call under its ids.
 */
function repeatedCallIds(messages: readonly Message[], resultIds: boolean, storedOf: (message: AssistantMessage) => StoredWireIds | null): Set<string> {
  const seen = new Set<string>();
  const repeated = new Set<string>();
  const count = (id: string | null): void => {
    if (id === null || id === '') return;
    if (seen.has(id)) repeated.add(id);
    seen.add(id);
  };
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    for (const call of message.toolCalls) {
      count(call.id);
      // On Responses a call is also sent under its call_id (its result id, else its id).
      if (resultIds) count(`\u0000${call.resultId ?? call.id}`);
    }
    for (const content of storedOf(message)?.unheld ?? []) {
      if (content.states !== undefined) for (const id of unheldIdsOf(content, resultIds)) count(id);
    }
  }
  return repeated;
}

/**
 * The ids replayed content holding no call is counted under when finding
 * repeated ids: the id a result names it by and, on Responses, where that is
 * its call_id (counted apart, as a call's), the item id it sends besides.
 */
function unheldIdsOf(content: UnheldContent, resultIds: boolean): string[] {
  if (content.key === null || content.key === '') return [];
  if (!resultIds) return [content.key];
  const others = [...content.ids];
  // Its call_id is sent once among its ids; what remains is its item id, if any.
  const at = others.indexOf(content.key);
  if (at !== -1) others.splice(at, 1);
  return [`\u0000${content.key}`, ...others.filter((id) => id !== '')];
}

/** Whether `call`'s id (or, with `resultIds`, its call_id) is one more than one call of the request carries. */
function repeatsIn(repeated: ReadonlySet<string>, call: ToolCall, resultIds: boolean): boolean {
  return repeated.has(call.id) || (resultIds && repeated.has(`\u0000${call.resultId ?? call.id}`));
}

/** Whether a result names a tool that is not the call's (a result naming none says nothing). */
function namesOtherTool(result: ToolResult, call: ToolCall): boolean {
  return result.toolName !== '' && result.toolName !== call.name;
}

/**
 * Whether a result says it answers another call than `call`: a tool name that
 * is not the call's, or arguments that are not the call's. A result with no
 * name or no arguments (absent, or {}) of its own says nothing; arguments it
 * does state contradict a call whose arguments cannot be read.
 */
function contradicts(result: ToolResult, call: ToolCall): boolean {
  if (result.toolName !== '' && result.toolName !== call.name) return true;
  // By the canonical key of each (see canonicalKey()).
  const given = keyOrNull(result.args);
  if (given === null || given === canonicalKey({})) return false;
  const own = call.argumentsKey();

  return own === null || own !== given;
}

/** The canonical key of a result's stated arguments (see canonicalKey()), or null when they are not an object or cannot be written. */
function keyOrNull(value: unknown): string | null {
  if (value === null || typeof value !== 'object' || Array.isArray(value)) return null;
  try {
    return canonicalKey(value);
  } catch {
    return null;
  }
}

/**
 * Refused when some id of the turn has results, but fewer than it has calls:
 * which call each answers cannot be known. Content holding no call counts
 * only where no call has its id (it takes no result where one does). On
 * Responses, where a result was placed by a call_id alone that several calls
 * share, every one of them must be answered.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 * Replayed content carrying a call no tool call holds and no result answers
 * is reported through `unanswered`.
 */
function refuseUnpaired(latest: Latest | null, unanswered?: { found: boolean }): void {
  if (latest === null) return;
  for (const [key, taken] of latest.answered) {
    const named = latest.byKey.get(key) ?? [];
    const calls = named.filter((entry) => entry.call !== null).length;
    if (taken < (calls > 0 ? calls : named.length)) throw PrismError.duplicateToolCallId();
  }
  // Where several calls share a call_id and results answer some of them,
  // every one must be answered: with fewer results, which call each answers
  // cannot be known.
  for (const sharing of latest.sharing.values()) {
    if (sharing.length > 1 && sharing.some((call) => latest.answeredCalls.has(call)) && sharing.some((call) => !latest.answeredCalls.has(call))) throw PrismError.duplicateToolCallId();
  }
  // Replayed content carrying a call that no tool call of its message holds
  // and no result answers is a call the host never saw and never answered,
  // and a client call no result answers leaves the turn open: neither is
  // sent (the map refuses them, after its own checks). A call whose
  // arguments cannot be used is the map's own refusal; content stating no
  // call (a server tool use) is not counted.
  for (const named of latest.byKey.values()) {
    if (unanswered === undefined) break;
    if (named.some((entry) => (entry.call === null ? !latest.answeredStored.has(entry) : !latest.answeredCalls.has(entry.call) && !entry.call.hasMalformedArguments()))) unanswered.found = true;
  }
}

/** Marks the request as holding a turn that is not complete (see WireIdOptions.unanswered). */
function flag(unanswered: { found: boolean } | undefined): void {
  if (unanswered !== undefined) unanswered.found = true;
}

/** Every id the calls of `messages`, and the stored content they are replayed with, carry. */
function knownIds(messages: readonly Message[], storedOf: (message: AssistantMessage) => StoredWireIds | null): Set<string> {
  const known = new Set<string>();
  const add = (id: string | null): void => { if (id !== null && id !== '') known.add(id); };
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    for (const call of message.toolCalls) {
      add(call.id);
      add(call.resultId);
    }
    const stored = storedOf(message);
    for (const ids of stored?.held.values() ?? []) ids.forEach(add);
    for (const content of stored?.unheld ?? []) content.ids.forEach(add);
  }
  return known;
}

/**
 * The n-th candidate for a renamed id.
 *
 * The shared form: `<id>_<n>` when `<id>` is entirely [A-Za-z0-9_-] and the
 * result is at most 64 characters; otherwise `<p>_<h>`, where `<h>` is the
 * first 16 lowercase hex characters of SHA-256 over the UTF-8 bytes of `<id>`,
 * U+000A and decimal `<n>`, and `<p>` is `<id>` with every other character
 * removed, cut to its first 47, or `id` when nothing is left.
 *
 * Mistral's form (it takes nine characters of [a-zA-Z0-9]): D[H[i] mod 62]
 * for i = 0..8, over the same SHA-256 H, with D the digits, then lowercase,
 * then uppercase letters.
 */
export function wireCandidate(id: string, n: number, form: WireIdForm = 'default'): string {
  const digest = createHash('sha256').update(`${id}\n${n}`, 'utf8').digest();
  if (form === 'mistral') {
    let out = '';
    for (let at = 0; at < 9; at += 1) out += MISTRAL_ALPHABET[digest[at]! % 62];
    return out;
  }
  let kept = '';
  for (const char of id) if (inAlphabet(char)) kept += char;
  const simple = `${id}_${n}`;
  if (kept.length === id.length && simple.length <= MAX_WIRE_ID) return simple;

  return `${kept.slice(0, 47) || 'id'}_${digest.toString('hex').slice(0, 16)}`;
}

const MAX_WIRE_ID = 64;
const MISTRAL_ALPHABET = '0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ';

/** Whether `char` is one of [A-Za-z0-9_-]. */
function inAlphabet(char: string): boolean {
  return (char >= 'a' && char <= 'z') || (char >= 'A' && char <= 'Z') || (char >= '0' && char <= '9') || char === '_' || char === '-';
}

/**
 * The item id a call is sent with once its id is sent as `id`: a call whose
 * item id is its id carries that id renamed with it; a call with no item id
 * still has none.
 */
function renamedItemId(call: ToolCall, id: string): string | null {
  if (call.providerItemId === null) return null;

  return call.providerItemId === call.id ? id : call.providerItemId;
}
