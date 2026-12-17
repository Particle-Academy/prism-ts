import { createHash } from 'node:crypto';
import type { JsonObject } from '../../json.js';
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
 *   - The first occurrence of an id is sent as it is. A later call whose id is
 *     in USED is sent under the first candidate not in USED, for n = 1, 2, ...
 *     (see {@link wireCandidate}); the chosen id joins USED.
 *   - A result pairs only with the LATEST assistant message that has tool
 *     calls before it (on OpenAI Responses, the latest run of calls no result
 *     came between, whatever assistant messages did), and takes its call's
 *     wire ids. Replayed content holding no call counts as a call of its
 *     message, answered under its ids as stored. Results naming one id
 *     answer that id's calls there in order. For an id called k times there
 *     with r results, 0 < r < k or r > k is refused; r = 0 is sent.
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
 * What an assistant message's replayed provider content emits, as one map
 * reads it: the ids sent by content that holds none of the message's calls
 * (`foreign`); for content holding a call, by the call's position, the ids it
 * sends that are neither the call's id nor its result id (`held`); and how to
 * rewrite the content once each call's wire ids are known, so that content
 * holding a call is sent under that call's wire ids.
 */
export interface StoredWireIds {
  readonly foreign: readonly string[];
  /** The ids a result names to answer replayed content holding no call. */
  readonly calls: readonly string[];
  readonly held: ReadonlyMap<number, readonly string[]>;
  rewrite(wires: readonly WireCall[]): Readonly<JsonObject>;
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
   * Whether a turn is a run of calls that only a result ends (OpenAI
   * Responses, as the reference reads it), rather than one assistant message.
   */
  readonly runs?: boolean;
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

  for (const [index, message] of messages.entries()) {
    if (message.type === 'assistant') {
      const stored = options.stored?.(message) ?? null;
      for (const id of stored?.foreign ?? []) reserve(id);
      const storedCalls = (stored?.calls ?? []).map((key): Entry => ({ key, call: null, wire: null }));
      if (message.toolCalls.length === 0 && storedCalls.length === 0) continue;

      const continues: boolean = options.runs === true && inRun && latest !== null;
      if (!continues) refuseUnpaired(latest);
      const wires = message.toolCalls.map((call, at): WireCall => {
        const id = assign(call.id);
        const resultId = !resultIds || call.resultId === null ? call.resultId : call.resultId === call.id ? id : assign(call.resultId);
        const held = new Map<string, string>();
        for (const other of stored?.held.get(at) ?? []) {
          if (other !== call.id && other !== call.resultId && !held.has(other)) held.set(other, assign(other));
        }
        return { id, resultId, held };
      });
      const entries: Entry[] = [...message.toolCalls.map((call, at): Entry => ({ key: call.id, call, wire: wires[at]! })), ...storedCalls];
      latest = continues ? latest! : { byKey: new Map(), stored: new Set(), answered: new Map() };
      for (const entry of entries) {
        const list = latest.byKey.get(entry.key);
        if (list === undefined) latest.byKey.set(entry.key, [entry]);
        else list.push(entry);
        if (entry.call === null) latest.stored.add(entry.key);
      }
      inRun = options.runs === true;
      if (message.toolCalls.length === 0) continue;

      const changed = wires.some((wire, at) => wire.id !== message.toolCalls[at]!.id || wire.resultId !== message.toolCalls[at]!.resultId
        || [...wire.held].some(([original, sent]) => original !== sent));
      const additional = stored !== null && changed ? stored.rewrite(wires) : message.additionalContent;
      if (!changed && additional === message.additionalContent) continue;
      const calls = message.toolCalls.map((call, at) => {
        const wire = wires[at]!;
        return wire.id === call.id && wire.resultId === call.resultId
          ? call
          : new ToolCall(wire.id, call.name, call.arguments, wire.resultId, call.reasoningId, call.reasoningSummary);
      });
      const sent = message.carryOptionsTo(new AssistantMessage(message.content, calls, additional, message.toolApprovalRequests));
      // Its replayed content is still reported as the stored turn's.
      replayedFrom(sent, message);
      out[index] = sent;
    } else if (message.type === 'tool_result') {
      const results = message.toolResults.map((result) => {
        // A result with an empty id names no call by it: left as it is, for
        // the map's own pairing to decide.
        if (result.toolCallId === '') return result;
        const entry = pairedCall(latest, result, resultIds);
        if (entry === null) {
          // Names no call of the message it answers: sent under its own id,
          // unless an id it names was already sent, when it could answer
          // either. Only the id the wire carries joins USED.
          const sent = resultIds ? result.toolCallResultId ?? result.toolCallId : result.toolCallId;
          if (result.toolCallId !== '' && used.has(result.toolCallId)) throw PrismError.duplicateToolCallId();
          reserve(sent);
          return result;
        }
        // Replayed content holding no call is sent under its ids as stored.
        if (entry.call === null || entry.wire === null) return result;
        const { call, wire } = entry;
        const toolCallId = result.toolCallId === call.id ? wire.id : result.toolCallId;
        // A result id is renamed only when it is one of its call's ids; any
        // other is left as it is, for the map's own pairing check to refuse.
        const rid = resultIds && result.toolCallResultId !== null ? wireIdOf(call, wire, result.toolCallResultId) : result.toolCallResultId;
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

  refuseUnpaired(latest);

  return out;
}

/** A call a result may answer: one of the message's calls, or replayed content holding no call (`call` null), by the id a result names it by. */
interface Entry {
  readonly key: string;
  readonly call: ToolCall | null;
  readonly wire: WireCall | null;
}

/** The calls of the latest turn by the id a result names them by, the ids of its replayed content holding no call, and how many results each id has had. */
interface Latest {
  readonly byKey: Map<string, Entry[]>;
  readonly stored: Set<string>;
  readonly answered: Map<string, number>;
}

/**
 * The one place a result is paired with a call: the next unanswered call of
 * the latest turn whose id the result names, in order; failing that, replayed
 * content holding no call that the result names (by its id, or on Responses
 * by its result id). Null when the turn has nothing it names.
 *
 * @throws PrismError code `duplicate_tool_call_id` when everything it names
 *   is already answered.
 */
function pairedCall(latest: Latest | null, result: ToolResult, resultIds: boolean): Entry | null {
  if (latest === null) return null;
  const rid = result.toolCallResultId;
  let key = result.toolCallId;
  let named = latest.byKey.get(key) ?? [];
  if (named.length === 0 && resultIds && rid !== null && latest.stored.has(rid)) {
    key = rid;
    named = (latest.byKey.get(key) ?? []).filter((entry) => entry.call === null);
  }
  if (named.length === 0) return null;
  // A result naming both a call and replayed content holding no call, by its
  // id or, on Responses, by its result id, could answer either.
  const namesCall = named.some((entry) => entry.call !== null);
  if (namesCall && latest.stored.has(key)) throw PrismError.duplicateToolCallId();
  if (namesCall && resultIds && rid !== null && rid !== key && latest.stored.has(rid)) throw PrismError.duplicateToolCallId();
  const taken = latest.answered.get(key) ?? 0;
  if (taken >= named.length) throw PrismError.duplicateToolCallId();
  latest.answered.set(key, taken + 1);
  return named[taken]!;
}

/**
 * Refused when some id of the turn has results, but fewer than it has calls:
 * which call each answers cannot be known.
 *
 * @throws PrismError code `duplicate_tool_call_id`
 */
function refuseUnpaired(latest: Latest | null): void {
  if (latest === null) return;
  for (const [key, count] of latest.answered) {
    if (count < (latest.byKey.get(key)?.length ?? 0)) throw PrismError.duplicateToolCallId();
  }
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
