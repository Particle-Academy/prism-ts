import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// G-416 property: in every request a provider mapper builds, each tool call
// of the conversation is sent exactly once AS ITSELF (its id, its name, its
// arguments), and each tool result goes out under the id of the call whose
// arguments produced it: Anthropic tool_use / tool_result, OpenAI Responses
// function_call / function_call_output, Mistral tool_calls / tool messages.
// prism-ts ships these three providers (there is no Gemini mapper).
//
// The conversations are generated in the test, from a seeded generator
// (mulberry32): several steps, each a user turn, an assistant turn with tool
// calls, with or without stored provider content, then one result per call.
// Ids come from a small pool (so repeated, empty and provider-shaped `call_*`
// / `fc_*` ids occur, in any order) or are made distinct. Stored content
// holds some of the turn's own calls and, sometimes, a decoy: a stored call
// sharing an id with one of the turn's calls but with another name or other
// arguments, which must never stand in for that call. Each conversation is
// sent through Prism.text().withMessages() to every provider with a recording
// transport, no network.
//
// Results are drawn the same way a caller can get them wrong: a result id
// that is right, missing, or disagrees with its call (an id nothing is sent
// under, or another call's call_id); results naming no call of the request
// (with or without a result id); results sent a turn late, and in any order;
// and, sometimes, two calls of a turn with the same name and arguments.
//
// Anthropic and OpenAI refuse, before sending anything, a request in which two
// calls or two results would be sent with the same id
// (`duplicate_tool_call_id`). OpenAI also refuses a result it cannot pair with
// exactly one function_call (`unresolved_tool_result`). The oracle below
// derives both from the wire: which function_calls the request carries, under
// which call_id, and how many of them a result could be paired with (two, or
// none, is ambiguous). Every request that IS sent is then checked against the
// ground truth the generator knows: each result goes out under the call_id of
// the very call it answers.
//
// Normal CI runs a fixed seed set. PRISM_PROPERTY_EXAMPLES sets how many
// conversations, PRISM_PROPERTY_BASE_SEED where they start.

const DEFAULT_EXAMPLES = 1000;
const FIXED_BASE_SEED = 0x416;

function setting(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  if (!/^[0-9]+$/.test(raw)) throw new Error(`${name} must be a whole number, got '${raw}'`);
  return Number(raw);
}

class Rng {
  #state: number;
  constructor(seed: number) { this.#state = seed >>> 0; }
  next(): number {
    this.#state = (this.#state + 0x6d2b79f5) >>> 0;
    let t = this.#state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  int(min: number, max: number): number { return min + Math.floor(this.next() * (max - min + 1)); }
  chance(p: number): boolean { return this.next() < p; }
  pick<T>(items: readonly T[]): T { return items[Math.floor(this.next() * items.length)]!; }
  shuffle<T>(items: readonly T[]): T[] {
    const out = [...items];
    for (let i = out.length - 1; i > 0; i -= 1) { const j = Math.floor(this.next() * (i + 1)); [out[i], out[j]] = [out[j]!, out[i]!]; }
    return out;
  }
}

// Plain ids, an empty one, and ids shaped like the provider's call ids
// (`call_*`) and item ids (`fc_*`), so a call's own id can collide with
// another call's result id or with a stored item's id.
const ID_POOL = ['a', 'b', '', 'toolu_1', 'call_a', 'call_', 'fc_a'];

/** What a provider sent as one call: the id its result must carry, the name, the canonical arguments. */
interface Sent { key: string; name: string; args: string }

/** What one assistant turn must send, per provider. */
interface Expected { anthropic: Sent[]; openai: Sent[] }

/** A result as sent: the id it goes out under, and its content. */
interface Delivered { key: string; content: string }

interface Shape {
  steps: number; repeated: boolean; empty: boolean; blocks: boolean; items: boolean; fallback: boolean; thinking: boolean;
  partial: boolean; noResultId: boolean; mixed: boolean; streamShape: boolean; itemIdShape: boolean; decoy: boolean;
  malformed: boolean; malformedUncertain: boolean; malformedIdShared: boolean; droppedResultId: boolean; wrongResultId: boolean; ghost: boolean; ghostPassThrough: boolean; late: boolean; identical: boolean;
  anthropicCollides: boolean; openaiCollides: boolean; openaiUnresolved: boolean;
}

/** An OpenAI function_call the request must carry: the call it is (null for a stored item holding none), its call_id, its item id if any. */
interface Emitted { call: ToolCall | null; wire: string; itemId: string | undefined }

/** A result of the conversation: the call it really answers (null when it names none), and what it was sent with. */
interface Answer { call: ToolCall | null; toolCallId: string; resultId: string | null; content: string }

const canonical = (args: JsonValue): string => JSON.stringify(args);

/** A call's arguments as sent once answered: {} when they cannot be parsed. */
const argsOf = (call: ToolCall): JsonObject => (call.hasMalformedArguments() ? {} : call.parsedArguments());

/**
 * One conversation, what it is made of (for the coverage check), what each
 * provider must send for it, and the refusal each must give, if any.
 *
 * Calls: a call is sent as itself, by its stored content when that holds it
 * (same id, name and arguments; Anthropic replays tool_use blocks only from
 * the last fallback block on; an OpenAI item holds a call only under a
 * non-empty call_id), otherwise appended. A stored item that holds no call is
 * replayed as stored. OpenAI's call_id for a call is its result id, else its
 * own id (G-432), except for a call held by a stored item, which keeps that
 * item's call_id.
 *
 * Results, OpenAI: the candidate function_calls a result could be paired with
 * are those that are the call it names (by id), and those sent under the
 * call_id it carries. With a result id, the pairing is sound when every
 * candidate is the call it names and one of them is sent under that call_id;
 * when there is no candidate at all, the result is passed through as given
 * (it answers a call the server holds). Without a result id, it is sound when
 * exactly one function_call is the call it names, it is sent under a
 * non-empty call_id, and no other function_call is sent under the result's
 * own id. Anything else is two candidate pairings or none: refused.
 */
function generate(seed: number): { messages: Message[]; shape: Shape; expected: Expected[]; anthropicWant: string | null; openaiWant: Set<string>; openaiResults: Delivered[]; anthropicResults: Delivered[] } {
  const rng = new Rng(seed);
  const messages: Message[] = [];
  const shape: Shape = {
    steps: 0, repeated: false, empty: false, blocks: false, items: false, fallback: false, thinking: false,
    partial: false, noResultId: false, mixed: false, streamShape: false, itemIdShape: false, decoy: false,
    malformed: false, malformedUncertain: false, malformedIdShared: false, droppedResultId: false, wrongResultId: false, ghost: false, ghostPassThrough: false, late: false, identical: false,
    anthropicCollides: false, openaiCollides: false, openaiUnresolved: false,
  };
  const expected: Expected[] = [];
  const emitted: Emitted[] = [];
  const answers: Answer[] = [];
  // A replayed stored tool_use without a non-empty id is refused outright.
  let anthropicInvalid = false;
  // Most conversations draw ids distinct across the whole conversation;
  // the others draw from the pool as is, so ids repeat and collide.
  const distinct = rng.chance(0.6);
  const steps = rng.int(1, 3);
  shape.steps = steps;
  let late: ToolResult[] = [];
  for (let step = 0; step < steps; step += 1) {
    messages.push(new UserMessage(`Question ${step}.`));
    const count = rng.int(1, 3);
    const ids = Array.from({ length: count }, (_, at) => (distinct ? `${rng.pick(ID_POOL)}~${step}.${at}` : rng.pick(ID_POOL)));
    if (new Set(ids).size < ids.length) shape.repeated = true;
    if (ids.includes('')) shape.empty = true;
    // Arguments are unique per call, except that, sometimes, the second call
    // of a turn has the first one's name and arguments.
    const calls = ids.map((id, at) => new ToolCall(id, rng.pick(['lookup', 'search']), { q: `${step}-${at}` }, rng.chance(0.25) ? null : `call_${id}`));
    // Now and then, arguments that cannot be parsed: sent as {} once
    // answered, refused (malformed_tool_call_arguments) otherwise. Such a call
    // is never stored.
    calls.forEach((call, at) => {
      if (rng.chance(0.06)) { calls[at] = new ToolCall(call.id, call.name, '{bad', call.resultId); shape.malformed = true; }
    });
    if (calls.length > 1 && rng.chance(0.2)) {
      const [first, second] = calls as [ToolCall, ToolCall];
      calls[1] = new ToolCall(second.id, first.name, argsOf(first), second.resultId);
      shape.identical = true;
    }
    if (calls.some((call) => call.resultId === null)) shape.noResultId = true;
    if (calls.some((call) => call.resultId === null) && calls.some((call) => call.resultId !== null)) shape.mixed = true;
    const resultKeys = new Map<ToolCall, string>();
    const turn: Expected = { anthropic: [], openai: [] };
    const text = rng.chance(0.6) ? `Looking ${step}.` : '';
    const additional: JsonObject = {};

    /** A stored call sharing `call`'s id but not its name or not its arguments. */
    const decoyOf = (call: ToolCall): { name: string; args: JsonObject } => (rng.chance(0.5)
      ? { name: 'other', args: argsOf(call) }
      : { name: call.name, args: { q: `decoy-${step}` } });

    const anthropicHeld = new Set<ToolCall>();
    if (rng.chance(0.6)) {
      // Anthropic blocks: text, thinking, a fallback block, some of the turn's
      // own tool_use blocks and perhaps a decoy, in a random order.
      const blocks: JsonObject[] = [];
      const own = new Map<JsonObject, ToolCall>();
      for (const call of calls) {
        if (!rng.chance(0.5) || call.hasMalformedArguments()) continue;
        const block = { type: 'tool_use', id: call.id, name: call.name, input: argsOf(call) };
        own.set(block, call);
        blocks.push(block);
      }
      if (rng.chance(0.3)) {
        const target = rng.pick(calls);
        const decoy = decoyOf(target);
        blocks.push({ type: 'tool_use', id: target.id, name: decoy.name, input: decoy.args });
        shape.decoy = true;
      }
      if (text !== '') blocks.push({ type: 'text', text });
      if (rng.chance(0.4)) { blocks.push({ type: 'thinking', thinking: 'Thinking.', signature: 'sig' }); shape.thinking = true; }
      if (rng.chance(0.3)) { blocks.push({ type: 'fallback' }); shape.fallback = true; }
      const shuffled = rng.shuffle(blocks);
      additional.content_blocks = shuffled;
      shape.blocks = true;
      // Replayed tool_use blocks: those from the last fallback block on.
      const fallback = shuffled.map((block) => block.type).lastIndexOf('fallback');
      shuffled.forEach((block, index) => {
        if (block.type !== 'tool_use' || index < fallback) return;
        if (block.id === '') anthropicInvalid = true;
        const call = own.get(block);
        if (call !== undefined) anthropicHeld.add(call);
        turn.anthropic.push({ key: String(block.id), name: String(block.name), args: canonical(block.input as JsonValue) });
      });
    }
    for (const call of calls) if (!anthropicHeld.has(call)) turn.anthropic.push({ key: call.id, name: call.name, args: canonical(argsOf(call)) });
    if (calls.length > anthropicHeld.size) shape.partial = true;

    const openaiHeld = new Set<ToolCall>();
    if (rng.chance(0.6)) {
      // OpenAI output items: reasoning, the message, some of the turn's own
      // calls and perhaps a decoy. A call with no result id is stored in
      // either shape: the stream's (the call's id is the item's call_id) or
      // under its item id with a call_id the call does not know.
      const own: JsonObject[] = [];
      for (const call of calls) {
        if (!rng.chance(0.5) || call.hasMalformedArguments()) continue;
        const args = JSON.stringify(argsOf(call));
        let item: { type: string; id: string; call_id: string; name: string; arguments: string };
        if (call.resultId !== null) {
          item = { type: 'function_call', id: `fc_${call.id}`, call_id: call.resultId, name: call.name, arguments: args };
        } else if (rng.chance(0.5)) {
          shape.streamShape = true;
          item = { type: 'function_call', id: `fc_${call.id}`, call_id: call.id, name: call.name, arguments: args };
        } else {
          shape.itemIdShape = true;
          resultKeys.set(call, `c_${call.id}`);
          item = { type: 'function_call', id: call.id, call_id: `c_${call.id}`, name: call.name, arguments: args };
        }
        own.push(item);
        turn.openai.push({ key: item.call_id, name: call.name, args: canonical(argsOf(call)) });
        // An item under an empty call_id holds no call, nor does one found
        // only by an empty item id (an empty item id is no item id): it is
        // replayed as stored, and the call is appended.
        if (item.call_id === '' || item.id === '') {
          emitted.push({ call: null, wire: item.call_id, itemId: item.id });
          continue;
        }
        openaiHeld.add(call);
        emitted.push({ call, wire: item.call_id, itemId: item.id });
      }
      if (rng.chance(0.3)) {
        // A decoy shares the target's call_id, or, for a call with no result
        // id, its item id.
        const target = rng.pick(calls);
        const decoy = decoyOf(target);
        const byItemId = target.resultId === null && rng.chance(0.5);
        const item = byItemId
          ? { type: 'function_call', id: target.id, call_id: `d_${target.id}`, name: decoy.name, arguments: JSON.stringify(decoy.args) }
          : { type: 'function_call', id: `fd_${target.id}`, call_id: target.resultId ?? target.id, name: decoy.name, arguments: JSON.stringify(decoy.args) };
        own.push(item);
        emitted.push({ call: null, wire: item.call_id, itemId: item.id });
        turn.openai.push({ key: String(item.call_id), name: decoy.name, args: canonical(decoy.args) });
        shape.decoy = true;
      }
      const items: JsonObject[] = [];
      if (rng.chance(0.5)) items.push({ type: 'reasoning', id: `rs_${step}`, summary: [] });
      if (text !== '') items.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text }] });
      items.push(...rng.shuffle(own));
      additional.output_items = items;
      shape.items = true;
    }
    for (const call of calls) {
      if (openaiHeld.has(call)) continue;
      // Appended: only a call with a result id (and a non-empty id) carries an item id.
      emitted.push({ call, wire: call.resultId ?? call.id, itemId: call.resultId !== null && call.id !== '' ? call.id : undefined });
      turn.openai.push({ key: call.resultId ?? call.id, name: call.name, args: canonical(argsOf(call)) });
    }

    messages.push(new AssistantMessage(text, calls, additional));
    // A result carries the call_id its call is sent under; or no result id at
    // all, and is then resolved through its call; or, now and then, a result
    // id that disagrees with its call.
    const toolResults = calls.map((call, at) => {
      const right = call.resultId ?? resultKeys.get(call) ?? null;
      let resultId = right;
      const roll = rng.next();
      if (roll < 0.25) {
        resultId = null;
        if (right !== null) shape.droppedResultId = true;
      } else if (roll < 0.35) {
        const others = emitted.filter((entry) => entry.call !== null && entry.call !== call).map((entry) => entry.wire);
        resultId = others.length > 0 && rng.chance(0.5) ? rng.pick(others) : `wrong~${step}.${at}`;
        shape.wrongResultId = true;
      }
      const content = `found ${step}-${at}`;
      answers.push({ call, toolCallId: call.id, resultId, content });
      return new ToolResult(call.id, call.name, argsOf(call), content, resultId);
    });
    if (rng.chance(0.15)) {
      // A result naming no call of the request.
      const wires = emitted.map((entry) => entry.wire);
      const resultId = rng.pick([null, `ghost-result~${step}`, ...(wires.length > 0 ? [rng.pick(wires)] : [])]);
      const content = `ghost ${step}`;
      answers.push({ call: null, toolCallId: `ghost~${step}`, resultId, content });
      toolResults.push(new ToolResult(`ghost~${step}`, 'lookup', {}, content, resultId));
      shape.ghost = true;
    }
    // Some results are sent a turn late (never past the last turn), and a
    // turn's results go out in any order.
    const now = [...late];
    late = [];
    for (const result of toolResults) {
      if (step < steps - 1 && rng.chance(0.15)) { late.push(result); shape.late = true; } else now.push(result);
    }
    // Ground truth for a malformed call: it is clearly answered when its own
    // result names it in the very next results, no other call of its turn has
    // its id, and the two result ids do not disagree. Only a malformed call
    // that is not clearly answered may be refused as malformed.
    calls.forEach((call, at) => {
      if (!call.hasMalformedArguments()) return;
      const result = toolResults[at]!;
      const alone = calls.filter((other) => other.id === call.id).length === 1;
      const agree = result.toolCallResultId === null || call.resultId === null || result.toolCallResultId === call.resultId;
      if (!alone || !agree || late.includes(result)) shape.malformedUncertain = true;
    });
    if (now.length > 0) messages.push(new ToolResultMessage(rng.shuffle(now)));
    expected.push(turn);
  }
  messages.push(new UserMessage('Thanks.'));
  const repeats = (keys: readonly string[]): boolean => new Set(keys).size < keys.length;

  // Anthropic: a result goes out under the id of the call it names.
  const anthropicResults = answers.map((answer) => ({ key: answer.toolCallId, content: answer.content }));
  shape.anthropicCollides = repeats(expected.flatMap((turn) => turn.anthropic.map((sent) => sent.key))) || repeats(anthropicResults.map((r) => r.key));
  const anthropicWant = anthropicInvalid ? 'invalid_tool_call_id' : shape.anthropicCollides ? 'duplicate_tool_call_id' : null;

  // OpenAI: each result's candidate pairings, on the wire.
  const openaiResults: Delivered[] = [];
  for (const answer of answers) {
    const named = emitted.filter((entry) => entry.call !== null && entry.call.id === answer.toolCallId);
    let key: string | null;
    if (answer.resultId !== null) {
      const underIt = emitted.filter((entry) => entry.wire === answer.resultId);
      const candidates = new Set([...named, ...underIt]);
      if (candidates.size === 0) {
        key = answer.resultId;
        if (answer.call === null) shape.ghostPassThrough = true;
      } else {
        const sound = underIt.length > 0 && [...candidates].every((entry) => entry.call !== null && entry.call.id === answer.toolCallId);
        key = sound ? answer.resultId : null;
      }
    } else {
      const only = named[0];
      const crossed = emitted.some((entry) => entry !== only && entry.wire === answer.toolCallId);
      key = named.length === 1 && only !== undefined && only.wire !== '' && !crossed ? only.wire : null;
    }
    if (key === null) { shape.openaiUnresolved = true; continue; }
    openaiResults.push({ key, content: answer.content });
  }
  const itemIds = emitted.map((entry) => entry.itemId).filter((id): id is string => id !== undefined && id !== '');
  shape.openaiCollides = repeats(emitted.map((entry) => entry.wire)) || repeats(openaiResults.map((r) => r.key)) || repeats(itemIds);
  // An unresolved result is found before duplicate ids are; when both are
  // there, which one is met first depends on which call holds which item.
  // Two calls of the request sharing a non-empty id are refused first: no
  // result could say which of them it answers.
  const sharedCallId = repeats(emitted.flatMap((entry) => (entry.call !== null && entry.call.id !== '' ? [entry.call.id] : [])));
  if (sharedCallId) shape.openaiCollides = true;
  const openaiWant = new Set<string>();
  if (sharedCallId) {
    openaiWant.add('duplicate_tool_call_id');
  } else {
    if (shape.openaiUnresolved) openaiWant.add('unresolved_tool_result');
    if (shape.openaiCollides) openaiWant.add('duplicate_tool_call_id');
  }

  // Ground truth: when nothing is refused, each result answering a call goes
  // out under the call_id that very call is sent under. A pairing the rule
  // above accepts that does not do this is a fault in the rule.
  if (openaiWant.size === 0) {
    for (const answer of answers) {
      if (answer.call === null) continue;
      const own = emitted.filter((entry) => entry.call === answer.call);
      const sent = openaiResults.find((r) => r.content === answer.content);
      if (own.length !== 1 || sent === undefined || sent.key !== own[0]!.wire) throw new Error(`seed ${seed}: the oracle pairs ${JSON.stringify(answer.content)} with ${JSON.stringify(sent?.key)}, not with its own call`);
    }
  }
  // Ground truth for a malformed call on the providers that pair by id alone
  // (Anthropic, Mistral): its own result always names it, so it is answered
  // whenever no other call of the conversation has its id, however late the
  // result and whatever result ids say (they are not on those wires). Only a
  // malformed call sharing its id may be refused as malformed there.
  const callIds = messages.flatMap((message) => (message.type === 'assistant' ? message.toolCalls.map((call) => call.id) : []));
  shape.malformedIdShared = messages.some((message) => message.type === 'assistant'
    && message.toolCalls.some((call) => call.hasMalformedArguments() && callIds.filter((id) => id === call.id).length > 1));

  return { messages, shape, expected, anthropicWant, openaiWant, openaiResults, anthropicResults };
}

const BODIES: Record<string, unknown> = {
  anthropic: { id: 'msg_1', model: 'claude-sonnet-5-5', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  openai: { id: 'resp_1', model: 'gpt-5', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'cmpl-1', object: 'chat.completion', model: 'mistral-large-latest', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};
const MODELS: Record<string, string> = { anthropic: 'claude-sonnet-5-5', openai: 'gpt-5', mistral: 'mistral-large-latest' };

/** The request body sent, or the refusal raised before anything was sent. */
async function attempt(provider: string, messages: Message[]): Promise<{ body: JsonObject | null; refused: string | null; requests: number }> {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[provider] as JsonObject, rawBody: JSON.stringify(BODIES[provider]) });
  };
  try {
    await Prism.text().using(provider, MODELS[provider]!, { apiKey: 'sk-test', transport }).withMessages(messages).asText();
  } catch (error) {
    if (error instanceof PrismError && ['duplicate_tool_call_id', 'unresolved_tool_result', 'invalid_tool_call_id', 'malformed_tool_call_arguments'].includes(error.code)) return { body: null, refused: error.code, requests: calls.length };
    throw error;
  }
  return { body: JSON.parse(String(calls[0]?.body ?? '{}')) as JsonObject, refused: null, requests: calls.length };
}

/** A sent call or result, read off the request, in the turn it was sent in. */
interface Read { calls: Sent[][]; results: { key: string; content: string }[] }

function read(provider: 'anthropic' | 'openai', body: JsonObject): Read {
  const out: Read = { calls: [], results: [] };
  if (provider === 'anthropic') {
    for (const message of body.messages as JsonObject[]) {
      const blocks = Array.isArray(message.content) ? message.content as JsonObject[] : [];
      if (message.role === 'assistant') {
        out.calls.push(blocks.filter((b) => b.type === 'tool_use').map((b) => ({ key: String(b.id), name: String(b.name), args: canonical(b.input as JsonValue) })));
      }
      for (const b of blocks.filter((block) => block.type === 'tool_result')) out.results.push({ key: String(b.tool_use_id), content: String(b.content) });
    }
    return out;
  }
  // Flat input items: a turn's calls run from one user message to the next.
  let current: Sent[] | null = null;
  for (const item of body.input as JsonObject[]) {
    if (item.role === 'user') { if (current !== null) out.calls.push(current); current = null; continue; }
    if (item.type === 'function_call') {
      current ??= [];
      current.push({ key: String(item.call_id), name: String(item.name), args: canonical(JSON.parse(String(item.arguments)) as JsonValue) });
    }
    if (item.type === 'function_call_output') out.results.push({ key: String(item.call_id), content: String(item.output) });
  }
  if (current !== null) out.calls.push(current);
  return out;
}

const bag = (sent: Sent[]): string => sent.map((s) => JSON.stringify([s.key, s.name, s.args])).sort().join(' ');
const results = (delivered: Delivered[]): string => delivered.map((d) => JSON.stringify([d.key, d.content])).sort().join(' ');

/**
 * Anthropic and OpenAI: per turn, the (id, name, arguments) sent are exactly
 * the expected ones; and the results go out exactly as expected: each under
 * the id of the call it answers, once.
 */
function mismatches(provider: 'anthropic' | 'openai', body: JsonObject, expected: Expected[], want: Delivered[]): string[] {
  const sent = read(provider, body);
  const problems: string[] = [];
  expected.forEach((turn, at) => {
    const wantCalls = bag(turn[provider]);
    const got = bag(sent.calls[at] ?? []);
    if (wantCalls !== got) problems.push(`turn ${at}: expected calls [${wantCalls}] sent [${got}]`);
  });
  if (results(sent.results) !== results(want)) problems.push(`expected results [${results(want)}] sent [${results(sent.results)}]`);
  return problems;
}

/** Mistral: across the request, the tool messages answer exactly the calls sent, by id (results naming no call aside). */
function mistralUnpaired(body: JsonObject): string[] {
  const calls: string[] = [];
  const answered: string[] = [];
  for (const message of body.messages as JsonObject[]) {
    if (message.role === 'assistant' && Array.isArray(message.tool_calls)) calls.push(...(message.tool_calls as JsonObject[]).map((c) => String(c.id)));
    if (message.role === 'tool' && !String(message.tool_call_id).startsWith('ghost~')) answered.push(String(message.tool_call_id));
  }
  const sort = (ids: string[]): string => [...ids].sort().map((id) => JSON.stringify(id)).join(',');
  return sort(calls) === sort(answered) ? [] : [`calls [${sort(calls)}] results [${sort(answered)}]`];
}

describe('G-416 property: every tool call is sent once as itself, and every result under its own call', () => {
  const examples = setting('PRISM_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);
  const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

  it(`holds for ${examples} generated conversations from base seed ${base}, on anthropic, openai and mistral`, async () => {
    const seen: Shape[] = [];
    let refusedRight = 0;
    // Conversations holding a malformed call that each provider really sent.
    const malformedSent = { anthropic: 0, openai: 0, mistral: 0 };
    for (let i = 0; i < examples; i += 1) {
      const seed = (base + i) >>> 0;
      const { messages, shape, expected, anthropicWant, openaiWant, openaiResults, anthropicResults } = generate(seed);
      seen.push(shape);
      for (const provider of ['anthropic', 'openai', 'mistral'] as const) {
        const { body, refused, requests } = await attempt(provider, messages);
        const want: Set<string> = provider === 'anthropic'
          ? new Set(anthropicWant === null ? [] : [anthropicWant])
          : provider === 'openai' ? openaiWant : new Set();
        let problems: string[];
        if (refused !== null || body === null) {
          // A malformed call may be refused as such wherever its answer is not
          // certain on that provider's wire; nothing may be sent first.
          const uncertain = provider === 'openai' ? shape.malformedUncertain : shape.malformedIdShared;
          const acceptable = refused !== null && (want.has(refused) || (uncertain && refused === 'malformed_tool_call_arguments'));
          problems = acceptable && requests === 0 ? [] : [`refused with ${String(refused)} after ${requests} request(s), expected ${want.size === 0 ? 'no refusal' : [...want].join(' or ')}`];
          if (problems.length === 0) refusedRight += 1;
        } else if (want.size > 0) {
          problems = [`sent, but expected a refusal with ${[...want].join(' or ')}`];
        } else {
          problems = provider === 'mistral' ? mistralUnpaired(body) : mismatches(provider, body, expected, provider === 'openai' ? openaiResults : anthropicResults);
          if (shape.malformed) malformedSent[provider] += 1;
        }
        if (problems.length > 0) throw new Error(`${provider}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): ${problems.join('; ')}`);
      }
    }
    // The generator reaches every shape it is meant to.
    if (examples >= DEFAULT_EXAMPLES) {
      for (const key of ['repeated', 'empty', 'blocks', 'items', 'fallback', 'thinking', 'partial', 'noResultId', 'mixed', 'streamShape', 'itemIdShape', 'decoy', 'droppedResultId', 'wrongResultId', 'ghost', 'ghostPassThrough', 'late', 'identical', 'malformed', 'anthropicCollides', 'openaiCollides', 'openaiUnresolved'] as const) {
        expect(seen.some((shape) => shape[key]), key).toBe(true);
      }
      const sent = (shape: Shape): boolean => !shape.openaiCollides && !shape.openaiUnresolved;
      expect(seen.some((shape) => shape.steps > 1), 'several steps').toBe(true);
      expect(seen.some((shape) => !shape.blocks && !shape.items), 'no stored provider content').toBe(true);
      expect(seen.some((shape) => shape.items && shape.decoy && sent(shape)), 'an OpenAI decoy that is sent, not refused').toBe(true);
      expect(seen.some((shape) => shape.items && shape.noResultId && sent(shape)), 'OpenAI calls with no result id, sent').toBe(true);
      expect(seen.some((shape) => shape.itemIdShape && shape.droppedResultId && sent(shape)), 'OpenAI results with no result id resolved through a held call, sent').toBe(true);
      expect(seen.some((shape) => shape.ghostPassThrough && sent(shape)), 'an OpenAI result naming no call, passed through').toBe(true);
      expect(seen.some((shape) => shape.late && sent(shape)), 'OpenAI results a turn late, sent').toBe(true);
      expect(seen.some((shape) => shape.identical && sent(shape)), 'two identical OpenAI calls, sent').toBe(true);
      for (const provider of ['anthropic', 'openai', 'mistral'] as const) expect(malformedSent[provider], `${provider}: conversations with an answered malformed call, really sent`).toBeGreaterThan(0);
      expect(seen.some((shape) => shape.wrongResultId && shape.openaiUnresolved && !shape.openaiCollides), 'a disagreeing result id, refused as unresolved').toBe(true);
      expect(seen.some((shape) => shape.blocks && !shape.anthropicCollides), 'Anthropic stored content, sent').toBe(true);
      expect(refusedRight, 'refusals on colliding conversations').toBeGreaterThan(0);
    }
  }, 120_000);
});

// Fixed conversations, written by hand and independently of the pairing rule
// above: each one is well formed, so it MUST be sent, and every result must go
// out under its own call's call_id. These catch a rule that refuses too much,
// which the generated conversations (whose oracle follows the rule) cannot.
describe('G-416 fixed conversations that must be sent and pair', () => {
  const fc = (id: string, name: string, args: string, callId: string | null): JsonObject => ({ type: 'function_call', id, call_id: callId, name, arguments: args });
  const cases: { title: string; messages: Message[]; calls: [string, string][]; outputs: [string, string][] }[] = [
    {
      title: 'stream shape: a call with no result id held by its stored call_id, its result with none',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('call_s', 'lookup', { q: 1 })], { output_items: [fc('fc_s', 'lookup', '{"q":1}', 'call_s')] }),
        new ToolResultMessage([new ToolResult('call_s', 'lookup', { q: 1 }, 'rs')]),
        new UserMessage('t'),
      ],
      calls: [['call_s', '{"q":1}']],
      outputs: [['call_s', 'rs']],
    },
    {
      title: 'item-id shape: a call held by its stored item id, one result with the item call_id and one without a result id',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('fc_i', 'lookup', { q: 1 }), new ToolCall('fc_j', 'lookup', { q: 2 })], {
          output_items: [fc('fc_i', 'lookup', '{"q":1}', 'call_i'), fc('fc_j', 'lookup', '{"q":2}', 'call_j')],
        }),
        new ToolResultMessage([new ToolResult('fc_i', 'lookup', { q: 1 }, 'ri', 'call_i'), new ToolResult('fc_j', 'lookup', { q: 2 }, 'rj')]),
        new UserMessage('t'),
      ],
      calls: [['call_i', '{"q":1}'], ['call_j', '{"q":2}']],
      outputs: [['call_i', 'ri'], ['call_j', 'rj']],
    },
    {
      title: 'mixed: a call with a result id and one without, no stored content',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('fc_a', 'lookup', { q: 1 }, 'call_a'), new ToolCall('call_b', 'search', { q: 2 })]),
        new ToolResultMessage([new ToolResult('call_b', 'search', { q: 2 }, 'rb'), new ToolResult('fc_a', 'lookup', { q: 1 }, 'ra', 'call_a')]),
        new UserMessage('t'),
      ],
      calls: [['call_a', '{"q":1}'], ['call_b', '{"q":2}']],
      outputs: [['call_b', 'rb'], ['call_a', 'ra']],
    },
    {
      title: 'late: a result sent after a later turn, with and without a result id',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('fc_a', 'lookup', { q: 1 }, 'call_a'), new ToolCall('call_c', 'lookup', { q: 3 })]),
        new UserMessage('q2'),
        new AssistantMessage('', [new ToolCall('call_b', 'search', { q: 2 })]),
        new ToolResultMessage([new ToolResult('call_b', 'search', { q: 2 }, 'rb'), new ToolResult('fc_a', 'lookup', { q: 1 }, 'ra', 'call_a'), new ToolResult('call_c', 'lookup', { q: 3 }, 'rc')]),
        new UserMessage('t'),
      ],
      calls: [['call_a', '{"q":1}'], ['call_c', '{"q":3}'], ['call_b', '{"q":2}']],
      outputs: [['call_b', 'rb'], ['call_a', 'ra'], ['call_c', 'rc']],
    },
    {
      title: 'empty item ids: stored and sent calls with empty ids and distinct result ids',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('', 'lookup', { q: 1 }, 'call_1'), new ToolCall('', 'lookup', { q: 2 }, 'call_2')], {
          output_items: [fc('', 'lookup', '{"q":1}', 'call_1')],
        }),
        new ToolResultMessage([new ToolResult('', 'lookup', { q: 1 }, 'r1', 'call_1'), new ToolResult('', 'lookup', { q: 2 }, 'r2', 'call_2')]),
        new UserMessage('t'),
      ],
      calls: [['call_1', '{"q":1}'], ['call_2', '{"q":2}']],
      outputs: [['call_1', 'r1'], ['call_2', 'r2']],
    },
    {
      title: 'null item ids: stored calls with a null item id hold their calls by call_id',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('fc_1', 'lookup', { q: 1 }, 'call_1'), new ToolCall('fc_2', 'lookup', { q: 2 }, 'call_2')], {
          output_items: [{ type: 'function_call', id: null, call_id: 'call_1', name: 'lookup', arguments: '{"q":1}' }, { type: 'function_call', id: null, call_id: 'call_2', name: 'lookup', arguments: '{"q":2}' }],
        }),
        new ToolResultMessage([new ToolResult('fc_1', 'lookup', { q: 1 }, 'r1', 'call_1'), new ToolResult('fc_2', 'lookup', { q: 2 }, 'r2', 'call_2')]),
        new UserMessage('t'),
      ],
      calls: [['call_1', '{"q":1}'], ['call_2', '{"q":2}']],
      outputs: [['call_1', 'r1'], ['call_2', 'r2']],
    },
    {
      title: 'identical calls: two calls with the same name and arguments, one stored, results without result ids',
      messages: [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('call_x', 'lookup', { q: 1 }), new ToolCall('call_y', 'lookup', { q: 1 })], {
          output_items: [fc('fc_y', 'lookup', '{"q":1}', 'call_y')],
        }),
        new ToolResultMessage([new ToolResult('call_y', 'lookup', { q: 1 }, 'ry'), new ToolResult('call_x', 'lookup', { q: 1 }, 'rx')]),
        new UserMessage('t'),
      ],
      calls: [['call_y', '{"q":1}'], ['call_x', '{"q":1}']],
      outputs: [['call_y', 'ry'], ['call_x', 'rx']],
    },
  ];

  for (const { title, messages, calls, outputs } of cases) {
    it(`openai: ${title}`, async () => {
      const { body, refused } = await attempt('openai', messages);

      expect(refused).toBeNull();
      const input = (body?.input ?? []) as JsonObject[];
      expect(input.filter((item) => item.type === 'function_call').map((item) => [item.call_id, item.arguments])).toEqual(calls);
      expect(input.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output])).toEqual(outputs);
      expect(input.filter((item) => item.type === 'function_call').some((item) => item.id === null || item.id === '')).toBe(false);
    });
  }
});
