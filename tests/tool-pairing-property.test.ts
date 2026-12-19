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
// holds some of the turn's own calls and, sometimes, a stray entry: a stored call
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
// Every call goes out under a wire id no earlier one of the request used, so
// ids repeated across turns, or within one, never stop a request: a
// conversation with none of the hazards below MUST be sent, on every
// provider. A hazard (a result a turn late, a result naming no call, an empty
// id, a stray stored entry, unusable arguments, and on OpenAI a result id that
// disagrees with its call) may be refused, with nothing sent. Every request
// that IS sent is checked against the ground truth the generator knows, read
// off the wire alone: no two calls or results share an id, each turn sends
// exactly its calls (by name and arguments), and each result goes out under
// the id of the very call it answers. Results naming one id within a turn
// are delivered in the order of their calls, as a host must deliver them:
// the wire cannot tell such results apart, so their order is the contract.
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

type Provider = 'anthropic' | 'openai' | 'mistral';

/** What one assistant turn must send, per provider. */
interface Expected { anthropic: Sent[]; openai: Sent[]; mistral: Sent[] }

/** A result as sent: the id it goes out under, and its content. */
interface Delivered { key: string; content: string }

interface Shape {
  steps: number; repeated: boolean; empty: boolean; blocks: boolean; items: boolean; fallback: boolean; thinking: boolean;
  partial: boolean; noResultId: boolean; mixed: boolean; streamShape: boolean; itemIdShape: boolean; stray: boolean;
  malformed: boolean; droppedResultId: boolean; wrongResultId: boolean; ghost: boolean; late: boolean; identical: boolean;
}

/** An OpenAI function_call the request must carry: the call it is (null for a stored item holding none), its call_id, its item id if any. */
interface Emitted { call: ToolCall | null; wire: string; itemId: string | undefined }

/** A result of the conversation: the call it really answers (null when it names none), and what it was sent with. */
interface Answer { call: ToolCall | null; toolCallId: string; resultId: string | null; content: string; step: number }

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
function generate(seed: number): { messages: Message[]; shape: Shape; expected: Expected[]; answers: Answer[]; hazard: Record<Provider, boolean> } {
  const rng = new Rng(seed);
  const messages: Message[] = [];
  const shape: Shape = {
    steps: 0, repeated: false, empty: false, blocks: false, items: false, fallback: false, thinking: false,
    partial: false, noResultId: false, mixed: false, streamShape: false, itemIdShape: false, stray: false,
    malformed: false, droppedResultId: false, wrongResultId: false, ghost: false, late: false, identical: false,
  };
  const expected: Expected[] = [];
  const emitted: Emitted[] = [];
  const answers: Answer[] = [];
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
    const turn: Expected = { anthropic: [], openai: [], mistral: calls.map((call) => ({ key: call.id, name: call.name, args: canonical(argsOf(call)) })) };
    const text = rng.chance(0.6) ? `Looking ${step}.` : '';
    const additional: JsonObject = {};

    /**
     * A stored call sharing `call`'s id but not its arguments, under another
     * name or its own. (Stored content with a call's id and arguments is that
     * call, whatever its name.)
     */
    const strayOf = (call: ToolCall): { name: string; args: JsonObject } => (rng.chance(0.5)
      ? { name: 'other', args: { q: `stray-other-${step}` } }
      : { name: call.name, args: { q: `stray-${step}` } });

    const anthropicHeld = new Set<ToolCall>();
    if (rng.chance(0.6)) {
      // Anthropic blocks: text, thinking, a fallback block, some of the turn's
      // own tool_use blocks and perhaps a stray entry, in a random order.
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
        const stray = strayOf(target);
        blocks.push({ type: 'tool_use', id: target.id, name: stray.name, input: stray.args });
        shape.stray = true;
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
      // calls and perhaps a stray entry. A call with no result id is stored in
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
        // A stray entry shares the target's call_id, or, for a call with no result
        // id, its item id.
        const target = rng.pick(calls);
        const stray = strayOf(target);
        const byItemId = target.resultId === null && rng.chance(0.5);
        const item = byItemId
          ? { type: 'function_call', id: target.id, call_id: `d_${target.id}`, name: stray.name, arguments: JSON.stringify(stray.args) }
          : { type: 'function_call', id: `fd_${target.id}`, call_id: target.resultId ?? target.id, name: stray.name, arguments: JSON.stringify(stray.args) };
        own.push(item);
        emitted.push({ call: null, wire: item.call_id, itemId: item.id });
        turn.openai.push({ key: String(item.call_id), name: stray.name, args: canonical(stray.args) });
        shape.stray = true;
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
      answers.push({ call, toolCallId: call.id, resultId, content, step });
      return new ToolResult(call.id, call.name, argsOf(call), content, resultId);
    });
    if (rng.chance(0.15)) {
      // A result naming no call of the request.
      const wires = emitted.map((entry) => entry.wire);
      const resultId = rng.pick([null, `ghost-result~${step}`, ...(wires.length > 0 ? [rng.pick(wires)] : [])]);
      const content = `ghost ${step}`;
      answers.push({ call: null, toolCallId: `ghost~${step}`, resultId, content, step });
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
    if (now.length > 0) messages.push(new ToolResultMessage(inCallOrderPerId(rng.shuffle(now), now)));
    expected.push(turn);
  }
  messages.push(new UserMessage('Thanks.'));

  // What may stop a request, per provider. Result ids are on OpenAI's wire
  // only, so one that disagrees with its call is a hazard there alone.
  const common = shape.late || shape.ghost || shape.empty || shape.stray || shape.malformed;
  const hazard = { anthropic: common, openai: common || shape.wrongResultId, mistral: common };

  return { messages, shape, expected, answers, hazard };
}

/**
 * `shuffled`, with the results that name one id put back in the order they
 * have in `given` (their calls' order), each in a slot the shuffle gave that id.
 */
function inCallOrderPerId(shuffled: readonly ToolResult[], given: readonly ToolResult[]): ToolResult[] {
  const out = [...shuffled];
  for (const id of new Set(given.map((result) => result.toolCallId))) {
    const slots = out.flatMap((result, at) => (result.toolCallId === id ? [at] : []));
    const ordered = given.filter((result) => result.toolCallId === id);
    slots.forEach((slot, at) => { out[slot] = ordered[at]!; });
  }

  return out;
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
    if (error instanceof PrismError && ['duplicate_tool_call_id', 'unresolved_tool_result', 'invalid_tool_call_id', 'malformed_tool_call_arguments', 'unreplayable_stored_content'].includes(error.code)) return { body: null, refused: error.code, requests: calls.length };
    throw error;
  }
  return { body: JSON.parse(String(calls[0]?.body ?? '{}')) as JsonObject, refused: null, requests: calls.length };
}

/** A sent call or result, read off the request, in the turn it was sent in, and the OpenAI item ids. */
interface Read { calls: Sent[][]; results: Delivered[]; itemIds: string[] }

function read(provider: Provider, body: JsonObject): Read {
  const out: Read = { calls: [], results: [], itemIds: [] };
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
  if (provider === 'mistral') {
    for (const message of body.messages as JsonObject[]) {
      if (message.role === 'assistant' && Array.isArray(message.tool_calls)) {
        out.calls.push((message.tool_calls as JsonObject[]).map((c) => {
          const fn = c.function as JsonObject;
          return { key: String(c.id), name: String(fn.name), args: canonical(JSON.parse(String(fn.arguments)) as JsonValue) };
        }));
      }
      if (message.role === 'tool') out.results.push({ key: String(message.tool_call_id), content: String(message.content) });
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
      if (typeof item.id === 'string') out.itemIds.push(item.id);
    }
    if (item.type === 'function_call_output') out.results.push({ key: String(item.call_id), content: String(item.output) });
  }
  if (current !== null) out.calls.push(current);
  return out;
}

const bag = (sent: Sent[]): string => sent.map((s) => JSON.stringify([s.name, s.args])).sort().join(' ');
const repeats = (keys: readonly string[]): boolean => new Set(keys).size < keys.length;

/**
 * The ground truth on a request that was sent, read off the wire alone: no
 * two calls, results or OpenAI item ids share an id; each turn sends exactly
 * its calls, by name and arguments (stored content included); and each
 * result goes out once, under the id of a call of its turn that has its
 * call's name and arguments. A result naming no call goes out at most once.
 */
function groundTruth(provider: Provider, body: JsonObject, expected: Expected[], answers: Answer[]): string[] {
  const sent = read(provider, body);
  const problems: string[] = [];
  // On Mistral's id-keyed wire an empty id is no id, as in the reference: it
  // is sent as given (the conversation is a hazard), and not counted.
  const counted = (key: string): boolean => provider !== 'mistral' || key !== '';
  if (repeats(sent.calls.flat().map((call) => call.key).filter(counted))) problems.push('two calls share an id');
  if (repeats(sent.results.map((result) => result.key).filter(counted))) problems.push('two results share an id');
  if (repeats(sent.itemIds)) problems.push('two function_calls share an item id');
  expected.forEach((turn, at) => {
    const want = bag(turn[provider]);
    const got = bag(sent.calls[at] ?? []);
    if (want !== got) problems.push(`turn ${at}: expected calls [${want}] sent [${got}]`);
  });
  for (const answer of answers) {
    const delivered = sent.results.filter((result) => result.content === answer.content);
    if (answer.call === null) {
      if (delivered.length > 1) problems.push(`${answer.content} sent ${delivered.length} times`);
      continue;
    }
    // On Responses an empty id is no id: such a result names its call by its
    // result id (call_id) alone. It goes out once: under a call of its turn
    // sent under that call_id (renamed or not), by name and arguments; or,
    // when no call of its turn has it, under that call_id as it is.
    if (provider === 'openai' && answer.toolCallId === '' && answer.resultId !== null) {
      const byCallId = expected[answer.step]!.openai.filter((candidate) => candidate.key === answer.resultId);
      const under = (sent.calls[answer.step] ?? []).filter((candidate) => byCallId.some((wanted) => wanted.name === candidate.name && wanted.args === candidate.args)).map((candidate) => candidate.key);
      // Among those, only under its own call (by name and arguments).
      const own = (sent.calls[answer.step] ?? []).filter((candidate) => candidate.name === answer.call!.name && candidate.args === canonical(argsOf(answer.call!))).map((candidate) => candidate.key);
      const right = byCallId.length === 0 ? [answer.resultId] : under.filter((key) => own.includes(key));
      if (delivered.length !== 1 || !right.includes(delivered[0]!.key)) problems.push(`${answer.content}, naming only ${answer.resultId}, sent under [${delivered.map((d) => d.key).join(', ')}], its calls under [${right.join(', ')}]`);
      continue;
    }
    const call = answer.call;
    const own = (sent.calls[answer.step] ?? []).filter((candidate) => candidate.name === call.name && candidate.args === canonical(argsOf(call))).map((candidate) => candidate.key);
    if (delivered.length !== 1 || !own.includes(delivered[0]!.key)) {
      problems.push(`${answer.content} sent under [${delivered.map((d) => d.key).join(', ')}], its call under [${own.join(', ')}]`);
    }
  }
  return problems;
}

describe('G-416 property: every tool call is sent once as itself, and every result under its own call', () => {
  const examples = setting('PRISM_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);
  const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

  it(`holds for ${examples} generated conversations from base seed ${base}, on anthropic, openai and mistral`, async () => {
    const seen: { shape: Shape; sent: Record<Provider, boolean> }[] = [];
    let refusedRight = 0;
    // Conversations holding a malformed call, and conversations repeating an
    // id, that each provider really sent.
    const malformedSent = { anthropic: 0, openai: 0, mistral: 0 };
    const repeatedSent = { anthropic: 0, openai: 0, mistral: 0 };
    // Conversations with a stray stored entry (which nothing can answer) refused as such.
    const strayRefused = { anthropic: 0, openai: 0, mistral: 0 };
    for (let i = 0; i < examples; i += 1) {
      const seed = (base + i) >>> 0;
      const { messages, shape, expected, answers, hazard } = generate(seed);
      const sent = { anthropic: false, openai: false, mistral: false };
      seen.push({ shape, sent });
      for (const provider of ['anthropic', 'openai', 'mistral'] as const) {
        const { body, refused, requests } = await attempt(provider, messages);
        let problems: string[];
        if (refused !== null || body === null) {
          // Only a hazard may stop a request, and nothing may be sent first.
          problems = hazard[provider] && requests === 0 ? [] : [`refused with ${String(refused)} after ${requests} request(s), ${hazard[provider] ? 'a hazard' : 'with no hazard'}`];
          // Refused as unreplayable: stored content carrying a call nothing
          // holds or answers (a stray entry; Mistral stores nothing), or a turn
          // left incomplete (a result naming no call, or one sent a turn late,
          // leaving its call unanswered when the next turn starts).
          if (refused === 'unreplayable_stored_content') {
            const stray = shape.stray && provider !== 'mistral';
            if (!stray && !shape.ghost && !shape.late) problems.push(`refused as unreplayable stored content with no stray entry and no incomplete turn`);
            else if (stray) strayRefused[provider] += 1;
          }
          if (problems.length === 0) refusedRight += 1;
        } else {
          // A result naming no call is never sent; nor is a result a turn
          // late on a wire whose turns end where the next assistant message
          // starts (on Responses a run of calls continues until a result).
          if (shape.ghost || (provider !== 'openai' && shape.late)) throw new Error(`${provider}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): sent with ${shape.ghost ? 'a result naming no call' : 'a result a turn late'}`);
          problems = groundTruth(provider, body, expected, answers);
          sent[provider] = true;
          if (shape.malformed) malformedSent[provider] += 1;
          if (shape.repeated) repeatedSent[provider] += 1;
        }
        if (problems.length > 0) throw new Error(`${provider}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): ${problems.join('; ')}`);
      }
    }
    // The generator reaches every shape it is meant to.
    if (examples >= DEFAULT_EXAMPLES) {
      for (const key of ['repeated', 'empty', 'blocks', 'items', 'fallback', 'thinking', 'partial', 'noResultId', 'mixed', 'streamShape', 'itemIdShape', 'stray', 'droppedResultId', 'wrongResultId', 'ghost', 'late', 'identical', 'malformed'] as const) {
        expect(seen.some(({ shape }) => shape[key]), key).toBe(true);
      }
      expect(seen.some(({ shape }) => shape.steps > 1), 'several steps').toBe(true);
      expect(seen.some(({ shape }) => !shape.blocks && !shape.items), 'no stored provider content').toBe(true);
      // A stray entry shares a call's id, or is answered by no result: it carries a
      // call nothing holds or answers, and is refused as such.
      expect(strayRefused.openai, 'OpenAI stray entries refused as unreplayable stored content').toBeGreaterThan(0);
      expect(strayRefused.anthropic, 'Anthropic stray entries refused as unreplayable stored content').toBeGreaterThan(0);
      expect(seen.some(({ shape, sent }) => shape.items && shape.noResultId && sent.openai), 'OpenAI calls with no result id, sent').toBe(true);
      expect(seen.some(({ shape, sent }) => shape.itemIdShape && shape.droppedResultId && sent.openai), 'OpenAI results with no result id resolved through a held call, sent').toBe(true);
      expect(seen.some(({ shape, sent }) => shape.identical && sent.openai), 'two identical OpenAI calls, sent').toBe(true);
      expect(seen.some(({ shape, sent }) => shape.repeated && shape.items && sent.openai), 'repeated ids with OpenAI stored items, sent').toBe(true);
      expect(seen.some(({ shape, sent }) => shape.repeated && shape.blocks && sent.anthropic), 'repeated ids with Anthropic stored blocks, sent').toBe(true);
      for (const provider of ['anthropic', 'openai', 'mistral'] as const) {
        expect(malformedSent[provider], `${provider}: conversations with an answered malformed call, really sent`).toBeGreaterThan(0);
        expect(repeatedSent[provider], `${provider}: conversations repeating an id, really sent`).toBeGreaterThan(0);
      }
      expect(seen.some(({ shape, sent }) => shape.wrongResultId && !sent.openai), 'a disagreeing result id, refused').toBe(true);
      expect(seen.some(({ shape, sent }) => shape.blocks && sent.anthropic), 'Anthropic stored content, sent').toBe(true);
      expect(refusedRight, 'refusals on hazardous conversations').toBeGreaterThan(0);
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

  // A result answers the latest assistant message with tool calls before it;
  // one naming a call of an earlier message, whose id that message already
  // sent, cannot be told apart from an answer to it, and is refused.
  it('openai: a result after a user message is late, even for calls no output came between: refused, sending nothing', async () => {
    const { refused, requests } = await attempt('openai', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('fc_a', 'lookup', { q: 1 }, 'call_a'), new ToolCall('call_c', 'lookup', { q: 3 })]),
      new UserMessage('q2'),
      new AssistantMessage('', [new ToolCall('call_b', 'search', { q: 2 })]),
      new ToolResultMessage([new ToolResult('call_b', 'search', { q: 2 }, 'rb'), new ToolResult('fc_a', 'lookup', { q: 1 }, 'ra', 'call_a'), new ToolResult('call_c', 'lookup', { q: 3 }, 'rc')]),
      new UserMessage('t'),
    ]);

    expect(refused).toBe('duplicate_tool_call_id');
    expect(requests).toBe(0);
  });

  it('openai: calls no output came between are one turn, whatever assistant messages did, so their results pair with them', async () => {
    const { body, refused } = await attempt('openai', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('fc_a', 'lookup', { q: 1 }, 'call_a'), new ToolCall('call_c', 'lookup', { q: 3 })]),
      new AssistantMessage('between', []),
      new AssistantMessage('', [new ToolCall('call_b', 'search', { q: 2 })]),
      new ToolResultMessage([new ToolResult('call_b', 'search', { q: 2 }, 'rb'), new ToolResult('fc_a', 'lookup', { q: 1 }, 'ra', 'call_a'), new ToolResult('call_c', 'lookup', { q: 3 }, 'rc')]),
      new UserMessage('t'),
    ]);

    expect(refused).toBeNull();
    const input = (body?.input ?? []) as JsonObject[];
    expect(input.filter((item) => item.type === 'function_call').map((item) => [item.call_id, item.arguments]))
      .toEqual([['call_a', '{"q":1}'], ['call_c', '{"q":3}'], ['call_b', '{"q":2}']]);
    expect(input.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output]))
      .toEqual([['call_b', 'rb'], ['call_a', 'ra'], ['call_c', 'rc']]);
  });

  it('openai: late: a result sent after an output and a later call is refused, sending nothing', async () => {
    const { refused, requests } = await attempt('openai', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('fc_a', 'lookup', { q: 1 }, 'call_a'), new ToolCall('call_c', 'lookup', { q: 3 })]),
      new ToolResultMessage([new ToolResult('call_c', 'lookup', { q: 3 }, 'rc')]),
      new AssistantMessage('', [new ToolCall('call_b', 'search', { q: 2 })]),
      new ToolResultMessage([new ToolResult('call_b', 'search', { q: 2 }, 'rb'), new ToolResult('fc_a', 'lookup', { q: 1 }, 'ra', 'call_a')]),
      new UserMessage('t'),
    ]);

    expect(refused).toBe('duplicate_tool_call_id');
    expect(requests).toBe(0);
  });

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
