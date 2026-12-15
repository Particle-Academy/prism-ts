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
// Anthropic and OpenAI refuse, before sending anything, a request in which two
// calls or two results would share an id (`duplicate_tool_call_id`). The
// oracle below says which conversations really collide; the refusal is the
// right outcome there and only there.
//
// Normal CI runs a fixed seed set. PRISM_PROPERTY_EXAMPLES sets how many
// conversations, PRISM_PROPERTY_BASE_SEED where they start.

const DEFAULT_EXAMPLES = 300;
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

/** What one assistant turn must send, per provider, and the result each call (by name and arguments) produced. */
interface Expected { anthropic: Sent[]; openai: Sent[]; results: Map<string, string> }

const identity = (name: string, args: string): string => JSON.stringify([name, args]);

interface Shape {
  steps: number; repeated: boolean; empty: boolean; blocks: boolean; items: boolean; fallback: boolean; thinking: boolean;
  partial: boolean; noResultId: boolean; mixed: boolean; streamShape: boolean; itemIdShape: boolean; decoy: boolean;
  droppedResultId: boolean; anthropicCollides: boolean; openaiCollides: boolean; openaiUnresolved: boolean;
}

/** An OpenAI function_call the request must carry: the call it is (null for a decoy), its call_id, its item id if any. */
interface Emitted { callId: string | null; wire: string; itemId: string | undefined }

const canonical = (args: JsonValue): string => JSON.stringify(args);

/**
 * One conversation, what it is made of (for the coverage check), and what each
 * provider must send for it. A call is sent as itself: by its stored content
 * when that holds it (same id, name and arguments; Anthropic replays tool_use
 * blocks only from the last fallback block on), otherwise appended. A decoy
 * holds nothing and is replayed as stored. OpenAI's key for a call is its
 * result id, else its own id (G-432), except for a call held by a stored
 * item, which keeps that item's call_id. An OpenAI result with a result id is
 * sent under it; one without is resolved through the call it names: the one
 * function_call of the request that is a call with that id, unless no call
 * or several have it, or the id is another function_call's call_id, which is
 * refused (`unresolved_tool_result`).
 */
function generate(seed: number): { messages: Message[]; shape: Shape; expected: Expected[] } {
  const rng = new Rng(seed);
  const messages: Message[] = [];
  const shape: Shape = {
    steps: 0, repeated: false, empty: false, blocks: false, items: false, fallback: false, thinking: false,
    partial: false, noResultId: false, mixed: false, streamShape: false, itemIdShape: false, decoy: false,
    droppedResultId: false, anthropicCollides: false, openaiCollides: false, openaiUnresolved: false,
  };
  const expected: Expected[] = [];
  const emitted: Emitted[] = [];
  const resultsSent: { toolCallId: string; resultId: string | null }[] = [];
  // Half the conversations draw ids distinct across the whole conversation;
  // the other half draw from the pool as is, so ids repeat and collide.
  const distinct = rng.chance(0.5);
  const steps = rng.int(1, 3);
  shape.steps = steps;
  for (let step = 0; step < steps; step += 1) {
    messages.push(new UserMessage(`Question ${step}.`));
    const count = rng.int(1, 3);
    const ids = Array.from({ length: count }, (_, at) => (distinct ? `${rng.pick(ID_POOL)}~${step}.${at}` : rng.pick(ID_POOL)));
    if (new Set(ids).size < ids.length) shape.repeated = true;
    if (ids.includes('')) shape.empty = true;
    // Arguments are unique per call, so a call's identity (name and
    // arguments) is unique too, and no decoy shares one.
    const calls = ids.map((id, at) => new ToolCall(id, rng.pick(['lookup', 'search']), { q: `${step}-${at}` }, rng.chance(0.25) ? null : `call_${id}`));
    if (calls.some((call) => call.resultId === null)) shape.noResultId = true;
    if (calls.some((call) => call.resultId === null) && calls.some((call) => call.resultId !== null)) shape.mixed = true;
    const results = new Map<string, string>(calls.map((call, at) => [identity(call.name, canonical(call.parsedArguments())), `found ${step}-${at}`]));
    const resultKeys = new Map<ToolCall, string>();
    const turn: Expected = { anthropic: [], openai: [], results };
    const text = rng.chance(0.6) ? `Looking ${step}.` : '';
    const additional: JsonObject = {};

    /** A stored call sharing `call`'s id but not its name or not its arguments. */
    const decoyOf = (call: ToolCall): { name: string; args: JsonObject } => (rng.chance(0.5)
      ? { name: 'other', args: call.parsedArguments() }
      : { name: call.name, args: { q: `decoy-${step}` } });

    const anthropicHeld = new Set<ToolCall>();
    if (rng.chance(0.6)) {
      // Anthropic blocks: text, thinking, a fallback block, some of the turn's
      // own tool_use blocks and perhaps a decoy, in a random order.
      const blocks: JsonObject[] = [];
      const own = new Map<JsonObject, ToolCall>();
      for (const call of calls) {
        if (!rng.chance(0.5)) continue;
        const block = { type: 'tool_use', id: call.id, name: call.name, input: call.parsedArguments() };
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
        const call = own.get(block);
        if (call !== undefined) anthropicHeld.add(call);
        turn.anthropic.push({ key: String(block.id), name: String(block.name), args: canonical(block.input as JsonValue) });
      });
    }
    for (const call of calls) if (!anthropicHeld.has(call)) turn.anthropic.push({ key: call.id, name: call.name, args: canonical(call.parsedArguments()) });
    if (calls.length > anthropicHeld.size) shape.partial = true;

    const openaiHeld = new Set<ToolCall>();
    if (rng.chance(0.6)) {
      // OpenAI output items: reasoning, the message, some of the turn's own
      // calls and perhaps a decoy. A call with no result id is stored in
      // either shape: the stream's (the call's id is the item's call_id) or
      // under its item id with a call_id the call does not know.
      const own: JsonObject[] = [];
      for (const call of calls) {
        if (!rng.chance(0.5)) continue;
        const args = JSON.stringify(call.parsedArguments());
        openaiHeld.add(call);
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
        emitted.push({ callId: call.id, wire: item.call_id, itemId: item.id });
        turn.openai.push({ key: item.call_id, name: call.name, args: canonical(call.parsedArguments()) });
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
        emitted.push({ callId: null, wire: item.call_id, itemId: item.id });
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
      // Appended: a call with no result id carries no item id.
      emitted.push({ callId: call.id, wire: call.resultId ?? call.id, itemId: call.resultId !== null ? call.id : undefined });
      turn.openai.push({ key: call.resultId ?? call.id, name: call.name, args: canonical(call.parsedArguments()) });
    }

    messages.push(new AssistantMessage(text, calls, additional));
    // A result carries the call_id its call is sent under, or, sometimes, no
    // result id at all, and is then resolved through its call.
    const toolResults = calls.map((call, at) => {
      const resultId = rng.chance(0.3) ? null : (call.resultId ?? resultKeys.get(call) ?? null);
      if (resultId === null && (call.resultId ?? resultKeys.get(call)) !== undefined && (call.resultId ?? resultKeys.get(call)) !== null) shape.droppedResultId = true;
      resultsSent.push({ toolCallId: call.id, resultId });
      return new ToolResult(call.id, call.name, call.parsedArguments(), `found ${step}-${at}`, resultId);
    });
    messages.push(new ToolResultMessage(toolResults));
    expected.push(turn);
  }
  messages.push(new UserMessage('Thanks.'));
  const repeats = (keys: string[]): boolean => new Set(keys).size < keys.length;
  shape.anthropicCollides = repeats(expected.flatMap((turn) => turn.anthropic.map((sent) => sent.key)));
  // OpenAI: each result's call_id, or unresolved.
  const resultKeysSent: string[] = [];
  for (const result of resultsSent) {
    if (result.resultId !== null) { resultKeysSent.push(result.resultId); continue; }
    const named = emitted.filter((entry) => entry.callId === result.toolCallId);
    const crossed = named.length === 1 && emitted.some((entry) => entry !== named[0] && entry.wire === result.toolCallId);
    if (named.length !== 1 || crossed) { shape.openaiUnresolved = true; continue; }
    resultKeysSent.push(named[0]!.wire);
  }
  const itemIds = emitted.map((entry) => entry.itemId).filter((id): id is string => id !== undefined);
  shape.openaiCollides = repeats(emitted.map((entry) => entry.wire)) || repeats(resultKeysSent) || repeats(itemIds);
  return { messages, shape, expected };
}

const BODIES: Record<string, unknown> = {
  anthropic: { id: 'msg_1', model: 'claude-sonnet-5-5', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  openai: { id: 'resp_1', model: 'gpt-5', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'cmpl-1', object: 'chat.completion', model: 'mistral-large-latest', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};
const MODELS: Record<string, string> = { anthropic: 'claude-sonnet-5-5', openai: 'gpt-5', mistral: 'mistral-large-latest' };

/** The request body sent, or the duplicate refusal raised before anything was sent. */
async function attempt(provider: string, messages: Message[]): Promise<{ body: JsonObject | null; refused: string | null; requests: number }> {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[provider] as JsonObject, rawBody: JSON.stringify(BODIES[provider]) });
  };
  try {
    await Prism.text().using(provider, MODELS[provider]!, { apiKey: 'sk-test', transport }).withMessages(messages).asText();
  } catch (error) {
    if (error instanceof PrismError && ['duplicate_tool_call_id', 'unresolved_tool_result'].includes(error.code)) return { body: null, refused: error.code, requests: calls.length };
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

/**
 * Anthropic and OpenAI: per turn, the (id, name, arguments) sent are exactly
 * the expected ones; and each result goes out under the id of the call whose
 * arguments produced it, once. With no id alike in the request, that ties
 * every result to the right call.
 */
function mismatches(provider: 'anthropic' | 'openai', body: JsonObject, expected: Expected[]): string[] {
  const sent = read(provider, body);
  const problems: string[] = [];
  expected.forEach((turn, at) => {
    const want = bag(turn[provider]);
    const got = bag(sent.calls[at] ?? []);
    if (want !== got) problems.push(`turn ${at}: expected calls [${want}] sent [${got}]`);
  });
  const byKey = new Map(sent.calls.flat().map((call) => [call.key, call]));
  for (const result of sent.results) {
    const call = byKey.get(result.key);
    const produced = call === undefined ? undefined : expected.map((turn) => turn.results.get(identity(call.name, call.args))).find((content) => content !== undefined);
    if (produced === undefined || produced !== result.content) problems.push(`result under ${JSON.stringify(result.key)} carries ${JSON.stringify(result.content)}, but the call sent under that id is ${JSON.stringify(call ?? null)}`);
  }
  const resultCount = expected.reduce((total, turn) => total + turn.results.size, 0);
  if (sent.results.length !== resultCount) problems.push(`${sent.results.length} results sent for ${resultCount} calls`);
  return problems;
}

/** Mistral: each result pairs with exactly one call by id, per turn (by occurrence). */
function mistralUnpaired(body: JsonObject): string[] {
  const turns: { calls: string[]; results: string[] }[] = [];
  let current: { calls: string[]; results: string[] } | null = null;
  for (const message of body.messages as JsonObject[]) {
    if (message.role === 'assistant') {
      if (current !== null) turns.push(current);
      current = { calls: Array.isArray(message.tool_calls) ? (message.tool_calls as JsonObject[]).map((c) => String(c.id)) : [], results: [] };
    } else if (message.role === 'tool') {
      current ??= { calls: [], results: [] };
      current.results.push(String(message.tool_call_id));
    } else if (current !== null) { turns.push(current); current = null; }
  }
  if (current !== null) turns.push(current);
  const sort = (ids: string[]): string => [...ids].sort().map((id) => JSON.stringify(id)).join(',');
  return turns.flatMap((turn, at) => (sort(turn.calls) === sort(turn.results) ? [] : [`turn ${at}: calls [${sort(turn.calls)}] results [${sort(turn.results)}]`]));
}

describe('G-416 property: every tool call is sent once as itself, and every result under its own call', () => {
  const examples = setting('PRISM_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);
  const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

  it(`holds for ${examples} generated conversations from base seed ${base}, on anthropic, openai and mistral`, async () => {
    const seen: Shape[] = [];
    let refusedRight = 0;
    for (let i = 0; i < examples; i += 1) {
      const seed = (base + i) >>> 0;
      const { messages, shape, expected } = generate(seed);
      seen.push(shape);
      for (const provider of ['anthropic', 'openai', 'mistral'] as const) {
        const { body, refused, requests } = await attempt(provider, messages);
        // The refusal each provider must give, if any: an unresolved result is
        // found before duplicate ids are.
        const want = provider === 'anthropic'
          ? (shape.anthropicCollides ? 'duplicate_tool_call_id' : null)
          : provider === 'openai'
            ? (shape.openaiUnresolved ? 'unresolved_tool_result' : shape.openaiCollides ? 'duplicate_tool_call_id' : null)
            : null;
        let problems: string[];
        if (refused !== null || body === null) {
          problems = want === refused && requests === 0 ? [] : [`refused with ${String(refused)} after ${requests} request(s), expected ${String(want)}`];
          if (problems.length === 0) refusedRight += 1;
        } else if (want !== null) {
          problems = [`sent, but expected a refusal with ${want}`];
        } else {
          problems = provider === 'mistral' ? mistralUnpaired(body) : mismatches(provider, body, expected);
        }
        if (problems.length > 0) throw new Error(`${provider}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): ${problems.join('; ')}`);
      }
    }
    // The generator reaches every shape it is meant to.
    if (examples >= DEFAULT_EXAMPLES) {
      for (const key of ['repeated', 'empty', 'blocks', 'items', 'fallback', 'thinking', 'partial', 'noResultId', 'mixed', 'streamShape', 'itemIdShape', 'decoy', 'droppedResultId', 'anthropicCollides', 'openaiCollides', 'openaiUnresolved'] as const) {
        expect(seen.some((shape) => shape[key]), key).toBe(true);
      }
      expect(seen.some((shape) => shape.steps > 1), 'several steps').toBe(true);
      expect(seen.some((shape) => !shape.blocks && !shape.items), 'no stored provider content').toBe(true);
      expect(seen.some((shape) => shape.items && shape.decoy && !shape.openaiCollides && !shape.openaiUnresolved), 'an OpenAI decoy that is sent, not refused').toBe(true);
      expect(seen.some((shape) => shape.items && shape.noResultId && !shape.openaiCollides && !shape.openaiUnresolved), 'OpenAI calls with no result id, sent').toBe(true);
      expect(seen.some((shape) => shape.itemIdShape && shape.droppedResultId && !shape.openaiCollides && !shape.openaiUnresolved), 'OpenAI results with no result id resolved through a held call, sent').toBe(true);
      expect(seen.some((shape) => shape.blocks && !shape.anthropicCollides), 'Anthropic stored content, sent').toBe(true);
      expect(refusedRight, 'refusals on colliding conversations').toBeGreaterThan(0);
    }
  }, 120_000);
});
