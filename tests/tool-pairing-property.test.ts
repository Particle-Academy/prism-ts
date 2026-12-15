import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import { PrismError } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

// G-416 property: in every request a provider mapper builds, each tool result
// pairs with exactly one tool call ahead of it in the same turn, and every
// tool call gets exactly one result: Anthropic tool_use / tool_result, OpenAI
// Responses function_call / function_call_output, Mistral tool_calls / tool
// messages. prism-ts ships these three providers (there is no Gemini mapper).
//
// The conversations are generated in the test, from a seeded generator
// (mulberry32): several steps, each a user turn, an assistant turn with tool
// calls (ids from a small pool, so repeated and empty ids occur), with or
// without stored provider content (Anthropic content_blocks of text, thinking,
// fallback and some of the turn's own tool_use blocks; OpenAI output_items of
// reasoning, message and some of the turn's own function_call items), then
// one result per call. Each conversation is sent through Prism.text()
// .withMessages() to every provider with a recording transport, no network.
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

interface Shape { steps: number; repeated: boolean; empty: boolean; blocks: boolean; items: boolean; fallback: boolean; thinking: boolean; partial: boolean; noResultId: boolean; mixed: boolean; streamShape: boolean; collides: boolean }

/**
 * One conversation, what it is made of (for the coverage check), and the
 * call_id each assistant turn's calls must be sent with on OpenAI. That key
 * is the call's result id; for a call with none, the call's own id (G-432),
 * except when a stored function_call holds the call by its item id: the
 * documented contract is that such a call keeps the item's call_id, so its
 * result carries that call_id as toolCallResultId.
 */
function generate(seed: number): { messages: Message[]; shape: Shape; keys: string[][] } {
  const rng = new Rng(seed);
  const messages: Message[] = [];
  const shape: Shape = { steps: 0, repeated: false, empty: false, blocks: false, items: false, fallback: false, thinking: false, partial: false, noResultId: false, mixed: false, streamShape: false, collides: false };
  const keys: string[][] = [];
  // Half the conversations draw ids that are distinct across the whole
  // conversation; the other half draw from the pool as is, so ids repeat and
  // collide across namespaces.
  const distinct = rng.chance(0.5);
  const steps = rng.int(1, 3);
  shape.steps = steps;
  for (let step = 0; step < steps; step += 1) {
    messages.push(new UserMessage(`Question ${step}.`));
    const count = rng.int(1, 3);
    const ids = Array.from({ length: count }, (_, at) => (distinct ? `${rng.pick(ID_POOL)}~${step}.${at}` : rng.pick(ID_POOL)));
    if (new Set(ids).size < ids.length) shape.repeated = true;
    if (ids.includes('')) shape.empty = true;
    // Some calls have no result id, as OpenAI stream and Chat Completions
    // calls do, drawn per call so a turn can mix both kinds: a stored
    // function_call then holds such a call by its id, and its call_id is one
    // the call does not know.
    const calls = ids.map((id, at) => new ToolCall(id, 'lookup', { q: `${step}-${at}` }, rng.chance(0.25) ? null : `call_${id}`));
    if (calls.some((call) => call.resultId === null)) shape.noResultId = true;
    if (calls.some((call) => call.resultId === null) && calls.some((call) => call.resultId !== null)) shape.mixed = true;
    const resultKeys = new Map<ToolCall, string>();
    const text = rng.chance(0.6) ? `Looking ${step}.` : '';
    const additional: JsonObject = {};
    if (rng.chance(0.6)) {
      // Anthropic blocks: text, thinking, a fallback block and some of the
      // turn's own tool_use blocks, in a random order.
      const own = calls.filter(() => rng.chance(0.5)).map((call) => ({ type: 'tool_use', id: call.id, name: call.name, input: call.parsedArguments() }));
      if (own.length < calls.length) shape.partial = true;
      const blocks: JsonObject[] = [...own];
      if (text !== '') blocks.push({ type: 'text', text });
      if (rng.chance(0.4)) { blocks.push({ type: 'thinking', thinking: 'Thinking.', signature: 'sig' }); shape.thinking = true; }
      if (rng.chance(0.3)) { blocks.push({ type: 'fallback' }); shape.fallback = true; }
      additional.content_blocks = rng.shuffle(blocks);
      shape.blocks = true;
    }
    if (rng.chance(0.6)) {
      // OpenAI output items: reasoning, the message, and some of the turn's own calls.
      // A call with no result id is stored in either shape: the stream's
      // (the call's id is the item's call_id) or one holding it by item id,
      // with a call_id the call does not know. Per the documented contract,
      // the second keeps that stored call_id, so its result is keyed by it.
      const own = calls.filter(() => rng.chance(0.5)).map((call) => {
        const args = JSON.stringify(call.parsedArguments());
        if (call.resultId !== null) return { type: 'function_call', id: `fc_${call.id}`, call_id: call.resultId, name: call.name, arguments: args };
        if (rng.chance(0.5)) { shape.streamShape = true; return { type: 'function_call', id: `fc_${call.id}`, call_id: call.id, name: call.name, arguments: args }; }
        resultKeys.set(call, `c_${call.id}`);
        return { type: 'function_call', id: call.id, call_id: `c_${call.id}`, name: call.name, arguments: args };
      });
      if (own.length < calls.length) shape.partial = true;
      const items: JsonObject[] = [];
      if (rng.chance(0.5)) items.push({ type: 'reasoning', id: `rs_${step}`, summary: [] });
      if (text !== '') items.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text }] });
      items.push(...own);
      additional.output_items = items;
      shape.items = true;
    }
    messages.push(new AssistantMessage(text, calls, additional));
    // A result with no result id falls back to the call's id (G-432), except
    // for a call held by a stored item's id, whose result carries that item's
    // call_id (the documented contract).
    keys.push(calls.map((call) => call.resultId ?? resultKeys.get(call) ?? call.id));
    messages.push(new ToolResultMessage(calls.map((call, at) => new ToolResult(call.id, call.name, call.parsedArguments(), `found ${step}-${at}`, call.resultId ?? resultKeys.get(call) ?? null))));
  }
  messages.push(new UserMessage('Thanks.'));
  const all = keys.flat();
  shape.collides = new Set(all).size < all.length;
  return { messages, shape, keys };
}

const BODIES: Record<string, unknown> = {
  anthropic: { id: 'msg_1', model: 'claude-sonnet-5-5', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  openai: { id: 'resp_1', model: 'gpt-5', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'cmpl-1', object: 'chat.completion', model: 'mistral-large-latest', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};
const MODELS: Record<string, string> = { anthropic: 'claude-sonnet-5-5', openai: 'gpt-5', mistral: 'mistral-large-latest' };

/** The request body sent, or the refusal raised before anything was sent. */
async function attempt(provider: string, messages: Message[]): Promise<{ body: JsonObject | null; refusal: string | null; requests: number }> {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[provider] as JsonObject, rawBody: JSON.stringify(BODIES[provider]) });
  };
  try {
    await Prism.text().using(provider, MODELS[provider]!, { apiKey: 'sk-test', transport }).withMessages(messages).asText();
  } catch (error) {
    if (error instanceof PrismError && error.code === 'duplicate_tool_call_id') return { body: null, refusal: error.code, requests: calls.length };
    throw error;
  }
  return { body: JSON.parse(String(calls[0]?.body ?? '{}')) as JsonObject, refusal: null, requests: calls.length };
}

/**
 * The turns of a mapped request as (calls, results) pairs of id lists, one per
 * assistant turn that holds calls or is followed by results, read the way each
 * provider pairs them.
 */
function turns(provider: string, body: JsonObject): { calls: string[]; results: string[]; callItemIds?: string[] }[] {
  const out: { calls: string[]; results: string[]; callItemIds?: string[] }[] = [];
  if (provider === 'anthropic') {
    const messages = body.messages as JsonObject[];
    const blocks = (m: JsonObject | undefined): JsonObject[] => (Array.isArray(m?.content) ? m.content as JsonObject[] : []);
    messages.forEach((message, at) => {
      const results = blocks(message).filter((b) => b.type === 'tool_result').map((b) => String(b.tool_use_id));
      const previous = messages[at - 1];
      const calls = message.role === 'assistant' ? blocks(message).filter((b) => b.type === 'tool_use').map((b) => String(b.id)) : [];
      if (calls.length > 0) out.push({ calls, results: blocks(messages[at + 1]).filter((b) => b.type === 'tool_result').map((b) => String(b.tool_use_id)) });
      // A result whose previous message is not an assistant turn with calls is its own turn, with no calls.
      if (results.length > 0 && !(previous?.role === 'assistant' && blocks(previous).some((b) => b.type === 'tool_use'))) out.push({ calls: [], results });
    });
  } else if (provider === 'openai') {
    // Flat input items: a turn runs from one user message to the next.
    let current: { calls: string[]; results: string[]; callItemIds: string[] } | null = null;
    for (const item of body.input as JsonObject[]) {
      if (item.role === 'user') { if (current !== null) out.push(current); current = { calls: [], results: [], callItemIds: [] }; continue; }
      current ??= { calls: [], results: [], callItemIds: [] };
      if (item.type === 'function_call') { current.calls.push(String(item.call_id)); current.callItemIds.push(String(item.id)); }
      if (item.type === 'function_call_output') current.results.push(String(item.call_id));
    }
    if (current !== null) out.push(current);
  } else {
    let current: { calls: string[]; results: string[] } | null = null;
    for (const message of body.messages as JsonObject[]) {
      if (message.role === 'assistant') {
        if (current !== null) out.push(current);
        current = { calls: Array.isArray(message.tool_calls) ? (message.tool_calls as JsonObject[]).map((c) => String(c.id)) : [], results: [] };
      } else if (message.role === 'tool') {
        current ??= { calls: [], results: [] };
        current.results.push(String(message.tool_call_id));
      } else if (current !== null) { out.push(current); current = null; }
    }
    if (current !== null) out.push(current);
  }
  return out.filter((turn) => turn.calls.length > 0 || turn.results.length > 0);
}

const sortIds = (ids: string[]): string => [...ids].sort().map((id) => JSON.stringify(id)).join(',');

/** Each result pairs with exactly one call (by occurrence) and every call gets one: the same multiset. */
function unpaired(provider: string, body: JsonObject): string[] {
  return turns(provider, body).flatMap((turn, at) => (
    sortIds(turn.calls) === sortIds(turn.results) ? [] : [`turn ${at}: calls [${sortIds(turn.calls)}] results [${sortIds(turn.results)}]`]
  ));
}

/**
 * OpenAI: each of a turn's calls is sent as exactly one function_call,
 * neither dropped nor repeated, keyed as generate() says it must be. With no
 * two keys alike in the request, the same multiset of call_ids per turn means
 * every call went out once. Pairing with the results is checked by unpaired().
 */
function unsentOnce(body: JsonObject, keys: string[][]): string[] {
  const sentTurns = turns('openai', body);
  return keys.flatMap((expected, at) => {
    const actual = sentTurns[at]?.calls ?? [];
    return sortIds(expected) === sortIds(actual) ? [] : [`turn ${at}: expected call_ids [${sortIds(expected)}] sent [${sortIds(actual)}]`];
  });
}

describe('G-416 property: every mapped tool result pairs with exactly one tool call', () => {
  const examples = setting('PRISM_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);
  const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

  it(`holds for ${examples} generated conversations from base seed ${base}, on anthropic, openai and mistral`, async () => {
    const seen: Shape[] = [];
    for (let i = 0; i < examples; i += 1) {
      const seed = (base + i) >>> 0;
      const { messages, shape, keys } = generate(seed);
      seen.push(shape);
      for (const provider of ['anthropic', 'openai', 'mistral']) {
        const { body, refusal, requests } = await attempt(provider, messages);
        // OpenAI refuses a request in which two function_calls would share a
        // call_id, sending nothing. That is the right outcome only for a
        // conversation whose keys really do collide, and the only one there.
        const expectRefusal = provider === 'openai' && shape.collides;
        let problems: string[];
        if (refusal !== null || body === null) {
          problems = expectRefusal && requests === 0 ? [] : [`refused with ${String(refusal)} after ${requests} request(s), but the keys ${expectRefusal ? 'collide' : 'do not collide'}`];
        } else if (expectRefusal) {
          problems = ['colliding call_ids were sent instead of refused'];
        } else {
          problems = provider !== 'openai' ? unpaired(provider, body) : [...unsentOnce(body, keys), ...unpaired(provider, body)];
        }
        if (problems.length > 0) throw new Error(`${provider}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1): ${problems.join('; ')}`);
      }
    }
    // The generator reaches every shape it is meant to.
    if (examples >= DEFAULT_EXAMPLES) {
      for (const key of ['repeated', 'empty', 'blocks', 'items', 'fallback', 'thinking', 'partial', 'noResultId', 'mixed', 'streamShape', 'collides'] as const) expect(seen.some((shape) => shape[key]), key).toBe(true);
      expect(seen.some((shape) => shape.steps > 1), 'several steps').toBe(true);
      expect(seen.some((shape) => !shape.collides && shape.items && shape.noResultId), 'paired OpenAI turns with stored items and calls with no result id').toBe(true);
      expect(seen.some((shape) => !shape.blocks && !shape.items), 'no stored provider content').toBe(true);
    }
  }, 120_000);
});
