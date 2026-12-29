import process from 'node:process';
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

// Property, over generated conversations whose turns replay stored provider
// content: the content is a random mix of the turn's own calls and text, and,
// sometimes, entries that are not the turn's own (a call no call of the turn
// makes, a client tool result, a value that is not an entry, a type the
// provider does not write). The oracle reads only what reached the transport:
//
//   SAFETY   whatever is sent, every client tool call on the wire (Anthropic
//            tool_use, Responses function_call) is one of the request's own
//            calls, exactly once, with that call's name and arguments; no
//            assistant turn carries a client tool result; nothing generated as
//            foreign reaches the wire.
//   REFUSAL  a conversation holding any entry that is not its turns' own is
//            refused, and a refusal sends nothing.
//   LIVENESS a conversation the generator built from the turns' own content
//            only is sent: stored content a provider wrote never strands it.
//            An Anthropic block of a type the API documents later, holding
//            no call or result, is sent as stored.
//
// Replay: PRISM_PROPERTY_BASE_SEED=<seed> PRISM_PROPERTY_EXAMPLES=1.

const DEFAULT_EXAMPLES = 2000;
// The shares of conversations that must be refused for content that is not the
// turn's, and sent with stored content and calls: half of the least seen in ten seeds.
// Least in ten seeds of 500: anthropic 285 refused, 113 sent; openai 273 and 137.
const FLOOR = { anthropic: { refused: 0.285, sent: 0.113 }, openai: { refused: 0.273, sent: 0.137 } };
const FIXED_BASE_SEED = 0x13b;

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

type Route = 'anthropic' | 'openai';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

/** Marks every generated foreign entry, so the oracle can see whether one reached the wire. */
const FOREIGN = 'zz-foreign';

interface Case { messages: Message[]; calls: { key: string; name: string; args: string }[]; foreign: boolean; leftOut: boolean; switchedPlaced: boolean; later: string[] }

const canonical = (value: JsonValue): string => JSON.stringify(sortKeys(value));
function sortKeys(value: JsonValue): JsonValue {
  if (Array.isArray(value)) return value.map(sortKeys);
  if (value !== null && typeof value === 'object') return Object.fromEntries(Object.keys(value).sort().map((key) => [key, sortKeys((value as JsonObject)[key]!)]));
  return value;
}

function foreignAnthropic(rng: Rng, own: ToolCall[], step: number, at: number): JsonValue {
  const target = own.length > 0 ? rng.pick(own) : null;
  return rng.pick<() => JsonValue>([
    () => ({ type: 'tool_use', id: `${FOREIGN}-${step}.${at}`, name: 'other', input: { all: true } }),
    () => ({ type: 'tool_use', id: target?.id ?? `${FOREIGN}-${step}`, name: FOREIGN, input: {} }),
    () => ({ type: 'tool_use', id: target?.id ?? `${FOREIGN}-${step}`, name: target?.name ?? FOREIGN, input: { q: FOREIGN } }),
    () => ({ type: 'tool_result', tool_use_id: target?.id ?? FOREIGN, content: FOREIGN }),
    () => FOREIGN,
    () => 7,
    () => null,
    () => ({ text: FOREIGN }),
    () => ({ type: 7, text: FOREIGN }),
    () => ({ type: 'mystery_block', id: FOREIGN, input: {} }),
    () => ({ type: 'mystery_answer', tool_use_id: target?.id ?? FOREIGN, content: FOREIGN }),
    () => ({ type: 'Tool_Use', id: FOREIGN, name: FOREIGN, input: {} }),
    () => ({ type: 'image', source: { type: 'url', url: `https://example.com/${FOREIGN}.png` } }),
    () => ({ type: 'later_wrapper', content: [{ type: 'tool_use', id: `${FOREIGN}-${step}.${at}`, name: FOREIGN, input: {} }] }),
    () => ({ type: 'later_wrapper', content: [{ type: 'tool_result', tool_use_id: target?.id ?? FOREIGN, content: FOREIGN }] }),
    () => ({ type: 'later_wrapper', data: { items: [{ id: FOREIGN, name: FOREIGN }] } }),
    () => ({ type: 'tool_call', name: FOREIGN, input: {} }),
  ])();
}

function foreignOpenai(rng: Rng, own: ToolCall[], step: number, at: number): JsonValue {
  const target = own.length > 0 ? rng.pick(own) : null;
  const key = target === null ? `${FOREIGN}-${step}` : (target.resultId ?? target.id);
  return rng.pick<() => JsonValue>([
    () => ({ type: 'function_call', id: `fc_${FOREIGN}-${step}.${at}`, call_id: `${FOREIGN}-${step}.${at}`, name: 'other', arguments: '{"all":true}' }),
    () => ({ type: 'function_call', id: `fc_${FOREIGN}`, call_id: key, name: FOREIGN, arguments: '{}' }),
    () => ({ type: 'function_call', id: `fc_${FOREIGN}`, call_id: key, name: target?.name ?? FOREIGN, arguments: `{"q":"${FOREIGN}"}` }),
    () => ({ type: 'function_call_output', call_id: key, output: FOREIGN }),
    () => ({ type: 'custom_tool_call', id: FOREIGN, call_id: FOREIGN, name: FOREIGN, input: FOREIGN }),
    () => ({ type: 'computer_call', id: FOREIGN, call_id: FOREIGN, action: { type: 'click' } }),
    () => ({ type: 'tool_search_call', id: FOREIGN, call_id: FOREIGN, execution: 'client', arguments: {} }),
    () => FOREIGN,
    () => 7,
    () => null,
    () => ({ role: 'assistant', content: [{ type: 'output_text', text: FOREIGN }] }),
    () => ({ type: 'mystery_item', data: FOREIGN }),
    () => ({ type: 'message', role: 'user', content: [{ type: 'input_text', text: FOREIGN }] }),
  ])();
}

function generate(route: Route, seed: number): Case {
  const rng = new Rng(seed);
  const messages: Message[] = [];
  const calls: Case['calls'] = [];
  let foreign = false;
  // Whether a turn that switched models stores no tool_use for a call of its
  // own (refused: nothing says which model made it), or one for every call.
  let leftOut = false;
  let switchedPlaced = false;
  const later: string[] = [];
  const steps = rng.int(1, 3);
  for (let step = 0; step < steps; step += 1) {
    messages.push(new UserMessage(`Question ${step}.`));
    const count = rng.int(0, 3);
    const own = Array.from({ length: count }, (_, at) => {
      const id = route === 'openai' && rng.chance(0.5) ? `fc_${step}.${at}` : `call_${step}.${at}`;
      const resultId = route === 'openai' && id.startsWith('fc_') ? `call_${step}.${at}` : null;
      return new ToolCall(id, rng.pick(['lookup', 'search']), { q: `${step}-${at}` }, resultId);
    });
    for (const call of own) calls.push({ key: call.resultId ?? call.id, name: call.name, args: canonical(call.parsedArguments()) });
    const text = rng.chance(0.5) ? `Looking ${step}.` : '';
    const entries: JsonValue[] = [];
    const placed: ToolCall[] = [];
    if (route === 'anthropic') {
      if (rng.chance(0.3)) entries.push({ type: 'thinking', thinking: 't', signature: 's' });
      if (text !== '') entries.push({ type: 'text', text });
      for (const call of own) if (rng.chance(0.6)) placed.push(call);
      for (const call of placed) entries.push({ type: 'tool_use', id: call.id, name: call.name, input: call.parsedArguments() });
      if (rng.chance(0.2)) entries.push({ type: 'server_tool_use', id: `srvtoolu_${step}`, name: 'web_search', input: { query: 'q' } }, { type: 'web_search_tool_result', tool_use_id: `srvtoolu_${step}`, content: [] });
      if (rng.chance(0.15)) entries.push({ type: 'fallback' });
      if (rng.chance(0.3)) entries.push({ type: 'later_note', text: `note ${step}`, detail: { items: [{ label: `l${step}`, id: `n_${step}` }] } });
    } else {
      if (rng.chance(0.3)) entries.push({ type: 'reasoning', id: `rs_${step}`, summary: [] });
      if (text !== '') entries.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text }] });
      for (const call of own) if (rng.chance(0.6)) entries.push({ type: 'function_call', ...(call.resultId === null ? {} : { id: call.id }), call_id: call.resultId ?? call.id, name: call.name, arguments: canonical(call.parsedArguments()) });
      if (rng.chance(0.2)) entries.push({ type: 'web_search_call', id: `ws_${step}`, status: 'completed' });
    }
    const added = rng.chance(0.45) ? rng.int(1, 2) : 0;
    const foreignEntries = new Set<JsonValue>();
    for (let at = 0; at < added; at += 1) {
      const entry = route === 'anthropic' ? foreignAnthropic(rng, own, step, at) : foreignOpenai(rng, own, step, at);
      foreignEntries.add(entry);
      entries.push(entry);
    }
    // Most turns store their content; a turn that stores none replays nothing.
    const stores = rng.chance(0.85);
    // A later block is sent as stored where the replay sends every block: in a
    // turn with no fallback block.
    if (stores && !entries.some((entry) => (entry as JsonObject | null)?.type === 'fallback')) {
      for (const entry of entries) if ((entry as JsonObject | null)?.type === 'later_note') later.push(JSON.stringify(entry));
    }
    if (route === 'anthropic' && stores && own.length > 0 && entries.some((entry) => (entry as JsonObject | null)?.type === 'fallback')) {
      if (placed.length < own.length) leftOut = true; else switchedPlaced = true;
    }
    const shuffled = rng.shuffle(entries);
    if (stores) {
      // On Anthropic, the blocks ahead of the last fallback block that the
      // fallback echo rules drop (thinking, connector text, client tool_use, a
      // server_tool_use no result of the turn answers) are the declining
      // model's: never sent, so not foreign, but a tool_use among them reusing
      // a call id of the step is refused. Anything else foreign is refused.
      const objects = shuffled.every((entry) => entry !== null && typeof entry === 'object' && !Array.isArray(entry)) ? shuffled as JsonObject[] : null;
      const lastFallback = objects === null ? -1 : objects.map((entry) => entry.type).lastIndexOf('fallback');
      const answeredServer = new Set((objects ?? []).filter((entry) => typeof entry.type === 'string' && entry.type.endsWith('_tool_result')).map((entry) => entry.tool_use_id));
      const isDropped = (entry: JsonObject, index: number): boolean => index < lastFallback
        && (['thinking', 'redacted_thinking', 'connector_text', 'tool_use'].includes(String(entry.type)) || (entry.type === 'server_tool_use' && !answeredServer.has(entry.id)));
      shuffled.forEach((entry, index) => {
        const dropped = route === 'anthropic' && objects !== null && isDropped(objects[index]!, index);
        if (dropped && objects![index]!.type === 'tool_use' && own.some((call) => call.id === objects![index]!.id)) foreign = true;
        else if (!dropped && foreignEntries.has(entry)) foreign = true;
      });
    }
    const stored: JsonObject = stores ? { [route === 'anthropic' ? 'content_blocks' : 'output_items']: shuffled } : {};
    messages.push(new AssistantMessage(text, own, stored));
    if (own.length > 0) messages.push(new ToolResultMessage(own.map((call) => new ToolResult(call.id, call.name, call.parsedArguments(), `found ${call.id}`, call.resultId))));
  }
  messages.push(new UserMessage('Thanks.'));
  return { messages, calls, foreign, leftOut, switchedPlaced, later };
}

async function attempt(route: Route, messages: Message[]): Promise<{ refused: string | null; requests: number; body: JsonObject | null }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { refused: error.code, requests: sent.length, body: null };
  }
  return { refused: null, requests: sent.length, body: JSON.parse(String(sent[0]?.body)) as JsonObject };
}

/** Every safety violation in what was sent. */
function violations(route: Route, body: JsonObject, calls: Case['calls']): string[] {
  const problems: string[] = [];
  const raw = JSON.stringify(body);
  if (raw.includes(FOREIGN)) problems.push('a foreign entry reached the wire');
  const sentCalls: string[] = [];
  if (route === 'anthropic') {
    for (const message of body.messages as JsonObject[]) {
      const blocks = Array.isArray(message.content) ? message.content : [];
      for (const block of blocks) {
        if (block === null || typeof block !== 'object' || Array.isArray(block)) { problems.push('a non-object block was sent'); continue; }
        const b = block as JsonObject;
        if (message.role === 'assistant' && b.type === 'tool_result') problems.push('a client tool_result in an assistant turn');
        if (message.role === 'assistant' && b.type === 'tool_use') sentCalls.push(JSON.stringify([b.id, b.name, canonical(b.input!)]));
      }
    }
  } else {
    for (const item of body.input as JsonValue[]) {
      if (item === null || typeof item !== 'object' || Array.isArray(item)) { problems.push('a non-object item was sent'); continue; }
      const i = item as JsonObject;
      if (i.type === 'function_call') sentCalls.push(JSON.stringify([i.call_id, i.name, canonical(JSON.parse(String(i.arguments)) as JsonValue)]));
      if (typeof i.type === 'string' && !['message', 'reasoning', 'function_call', 'function_call_output'].includes(i.type)) problems.push(`an item of type ${i.type} was sent`);
    }
  }
  const want = calls.map((call) => JSON.stringify([call.key, call.name, call.args])).sort();
  if (JSON.stringify([...sentCalls].sort()) !== JSON.stringify(want)) problems.push(`calls sent ${JSON.stringify(sentCalls)} are not the request's own ${JSON.stringify(want)}`);
  return problems;
}

describe('stored-content refusal property', () => {
  const examples = setting('PRISM_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);
  const base = setting('PRISM_PROPERTY_BASE_SEED', FIXED_BASE_SEED);

  for (const route of ['anthropic', 'openai'] as const) {
    it(`${route}: ${examples} generated conversations from base seed ${base}: safe when sent, silent when refused, never stranded when clean`, async () => {
      let refusedForeign = 0, refusedLeftOut = 0, sentClean = 0, sentLater = 0, sentSwitched = 0, sentStored = 0;
      for (let i = 0; i < examples; i += 1) {
        const seed = (base + i) >>> 0;
        const { messages, calls, foreign, leftOut, switchedPlaced, later } = generate(route, seed);
        const { refused, requests, body } = await attempt(route, messages);
        const where = `${route}, seed ${seed} (replay: PRISM_PROPERTY_BASE_SEED=${seed} PRISM_PROPERTY_EXAMPLES=1)`;
        if (refused !== null) {
          if (requests !== 0) throw new Error(`${where}: refused ${refused} after ${requests} request(s)`);
          if (!foreign && leftOut) {
            if (refused !== 'unreplayable_stored_content') throw new Error(`${where}: a turn that switched models and leaves out a call of its own was refused with ${refused}`);
            refusedLeftOut += 1;
            continue;
          }
          if (!foreign) throw new Error(`${where}: a conversation of the turns' own content was refused with ${refused}`);
          refusedForeign += 1;
          continue;
        }
        const problems = violations(route, body!, calls);
        if (problems.length > 0) throw new Error(`${where}: ${problems.join('; ')}`);
        // Content that is not the turn's own is refused, never dropped and sent:
        // a conversation holding any is never sent, whatever reaches the wire.
        if (foreign) throw new Error(`${where}: a conversation holding content that is not its turns' own was sent`);
        if (leftOut) throw new Error(`${where}: a turn that switched models and leaves out a call of its own was sent`);
        if (switchedPlaced) sentSwitched += 1;
        const raw = JSON.stringify(body);
        for (const block of later) if (!raw.includes(block)) throw new Error(`${where}: a later block was not sent as stored: ${block}`);
        if (later.length > 0) sentLater += 1;
        sentClean += 1;
        // Sent, and compared, with stored content and a call of its own.
        if (calls.length > 0 && messages.some((message) => message instanceof AssistantMessage && Object.keys(message.additionalContent).length > 0)) sentStored += 1;
      }
      if (examples >= DEFAULT_EXAMPLES) {
        expect(refusedForeign, 'conversations with foreign content, refused').toBeGreaterThanOrEqual(examples * FLOOR[route].refused);
        expect(sentStored, 'conversations sent with stored content and calls').toBeGreaterThanOrEqual(examples * FLOOR[route].sent);
        expect(refusedForeign, 'conversations with foreign content, refused').toBeGreaterThan(0);
        expect(sentClean, 'clean conversations, sent').toBeGreaterThan(0);
        if (route === 'anthropic') {
          expect(sentLater, 'clean conversations with a later block, sent as stored').toBeGreaterThan(0);
          expect(refusedLeftOut, 'turns that switched models and leave out a call of their own, refused').toBeGreaterThan(0);
          expect(sentSwitched, 'turns that switched models with every call placed, sent').toBeGreaterThan(0);
        }
      }
      process.stdout.write(`stored content, ${route}: ${refusedForeign + refusedLeftOut + sentClean} conversations checked, ${refusedForeign + refusedLeftOut} refused, ${refusedForeign} of them for content that is not the turn's; sent with stored content and calls: ${sentStored}\n`);
      expect(refusedForeign + refusedLeftOut + sentClean).toBe(examples);
    }, 120_000);
  }
});
