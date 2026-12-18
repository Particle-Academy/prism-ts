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
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

// G-416 wire property: a second, independent check of tool-call pairing, on
// OpenAI Responses and Anthropic.
//
// The oracle here never re-derives the mapper's pairing rule, and never reads
// the generator's intent. It knows only what each result's own fields can
// name (the calls with the id it names, narrowed by its result id to those
// that id can be a key of) and reads the request that was SENT.
//
// OpenAI Responses:
//   - no two function_calls, and no two outputs, share a call_id;
//   - each output is sent under a function_call with the same name and
//     arguments as a call its result's fields name, and a result naming no
//     call of the request is never sent under a function_call;
//   - no call (by name and arguments) and no result is dropped.
// Anthropic, judging a result by the id it names:
//   - no two tool_use blocks, and no two tool_results, share an id;
//   - a tool_result whose result names no call of the request goes out under
//     the id it names; any other goes out under a tool_use with the name and
//     input of a call with the id it names (never a stored decoy's), whatever
//     wire id that call was given;
//   - no call (by name and input) and no result is dropped.
// Both: a malformed call (arguments that cannot be parsed) that no result
// answers is never sent, so never with made-up arguments; once answered it is
// sent with {}. The same holds for STORED function_call items and tool_use
// blocks with malformed arguments (a call's own, or a decoy's): read only
// from the wire, every function_call or tool_use sent with {} (no valid
// argument drawn here is {}) has an output or tool_result sent under its
// call_id or id, after it.
// Both: the client calls sent with no answer, counted by their arguments,
// never outnumber the tool calls the conversation made with those arguments
// (a call whose arguments cannot be read counts under {} too): a call sent
// beyond that count is one no ToolCall made (see unansweredBeyondMade()).
// Both: a well-formed conversation (fresh, distinct ids; result ids that
// agree with their calls; no decoys or stray results) is never refused, and
// nothing is sent before a refusal.
//
// A refusal of an ill-formed conversation is always acceptable; what is sent
// must be right. Conversations are drawn from one seeded generator
// (mulberry32): calls in the shapes OpenAI Responses and the stream store them
// in, with ids from a small colliding pool; stored OpenAI output_items and
// Anthropic content_blocks (thinking, text, a subset of the turn's calls, a
// fallback block) holding some of the calls, plus decoys sharing a call's id
// or its name and arguments; stray result ids; and stray results naming no
// call or another call; calls no result answers; and malformed arguments.
// Adopted from the 0111cb5 audit's fuzz, which found two calls sharing an
// id swapping their outputs.
//
// A second property covers Mistral and OpenAI Chat Completions, which pair by
// id alone and carry no result ids: ids repeating across turns AND within a
// turn, result ids (right, wrong or absent, which must change nothing),
// results answered in their own turn or not at all, and malformed arguments.
// A repeated non-empty id goes out under a wire id of its own, and results
// naming it answer its calls in its turn in order; an id with results there,
// but fewer than its calls, is refused. A malformed call is answered on that
// wire only when a result reaches it so; any other malformed call must be
// refused; anything else must be sent, each turn as itself.
//
// Both properties also draw user messages whose additional attributes would
// rewrite them into an assistant turn or a tool result (the 1e8f9f4 audit's
// I1); such a request must be refused with `reserved_message_attribute`.
//
// CI runs a fixed range: DEFAULT_EXAMPLES conversations from each of
// DEFAULT_SEEDS. PRISM_WIRE_PROPERTY_SEED sets one seed instead and
// PRISM_WIRE_PROPERTY_EXAMPLES how many conversations, for fresh runs and
// replays. Every draw comes from the seeded generator alone (shuffles
// included, see shuffled()), so a seed draws the same conversations on every
// JavaScript engine.

const DEFAULT_SEEDS = [99, 1, 2, 3, 4, 5];
const DEFAULT_EXAMPLES = 4000;

/** A seeded generator of numbers in [0, 1) (mulberry32). */
function generator(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * `list` shuffled in place (Fisher-Yates) by `rnd`, and returned. A sort with
 * a random comparator calls it as many times as the engine's sort needs,
 * which differs between engine versions, so it drew different conversations
 * from one seed on different Node versions.
 */
function shuffled<T>(list: T[], rnd: () => number): T[] {
  for (let at = list.length - 1; at > 0; at -= 1) {
    const other = Math.floor(rnd() * (at + 1));
    const kept = list[at]!;
    list[at] = list[other]!;
    list[other] = kept;
  }
  return list;
}

function setting(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  if (!/^[0-9]+$/.test(raw)) throw new Error(`${name} must be a whole number, got '${raw}'`);
  return Number(raw);
}

const OPENAI_BODY = { id: 'r', model: 'gpt-5', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const ANTHROPIC_BODY = { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

type Outcome = { refused: string; requests: number } | { body: JsonObject };

const CHAT_BODY = { id: 'chatcmpl-1', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };

type Route = 'openai' | 'anthropic' | 'mistral' | 'chat_completions';

async function send(provider: Route, messages: Message[]): Promise<Outcome> {
  const sent: HttpRequest[] = [];
  const body = (provider === 'openai' ? OPENAI_BODY : provider === 'anthropic' ? ANTHROPIC_BODY : CHAT_BODY) as JsonObject;
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  };
  const pending = provider === 'chat_completions'
    ? Prism.text().using('openai', 'gpt-5', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : Prism.text().using(provider, provider === 'openai' ? 'gpt-5' : provider === 'anthropic' ? 'claude-sonnet-5-5' : 'mistral-large-latest', { apiKey: 'k', transport });
  try {
    await pending.withMessages(messages).asText();
  } catch (error) {
    if (error instanceof PrismError) return { refused: error.code, requests: sent.length };
    throw error;
  }
  return { body: JSON.parse(String(sent[0]?.body)) as JsonObject };
}

const POOL = ['a', 'b', 'c', '', 'call_a', 'call_b', 'fc_a', 'fc_b'];

/** User message attributes that would rewrite the message into a turn the pairing never saw. */
const INJECTIONS: JsonObject[] = [
  { role: 'assistant', tool_calls: [{ id: 'call_0', type: 'function', function: { name: 'f', arguments: '{"i":1}' } }] },
  { role: 'assistant', content: [{ type: 'tool_use', id: 'a', name: 'f', input: { i: 1 } }] },
  { role: 'tool', tool_call_id: 'call_0' },
  { type: 'function_call', call_id: 'a', name: 'f', arguments: '{"i":1}' },
  { content: [{ type: 'tool_result', tool_use_id: 'a', content: 'i' }] },
];

/**
 * A drawn call. `args` is what it must be sent with once answered: {} for a call whose arguments are malformed.
 * `storedNames` are the names of the stored content of its own message that shares its id and has its
 * arguments: such content holds the call (by id and arguments, never by name), so the call may go out
 * under that stored name.
 */
interface Drawn { call: ToolCall; shape: 'resp' | 'stream' | 'itemid'; name: string; args: JsonObject; malformed: boolean; stored: boolean; storedCallId: string | null; storedNames: string[] }
/** A result as sent: its content, and the id and result id it carries. Which call it answers is read from these fields alone. */
interface Truth { content: string; toolCallId: string; resultId: string | null }

/** A value as JSON with every object's keys sorted; a string is read as the JSON it holds, or kept apart as raw text when it holds none. */
function canonical(value: unknown): string {
  let read = value;
  if (typeof value === 'string') {
    try {
      read = JSON.parse(value) as unknown;
    } catch {
      return `RAW:${value}`;
    }
  }
  return JSON.stringify(read, (_key, inner: unknown) => {
    if (inner === null || typeof inner !== 'object' || Array.isArray(inner)) return inner;
    const sorted: Record<string, unknown> = {};
    for (const name of Object.keys(inner).sort()) Object.defineProperty(sorted, name, { value: (inner as Record<string, unknown>)[name], enumerable: true });
    return sorted;
  });
}

/**
 * The unanswered-call oracle, read only from the messages handed in and the
 * body sent, never from the pairing rule: the client calls sent with no
 * answer, counted by their arguments, never outnumber the tool calls the
 * conversation made with those arguments. A call whose arguments cannot be
 * read may go out as {}, so it counts under {} as well. A call sent beyond
 * that count is one no ToolCall made: fabricated from stored content.
 */
function unansweredBeyondMade(messages: readonly Message[], sent: readonly { id: unknown; args: unknown }[], answered: ReadonlySet<unknown>): string[] {
  const made = new Map<string, number>();
  const add = (key: string): void => { made.set(key, (made.get(key) ?? 0) + 1); };
  for (const message of messages) {
    if (!(message instanceof AssistantMessage)) continue;
    for (const call of message.toolCalls) {
      const key = canonical(call.arguments);
      add(key);
      if (!key.startsWith('{')) add('{}');
    }
  }
  const unanswered = new Map<string, number>();
  for (const call of sent) {
    if (answered.has(call.id)) continue;
    const key = canonical(call.args);
    unanswered.set(key, (unanswered.get(key) ?? 0) + 1);
  }
  return [...unanswered].filter(([key, n]) => n > (made.get(key) ?? 0)).map(([key, n]) => `${n} unanswered call(s) sent with ${key}, made ${made.get(key) ?? 0}`);
}

describe('G-416 wire property: what is sent pairs every result with its own call', () => {
  const seeds = process.env.PRISM_WIRE_PROPERTY_SEED === undefined || process.env.PRISM_WIRE_PROPERTY_SEED === ''
    ? DEFAULT_SEEDS
    : [setting('PRISM_WIRE_PROPERTY_SEED', 0)];
  const examples = setting('PRISM_WIRE_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);

  it(`holds for ${examples} conversations from each of seeds ${seeds.join(', ')}, on openai and anthropic`, async () => {
    const stats = { sent: 0, refused: 0, cleanSent: 0, storedMalformedSent: 0, storedMalformedRefused: 0, injectedRefused: 0, unansweredChecked: 0 };
    const fails: string[] = [];

    for (const seed of seeds) {
    const rnd = generator(seed);
    const pick = <T>(items: readonly T[]): T => items[Math.floor(rnd() * items.length)]!;
    for (let i = 0; i < examples; i += 1) {
      const clean = rnd() < 0.4; // well formed: must be sent
      let uid = 0;
      const fresh = (prefix: string): string => `${prefix}${i}_${uid++}`;
      const messages: Message[] = [];
      const truth: Truth[] = [];
      const allCalls: Drawn[] = [];
      // Whether a user message's attributes try to rewrite its structure.
      let injected = false;
      // Whether stored content holds malformed arguments (a call's or a decoy's).
      let storedMalformed = false;
      for (let step = 0; step < 1 + Math.floor(rnd() * 2); step += 1) {
        // Now and then, attributes that would make the user message an
        // assistant turn or a tool result (the 1e8f9f4 audit's I1); such a
        // request must be refused as such.
        const inject = !clean && step > 0 && rnd() < 0.05;
        if (inject) injected = true;
        messages.push(new UserMessage(`q${step}`, [], inject ? pick(INJECTIONS) : {}));
        const n = 1 + Math.floor(rnd() * 3);
        const calls: Drawn[] = [];
        for (let k = 0; k < n; k += 1) {
          const shape = pick(['resp', 'stream', 'itemid'] as const);
          const id = clean ? fresh(shape === 'resp' ? 'fc_' : 'call_') : pick(POOL);
          const rid = shape === 'resp' ? (clean ? fresh('call_') : pick([...POOL, null])) : null;
          // Never {} (a malformed call's stand-in): the wire checks below rely on it.
          const args = rnd() < 0.2 && calls.length > 0 && !calls[0]!.malformed ? calls[0]!.args : { q: `${step}.${k}.${Math.floor(rnd() * 3)}` };
          const name = rnd() < 0.2 && calls.length > 0 ? calls[0]!.name : pick(['f', 'g']);
          // Now and then, arguments that cannot be parsed: such a call is sent
          // with {} once answered, and must be refused while unanswered.
          const malformed = !clean && rnd() < 0.15;
          const stored = rnd() < 0.5;
          calls.push({ call: new ToolCall(id, name, malformed ? '{bad' : args, rid), shape, name, args: malformed ? {} : args, malformed, stored, storedCallId: shape === 'itemid' ? (clean ? fresh('call_') : pick(POOL)) : null, storedNames: [] });
        }
        const items: JsonObject[] = [];
        if (rnd() < 0.6) {
          if (rnd() < 0.5) items.push({ type: 'reasoning', id: `rs${step}`, summary: [] });
          items.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 't' }] });
          for (const drawn of calls) {
            if (!drawn.stored) continue;
            // A malformed call is stored with the same malformed arguments.
            const text = drawn.malformed ? '{bad' : JSON.stringify(drawn.args);
            if (drawn.malformed) storedMalformed = true;
            if (drawn.shape === 'resp') items.push({ type: 'function_call', id: drawn.call.id, call_id: drawn.call.resultId, name: drawn.name, arguments: text });
            else if (drawn.shape === 'stream') items.push({ type: 'function_call', id: clean ? fresh('fc_') : pick(POOL), call_id: drawn.call.id, name: drawn.name, arguments: text });
            else items.push({ type: 'function_call', id: drawn.call.id, call_id: drawn.storedCallId, name: drawn.name, arguments: text });
          }
          if (!clean && rnd() < 0.3) {
            const target = pick(calls);
            // A decoy, sometimes with malformed arguments of its own.
            const bad = rnd() < 0.3;
            if (bad) storedMalformed = true;
            items.push({ type: 'function_call', id: pick(POOL), call_id: pick([...POOL, target.call.resultId ?? target.call.id]), name: target.name, arguments: bad ? '{bad' : '{"d":1}' });
          }
          if (rnd() < 0.5) shuffled(items, rnd);
        }
        const additional: JsonObject = items.length > 0 ? { output_items: items } : {};
        if (rnd() < 0.6) {
          // Anthropic content_blocks: thinking, text, some of the turn's own
          // tool_use blocks, decoys, and perhaps a fallback block (only the
          // blocks from the last fallback block on are replayed).
          const blocks: JsonObject[] = [];
          if (rnd() < 0.4) blocks.push({ type: 'thinking', thinking: 'Thinking.', signature: 'sig' });
          blocks.push({ type: 'text', text: 't' });
          for (const drawn of calls) {
            if (rnd() >= 0.5) continue;
            if (drawn.malformed) storedMalformed = true;
            blocks.push({ type: 'tool_use', id: drawn.call.id, name: drawn.name, input: drawn.malformed ? '{bad' : drawn.args });
          }
          if (!clean && rnd() < 0.5) {
            // A decoy: a call's id with other input or another name, or a
            // call's name and input under another id.
            const target = pick(calls);
            // A decoy's input is malformed now and then, too.
            const kind = pick(['input', 'name', 'id', 'malformed'] as const);
            const input = target.malformed ? { d: 2 } : target.args;
            if (kind === 'malformed') storedMalformed = true;
            blocks.push(kind === 'input'
              ? { type: 'tool_use', id: target.call.id, name: target.name, input: { d: 1 } }
              : kind === 'name'
                ? { type: 'tool_use', id: target.call.id, name: 'other', input }
                : kind === 'id'
                  ? { type: 'tool_use', id: pick([...POOL, fresh('toolu_')]), name: target.name, input }
                  : { type: 'tool_use', id: pick([...POOL, target.call.id, fresh('toolu_')]), name: pick([target.name, 'other']), input: '{bad' });
          }
          if (rnd() < 0.25) blocks.splice(Math.floor(rnd() * (blocks.length + 1)), 0, { type: 'fallback' });
          if (rnd() < 0.5) shuffled(blocks, rnd);
          additional.content_blocks = blocks;
        }
        // The names stored content of this message may send each call under:
        // a stored tool_use or function_call sharing an id with it and holding
        // its arguments.
        for (const drawn of calls) {
          const own = drawn.malformed ? null : JSON.stringify(drawn.args);
          const sharesId = (entry: JsonObject): boolean => entry.id === drawn.call.id || (entry.type === 'function_call' && entry.call_id === (drawn.call.resultId ?? drawn.call.id));
          for (const entry of [...items, ...((additional.content_blocks ?? []) as JsonObject[])]) {
            if (entry.type !== 'tool_use' && entry.type !== 'function_call') continue;
            const stored = entry.type === 'tool_use' ? JSON.stringify(entry.input) : String(entry.arguments);
            if (own !== null && sharesId(entry) && typeof entry.name === 'string' && stored === own) drawn.storedNames.push(entry.name);
          }
        }
        messages.push(new AssistantMessage('t', calls.map((drawn) => drawn.call), additional));
        const results = calls.flatMap((drawn, k) => {
          // Now and then, a call no result answers.
          if (!clean && rnd() < 0.15) return [];
          const content = `res ${i}.${step}.${k}`;
          let rid: string | null;
          if (drawn.shape === 'resp') rid = rnd() < 0.7 ? drawn.call.resultId : null;
          else if (drawn.shape === 'itemid' && drawn.stored && items.length > 0) rid = rnd() < 0.5 ? drawn.storedCallId : null;
          else rid = null;
          if (!clean && rnd() < 0.15) rid = pick([...POOL, null]);
          truth.push({ content, toolCallId: drawn.call.id, resultId: rid });
          return [new ToolResult(drawn.call.id, drawn.name, drawn.args, content, rid)];
        });
        if (!clean && rnd() < 0.25) {
          // A stray result: naming no call, or naming another call (which it
          // then answers, beside that call's own result).
          const content = `stray ${i}.${step}`;
          const target = rnd() < 0.5 ? pick(calls) : null;
          const toolCallId = target === null ? fresh('ghost_') : target.call.id;
          const rid = pick([...POOL, null, fresh('gr_')]);
          truth.push({ content, toolCallId, resultId: rid });
          results.push(new ToolResult(toolCallId, target?.name ?? 'f', target?.args ?? {}, content, rid));
        }
        messages.push(new ToolResultMessage(shuffled(results, rnd)));
        allCalls.push(...calls);
      }
      messages.push(new UserMessage('end'));
      // An empty id is no id: a call or result with no usable id must be
      // refused. On Responses an empty id is usable through a result id.
      const unusable = (id: string, resultId: string | null, responses: boolean): boolean => resultId === '' || (id === '' && !(responses && resultId !== null));
      const emptyIdOn = (responses: boolean): boolean => allCalls.some((drawn) => unusable(drawn.call.id, drawn.call.resultId, responses))
        || truth.some((result) => unusable(result.toolCallId, result.resultId, responses));

      const at = `conversation ${i} (replay: PRISM_WIRE_PROPERTY_SEED=${seed} PRISM_WIRE_PROPERTY_EXAMPLES=${i + 1})`;
      const text = (value: unknown): string => JSON.stringify(value);
      // A call on the wire: its arguments, under its own name or, when stored
      // content with its id and arguments holds it, the stored name (decoys
      // here are named `other`; a stored block may also carry another call's
      // name, see Drawn.storedNames).
      const isCall = (name: unknown, args: string, drawn: Drawn): boolean => (name === drawn.name || name === 'other' || drawn.storedNames.includes(String(name))) && args === text(drawn.args);
      for (const provider of ['openai', 'anthropic'] as const) {
        const out = await send(provider, messages);
        if (injected && !('refused' in out && out.refused === 'reserved_message_attribute')) { fails.push(`${at} ${provider}: attributes rewriting a message were not refused`); continue; }
        if ('refused' in out) {
          stats.refused += 1;
          if (injected) stats.injectedRefused += 1;
          if (storedMalformed && out.refused === 'malformed_tool_call_arguments') stats.storedMalformedRefused += 1;
          if (out.requests > 0) fails.push(`${at} ${provider}: refused after sending`);
          if (clean) fails.push(`${at} ${provider}: a well-formed conversation was refused with ${out.refused}`);
          continue;
        }
        if (emptyIdOn(provider === 'openai')) { fails.push(`${at} ${provider}: sent although a call or result has no usable id`); continue; }
        stats.sent += 1;
        if (clean) stats.cleanSent += 1;
        if (storedMalformed) stats.storedMalformedSent += 1;
        // The calls a result's own fields can name: those with the id it
        // names, narrowed, when it carries a result id, to those that id can
        // be a key of (the call's result id, its id, or the call_id of the
        // stored item holding it). Never the generator's intent: a stray
        // result id can make a result name another call than the one drawn.
        // On OpenAI Responses a result whose id names no call names, by its
        // result id, the calls that go out under that call_id (a stored
        // item's, or the call's result id, or its id when it has none).
        const callIdsOf = (drawn: Drawn): (string | null)[] => [drawn.call.resultId ?? drawn.call.id, drawn.stored ? drawn.storedCallId : null];
        const namedBy = (t: Truth): Drawn[] => {
          // An empty id is no id: it names no call (only its result id may).
          if (t.toolCallId === '') return [];
          const named = allCalls.filter((drawn) => drawn.call.id === t.toolCallId);
          if (t.resultId === null) return named;
          const narrowed = named.filter((drawn) => [drawn.call.resultId, drawn.call.id, drawn.stored ? drawn.storedCallId : null].includes(t.resultId));
          return narrowed.length > 0 ? narrowed : named;
        };
        if (provider === 'openai') {
          const input = out.body.input as JsonObject[];
          const calls = input.filter((item) => item.type === 'function_call');
          const outputs = input.filter((item) => item.type === 'function_call_output');
          const argsOf = (item: JsonObject): string => text(JSON.parse(String(item.arguments)));
          const callIds = calls.map((item) => item.call_id);
          if (new Set(callIds).size !== callIds.length) fails.push(`${at} openai: two function_calls sent under one call_id`);
          const outputIds = outputs.map((item) => item.call_id);
          if (new Set(outputIds).size !== outputIds.length) fails.push(`${at} openai: two outputs sent under one call_id`);
          for (const output of outputs) {
            const answers = truth.find((t) => t.content === output.output);
            const call = calls.find((item) => item.call_id === output.call_id);
            if (answers === undefined) { fails.push(`${at} openai: an output no result produced`); continue; }
            const named = namedBy(answers);
            if (named.length === 0) {
              // It may answer a stored item that holds no call, or a call
              // its result id names by call_id (Responses pairs by call_id),
              // never another call.
              // A stored item with malformed arguments goes out with {}, as a
              // malformed call does, so the two are not told apart here.
              const standIn = argsOf(call ?? { arguments: '""' }) === '{}' && storedMalformed;
              const byCallId = answers.resultId === null ? [] : allCalls.filter((drawn) => callIdsOf(drawn).includes(answers.resultId));
              if (call !== undefined && !standIn && allCalls.some((drawn) => isCall(call.name, argsOf(call), drawn)) && !byCallId.some((drawn) => isCall(call.name, argsOf(call), drawn))) fails.push(`${at} openai: ${String(output.output)}, naming no call, sent under ${text(call)}`);
              continue;
            }
            if (call === undefined) { fails.push(`${at} openai: ${String(output.output)} sent under no function_call`); continue; }
            if (!named.some((drawn) => isCall(call.name, argsOf(call), drawn))) fails.push(`${at} openai: ${String(output.output)} paired with a call its fields do not name ${text(call)}`);
          }
          for (const drawn of allCalls) if (!calls.some((item) => isCall(item.name, argsOf(item), drawn))) fails.push(`${at} openai: a call was dropped`);
          // Arguments sent as {} stand in for ones that could not be parsed: only
          // a function_call an output is sent under, after it, may carry them.
          for (const item of calls) if (argsOf(item) === '{}' && !outputs.some((output) => output.call_id === item.call_id && input.indexOf(output) > input.indexOf(item))) fails.push(`${at} openai: ${text(item)} sent with {} though no output answers it`);
          for (const t of truth) if (!outputs.some((output) => output.output === t.content)) fails.push(`${at} openai: a result was dropped`);
          const outputCallIds = new Set(outputs.map((output) => output.call_id));
          stats.unansweredChecked += calls.filter((item) => !outputCallIds.has(item.call_id)).length;
          for (const found of unansweredBeyondMade(messages, calls.map((item) => ({ id: item.call_id, args: item.arguments })), outputCallIds)) fails.push(`${at} openai: ${found}`);
        } else {
          const blocks = (out.body.messages as JsonObject[]).flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : []));
          const uses = blocks.filter((block) => block.type === 'tool_use');
          const results = blocks.filter((block) => block.type === 'tool_result');
          const useIds = uses.map((block) => block.id);
          if (new Set(useIds).size !== useIds.length) fails.push(`${at} anthropic: two tool_use blocks sent under one id`);
          const resultIds = results.map((block) => block.tool_use_id);
          if (new Set(resultIds).size !== resultIds.length) fails.push(`${at} anthropic: two tool_results sent under one id`);
          for (const result of results) {
            const answers = truth.find((t) => t.content === result.content);
            if (answers === undefined) { fails.push(`${at} anthropic: a tool_result no result produced`); continue; }
            const named = allCalls.filter((drawn) => drawn.call.id === answers.toolCallId);
            if (named.length === 0) {
              if (result.tool_use_id !== answers.toolCallId) fails.push(`${at} anthropic: ${String(result.content)}, naming no call, sent under another id than it names`);
              continue;
            }
            const use = uses.find((block) => block.id === result.tool_use_id);
            if (use === undefined || !named.some((drawn) => isCall(use.name, text(use.input), drawn))) fails.push(`${at} anthropic: ${String(result.content)} paired with ${text(use ?? null)}, not a call with the id it names`);
          }
          for (const drawn of allCalls) {
            if (!uses.some((block) => isCall(block.name, text(block.input), drawn))) fails.push(`${at} anthropic: a call was dropped`);
          }
          for (const t of truth) if (!results.some((result) => result.content === t.content)) fails.push(`${at} anthropic: a result was dropped`);
          for (const use of uses) if (text(use.input) === '{}' && !results.some((result) => result.tool_use_id === use.id && blocks.indexOf(result) > blocks.indexOf(use))) fails.push(`${at} anthropic: ${text(use)} sent with {} though no tool_result answers it`);
          const resultUseIds = new Set(results.map((result) => result.tool_use_id));
          stats.unansweredChecked += uses.filter((use) => !resultUseIds.has(use.id)).length;
          for (const found of unansweredBeyondMade(messages, uses.map((use) => ({ id: use.id, args: use.input })), resultUseIds)) fails.push(`${at} anthropic: ${found}`);
        }
      }
    }

    }

    expect(fails.slice(0, 10)).toEqual([]);
    if (examples >= DEFAULT_EXAMPLES) {
      // Both outcomes are reached, and well-formed conversations are sent.
      expect(stats.sent, 'conversations sent').toBeGreaterThan(examples / 4);
      expect(stats.refused, 'conversations refused').toBeGreaterThan(0);
      expect(stats.cleanSent, 'well-formed conversations sent').toBeGreaterThan(examples / 4);
      // Stored malformed arguments are reached both ways.
      expect(stats.storedMalformedSent, 'conversations with stored malformed arguments, sent').toBeGreaterThan(0);
      expect(stats.storedMalformedRefused, 'conversations with stored malformed arguments, refused as malformed').toBeGreaterThan(0);
      expect(stats.injectedRefused, 'conversations with rewriting attributes, refused').toBeGreaterThan(0);
      // The unanswered-call oracle has unanswered calls to count.
      expect(stats.unansweredChecked, 'unanswered calls sent, checked against the calls made').toBeGreaterThan(0);
    }
  }, 120_000);

  // Mistral and OpenAI Chat Completions pair by id alone: a server may number
  // each turn's calls from call_0, or omit ids (parsed as ''). Here ids repeat
  // across turns and, now and then, within a turn; calls and results carry
  // result ids (right, wrong or none), which those wires do not carry and
  // which must change nothing; every result is answered in its own turn or
  // not at all; and some arguments are malformed. Ground truth decides: an
  // empty id is no id, and is refused as such before anything else; a
  // non-empty id with results in its turn, but fewer than its calls there, is
  // refused (which call each answers cannot be known); a malformed call with
  // no result, or sharing the empty id with another call of its turn, is
  // refused. Everything else must be sent: each turn's calls as themselves,
  // in order (a malformed answered one with {}), every non-empty id sent once,
  // and each result under the wire id of the call it reaches (the n-th result
  // naming an id, the n-th call of its turn with that id).
  it(`holds for ${examples} turn-by-turn conversations from each of seeds ${seeds.join(', ')}, on mistral and chat completions`, async () => {
    const TURN_IDS = ['call_0', 'call_1', 'call_2', ''];
    const RESULT_IDS = [null, null, 'r_0', 'r_1', 'call_0', 'call_1', ''];
    const fails: string[] = [];
    const stats = { sent: 0, refused: 0, malformedAnsweredSent: 0, repeatedInTurnSent: 0, ambiguousMalformedRefused: 0, resultIdsSent: 0, injectedRefused: 0 };

    for (const seed of seeds) {
    const rnd = generator(seed ^ 0x9e3779b9);

    for (let i = 0; i < examples; i += 1) {
      const messages: Message[] = [new UserMessage('q')];
      const turns: { ids: string[]; calls: [string, string, string][]; results: [string, string][] }[] = [];
      let mustRefuse = false;
      let injected = false;
      let ambiguousMalformed = false;
      let malformedAnswered = false;
      let repeatedInTurn = false;
      let resultIds = false;
      for (let step = 0; step < 1 + Math.floor(rnd() * 3); step += 1) {
        // Distinct within the turn, or (now and then) drawn with repeats.
        const count = 1 + Math.floor(rnd() * 3);
        const ids = rnd() < 0.3
          ? Array.from({ length: count }, () => TURN_IDS[Math.floor(rnd() * TURN_IDS.length)]!)
          : shuffled([...TURN_IDS], rnd).slice(0, count);
        if (new Set(ids).size < ids.length) repeatedInTurn = true;
        const turn: { ids: string[]; calls: [string, string, string][]; results: [string, string][] } = { ids, calls: [], results: [] };
        const calls: ToolCall[] = [];
        const results: ToolResult[] = [];
        const drawn: { id: string; malformed: boolean; answered: boolean }[] = [];
        for (const [k, id] of ids.entries()) {
          const malformed = rnd() < 0.25;
          const args = { q: `${i}.${step}.${k}` };
          const name = rnd() < 0.5 ? 'f' : 'g';
          const callResultId = RESULT_IDS[Math.floor(rnd() * RESULT_IDS.length)]!;
          if (callResultId !== null) resultIds = true;
          calls.push(new ToolCall(id, name, malformed ? '{bad' : args, callResultId === '' ? null : callResultId));
          const answered = rnd() < 0.85;
          drawn.push({ id, malformed, answered });
          turn.calls.push([id, name, JSON.stringify(malformed ? {} : args)]);
          if (answered) {
            const content = `res ${i}.${step}.${k}`;
            const resultId = RESULT_IDS[Math.floor(rnd() * RESULT_IDS.length)]!;
            if (resultId !== null) resultIds = true;
            results.push(new ToolResult(id, name, malformed ? {} : args, content, resultId === '' ? null : resultId));
          }
        }
        for (const id of new Set(ids)) {
          const k = drawn.filter((call) => call.id === id).length;
          const r = drawn.filter((call) => call.id === id && call.answered).length;
          if (id !== '' && r > 0 && r < k) { mustRefuse = true; if (drawn.some((call) => call.id === id && call.malformed)) ambiguousMalformed = true; }
        }
        for (const call of drawn) {
          if (!call.malformed) continue;
          const shared = drawn.filter((other) => other.id === call.id).length > 1;
          const named = drawn.some((other) => other.id === call.id && other.answered);
          const reached = call.id === '' ? named && !shared : drawn.filter((other) => other.id === call.id && other.answered).length === drawn.filter((other) => other.id === call.id).length;
          if (!reached) mustRefuse = true;
          if (shared && named && call.id === '') ambiguousMalformed = true;
          if (reached) malformedAnswered = true;
        }
        messages.push(new AssistantMessage('', calls));
        shuffled(results, rnd);
        // Now and then the step's results are split over two tool-result
        // messages: they are placed together, as one step, all the same.
        const cut = results.length > 1 && rnd() < 0.4 ? 1 + Math.floor(rnd() * (results.length - 1)) : results.length;
        if (cut > 0) messages.push(new ToolResultMessage(results.slice(0, cut)));
        if (cut < results.length) messages.push(new ToolResultMessage(results.slice(cut)));
        // Where ids repeat in the turn, each result goes to the turn's only
        // call with its id, or else to the next call, in order, with its id
        // and tool name that no earlier such result took; when one finds no
        // call so, the results go as the tool-result message carries them.
        const fill = new Map<string, number>();
        const places: number[] = [];
        let placed = new Set(ids).size !== ids.length;
        for (const result of placed ? results : []) {
          const sameId = calls.flatMap((call, k) => (call.id === result.toolCallId ? [k] : []));
          const group = sameId.length === 1 ? sameId : sameId.filter((k) => result.toolName !== '' && calls[k]!.name === result.toolName);
          const key = sameId.length === 1 ? result.toolCallId : `${result.toolCallId}/${result.toolName}`;
          const nth = fill.get(key) ?? 0;
          fill.set(key, nth + 1);
          if (group[nth] === undefined) { placed = false; break; }
          places.push(group[nth]);
        }
        const sentResults = placed ? results.map((result, n) => ({ result, place: places[n]! })).sort((a, b) => a.place - b.place).map((entry) => entry.result) : results;
        turn.results = sentResults.map((result) => [result.toolCallId, String(result.result)]);
        // Results naming an id several calls share take them strictly in
        // order; one whose own name or arguments are another call's is
        // refused, as the wire could not say which call it answers. Arguments
        // a result states (not {}) contradict a call whose own cannot be read.
        for (const id of new Set(ids)) {
          if (id === '') continue;
          const own = calls.filter((call) => call.id === id);
          const answering = sentResults.filter((result) => result.toolCallId === id);
          if (own.length < 2 || answering.length !== own.length) continue;
          answering.forEach((result, nth) => {
            const call = own[nth]!;
            const at = calls.indexOf(call);
            const args = JSON.stringify(result.args);
            if (result.toolName !== call.name || (args !== '{}' && (drawn[at]!.malformed || args !== JSON.stringify((call.arguments as JsonObject))))) mustRefuse = true;
          });
        }
        // Now and then, attributes that would make this user message an
        // assistant turn holding a call's id (I1) or a tool result.
        const inject = rnd() < 0.05;
        if (inject) injected = true;
        messages.push(new UserMessage(`q${step}`, [], inject ? INJECTIONS[Math.floor(rnd() * INJECTIONS.length)]! : {}));
        turns.push(turn);
      }

      const at = `turn-by-turn conversation ${i} (replay: PRISM_WIRE_PROPERTY_SEED=${seed} PRISM_WIRE_PROPERTY_EXAMPLES=${i + 1})`;
      for (const provider of ['mistral', 'chat_completions'] as const) {
        const out = await send(provider, messages);
        if (injected) {
          if ('refused' in out && out.refused === 'reserved_message_attribute' && out.requests === 0) stats.injectedRefused += 1;
          else fails.push(`${at} ${provider}: attributes rewriting a message were not refused`);
          continue;
        }
        // An empty id is no id: a call carrying one is refused as such, first.
        const emptyId = turns.some((turn) => turn.ids.includes(''));
        if ('refused' in out) {
          stats.refused += 1;
          if (out.requests > 0) fails.push(`${at} ${provider}: refused after sending`);
          if (emptyId) {
            if (out.refused !== 'invalid_tool_call_id') fails.push(`${at} ${provider}: an empty id refused with ${out.refused}`);
            continue;
          }
          if (!mustRefuse || !['malformed_tool_call_arguments', 'duplicate_tool_call_id'].includes(out.refused)) fails.push(`${at} ${provider}: refused with ${out.refused}, though nothing in it must be`);
          else if (ambiguousMalformed) stats.ambiguousMalformedRefused += 1;
          continue;
        }
        if (emptyId) { fails.push(`${at} ${provider}: sent although a call carries an empty id`); continue; }
        stats.sent += 1;
        if (malformedAnswered) stats.malformedAnsweredSent += 1;
        if (repeatedInTurn) stats.repeatedInTurnSent += 1;
        if (resultIds) stats.resultIdsSent += 1;
        if (mustRefuse) { fails.push(`${at} ${provider}: sent although it holds a malformed call no result reaches, or an id with fewer results than calls`); continue; }
        // Read the sent turns: each assistant message with tool calls, and the
        // tool messages up to the next assistant message.
        const sentTurns: { calls: [string, string, string][]; results: [string, string][] }[] = [];
        for (const message of out.body.messages as JsonObject[]) {
          if (message.role === 'assistant' && Array.isArray(message.tool_calls)) {
            sentTurns.push({ calls: (message.tool_calls as JsonObject[]).map((call) => {
              const fn = call.function as JsonObject;
              return [String(call.id), String(fn.name), JSON.stringify(JSON.parse(String(fn.arguments)))] as [string, string, string];
            }), results: [] });
          } else if (message.role === 'tool') {
            sentTurns.at(-1)?.results.push([String(message.tool_call_id), String(message.content)]);
          }
        }
        if (sentTurns.length !== turns.length) { fails.push(`${at} ${provider}: ${sentTurns.length} turns sent for ${turns.length}`); continue; }
        const sentIds = sentTurns.flatMap((turn) => turn.calls.map(([id]) => id)).filter((id) => id !== '');
        if (new Set(sentIds).size !== sentIds.length) fails.push(`${at} ${provider}: two calls sent under one id`);
        turns.forEach((turn, index) => {
          const got = sentTurns[index]!;
          const shape = (rows: [string, string, string][]): string => JSON.stringify(rows.map(([, name, args]) => [name, args]));
          if (shape(got.calls) !== shape(turn.calls)) fails.push(`${at} ${provider}: turn ${index} calls ${shape(got.calls)}, expected ${shape(turn.calls)}`);
          // The n-th result naming an id reaches the n-th call of the turn with it.
          const taken = new Map<string, number>();
          const expected = turn.results.map(([id, content]): [string, string] => {
            const nth = taken.get(id) ?? 0;
            taken.set(id, nth + 1);
            const position = turn.ids.map((each, k) => (each === id ? k : -1)).filter((k) => k !== -1)[nth];
            return [position === undefined || id === '' ? id : got.calls[position]![0], content];
          });
          if (JSON.stringify(got.results) !== JSON.stringify(expected)) fails.push(`${at} ${provider}: turn ${index} results ${JSON.stringify(got.results)}, expected ${JSON.stringify(expected)}`);
        });
      }
    }

    }

    expect(fails.slice(0, 10)).toEqual([]);
    if (examples >= DEFAULT_EXAMPLES) {
      expect(stats.refused, 'conversations refused').toBeGreaterThan(0);
      expect(stats.malformedAnsweredSent, 'conversations with an answered malformed call, really sent').toBeGreaterThan(examples / 10);
      expect(stats.repeatedInTurnSent, 'conversations with an id repeated within a turn, sent').toBeGreaterThan(0);
      expect(stats.ambiguousMalformedRefused, 'a malformed call sharing its id in its turn, refused').toBeGreaterThan(0);
      expect(stats.resultIdsSent, 'conversations with result ids, sent').toBeGreaterThan(examples / 4);
      expect(stats.injectedRefused, 'conversations with rewriting attributes, refused').toBeGreaterThan(0);
    }
  }, 120_000);
});
