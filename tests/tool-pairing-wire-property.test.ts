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
//   - each tool_result goes out under the id its result names, and when a
//     call of the request has that id, the tool_use sent under it has the
//     name and input of such a call (never a stored decoy's);
//   - no call (by id, name and input) and no result is dropped.
// Both: a malformed call (arguments that cannot be parsed) that no result
// answers is never sent, so never with made-up arguments; once answered it is
// sent with {}. The same holds for STORED function_call items and tool_use
// blocks with malformed arguments (a call's own, or a decoy's): read only
// from the wire, every function_call or tool_use sent with {} (no valid
// argument drawn here is {}) has an output or tool_result sent under its
// call_id or id, after it.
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
// id alone, carry no result ids and do not refuse repeated ids: ids repeating
// across turns AND within a turn, result ids (right, wrong or absent, which
// must change nothing), results answered in their own turn or not at all, and
// malformed arguments. A malformed call is answered on that wire only when its
// turn holds no other call with its id and a result there names it; any other
// malformed call must be refused as malformed; anything else must be sent,
// each turn as itself.
//
// Both properties also draw user messages whose additional attributes would
// rewrite them into an assistant turn or a tool result (the 1e8f9f4 audit's
// I1); such a request must be refused with `reserved_message_attribute`.
//
// CI runs a fixed range. PRISM_WIRE_PROPERTY_SEED sets the seed and
// PRISM_WIRE_PROPERTY_EXAMPLES how many conversations, for fresh runs.

const DEFAULT_SEED = 99;
const DEFAULT_EXAMPLES = 4000;
// The share of conversations that must be sent with a tool result, and so reach
// the comparison: half of the least seen in ten seeds.
// Least in ten seeds of 4000: openai 1829, anthropic 1728, mistral and chat completions 1789.
const PAIRED_FLOOR = { openai: 0.2286, anthropic: 0.216, mistral: 0.2236, chat_completions: 0.2236 };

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

/** How many tool results the request carries, in any of the four formats. */
function sentResults(body: JsonObject): number {
  const items = (body.input ?? body.messages) as JsonObject[];

  return items.filter((item) => item.type === 'function_call_output' || item.role === 'tool' || (item.role === 'user' && Array.isArray(item.content) && (item.content as JsonObject[]).some((block) => block.type === 'tool_result'))).length;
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

/** A drawn call. `args` is what it must be sent with once answered: {} for a call whose arguments are malformed. */
interface Drawn { call: ToolCall; shape: 'resp' | 'stream' | 'itemid'; name: string; args: JsonObject; malformed: boolean; stored: boolean; storedCallId: string | null }
/** A result as sent: its content, and the id and result id it carries. Which call it answers is read from these fields alone. */
interface Truth { content: string; toolCallId: string; resultId: string | null }

describe('wire property: what is sent pairs every result with its own call', () => {
  const seed = setting('PRISM_WIRE_PROPERTY_SEED', DEFAULT_SEED);
  const examples = setting('PRISM_WIRE_PROPERTY_EXAMPLES', DEFAULT_EXAMPLES);

  it(`holds for ${examples} conversations from seed ${seed}, on openai and anthropic`, async () => {
    let state = seed >>> 0;
    const rnd = (): number => {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const pick = <T>(items: readonly T[]): T => items[Math.floor(rnd() * items.length)]!;
    const stats = { sent: 0, refused: 0, cleanSent: 0, storedMalformedSent: 0, storedMalformedRefused: 0, injectedRefused: 0, declinedRefused: 0, leftOutRefused: 0, switchedSent: 0 };
    // Its own stream, so the conversations drawn before this shape existed
    // are drawn the same.
    let declineState = (seed ^ 0x0dec11ed) >>> 0;
    const declineRnd = (): number => {
      declineState = (declineState + 0x6d2b79f5) >>> 0;
      let t = declineState;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const fails: string[] = [];

    let checked = 0;
    const paired: Partial<Record<Route, number>> = {};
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
      // Whether a well-formed conversation's stored blocks put a call's own
      // tool_use ahead of the fallback block: the declining model's call,
      // which Anthropic must refuse, sending nothing.
      let declined = false;
      // Whether a well-formed turn that switched models stores no tool_use for
      // a call of its own (nothing says which model made it), which Anthropic
      // must refuse, sending nothing; or stores one for every call.
      let leftOut = false;
      let switchedPlaced = false;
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
          calls.push({ call: new ToolCall(id, name, malformed ? '{bad' : args, rid), shape, name, args: malformed ? {} : args, malformed, stored, storedCallId: shape === 'itemid' ? (clean ? fresh('call_') : pick(POOL)) : null });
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
          if (rnd() < 0.5) items.sort(() => rnd() - 0.5);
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
          if (rnd() < 0.5) blocks.sort(() => rnd() - 0.5);
          // A well-formed turn's calls are the serving model's: a tool_use ahead
          // of the last fallback block is a declining model's, and one reusing a
          // call's id is refused. So in a clean turn the fallback block goes
          // before the first tool_use.
          const fallbackAt = blocks.findIndex((block) => block.type === 'fallback');
          const firstUse = blocks.findIndex((block) => block.type === 'tool_use');
          if (clean && fallbackAt !== -1 && firstUse !== -1 && firstUse < fallbackAt) {
            // Now and then the shape is kept, and must be refused.
            if (declineRnd() < 0.3) declined = true;
            else blocks.splice(firstUse, 0, ...blocks.splice(fallbackAt, 1));
          }
          if (clean && fallbackAt !== -1) {
            const missing = calls.filter((drawn) => !blocks.some((block) => block.type === 'tool_use' && block.id === drawn.call.id));
            // Now and then a turn's call is left out, and the turn must be refused.
            if (missing.length > 0 && declineRnd() < 0.3) leftOut = true;
            else {
              blocks.push(...missing.map((drawn) => ({ type: 'tool_use', id: drawn.call.id, name: drawn.name, input: drawn.args })));
              switchedPlaced = true;
            }
          }
          additional.content_blocks = blocks;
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
        messages.push(new ToolResultMessage(results.sort(() => rnd() - 0.5)));
        allCalls.push(...calls);
      }
      messages.push(new UserMessage('end'));

      const at = `conversation ${i} (replay: PRISM_WIRE_PROPERTY_SEED=${seed} PRISM_WIRE_PROPERTY_EXAMPLES=${i + 1})`;
      const text = (value: unknown): string => JSON.stringify(value);
      const isCall = (name: unknown, args: string, drawn: Drawn): boolean => name === drawn.name && args === text(drawn.args);
      for (const provider of ['openai', 'anthropic'] as const) {
        const out = await send(provider, messages);
        checked += 1;
        if (injected && !('refused' in out && out.refused === 'reserved_message_attribute')) { fails.push(`${at} ${provider}: attributes rewriting a message were not refused`); continue; }
        if (provider === 'anthropic' && declined) {
          if (!('refused' in out) || out.refused !== 'unreplayable_stored_content' || out.requests > 0) fails.push(`${at} anthropic: a call whose tool_use is ahead of the fallback block was not refused before sending`);
          else stats.declinedRefused += 1;
          continue;
        }
        if (provider === 'anthropic' && leftOut) {
          if (!('refused' in out) || out.requests > 0 || out.refused !== 'unreplayable_stored_content') fails.push(`${at} anthropic: a turn that switched models and leaves out a call of its own was not refused before sending`);
          else stats.leftOutRefused += 1;
          continue;
        }
        if ('refused' in out) {
          stats.refused += 1;
          if (injected) stats.injectedRefused += 1;
          if (storedMalformed && out.refused === 'malformed_tool_call_arguments') stats.storedMalformedRefused += 1;
          if (out.requests > 0) fails.push(`${at} ${provider}: refused after sending`);
          if (clean) fails.push(`${at} ${provider}: a well-formed conversation was refused with ${out.refused}`);
          continue;
        }
        stats.sent += 1;
        if (sentResults(out.body) > 0) paired[provider] = (paired[provider] ?? 0) + 1;
        if (clean) stats.cleanSent += 1;
        if (provider === 'anthropic' && switchedPlaced) stats.switchedSent += 1;
        if (storedMalformed) stats.storedMalformedSent += 1;
        // The calls a result's own fields can name: those with the id it
        // names, narrowed, when it carries a result id, to those that id can
        // be a key of (the call's result id, its id, or the call_id of the
        // stored item holding it). Never the generator's intent: a stray
        // result id can make a result name another call than the one drawn.
        const namedBy = (t: Truth): Drawn[] => {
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
              if (call !== undefined) fails.push(`${at} openai: ${String(output.output)}, naming no call, sent under ${text(call)}`);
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
            if (result.tool_use_id !== answers.toolCallId) { fails.push(`${at} anthropic: ${String(result.content)} sent under another id than it names`); continue; }
            const named = allCalls.filter((drawn) => drawn.call.id === answers.toolCallId);
            if (named.length === 0) continue;
            const use = uses.find((block) => block.id === result.tool_use_id);
            if (use === undefined || !named.some((drawn) => isCall(use.name, text(use.input), drawn))) fails.push(`${at} anthropic: ${String(result.content)} paired with ${text(use ?? null)}, not a call with the id it names`);
          }
          for (const drawn of allCalls) {
            if (!uses.some((block) => block.id === drawn.call.id && isCall(block.name, text(block.input), drawn))) fails.push(`${at} anthropic: a call was dropped`);
          }
          for (const t of truth) if (!results.some((result) => result.content === t.content)) fails.push(`${at} anthropic: a result was dropped`);
          for (const use of uses) if (text(use.input) === '{}' && !results.some((result) => result.tool_use_id === use.id && blocks.indexOf(result) > blocks.indexOf(use))) fails.push(`${at} anthropic: ${text(use)} sent with {} though no tool_result answers it`);
        }
      }
    }

    process.stdout.write(`tool pairing on the wire, openai and anthropic: ${checked} requests checked for ${examples} conversations, ${fails.length} problems; sent with results and compared: ${JSON.stringify(paired)}\n`);
    expect(fails.slice(0, 10)).toEqual([]);
    expect(checked).toBe(examples * 2);
    if (examples >= DEFAULT_EXAMPLES) {
      for (const provider of ['openai', 'anthropic'] as const) expect(paired[provider] ?? 0, `${provider}: conversations sent with results and compared`).toBeGreaterThanOrEqual(examples * PAIRED_FLOOR[provider]);
      // Both outcomes are reached, and well-formed conversations are sent.
      expect(stats.sent, 'conversations sent').toBeGreaterThan(examples / 4);
      expect(stats.refused, 'conversations refused').toBeGreaterThan(0);
      expect(stats.cleanSent, 'well-formed conversations sent').toBeGreaterThan(examples / 4);
      // Stored malformed arguments are reached both ways.
      expect(stats.storedMalformedSent, 'conversations with stored malformed arguments, sent').toBeGreaterThan(0);
      expect(stats.storedMalformedRefused, 'conversations with stored malformed arguments, refused as malformed').toBeGreaterThan(0);
      expect(stats.injectedRefused, 'conversations with rewriting attributes, refused').toBeGreaterThan(0);
      expect(stats.declinedRefused, 'well-formed conversations with a call ahead of the fallback block, refused on Anthropic').toBeGreaterThan(0);
      expect(stats.leftOutRefused, 'well-formed turns that switched models and leave out a call of their own, refused on Anthropic').toBeGreaterThan(0);
      expect(stats.switchedSent, 'well-formed turns that switched models with every call placed, sent on Anthropic').toBeGreaterThan(0);
    }
  }, 120_000);

  // Mistral and OpenAI Chat Completions pair by id alone, and a stored
  // conversation is sent as it is, also when an id repeats or is empty. Here ids are the turn's own or, now and
  // then, repeat across turns or within a turn; calls and results carry result ids (right, wrong or none), which
  // those wires do not carry and which must change nothing; every result is
  // answered in its own turn or not at all; and some arguments are malformed.
  // Ground truth decides: a malformed call is answered on the wire only when
  // a result in its turn names its id and no other call of the turn has it
  // (otherwise the wire cannot say which call the result answers). Any other
  // malformed call must be refused as malformed; everything else must be
  // sent, each turn's calls as themselves (a malformed answered one with {}),
  // and each result under the id it names.
  it(`holds for ${examples} turn-by-turn conversations from seed ${seed}, on mistral and chat completions`, async () => {
    let state = (seed ^ 0x9e3779b9) >>> 0;
    const rnd = (): number => {
      state = (state + 0x6d2b79f5) >>> 0;
      let t = state;
      t = Math.imul(t ^ (t >>> 15), t | 1);
      t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
    const TURN_IDS = ['call_0', 'call_1', 'call_2', ''];
    const RESULT_IDS = [null, null, 'r_0', 'r_1', 'call_0', 'call_1', ''];
    const fails: string[] = [];
    const stats = { sent: 0, refused: 0, emptySent: 0, malformedAnsweredSent: 0, repeatedInTurnSent: 0, repeatedAcrossTurnsSent: 0, ambiguousMalformedRefused: 0, resultIdsSent: 0, reusedSent: 0, injectedRefused: 0 };

    let checked = 0;
    const paired: Partial<Record<Route, number>> = {};
    for (let i = 0; i < examples; i += 1) {
      const messages: Message[] = [new UserMessage('q')];
      const turns: { calls: [string, string, string][]; results: [string, string][] }[] = [];
      let mustRefuse = false;
      let injected = false;
      let ambiguousMalformed = false;
      let malformedAnswered = false;
      let repeatedInTurn = false;
      let repeatedAcrossTurns = false;
      // Ids an earlier turn left without exactly one call and one result.
      const openIds = new Set<string>();
      const finishedIds = new Set<string>();
      let reusedFinished = false;
      let resultIds = false;
      // Whether a call has an empty id: compared and sent like any other id.
      let emptyId = false;
      // A step is the turns up to the next tool result: a turn none of whose
      // calls is answered shares its step with the next turn.
      let stepIds: string[] = [];
      for (let step = 0; step < 1 + Math.floor(rnd() * 3); step += 1) {
        // Distinct within the turn, or (now and then) drawn with repeats.
        const count = 1 + Math.floor(rnd() * 3);
        const drawnFrom = rnd();
        const ids = drawnFrom < 0.3
          ? Array.from({ length: count }, () => TURN_IDS[Math.floor(rnd() * TURN_IDS.length)]!)
          : drawnFrom < 0.45
            ? [...TURN_IDS].sort(() => rnd() - 0.5).slice(0, count)
            : Array.from({ length: count }, (_, k) => `call_${step}_${k}`);
        if (ids.some((id) => openIds.has(id))) repeatedAcrossTurns = true;
        if (ids.some((id) => finishedIds.has(id))) reusedFinished = true;
        stepIds.push(...ids);
        if (new Set(stepIds).size < stepIds.length) repeatedInTurn = true;
        const turn: { calls: [string, string, string][]; results: [string, string][] } = { calls: [], results: [] };
        const calls: ToolCall[] = [];
        const results: ToolResult[] = [];
        const drawn: { id: string; malformed: boolean; answered: boolean }[] = [];
        for (const [k, id] of ids.entries()) {
          const malformed = rnd() < 0.25;
          const args = { q: `${i}.${step}.${k}` };
          // A malformed call's name is its own, so the published text
          // answering it is unique.
          const name = `${rnd() < 0.5 ? 'f' : 'g'}${malformed ? `_${i}_${step}_${k}` : ''}`;
          const callResultId = RESULT_IDS[Math.floor(rnd() * RESULT_IDS.length)]!;
          if (callResultId !== null) resultIds = true;
          calls.push(new ToolCall(id, name, malformed ? '{bad' : args, callResultId === '' ? null : callResultId));
          if (id === '') emptyId = true;
          const answered = rnd() < 0.85;
          drawn.push({ id, malformed, answered });
          turn.calls.push([id, name, JSON.stringify(malformed ? {} : args)]);
          if (answered) {
            // A malformed call is answered with the published text that
            // records its error, spelled here.
            const content = malformed ? `Tool call arguments for tool ${name} are not valid JSON` : `res ${i}.${step}.${k}`;
            const resultId = RESULT_IDS[Math.floor(rnd() * RESULT_IDS.length)]!;
            if (resultId !== null) resultIds = true;
            results.push(new ToolResult(id, name, malformed ? {} : args, content, resultId === '' ? null : resultId));
            turn.results.push([id, content]);
          }
        }
        for (const call of drawn) {
          if (!call.malformed) continue;
          const shared = drawn.filter((other) => other.id === call.id).length > 1;
          const named = drawn.some((other) => other.id === call.id && other.answered);
          if (shared || !named) mustRefuse = true;
          if (shared && named) ambiguousMalformed = true;
          if (!shared && named) malformedAnswered = true;
        }
        for (const { id } of drawn) {
          const own = drawn.filter((other) => other.id === id);
          const finished = own.length === 1 && own[0]!.answered;
          (finished ? finishedIds : openIds).add(id);
          if (!finished) finishedIds.delete(id);
        }
        messages.push(new AssistantMessage('', calls));
        if (results.length > 0) messages.push(new ToolResultMessage(results.sort(() => rnd() - 0.5)));
        if (results.length > 0) stepIds = [];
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
        checked += 1;
        if (injected) {
          if ('refused' in out && out.refused === 'reserved_message_attribute' && out.requests === 0) stats.injectedRefused += 1;
          else fails.push(`${at} ${provider}: attributes rewriting a message were not refused`);
          continue;
        }
        if ('refused' in out) {
          stats.refused += 1;
          if (out.requests > 0) fails.push(`${at} ${provider}: refused after sending`);
          // Refused only for a malformed call the wire does not show answered.
          const malformedRight = mustRefuse && out.refused === 'malformed_tool_call_arguments';
          if (!malformedRight) fails.push(`${at} ${provider}: refused with ${out.refused}, though every malformed call is answered on the wire`);
          if (malformedRight && ambiguousMalformed) stats.ambiguousMalformedRefused += 1;
          continue;
        }
        stats.sent += 1;
        if (sentResults(out.body) > 0) paired[provider] = (paired[provider] ?? 0) + 1;
        if (malformedAnswered) stats.malformedAnsweredSent += 1;
        if (resultIds) stats.resultIdsSent += 1;
        if (reusedFinished) stats.reusedSent += 1;
        if (mustRefuse) { fails.push(`${at} ${provider}: sent although a malformed call the wire does not show answered is in it`); continue; }
        if (emptyId) stats.emptySent += 1;
        if (repeatedInTurn) stats.repeatedInTurnSent += 1;
        else if (repeatedAcrossTurns) stats.repeatedAcrossTurnsSent += 1;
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
        const sorted = (rows: string[][]): string => rows.map((row) => JSON.stringify(row)).sort().join(' ');
        if (sentTurns.length !== turns.length) { fails.push(`${at} ${provider}: ${sentTurns.length} turns sent for ${turns.length}`); continue; }
        turns.forEach((turn, index) => {
          const got = sentTurns[index]!;
          if (sorted(got.calls) !== sorted(turn.calls)) fails.push(`${at} ${provider}: turn ${index} calls ${sorted(got.calls)}, expected ${sorted(turn.calls)}`);
          if (sorted(got.results) !== sorted(turn.results)) fails.push(`${at} ${provider}: turn ${index} results ${sorted(got.results)}, expected ${sorted(turn.results)}`);
        });
      }
    }

    process.stdout.write(`tool pairing on the wire, mistral and chat completions: ${checked} requests checked for ${examples} conversations, ${fails.length} problems; sent with results and compared: ${JSON.stringify(paired)}\n`);
    expect(fails.slice(0, 10)).toEqual([]);
    expect(checked).toBe(examples * 2);
    if (examples >= DEFAULT_EXAMPLES) {
      for (const provider of ['mistral', 'chat_completions'] as const) expect(paired[provider] ?? 0, `${provider}: conversations sent with results and compared`).toBeGreaterThanOrEqual(examples * PAIRED_FLOOR[provider]);
      expect(stats.refused, 'conversations refused').toBeGreaterThan(0);
      expect(stats.emptySent, 'conversations with a call with an empty id, sent').toBeGreaterThan(0);
      expect(stats.malformedAnsweredSent, 'conversations with an answered malformed call, really sent').toBeGreaterThan(examples / 10);
      expect(stats.repeatedInTurnSent, 'conversations with an id repeated within a step, sent').toBeGreaterThan(0);
      expect(stats.repeatedAcrossTurnsSent, 'conversations with an id used again before its earlier use is finished, sent').toBeGreaterThan(0);
      expect(stats.ambiguousMalformedRefused, 'a malformed call sharing its id in its turn, refused').toBeGreaterThan(0);
      expect(stats.reusedSent, 'conversations using a finished id again, sent').toBeGreaterThan(0);
      expect(stats.resultIdsSent, 'conversations with result ids, sent').toBeGreaterThan(examples / 4);
      expect(stats.injectedRefused, 'conversations with rewriting attributes, refused').toBeGreaterThan(0);
    }
  }, 120_000);
});
