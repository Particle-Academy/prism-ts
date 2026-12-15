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
// The oracle here never re-derives the mapper's pairing rule. It knows only
// what the conversation means (which call each result answers: the call whose
// id it names, by name and arguments) and reads the request that was SENT.
//
// OpenAI Responses:
//   - no two function_calls, and no two outputs, share a call_id;
//   - each output is sent under a function_call with the same name and
//     arguments as the call its result answers, and a result answering no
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
// sent with {}.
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
// CI runs a fixed range. PRISM_WIRE_PROPERTY_SEED sets the seed and
// PRISM_WIRE_PROPERTY_EXAMPLES how many conversations, for fresh runs.

const DEFAULT_SEED = 99;
const DEFAULT_EXAMPLES = 4000;

function setting(name: string, fallback: number): number {
  const raw = process.env[name];
  if (raw === undefined || raw === '') return fallback;
  if (!/^[0-9]+$/.test(raw)) throw new Error(`${name} must be a whole number, got '${raw}'`);
  return Number(raw);
}

const OPENAI_BODY = { id: 'r', model: 'gpt-5', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const ANTHROPIC_BODY = { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

type Outcome = { refused: string; requests: number } | { body: JsonObject };

async function send(provider: 'openai' | 'anthropic', messages: Message[]): Promise<Outcome> {
  const sent: HttpRequest[] = [];
  const body = (provider === 'openai' ? OPENAI_BODY : ANTHROPIC_BODY) as JsonObject;
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
  };
  try {
    await Prism.text().using(provider, provider === 'openai' ? 'gpt-5' : 'claude-sonnet-5-5', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    if (error instanceof PrismError) return { refused: error.code, requests: sent.length };
    throw error;
  }
  return { body: JSON.parse(String(sent[0]?.body)) as JsonObject };
}

const POOL = ['a', 'b', 'c', '', 'call_a', 'call_b', 'fc_a', 'fc_b'];

/** A drawn call. `args` is what it must be sent with once answered: {} for a call whose arguments are malformed. */
interface Drawn { call: ToolCall; shape: 'resp' | 'stream' | 'itemid'; name: string; args: JsonObject; malformed: boolean; stored: boolean; storedCallId: string | null }
/** A result as the conversation means it: its content, the id it names, and the call it answers (null for none). */
interface Truth { content: string; toolCallId: string; call: Drawn | null }

describe('G-416 wire property: what is sent pairs every result with its own call', () => {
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
    const stats = { sent: 0, refused: 0, cleanSent: 0 };
    const fails: string[] = [];

    for (let i = 0; i < examples; i += 1) {
      const clean = rnd() < 0.4; // well formed: must be sent
      let uid = 0;
      const fresh = (prefix: string): string => `${prefix}${i}_${uid++}`;
      const messages: Message[] = [];
      const truth: Truth[] = [];
      const allCalls: Drawn[] = [];
      for (let step = 0; step < 1 + Math.floor(rnd() * 2); step += 1) {
        messages.push(new UserMessage(`q${step}`));
        const n = 1 + Math.floor(rnd() * 3);
        const calls: Drawn[] = [];
        for (let k = 0; k < n; k += 1) {
          const shape = pick(['resp', 'stream', 'itemid'] as const);
          const id = clean ? fresh(shape === 'resp' ? 'fc_' : 'call_') : pick(POOL);
          const rid = shape === 'resp' ? (clean ? fresh('call_') : pick([...POOL, null])) : null;
          const args = rnd() < 0.2 && calls.length > 0 ? calls[0]!.args : { q: `${step}.${k}.${Math.floor(rnd() * 3)}` };
          const name = rnd() < 0.2 && calls.length > 0 ? calls[0]!.name : pick(['f', 'g']);
          // Now and then, arguments that cannot be parsed: such a call is sent
          // with {} once answered, and must be refused while unanswered.
          const malformed = !clean && rnd() < 0.15;
          const stored = rnd() < 0.5 && !malformed;
          calls.push({ call: new ToolCall(id, name, malformed ? '{bad' : args, rid), shape, name, args: malformed ? {} : args, malformed, stored, storedCallId: shape === 'itemid' ? (clean ? fresh('call_') : pick(POOL)) : null });
        }
        const items: JsonObject[] = [];
        if (rnd() < 0.6) {
          if (rnd() < 0.5) items.push({ type: 'reasoning', id: `rs${step}`, summary: [] });
          items.push({ type: 'message', role: 'assistant', content: [{ type: 'output_text', text: 't' }] });
          for (const drawn of calls) {
            if (!drawn.stored) continue;
            const text = JSON.stringify(drawn.args);
            if (drawn.shape === 'resp') items.push({ type: 'function_call', id: drawn.call.id, call_id: drawn.call.resultId, name: drawn.name, arguments: text });
            else if (drawn.shape === 'stream') items.push({ type: 'function_call', id: clean ? fresh('fc_') : pick(POOL), call_id: drawn.call.id, name: drawn.name, arguments: text });
            else items.push({ type: 'function_call', id: drawn.call.id, call_id: drawn.storedCallId, name: drawn.name, arguments: text });
          }
          if (!clean && rnd() < 0.3) {
            const target = pick(calls);
            items.push({ type: 'function_call', id: pick(POOL), call_id: pick([...POOL, target.call.resultId ?? target.call.id]), name: target.name, arguments: '{"d":1}' });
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
          for (const drawn of calls) if (rnd() < 0.5 && !drawn.malformed) blocks.push({ type: 'tool_use', id: drawn.call.id, name: drawn.name, input: drawn.args });
          if (!clean && rnd() < 0.5) {
            // A decoy: a call's id with other input or another name, or a
            // call's name and input under another id.
            const target = pick(calls);
            const kind = pick(['input', 'name', 'id'] as const);
            blocks.push(kind === 'input'
              ? { type: 'tool_use', id: target.call.id, name: target.name, input: { d: 1 } }
              : kind === 'name'
                ? { type: 'tool_use', id: target.call.id, name: 'other', input: target.args }
                : { type: 'tool_use', id: pick([...POOL, fresh('toolu_')]), name: target.name, input: target.args });
          }
          if (rnd() < 0.25) blocks.splice(Math.floor(rnd() * (blocks.length + 1)), 0, { type: 'fallback' });
          if (rnd() < 0.5) blocks.sort(() => rnd() - 0.5);
          additional.content_blocks = blocks;
        }
        messages.push(new AssistantMessage('t', calls.map((drawn) => drawn.call), additional));
        const results = calls.flatMap((drawn, k) => {
          // Now and then, a call no result answers.
          if (!clean && rnd() < 0.15) return [];
          const content = `res ${i}.${step}.${k}`;
          truth.push({ content, toolCallId: drawn.call.id, call: drawn });
          let rid: string | null;
          if (drawn.shape === 'resp') rid = rnd() < 0.7 ? drawn.call.resultId : null;
          else if (drawn.shape === 'itemid' && drawn.stored && items.length > 0) rid = rnd() < 0.5 ? drawn.storedCallId : null;
          else rid = null;
          if (!clean && rnd() < 0.15) rid = pick([...POOL, null]);
          return [new ToolResult(drawn.call.id, drawn.name, drawn.args, content, rid)];
        });
        if (!clean && rnd() < 0.25) {
          // A stray result: naming no call, or naming another call (which it
          // then answers, beside that call's own result).
          const content = `stray ${i}.${step}`;
          const target = rnd() < 0.5 ? pick(calls) : null;
          const toolCallId = target === null ? fresh('ghost_') : target.call.id;
          truth.push({ content, toolCallId, call: target });
          results.push(new ToolResult(toolCallId, target?.name ?? 'f', target?.args ?? {}, content, pick([...POOL, null, fresh('gr_')])));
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
        if ('refused' in out) {
          stats.refused += 1;
          if (out.requests > 0) fails.push(`${at} ${provider}: refused after sending`);
          if (clean) fails.push(`${at} ${provider}: a well-formed conversation was refused with ${out.refused}`);
          continue;
        }
        stats.sent += 1;
        if (clean) stats.cleanSent += 1;
        // Ground truth: a malformed call no result answers cannot be sent at
        // all; sending the request means it went out with made-up arguments.
        const unansweredMalformed = allCalls.filter((drawn) => drawn.malformed && !truth.some((t) => t.call === drawn));
        if (unansweredMalformed.length > 0) fails.push(`${at} ${provider}: sent although a malformed call no result answers is in it`);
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
            if (answers.call === null) {
              if (call !== undefined) fails.push(`${at} openai: ${String(output.output)}, answering no call, sent under ${text(call)}`);
              continue;
            }
            if (call === undefined) { fails.push(`${at} openai: ${String(output.output)} sent under no function_call`); continue; }
            if (!isCall(call.name, argsOf(call), answers.call)) fails.push(`${at} openai: ${String(output.output)} paired with a DIFFERENT call ${text(call)}`);
          }
          for (const drawn of allCalls) if (!unansweredMalformed.includes(drawn) && !calls.some((item) => isCall(item.name, argsOf(item), drawn))) fails.push(`${at} openai: a call was dropped`);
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
            if (unansweredMalformed.includes(drawn)) continue;
            if (!uses.some((block) => block.id === drawn.call.id && isCall(block.name, text(block.input), drawn))) fails.push(`${at} anthropic: a call was dropped`);
          }
          for (const t of truth) if (!results.some((result) => result.content === t.content)) fails.push(`${at} anthropic: a result was dropped`);
        }
      }
    }

    expect(fails.slice(0, 10)).toEqual([]);
    if (examples >= DEFAULT_EXAMPLES) {
      // Both outcomes are reached, and well-formed conversations are sent.
      expect(stats.sent, 'conversations sent').toBeGreaterThan(examples / 4);
      expect(stats.refused, 'conversations refused').toBeGreaterThan(0);
      expect(stats.cleanSent, 'well-formed conversations sent').toBeGreaterThan(examples / 4);
    }
  }, 120_000);
});
