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

// G-416 wire property: a second, independent check of tool-call pairing.
//
// The oracle here never re-derives the mapper's pairing rule. It knows only
// what the conversation means (which result answers which call: the call's
// name and arguments) and reads the request that was SENT:
//
//   - no two function_calls, and no two outputs, share a call_id on the wire;
//   - each output is sent under a function_call with the same name and
//     arguments as the call its result answers;
//   - no call and no result is dropped;
//   - a well-formed conversation (fresh, distinct ids; result ids that agree
//     with their calls) is never refused.
//
// A refusal of an ill-formed conversation is always acceptable; what is
// sent must be right. Conversations are drawn from one seeded generator
// (mulberry32), in the shapes OpenAI Responses and the stream store calls in,
// with ids from a small colliding pool, decoy stored items and stray result
// ids. Adopted from the 0111cb5 audit's fuzz, which found two calls sharing an
// id swapping their outputs (seed 99, conversation 3365).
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

interface Drawn { call: ToolCall; shape: 'resp' | 'stream' | 'itemid'; name: string; args: JsonObject; stored: boolean; storedCallId: string | null }
interface Truth { content: string; name: string; args: string }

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
          calls.push({ call: new ToolCall(id, name, args, rid), shape, name, args, stored: rnd() < 0.5, storedCallId: shape === 'itemid' ? (clean ? fresh('call_') : pick(POOL)) : null });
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
        messages.push(new AssistantMessage('t', calls.map((drawn) => drawn.call), items.length > 0 ? { output_items: items } : {}));
        const results = calls.map((drawn, k) => {
          const content = `res ${i}.${step}.${k}`;
          truth.push({ content, name: drawn.name, args: JSON.stringify(drawn.args) });
          let rid: string | null;
          if (drawn.shape === 'resp') rid = rnd() < 0.7 ? drawn.call.resultId : null;
          else if (drawn.shape === 'itemid' && drawn.stored && items.length > 0) rid = rnd() < 0.5 ? drawn.storedCallId : null;
          else rid = null;
          if (!clean && rnd() < 0.15) rid = pick([...POOL, null]);
          return new ToolResult(drawn.call.id, drawn.name, drawn.args, content, rid);
        });
        messages.push(new ToolResultMessage(results.sort(() => rnd() - 0.5)));
        allCalls.push(...calls);
      }
      messages.push(new UserMessage('end'));

      const at = `conversation ${i} (replay: PRISM_WIRE_PROPERTY_SEED=${seed} PRISM_WIRE_PROPERTY_EXAMPLES=${i + 1})`;
      const sameCall = (name: unknown, args: string, truthOf: { name: string; args: string }): boolean => name === truthOf.name && args === truthOf.args;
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
        if (provider === 'openai') {
          const input = out.body.input as JsonObject[];
          const calls = input.filter((item) => item.type === 'function_call');
          const outputs = input.filter((item) => item.type === 'function_call_output');
          const callIds = calls.map((item) => item.call_id);
          if (new Set(callIds).size !== callIds.length) fails.push(`${at} openai: two function_calls sent under one call_id`);
          const outputIds = outputs.map((item) => item.call_id);
          if (new Set(outputIds).size !== outputIds.length) fails.push(`${at} openai: two outputs sent under one call_id`);
          for (const output of outputs) {
            const answers = truth.find((t) => t.content === output.output);
            const call = calls.find((item) => item.call_id === output.call_id);
            if (answers === undefined) { fails.push(`${at} openai: an output no result produced`); continue; }
            if (call === undefined) { fails.push(`${at} openai: ${String(output.output)} sent under no function_call`); continue; }
            if (!sameCall(call.name, JSON.stringify(JSON.parse(String(call.arguments))), answers)) fails.push(`${at} openai: ${String(output.output)} paired with a DIFFERENT call ${JSON.stringify(call)}`);
          }
          for (const drawn of allCalls) {
            if (!calls.some((item) => sameCall(item.name, JSON.stringify(JSON.parse(String(item.arguments))), { name: drawn.name, args: JSON.stringify(drawn.args) }))) fails.push(`${at} openai: a call was dropped`);
          }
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
            const use = uses.find((block) => block.id === result.tool_use_id);
            if (answers === undefined || use === undefined || !sameCall(use.name, JSON.stringify(use.input), answers)) fails.push(`${at} anthropic: ${String(result.content)} paired with the wrong call`);
          }
          for (const drawn of allCalls) {
            if (!uses.some((block) => sameCall(block.name, JSON.stringify(block.input), { name: drawn.name, args: JSON.stringify(drawn.args) }))) fails.push(`${at} anthropic: a call was dropped`);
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
