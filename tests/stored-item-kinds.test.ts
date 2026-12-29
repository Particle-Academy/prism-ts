import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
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

// The one classification of stored provider content every Prism core and
// harness shares (tests/fixtures/stored-item-kinds.json, a byte-identical copy
// of the canonical file). Every kind's example and every vector is sent through
// the public API, and the assertions read only the refusal code, the request
// count and the bytes sent.

const FILE = new URL('./fixtures/stored-item-kinds.json', import.meta.url);
/** The sha256 of the canonical file; every copy must have these bytes. */
const CANONICAL_SHA256 = 'b9257808cf35d97fe549d9ba82c58bd8df22cea0d2baa98ced9a7aa11b52ea1c';
/** Earlier versions of the file, which a copy must no longer match. */
const SUPERSEDED_SHA256 = [
  'f25e752e4ce283c0d38fe2d0b4e44f1e45fd3ee488f780e3be0052778418cf60',
  'c729ac8f4df4fd48eecbace63155ca07b1718660746055e943760a2ecd7d2d40',
];

type Provider = 'anthropic' | 'openai_responses';
type Route = 'anthropic' | 'openai';
interface Kind { kind: string; class: string; when?: string; with?: JsonValue[]; example: JsonValue }
interface Vector { provider: Provider; item: JsonValue; expected: string }
interface Classification { classes: string[]; providers: Record<Provider, { kinds: Kind[] }>; vectors: Vector[] }

const bytes = readFileSync(FILE);
const classification = JSON.parse(bytes.toString('utf8')) as Classification;
const ROUTE: Record<Provider, Route> = { anthropic: 'anthropic', openai_responses: 'openai' };
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number; body: JsonObject | null; raw: string }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : `raw:${String(error)}`, requests: sent.length, body: null, raw: '' };
  }
  return { code: null, requests: sent.length, body: JSON.parse(String(sent[0]?.body)) as JsonObject, raw: String(sent[0]?.body) };
}

/** A turn storing `entries`, with the one tool call an entry may be (a tool_use or a function_call), answered. */
function conversation(provider: Provider, entries: JsonValue[]): Message[] {
  const own = entries.find((entry): entry is JsonObject => entry !== null && typeof entry === 'object' && !Array.isArray(entry) && (entry.type === 'tool_use' || entry.type === 'function_call'));
  const calls: ToolCall[] = [];
  if (provider === 'anthropic' && own?.type === 'tool_use') calls.push(new ToolCall(String(own.id), String(own.name), own.input as JsonObject));
  if (provider === 'openai_responses' && own?.type === 'function_call') calls.push(new ToolCall(String(own.id), String(own.name), JSON.parse(String(own.arguments)) as JsonObject, String(own.call_id)));
  const field = provider === 'anthropic' ? 'content_blocks' : 'output_items';
  return [
    new UserMessage('q'),
    new AssistantMessage('', calls, { [field]: entries }),
    ...(calls.length > 0 ? [new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, 'ok', call.resultId)))] : []),
    new UserMessage('e'),
  ];
}

/** What reached the wire as the stored turn's content. */
function storedOnWire(provider: Provider, body: JsonObject): JsonValue[] {
  if (provider === 'anthropic') {
    const assistant = (body.messages as JsonObject[]).find((message) => message.role === 'assistant');
    return Array.isArray(assistant?.content) ? assistant.content : [];
  }
  return (body.input as JsonObject[]).filter((item) => item.role !== 'user' && item.type !== 'function_call_output');
}

async function expectClass(provider: Provider, item: JsonValue, expected: string, alongside: JsonValue[] = []): Promise<void> {
  const outcome = await send(ROUTE[provider], conversation(provider, [...alongside, item]));
  if (['replayed', 'provider_run_replayed'].includes(expected)) {
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(storedOnWire(provider, outcome.body!)).toContainEqual(item);
    // Byte for byte: values are never folded or escaped differently.
    expect(outcome.raw).toContain(JSON.stringify(item));
  } else if (expected === 'provider_run_not_sent') {
    expect(outcome).toMatchObject({ code: null, requests: 1 });
    expect(JSON.stringify(outcome.body)).not.toContain(JSON.stringify((item as JsonObject).type));
  } else {
    expect(outcome).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  }
}

describe('the shared stored-item classification', () => {
  it('this copy has the canonical bytes', () => {
    expect(createHash('sha256').update(bytes).digest('hex')).toBe(CANONICAL_SHA256);
  });

  it('this copy is no superseded version', () => {
    expect(SUPERSEDED_SHA256).not.toContain(createHash('sha256').update(bytes).digest('hex'));
  });

  it('names only its own classes', () => {
    for (const provider of Object.values(classification.providers)) for (const kind of provider.kinds) expect(classification.classes).toContain(kind.class);
    for (const vector of classification.vectors) expect(classification.classes).toContain(vector.expected);
  });

  for (const provider of ['anthropic', 'openai_responses'] as const) {
    it.each(classification.providers[provider].kinds.map((kind) => [`${kind.kind}${kind.when === undefined ? '' : ` (${kind.when})`}`, kind] as const))(`${provider}: %s is handled as its class`, async (_label, kind) => {
      await expectClass(provider, kind.example, kind.class, kind.with ?? []);
    });
  }

  it.each(classification.vectors.map((vector, index) => [index, vector.provider, JSON.stringify(vector.item), vector] as const))('vector %i (%s) %s is handled as its expected class', async (_index, _provider, _item, vector) => {
    await expectClass(vector.provider, vector.item, vector.expected);
  });
});
