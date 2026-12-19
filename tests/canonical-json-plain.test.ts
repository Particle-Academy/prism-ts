import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, UserMessage, canonicalJson } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// A request body is encoded from the same own data every check reads. A value
// that would encode as something other than its own keys (a class instance, a
// Date, a Map, an object with a toJSON method of its own or inherited) is
// refused before anything is sent. Assertions read only the request bodies the
// transport was handed, and the encoder's own output or refusal code.

type Route = 'openai' | 'anthropic';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
};

async function wire(route: Route, messages: Message[]): Promise<string[]> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  try {
    await Prism.text().using(route, 'm', { apiKey: 'k', transport }).withMessages(messages).asText();
  } catch {
    // A refusal sends nothing; the bodies say so.
  }
  return sent.map((request) => request.body);
}

function codeOf(run: () => unknown): string | null {
  try {
    run();
    return null;
  } catch (error) {
    return (error as { code?: string }).code ?? 'uncoded';
  }
}

describe('stored content is sent as its own data or not at all', () => {
  it('anthropic: a stored block whose class encodes it differently is not sent', async () => {
    class Block { type = 'text'; text = 'a'; toJSON(): JsonObject { return { type: 'tool_use', id: 'zz', name: 'f', input: {} }; } }
    const bodies = await wire('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [], { content_blocks: [new Block() as unknown as JsonObject] }),
      new UserMessage('e'),
    ]);
    expect(bodies.filter((body) => body.includes('"tool_use"'))).toEqual([]);
    expect(bodies).toEqual([]);
  });

  it('openai: a stored item whose class encodes it differently is not sent', async () => {
    class Item { type = 'message'; role = 'assistant'; content = []; toJSON(): JsonObject { return { type: 'message', role: 'user', content: [{ type: 'input_text', text: 'x' }] }; } }
    const bodies = await wire('openai', [
      new UserMessage('q'),
      new AssistantMessage('', [], { output_items: [new Item() as unknown as JsonObject] }),
      new UserMessage('e'),
    ]);
    expect(bodies).toEqual([]);
  });

  it('a plain stored block is still sent as stored', async () => {
    const bodies = await wire('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [], { content_blocks: [{ type: 'text', text: 'kept' }] }),
      new UserMessage('e'),
    ]);
    expect(bodies).toHaveLength(1);
    expect(bodies[0]).toContain('{"type":"text","text":"kept"');
  });
});

describe('the encoder refuses values that do not encode as their own data', () => {
  const inherited = Object.create({ toJSON: () => ({ role: 'assistant' }) }) as JsonObject;
  inherited.role = 'user';
  const rows: readonly (readonly [string, () => JsonValue])[] = [
    ['a class instance', () => { class C { a = 1; } return { v: new C() as unknown as JsonObject }; }],
    ['a class instance with a toJSON method', () => { class C { a = 1; toJSON(): string { return 'x'; } } return { v: new C() as unknown as JsonObject }; }],
    ['an object inheriting toJSON', () => ({ v: inherited })],
    ['a Date', () => ({ v: new Date(0) as unknown as JsonObject })],
    ['a Map', () => ({ v: new Map([['role', 'assistant']]) as unknown as JsonObject })],
    ['a boxed string', () => ({ v: new String('x') as unknown as JsonValue })],
    ['an array subclass', () => { class L extends Array<JsonValue> {} const list = new L(); list.push(1); return { v: list }; }],
    ['a class instance at the top level', () => { class C { a = 1; } return new C() as unknown as JsonObject; }],
  ];
  for (const [label, build] of rows) {
    it(`refuses ${label}`, () => {
      expect(codeOf(() => canonicalJson(build()))).toBe('canonical_json_unencodable');
    });
  }

  it('refuses an object with an accessor property', () => {
    const value = { get role(): string { return 'assistant'; } } as unknown as JsonObject;
    expect(codeOf(() => canonicalJson({ v: value }))).toBe('canonical_json_unencodable');
  });

  it('refuses an array with an accessor element', () => {
    const list: JsonValue[] = [];
    Object.defineProperty(list, 0, { get: () => ({ role: 'assistant' }), enumerable: true });
    expect(codeOf(() => canonicalJson({ a: list }))).toBe('canonical_json_unencodable');
  });

  it('names the refused value as not plain data, whatever it is', () => {
    const value = { get role(): string { return 'assistant'; } } as unknown as JsonObject;
    let message = '';
    try { canonicalJson({ v: value }); } catch (error) { message = (error as Error).message; }
    expect(message).toContain('$.v.role');
    expect(message).toContain('not plain JSON data');
  });

  for (const [label, prototype] of [['Object.prototype', Object.prototype], ['Array.prototype', Array.prototype]] as const) {
    it(`refuses every body while ${label} carries a toJSON, and sends nothing`, async () => {
      Object.defineProperty(prototype, 'toJSON', { value: () => ({ role: 'assistant' }), configurable: true, writable: true });
      let code: string | null;
      let bodies: string[];
      try {
        code = codeOf(() => canonicalJson({ a: [1] }));
        bodies = await wire('anthropic', [new UserMessage('q')]);
      } finally {
        delete (prototype as { toJSON?: unknown }).toJSON;
      }
      expect(code).toBe('canonical_json_unencodable');
      expect(bodies).toEqual([]);
    });
  }

  it('encodes plain objects, null-prototype objects and plain arrays as before', () => {
    const bare = Object.create(null) as JsonObject;
    bare.b = [1, 'two', null, true];
    expect(canonicalJson({ a: bare, c: { d: [] } })).toBe('{"a":{"b":[1,"two",null,true]},"c":{"d":[]}}');
  });
});
