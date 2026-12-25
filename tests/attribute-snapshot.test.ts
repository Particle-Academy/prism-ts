import { describe, expect, it } from 'vitest';
import { Prism, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';

// A user message's additional attributes are read once per request: the
// reserved-key check and the request body use that one copy. Every assertion
// here reads only the request bodies the transport was handed.

type Route = 'openai' | 'anthropic' | 'mistral' | 'chat_completions';
const ROUTES: readonly Route[] = ['openai', 'anthropic', 'mistral', 'chat_completions'];
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'c1', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
  chat_completions: { id: 'c1', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

/** The request bodies the transport was handed. */
async function wire(route: Route, messages: Message[]): Promise<JsonObject[]> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  const pending = route === 'chat_completions'
    ? Prism.text().using('openai', 'm', { apiKey: 'sk-test', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : Prism.text().using(route, 'm', { apiKey: 'k', transport });
  try {
    await pending.withMessages(messages).asText();
  } catch {
    // A refusal sends nothing; the bodies below say so.
  }
  return sent.map((request) => JSON.parse(request.body) as JsonObject);
}

/** The conversation items of a request body. */
const items = (body: JsonObject): JsonObject[] => (Array.isArray(body.messages) ? body.messages : body.input) as JsonObject[];

/** Whether every request sent carries the one user turn as a user turn, and nothing else. */
const sentAsUserTurn = (bodies: JsonObject[]): boolean => bodies.length === 1
  && items(bodies[0]!).length === 1
  && items(bodies[0]!)[0]!.role === 'user'
  && !Object.keys(items(bodies[0]!)[0]!).some((key) => ['tool_calls', 'tool_call_id', 'type', 'call_id', 'output'].includes(key));

/** Whether no request sent carries anything but the one user turn (a refusal sends nothing). */
const neverSentOtherwise = (bodies: JsonObject[]): boolean => bodies.length === 0 || sentAsUserTurn(bodies);

/** Attributes that read as `{}` the first time and set `role` every time after. */
function shifting(): () => JsonObject {
  let reads = 0;
  return () => (reads++ === 0 ? {} : { role: 'assistant', tool_calls: [{ id: 'x', type: 'function', function: { name: 'f', arguments: '{}' } }] });
}

/** An object whose keys are listed as none the first time and as `role` every time after. */
function shiftingKeys(): JsonObject {
  let lists = 0;
  return new Proxy({ role: 'assistant' } as JsonObject, {
    ownKeys: (target) => (lists++ === 0 ? [] : Reflect.ownKeys(target)),
  });
}

/** Replaces `additionalAttributes` on `message` where the message allows it. */
function replace(message: object, descriptor: PropertyDescriptor): void {
  try {
    Object.defineProperty(message, 'additionalAttributes', { ...descriptor, configurable: true, enumerable: true });
  } catch {
    // A message that keeps its attributes fixed sends what it was built with.
  }
}

describe('a user message keeps the attributes it was built with', () => {
  it('holds them as a frozen copy on a property that cannot be replaced', () => {
    const message = new UserMessage('q', [], { name: 'n' });
    expect(Object.isFrozen(message.additionalAttributes)).toBe(true);
    expect(() => { (message as unknown as { additionalAttributes: JsonObject }).additionalAttributes = { role: 'assistant' }; }).toThrow(TypeError);
    expect(() => Object.defineProperty(message, 'additionalAttributes', { value: { role: 'assistant' } })).toThrow(TypeError);
  });

  for (const route of ROUTES) {
    it(`${route}: changing the object it was built from changes nothing sent`, async () => {
      const source: JsonObject = { name: 'n' };
      const message = new UserMessage('q', [], source);
      source.role = 'assistant';
      source.tool_calls = [];
      const bodies = await wire(route, [message]);
      expect(sentAsUserTurn(bodies)).toBe(true);
      if (route !== 'chat_completions') expect(items(bodies[0]!)[0]!.name).toBe('n');
    });
  }
});

describe('the attributes checked are the attributes sent', () => {
  for (const route of ROUTES) {
    it(`${route}: attributes replaced by a getter after construction go out as checked`, async () => {
      const message = new UserMessage('q');
      replace(message, { get: shifting() });
      expect(sentAsUserTurn(await wire(route, [message]))).toBe(true);
    });

    it(`${route}: attributes replaced by an object whose keys change between reads go out as checked`, async () => {
      const message = new UserMessage('q');
      replace(message, { value: shiftingKeys(), writable: true });
      expect(sentAsUserTurn(await wire(route, [message]))).toBe(true);
    });

    it(`${route}: attributes mutated after they are first read go out as checked`, async () => {
      const message = new UserMessage('q');
      const attributes: JsonObject = {};
      let reads = 0;
      replace(message, {
        get: () => {
          if (reads++ > 0) attributes.role = 'assistant';
          return attributes;
        },
      });
      expect(sentAsUserTurn(await wire(route, [message]))).toBe(true);
    });

    it(`${route}: a message built over a user message with a getter of its own goes out as checked`, async () => {
      const message = Object.create(new UserMessage('q'), { additionalAttributes: { get: shifting(), enumerable: true } }) as UserMessage;
      expect(neverSentOtherwise(await wire(route, [message]))).toBe(true);
    });

    it(`${route}: a message that forwards to a user message but answers its attributes itself goes out as checked`, async () => {
      const real = new UserMessage('q');
      const attributes = shifting();
      const message = new Proxy({}, {
        get: (_target, key) => {
          if (key === 'additionalAttributes') return attributes();
          const value: unknown = Reflect.get(real, key, real);
          return typeof value === 'function' ? (value as (...args: unknown[]) => unknown).bind(real) : value;
        },
        has: (_target, key) => key in real,
        getPrototypeOf: () => UserMessage.prototype,
      }) as UserMessage;
      expect(sentAsUserTurn(await wire(route, [message]))).toBe(true);
    });

    it(`${route}: the attributes a message was built with are still sent`, async () => {
      const bodies = await wire(route, [new UserMessage('q', [], { name: 'n' })]);
      expect(bodies).toHaveLength(1);
      if (route !== 'chat_completions') expect(items(bodies[0]!)[0]).toMatchObject({ role: 'user', name: 'n' });
    });
  }
});
