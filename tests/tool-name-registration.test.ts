import { describe, expect, it } from 'vitest';
import { BatchRequestItem, ObjectSchema, Prism, PrismError, resolveProvider, StringSchema, TextRequest, Tool, UserMessage } from '../src/index.js';
import type { HttpBinaryTransport, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject } from '../src/index.js';

// A tool cannot be registered with an empty or invisible name: as()
// refuses a name that is not a string, is empty, or is made only of invisible
// codepoints, with invalid_tool_name. A name with a visible
// character is kept exactly as given and sent exactly as given; U+180E is
// visible.
//
// The invisible codepoints are listed here literally, not read from the code
// under test. Assertions read only what as() throws and the bytes sent.

const INVISIBLE = [
  0x0000, 0x0009, 0x000a, 0x000b, 0x000c, 0x000d, 0x0020, 0x0085, 0x00a0, 0x1680,
  0x2000, 0x2001, 0x2002, 0x2003, 0x2004, 0x2005, 0x2006, 0x2007, 0x2008, 0x2009, 0x200a,
  0x200b, 0x200c, 0x200d, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff,
];
const hex = (codepoint: number): string => `U+${codepoint.toString(16).toUpperCase().padStart(4, '0')}`;

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];

function reply(route: Route): JsonObject {
  if (route === 'anthropic') return { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  if (route === 'responses') return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
  return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
}

/** The tool names the request sends, as the wire carries them. */
async function sentToolNames(route: Route, tool: Tool): Promise<unknown[]> {
  let body: JsonObject = {};
  const transport: HttpTransport = (request: HttpRequest) => { body = JSON.parse(String(request.body)) as JsonObject; const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
  const [provider, options] = route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
  await Prism.text().using(provider, 'm', options).withPrompt('q').withTools([tool]).asText();
  return (body.tools as JsonObject[]).map((entry) => (isObject(entry.function) ? entry.function.name : entry.name));
}

const isObject = (value: unknown): value is JsonObject => typeof value === 'object' && value !== null && !Array.isArray(value);
const tool = (name: string): Tool => new Tool().as(name).for('Look it up').withStringParameter('q', 'Query');

/** The refusal code a call throws; anything that is not a PrismError is reported by its kind. */
function refusal(call: () => unknown): string | null {
  try {
    call();
    return null;
  } catch (error) {
    return error instanceof PrismError ? error.code : `not a PrismError: ${String(error)}`;
  }
}

describe('a tool name', () => {
  it('that is empty is refused with invalid_tool_name', () => {
    expect(refusal(() => new Tool().as(''))).toBe('invalid_tool_name');
  });

  it.each(INVISIBLE)('made only of %s is refused', (codepoint) => {
    expect(refusal(() => new Tool().as(String.fromCodePoint(codepoint))), hex(codepoint)).toBe('invalid_tool_name');
  });

  it('made only of several invisible codepoints is refused', () => {
    expect(refusal(() => new Tool().as(' ​﻿'))).toBe('invalid_tool_name');
  });

  it('that is not a string is refused', () => {
    expect(refusal(() => new Tool().as(5 as unknown as string))).toBe('invalid_tool_name');
    expect(refusal(() => new Tool().as(undefined as unknown as string))).toBe('invalid_tool_name');
  });

  it.each(ROUTES)('control, %s: a visible name padded with invisible codepoints, and one of U+180E, are sent exactly as given', async (route) => {
    expect(await sentToolNames(route, tool(' lookup​'))).toEqual([' lookup​']);
    expect(await sentToolNames(route, tool('᠎'))).toEqual(['᠎']);
  });

  it('control: a padded name is kept as given, not trimmed', () => {
    expect(tool(' lookup​').name()).toBe(' lookup​');
  });
});

describe.each(ROUTES)('%s: registering a tool that names no tool', (route) => {
  // A Tool never given a name names no tool. Registering it is refused with
  // invalid_tool_name, whether at withTools() or before the request is sent,
  // and nothing is sent.
  it('is refused with invalid_tool_name, and nothing is sent', async () => {
    let requests = 0;
    const transport: HttpTransport = () => { requests += 1; const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
    const [provider, options] = route === 'chat'
      ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
      : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
    let code: string | null = null;
    try {
      await Prism.text().using(provider, 'm', options).withPrompt('q').withTools([new Tool().for('Look it up').withStringParameter('q', 'Query')]).asText();
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      code = error.code;
    }
    expect({ code, requests }).toEqual({ code: 'invalid_tool_name', requests: 0 });
  });
});

describe.each(ROUTES)('%s: a request whose tool names no tool when its body is built', (route) => {
  // Registration is not the only way in: a request built directly with its
  // tools, or a tool whose name stops naming a tool after it was registered,
  // reaches the request body. The body is refused there with
  // invalid_tool_name, and nothing is sent.
  const target = (transport: HttpTransport): [string, Record<string, unknown>] => (route === 'chat'
    ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
    : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }]);
  const counting = (): { transport: HttpTransport; requests: () => number } => {
    let requests = 0;
    return { transport: () => { requests += 1; const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); }, requests: () => requests };
  };
  const codeOf = async (run: () => Promise<unknown>): Promise<string | null> => {
    try {
      await run();
      return null;
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      return error.code;
    }
  };

  it('a request built directly with an unnamed tool is refused, and nothing is sent', async () => {
    const { transport, requests } = counting();
    const [key, config] = target(transport);
    const request = new TextRequest({ model: 'm', messages: [new UserMessage('q')], tools: [new Tool().for('Look it up').withStringParameter('q', 'Query')] });
    expect({ code: await codeOf(() => resolveProvider(key, config).text(request)), requests: requests() }).toEqual({ code: 'invalid_tool_name', requests: 0 });
  });

  it('a tool whose name stops naming a tool after it was registered is refused, and nothing is sent', async () => {
    let reads = 0;
    class Fading extends Tool {
      override name(): string {
        reads += 1;
        return reads <= 1 ? 'lookup' : '\u200b';
      }
    }
    const { transport, requests } = counting();
    const [provider, options] = target(transport);
    const pending = Prism.text().using(provider, 'm', options).withPrompt('q').withTools([new Fading().as('lookup').for('Look it up').withStringParameter('q', 'Query')]);
    expect({ code: await codeOf(() => pending.asText()), requests: requests() }).toEqual({ code: 'invalid_tool_name', requests: 0 });
  });
});

describe.each(ROUTES)('%s: every way a request is sent refuses a tool that names no tool', (route) => {
  // The tool is named when registered and names no tool afterwards, so only a
  // check made when the body is built can see it.
  const fading = (): Tool => {
    let reads = 0;
    class Fading extends Tool {
      override name(): string {
        reads += 1;
        return reads <= 1 ? 'lookup' : '';
      }
    }
    return new Fading().as('lookup').for('Look it up').withStringParameter('q', 'Query');
  };
  const run = async (send: (provider: string, options: Record<string, unknown>) => Promise<unknown>): Promise<{ code: string | null; requests: number; tools?: unknown }> => {
    let requests = 0;
    let body: JsonObject = {};
    // Every transport a provider can send through is counted, so a request
    // sent any way is seen and none leaves the test.
    const transport: HttpTransport = (request: HttpRequest) => { requests += 1; body = JSON.parse(String(request.body)) as JsonObject; const sent = reply(route); return Promise.resolve({ status: 200, headers: {}, body: sent, rawBody: JSON.stringify(sent) }); };
    const streamTransport: HttpStreamTransport = () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* no frames */ })() }); };
    const binaryTransport: HttpBinaryTransport = () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, bytes: new Uint8Array() }); };
    const transports = { transport, streamTransport, binaryTransport };
    const [provider, options] = route === 'chat'
      ? ['openai', { apiKey: 'k', ...transports, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
      : [route === 'responses' ? 'openai' : route, { apiKey: 'k', ...transports }];
    try {
      await send(provider, options);
      return { code: null, requests, tools: body.tools ?? 'none' };
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      return { code: error.code, requests };
    }
  };

  // Structured output on the Chat Completions and Mistral routes sends no
  // tools at all, so the tool's name never reaches the wire there: the
  // request is sent with no tools.
  const structuredSendsTools = route === 'anthropic' || route === 'responses';
  it.runIf(structuredSendsTools)('structured: refused with invalid_tool_name, and nothing is sent', async () => {
    const schema = new ObjectSchema('result', 'Result', [new StringSchema('value', 'Value')], { requiredFields: ['value'] });
    expect(await run((provider, options) => Prism.structured().using(provider, 'm', options).withSchema(schema).withPrompt('q').withTools([fading()]).asStructured()))
      .toEqual({ code: 'invalid_tool_name', requests: 0 });
  });

  it.runIf(!structuredSendsTools)('structured: the request carries no tools, so no tool name is sent', async () => {
    const schema = new ObjectSchema('result', 'Result', [new StringSchema('value', 'Value')], { requiredFields: ['value'] });
    const result = await run(async (provider, options) => { try { await Prism.structured().using(provider, 'm', options).withSchema(schema).withPrompt('q').withTools([fading()]).asStructured(); } catch (error) { if (!(error instanceof PrismError) || error.code === 'invalid_tool_name') throw error; } });
    expect(result).toEqual({ code: null, requests: 1, tools: 'none' });
  });

  it('stream: refused with invalid_tool_name, and nothing is sent', async () => {
    expect(await run(async (provider, options) => {
      for await (const event of Prism.text().using(provider, 'm', options).withPrompt('q').withTools([fading()]).asStream()) void event;
    })).toEqual({ code: 'invalid_tool_name', requests: 0 });
  });

  it.runIf(route === 'responses')('batch: an item whose tool names no tool is refused, and nothing is sent', async () => {
    const item = new BatchRequestItem('a', new TextRequest({ model: 'm', messages: [new UserMessage('q')], tools: [new Tool().for('Look it up')] }));
    expect(await run((provider, options) => Prism.batch().using(provider, options).create([item])))
      .toEqual({ code: 'invalid_tool_name', requests: 0 });
  });
});
