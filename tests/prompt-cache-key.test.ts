import { describe, expect, it } from 'vitest';
import { ObjectSchema, Prism, PrismError, StringSchema } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject } from '../src/index.js';

// G-391.2: OpenAI `prompt_cache_key` and `prompt_cache_retention`, Mistral
// `prompt_cache_key`, on every route that sends a text, structured or stream
// request. Each assertion reads the body SENT, or that nothing was sent.

const SCHEMA = new ObjectSchema('person', 'A person', [new StringSchema('name', 'Their name')], { requiredFields: ['name'] });

const RESPONSES_OK = {
  id: 'resp_1', model: 'gpt-test', status: 'completed',
  output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: '{"name":"a"}' }] }],
  usage: { input_tokens: 10, output_tokens: 2 },
};
const CHAT_OK = {
  id: 'c1', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '{"name":"a"}' }, finish_reason: 'stop' }],
  usage: { prompt_tokens: 10, completion_tokens: 2 },
};

type Route = 'responses' | 'chat_completions' | 'mistral';
type Mode = 'text' | 'structured' | 'stream';

interface Sent { code: string | null; requests: number; body: JsonObject }

function using(route: Route, transport: HttpTransport, streamTransport: HttpStreamTransport): [string, string, Record<string, unknown>] {
  if (route === 'mistral') return ['mistral', 'mistral-large-latest', { apiKey: 'k', transport, streamTransport }];
  return ['openai', 'gpt-test', { apiKey: 'k', transport, streamTransport, ...(route === 'chat_completions' ? { apiFormat: 'chat_completions' } : {}) }];
}

async function send(route: Route, mode: Mode, providerOptions: JsonObject, reply: JsonObject = route === 'responses' ? RESPONSES_OK : CHAT_OK): Promise<Sent & { usage?: unknown }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const [provider, model, config] = using(route, transport, streamTransport);
  let usage: unknown;
  try {
    if (mode === 'structured') {
      await Prism.structured().using(provider, model, config).withSchema(SCHEMA).withPrompt('p').withProviderOptions(providerOptions).asStructured();
    } else if (mode === 'stream') {
      for await (const _event of Prism.text().using(provider, model, config).withPrompt('p').withProviderOptions(providerOptions).asStream()) { /* drained */ }
    } else {
      usage = (await Prism.text().using(provider, model, config).withPrompt('p').withProviderOptions(providerOptions).asText()).usage;
    }
  } catch (error) {
    if (sent.length === 0) return { code: error instanceof PrismError ? error.code : String(error), requests: 0, body: {} };
  }
  return { code: null, requests: sent.length, body: JSON.parse(String(sent[0]?.body)) as JsonObject, usage };
}

const ROUTES: readonly Route[] = ['responses', 'chat_completions', 'mistral'];
const MODES: readonly Mode[] = ['text', 'structured', 'stream'];

describe('G-391.2 prompt_cache_key', () => {
  for (const route of ROUTES) {
    for (const mode of MODES) {
      it(`${route} ${mode}: sends prompt_cache_key as given, and nothing when unset`, async () => {
        const key = 'phk1_0123456789abcdef0123456789abcdef';
        expect((await send(route, mode, { prompt_cache_key: key })).body.prompt_cache_key).toBe(key);
        expect(await send(route, mode, {})).not.toHaveProperty('body.prompt_cache_key');
      });

      it.each([
        ['65 characters', 'k'.repeat(65)],
        ['empty', ''],
        ['a number', 42],
        ['an object', { key: 'x' }],
        ['a lone surrogate', 'k\ud800'],
      ] as const)(`${route} ${mode}: refuses a key that is %s, sending nothing`, async (_label, key) => {
        expect(await send(route, mode, { prompt_cache_key: key as unknown as string })).toMatchObject({ code: 'invalid_provider_option', requests: 0 });
      });
    }
    it(`${route}: takes 64 characters counted as characters, not bytes or UTF-16 units`, async () => {
      const key = '\u{1F600}'.repeat(64);
      expect((await send(route, 'text', { prompt_cache_key: key })).body.prompt_cache_key).toBe(key);
    });
  }
});

describe('G-391.2 prompt_cache_retention (OpenAI)', () => {
  for (const route of ['responses', 'chat_completions'] as const) {
    for (const mode of MODES) {
      it(`${route} ${mode}: sends in_memory and 24h, and refuses anything else, sending nothing`, async () => {
        expect((await send(route, mode, { prompt_cache_retention: 'in_memory' })).body.prompt_cache_retention).toBe('in_memory');
        expect((await send(route, mode, { prompt_cache_retention: '24h' })).body.prompt_cache_retention).toBe('24h');
        for (const retention of ['forever', '24H', ' 24h', '', 24]) {
          expect(await send(route, mode, { prompt_cache_retention: retention }), String(retention)).toMatchObject({ code: 'invalid_provider_option', requests: 0 });
        }
      });
    }
  }

  it('mistral: is not a Mistral option and is not sent', async () => {
    expect(await send('mistral', 'text', { prompt_cache_retention: '24h' })).not.toHaveProperty('body.prompt_cache_retention');
  });
});

describe('G-391.2 cache write usage (OpenAI)', () => {
  it('responses: reads cache_write_tokens and takes reads and writes out of the prompt count', async () => {
    const reply = { ...RESPONSES_OK, usage: { input_tokens: 100, output_tokens: 2, input_tokens_details: { cached_tokens: 30, cache_write_tokens: 50 } } };
    expect((await send('responses', 'text', {}, reply)).usage).toMatchObject({ promptTokens: 20, cacheReadInputTokens: 30, cacheWriteInputTokens: 50 });
  });

  it('responses: never reports a negative prompt count, and null writes when none are reported', async () => {
    const reply = { ...RESPONSES_OK, usage: { input_tokens: 10, output_tokens: 2, input_tokens_details: { cached_tokens: 30, cache_write_tokens: 50 } } };
    expect((await send('responses', 'text', {}, reply)).usage).toMatchObject({ promptTokens: 0 });
    expect((await send('responses', 'text', {})).usage).toMatchObject({ cacheWriteInputTokens: null });
  });

  it('chat completions: reads prompt_tokens_details.cache_write_tokens the same way', async () => {
    const reply = { ...CHAT_OK, usage: { prompt_tokens: 100, completion_tokens: 2, prompt_tokens_details: { cached_tokens: 30, cache_write_tokens: 50 } } };
    expect((await send('chat_completions', 'text', {}, reply)).usage).toMatchObject({ promptTokens: 20, cacheReadInputTokens: 30, cacheWriteInputTokens: 50 });
    expect((await send('chat_completions', 'text', {})).usage).toMatchObject({ promptTokens: 10, cacheWriteInputTokens: null });
  });
});
