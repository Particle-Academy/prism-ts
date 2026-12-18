import { describe, expect, it } from 'vitest';
import { ObjectSchema, Prism, PrismError, ProviderTool, StringSchema, Tool } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject } from '../src/index.js';

/**
 * Provider tools (tools the provider runs itself) reach Anthropic as the
 * reference sends them, and a provider whose request has no place for them
 * refuses the request before anything is sent, rather than dropping them.
 * Checked on the wire body of the public send, or on nothing being sent.
 */

const ANTHROPIC_REPLY: JsonObject = {
  id: 'msg_1', type: 'message', role: 'assistant', model: 'm',
  content: [{ type: 'text', text: '{"answer":"ok"}' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 },
};

function recording(reply: JsonObject = ANTHROPIC_REPLY): { transport: HttpTransport; streamTransport: HttpStreamTransport; calls: HttpRequest[] } {
  const calls: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    calls.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    calls.push(request);
    return Promise.reject(new Error('a refused request reached the stream transport'));
  };

  return { transport, streamTransport, calls };
}

const TICK = String.fromCodePoint(0x60);
const weather = new Tool().as('weather').for('Weather').withStringParameter('city', 'City').using(() => 'sunny');
const schema = new ObjectSchema('answer', 'An answer', [new StringSchema('answer', 'The answer')], { requiredFields: ['answer'] });

async function failure(send: () => Promise<unknown>): Promise<unknown> {
  return await send().then(() => null, (error: unknown) => error);
}

describe('provider tools on Anthropic', () => {
  for (const type of ['web_fetch_20250910', 'web_fetch_20260209']) {
    it(`sends ${type} as {type, name, ...options}, ahead of the caller's tools`, async () => {
      const { transport, calls } = recording();
      await Prism.text().using('anthropic', 'm', { transport, apiKey: 'k' })
        .withPrompt('Read the page')
        .withTools([weather])
        .withProviderTools([new ProviderTool(type, 'web_fetch', { max_uses: 5, allowed_domains: ['example.com'] })])
        .asText();

      const tools = (JSON.parse(String(calls[0]?.body)) as { tools: JsonObject[] }).tools;
      expect(tools[0]).toEqual({ type, name: 'web_fetch', max_uses: 5, allowed_domains: ['example.com'] });
      expect(Object.keys(tools[0]!)).toEqual(['type', 'name', 'max_uses', 'allowed_domains']);
      expect(tools[1]).toMatchObject({ name: 'weather' });
      expect(tools).toHaveLength(2);
    });
  }

  it('sends a provider tool on a structured request too', async () => {
    const { transport, calls } = recording();
    await Prism.structured().using('anthropic', 'm', { transport, apiKey: 'k' })
      .withSchema(schema)
      .withPrompt('Read the page')
      .withProviderTools([new ProviderTool('web_fetch_20260209', 'web_fetch')])
      .asStructured();

    expect((JSON.parse(String(calls[0]?.body)) as { tools: JsonObject[] }).tools).toEqual([{ type: 'web_fetch_20260209', name: 'web_fetch' }]);
  });

  for (const key of ['type', 'name']) {
    it(`refuses an option named ${key}, sending nothing`, async () => {
      const { transport, calls } = recording();
      const error = await failure(() => Prism.text().using('anthropic', 'm', { transport, apiKey: 'k' })
        .withPrompt('Read the page')
        .withProviderTools([new ProviderTool('web_fetch_20250910', 'web_fetch', { [key]: 'bash_20250124' })])
        .asText());

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('reserved_provider_tool_option');
      expect((error as PrismError).message).toBe(`A provider tool option may not set ${TICK}${key}${TICK}; set it on the provider tool itself.`);
      expect(calls).toHaveLength(0);
    });
  }

  it('sends an option whose key differs from type only in case as its own key, leaving the type as declared', async () => {
    const { transport, calls } = recording();
    await Prism.text().using('anthropic', 'm', { transport, apiKey: 'k' })
      .withPrompt('Read the page')
      .withProviderTools([new ProviderTool('web_fetch_20250910', 'web_fetch', { Type: 'other' })])
      .asText();

    expect((JSON.parse(String(calls[0]?.body)) as { tools: JsonObject[] }).tools[0]).toEqual({ type: 'web_fetch_20250910', name: 'web_fetch', Type: 'other' });
  });
});

describe('provider tools on OpenAI Responses', () => {
  const OPENAI_REPLY: JsonObject = {
    id: 'r1', model: 'm', status: 'completed',
    output: [{ id: 'msg_1', type: 'message', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }],
    usage: { input_tokens: 1, output_tokens: 1 },
  };

  it('refuses an option named type, sending nothing', async () => {
    const { transport, calls } = recording(OPENAI_REPLY);
    const error = await failure(() => Prism.text().using('openai', 'm', { transport, apiKey: 'k' })
      .withPrompt('Search').withProviderTools([new ProviderTool('web_search', null, { type: 'code_interpreter' })]).asText());

    expect((error as PrismError).code).toBe('reserved_provider_tool_option');
    expect((error as PrismError).message).toBe(`A provider tool option may not set ${TICK}type${TICK}; set it on the provider tool itself.`);
    expect(calls).toHaveLength(0);
  });

  it('sends {type, ...options} as before', async () => {
    const { transport, calls } = recording(OPENAI_REPLY);
    await Prism.text().using('openai', 'm', { transport, apiKey: 'k' })
      .withPrompt('Search').withProviderTools([new ProviderTool('web_search', null, { search_context_size: 'low' })]).asText();

    expect((JSON.parse(String(calls[0]?.body)) as { tools: JsonObject[] }).tools).toEqual([{ type: 'web_search', search_context_size: 'low' }]);
  });
});

describe('a provider whose request has no place for provider tools', () => {
  const CHAT = { apiKey: 'k', apiFormat: 'chat_completions' };
  const routes: [string, string, JsonObject][] = [['Mistral', 'mistral', { apiKey: 'k' }], ['OpenAI Chat Completions', 'openai', CHAT]];
  const tool = new ProviderTool('web_fetch_20250910', 'web_fetch');

  for (const [label, provider, config] of routes) {
    it(`${label}: refuses text, sending nothing`, async () => {
      const { transport, calls } = recording();
      const error = await failure(() => Prism.text().using(provider, 'm', { ...config, transport })
        .withPrompt('Read the page').withProviderTools([tool]).asText());

      expect(error).toBeInstanceOf(PrismError);
      expect((error as PrismError).code).toBe('provider_tools_unsupported');
      expect((error as PrismError).message).toBe(`${label} has no mapping for provider tools, so the request was not sent.`);
      expect(calls).toHaveLength(0);
    });

    it(`${label}: refuses a stream, sending nothing`, async () => {
      const { streamTransport, calls } = recording();
      const error = await failure(async () => {
        for await (const _event of Prism.text().using(provider, 'm', { ...config, streamTransport })
          .withPrompt('Read the page').withProviderTools([tool]).asStream()) { /* drain */ }
      });

      expect((error as PrismError).code).toBe('provider_tools_unsupported');
      expect(calls).toHaveLength(0);
    });

    it(`${label}: refuses a structured request, sending nothing`, async () => {
      const { transport, calls } = recording();
      const error = await failure(() => Prism.structured().using(provider, 'm', { ...config, transport })
        .withSchema(schema).withPrompt('Read the page').withProviderTools([tool]).asStructured());

      expect((error as PrismError).code).toBe('provider_tools_unsupported');
      expect(calls).toHaveLength(0);
    });
  }

  const unusual: [string, string][] = [
    ['a newline', `web${String.fromCodePoint(0x0a)}INFO forged line`],
    ['a bidi override', `web${String.fromCodePoint(0x202e)}hctef`],
    ['a 10 KB name', 'Z'.repeat(10 * 1024)],
  ];

  for (const [label, name] of unusual) {
    it(`names the provider only, never a tool whose name holds ${label}`, async () => {
      const { transport, calls } = recording();
      const error = await failure(() => Prism.text().using('mistral', 'm', { apiKey: 'k', transport })
        .withPrompt('Read the page').withProviderTools([new ProviderTool(name, name)]).asText());

      expect((error as PrismError).code).toBe('provider_tools_unsupported');
      expect((error as PrismError).message).toBe('Mistral has no mapping for provider tools, so the request was not sent.');
      expect(calls).toHaveLength(0);
    });
  }
});
