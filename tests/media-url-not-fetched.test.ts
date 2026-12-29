import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { Audio, Document, Image, Prism, PrismError, UserMessage, Video } from '../src/index.js';
import type { HttpTransport, JsonObject, Media } from '../src/index.js';

// A media url is fetched only when the app asks for it: building, reading,
// storing and sending a payload of any kind makes no request of its own.
// Assertions count the calls of the platform's fetch; the control shows that
// one the app asks for is counted.

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const URL_OF = 'https://media.example.test/file';
const KINDS: [string, () => Media][] = [
  ['image', () => Image.fromUrl(URL_OF)],
  ['document', () => Document.fromUrl(URL_OF)],
  ['audio', () => Audio.fromUrl(URL_OF)],
  ['video', () => Video.fromUrl(URL_OF)],
];
const REPLY: Record<Route, JsonObject> = {
  anthropic: { id: 'msg', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  responses: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  chat: { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } },
  mistral: { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } },
};

const original = globalThis.fetch;
let fetched = 0;
beforeEach(() => {
  fetched = 0;
  globalThis.fetch = () => { fetched += 1; return Promise.resolve(new Response('hello', { headers: { 'content-type': 'image/png' } })); };
});
afterEach(() => { globalThis.fetch = original; });
/** Lets a fetch that was started without being awaited be counted. */
const settle = (): Promise<void> => new Promise((resolve) => { setTimeout(resolve, 5); });

describe.each(KINDS)('%s', (_kind, media) => {
  it.each(['anthropic', 'responses', 'chat', 'mistral'] as Route[])('sent or refused on %s: no fetch', async (route) => {
    let requests = 0;
    const transport: HttpTransport = () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, body: REPLY[route], rawBody: JSON.stringify(REPLY[route]) }); };
    const [provider, options] = route === 'chat'
      ? ['openai', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }]
      : [route === 'responses' ? 'openai' : route, { apiKey: 'k', transport }];
    const part = media();
    const message = new UserMessage('q', [part]);
    JSON.stringify(message.toObject());
    expect([part.isUrl(), part.hasBase64(), part.url]).toEqual([true, false, URL_OF]);
    let refused = 0;
    try {
      await Prism.text().using(provider, 'm', options).withMessages([message]).asText();
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      refused += 1;
    }
    await settle();
    expect(requests + refused).toBe(1);
    expect(fetched).toBe(0);
  });

  it('control: fetch() makes one request, and it is counted', async () => {
    await media().fetch();
    expect(fetched).toBe(1);
  });
});
