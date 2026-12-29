import { describe, expect, it } from 'vitest';
import { Audio, Meta, ObjectSchema, Prism, ResponseBuilder, StringSchema, StreamEndEvent, TextStep, FinishReason, Usage } from '../src/index.js';
import type { HttpBinaryResponse, HttpBinaryTransport, HttpRequest, HttpTransport, JsonObject, StreamEvent } from '../src/index.js';

// A response whose provider sends no usage is marked usage_missing: its token
// counts are then not real and must not be read as zero cost. So is one whose
// provider leaves out a count it always sends (input or output tokens). A
// cache count the provider leaves out stays absent and marks nothing.
// Assertions read only the response as serialised (toObject()).

type Route = 'anthropic' | 'responses' | 'chat' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat', 'mistral'];

const FULL: Record<Route, JsonObject> = {
  anthropic: { input_tokens: 3, output_tokens: 4 },
  responses: { input_tokens: 3, output_tokens: 4 },
  chat: { prompt_tokens: 3, completion_tokens: 4 },
  mistral: { prompt_tokens: 3, completion_tokens: 4 },
};
const PARTIAL: Record<Route, JsonObject> = {
  anthropic: { input_tokens: 3 },
  responses: { input_tokens: 3 },
  chat: { prompt_tokens: 3 },
  mistral: { prompt_tokens: 3 },
};

function body(route: Route, usage: JsonObject | undefined): JsonObject {
  const u = usage === undefined ? {} : { usage };
  switch (route) {
    case 'anthropic': return { id: 'msg_1', model: 'm', content: [{ type: 'text', text: '{"a":"b"}' }], stop_reason: 'end_turn', ...u };
    case 'responses': return { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: '{"a":"b"}' }] }], ...u };
    default: return { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: '{"a":"b"}' }, finish_reason: 'stop' }], ...u };
  }
}

function using(route: Route, transport: HttpTransport): [string, string, Record<string, unknown>] {
  if (route === 'chat') return ['openai', 'm', { apiKey: 'k', transport, url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' }];
  return [route === 'responses' ? 'openai' : route, 'm', { apiKey: 'k', transport }];
}

async function serialised(route: Route, entry: 'text' | 'structured', usage: JsonObject | undefined): Promise<JsonObject> {
  const reply = body(route, usage);
  const transport: HttpTransport = (_request: HttpRequest) => Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) });
  const [provider, model, options] = using(route, transport);
  if (entry === 'structured') {
    const response = await Prism.structured().using(provider, model, options).withSchema(new ObjectSchema('o', 'd', [new StringSchema('a', 'b')], { requiredFields: ['a'] })).withPrompt('p').asStructured();
    return response.toObject();
  }
  return (await Prism.text().using(provider, model, options).withPrompt('p').asText()).toObject();
}

describe.each(ROUTES.flatMap((route) => (['text', 'structured'] as const).map((entry) => ({ route, entry }))))('$route, $entry', ({ route, entry }) => {
  it('a reply with no usage is marked usage_missing, on the response and on its step', async () => {
    const wire = await serialised(route, entry, undefined);
    expect(wire.usage_missing).toBe(true);
    expect((wire.steps as JsonObject[]).every((step) => step.usage_missing === true)).toBe(true);
  });

  it('a reply leaving out the output count is marked usage_missing', async () => {
    expect((await serialised(route, entry, PARTIAL[route])).usage_missing).toBe(true);
  });

  it('control: a reply with both counts is not marked, and the counts are as sent', async () => {
    const wire = await serialised(route, entry, FULL[route]);
    expect(wire).not.toHaveProperty('usage_missing');
    expect(wire.usage).toMatchObject({ prompt_tokens: 3, completion_tokens: 4 });
  });

  it('control: a reply leaving out its cache counts is not marked, and they stay null', async () => {
    const wire = await serialised(route, entry, FULL[route]);
    expect(wire).not.toHaveProperty('usage_missing');
    expect(wire.usage).toMatchObject({ cache_write_input_tokens: null });
  });
});

describe('a total over steps', () => {
  const step = (usage: Usage): TextStep => new TextStep({ text: 't', finishReason: FinishReason.Stop, usage, meta: new Meta('', '') });

  it('is marked usage_missing when any step lacks usage, and that step is marked too', () => {
    const builder = new ResponseBuilder();
    builder.addStep(step(new Usage(3, 4)));
    builder.addStep(step(new Usage(0, 0, null, null, null, null, null, null, true)));
    const wire = builder.toResponse().toObject();
    expect(wire.usage_missing).toBe(true);
    expect((wire.steps as JsonObject[]).map((s) => s.usage_missing === true)).toEqual([false, true]);
  });

  it('control: is not marked when every step has usage', () => {
    const builder = new ResponseBuilder();
    builder.addStep(step(new Usage(3, 4)));
    builder.addStep(step(new Usage(1, 2)));
    expect(builder.toResponse().toObject()).not.toHaveProperty('usage_missing');
  });
});

describe('openai responses stream: an end with no usage, or a partial one, is marked usage_missing', () => {
  const run = async (usage: JsonObject | undefined): Promise<JsonObject> => {
    const completed = { type: 'response.completed', response: { status: 'completed', ...(usage === undefined ? {} : { usage }) } };
    const streamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield `data: ${JSON.stringify(completed)}\n\n`; })() });
    let end: StreamEndEvent | null = null;
    for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('p').asStream() as AsyncIterable<StreamEvent>) if (event instanceof StreamEndEvent) end = event;
    return end!.toObject();
  };

  it('no usage: usage null, marked', async () => {
    expect(await run(undefined)).toMatchObject({ usage: null, usage_missing: true });
  });

  it('no output count: marked', async () => {
    expect((await run({ input_tokens: 3 })).usage_missing).toBe(true);
  });

  it('control: both counts, not marked', async () => {
    expect(await run({ input_tokens: 3, output_tokens: 4 })).not.toHaveProperty('usage_missing');
  });
});

describe('the other response types that carry usage', () => {
  const json = (value: unknown): HttpTransport => () => Promise.resolve({ status: 200, headers: {}, body: value as JsonObject, rawBody: JSON.stringify(value) });

  it('mistral fim: no usage is marked; both counts are not', async () => {
    const fim = async (usage?: JsonObject) => (await Prism.fim().using('mistral', 'codestral-latest', { apiKey: 'k', transport: json({ id: 'f', model: 'codestral-latest', choices: [{ index: 0, message: { content: 'x' }, finish_reason: 'stop' }], ...(usage === undefined ? {} : { usage }) }) }).withPrompt('x').asText()).toObject();
    expect((await fim()).usage_missing).toBe(true);
    expect((await fim({ prompt_tokens: 3 })).usage_missing).toBe(true);
    expect(await fim({ prompt_tokens: 3, completion_tokens: 4 })).not.toHaveProperty('usage_missing');
  });

  it('openai images: no usage is marked; both counts are not', async () => {
    const images = async (usage?: JsonObject) => (await Prism.images().using('openai', 'gpt-image-1', { apiKey: 'k', transport: json({ created: 1, data: [{ b64_json: 'AA==' }], ...(usage === undefined ? {} : { usage }) }) }).withPrompt('a cat').generate()).toObject();
    expect((await images()).usage_missing).toBe(true);
    expect((await images({ input_tokens: 3 })).usage_missing).toBe(true);
    expect(await images({ input_tokens: 3, output_tokens: 4 })).not.toHaveProperty('usage_missing');
  });

  it.each(['openai', 'mistral'] as const)('%s embeddings: no usage is marked, the count stays null; a count is not marked', async (provider) => {
    const embed = async (usage?: JsonObject) => (await Prism.embeddings().using(provider, 'e', { apiKey: 'k', transport: json({ object: 'list', model: 'e', data: [{ object: 'embedding', index: 0, embedding: [0.5] }], ...(usage === undefined ? {} : { usage }) }) }).fromInput('x').asEmbeddings()).toObject();
    expect(await embed()).toMatchObject({ usage: { tokens: null }, usage_missing: true });
    expect(await embed({ prompt_tokens: 3, total_tokens: 3 })).not.toHaveProperty('usage_missing');
  });

  it('openai speech to text: no usage is marked, usage stays null; usage is not marked', async () => {
    const transcribe = async (usage?: JsonObject) => {
      const bytes = new Uint8Array(Buffer.from(JSON.stringify({ text: 'hi', ...(usage === undefined ? {} : { usage }) })));
      const binaryTransport: HttpBinaryTransport = () => Promise.resolve({ status: 200, headers: {}, bytes } as HttpBinaryResponse);
      return (await Prism.audio().using('openai', 'whisper-1', { apiKey: 'k', binaryTransport }).withInput(Audio.fromBase64(Buffer.from('WAV').toString('base64'), 'audio/wav')).asText()).toObject();
    };
    expect(await transcribe()).toMatchObject({ usage: null, usage_missing: true });
    expect(await transcribe({ input_tokens: 3, output_tokens: 4 })).not.toHaveProperty('usage_missing');
  });

  it('openai batch: a succeeded item with no usage is marked; one with both counts is not', async () => {
    const text = (value: string): Uint8Array => new Uint8Array(Buffer.from(value));
    const row = (usage?: JsonObject) => JSON.stringify({ custom_id: 'row-1', response: { body: { id: 'resp_1', model: 'gpt-4o', output: [{ type: 'message', content: [{ type: 'output_text', text: 'hello' }] }], ...(usage === undefined ? {} : { usage }) } } });
    const results = async (usage?: JsonObject) => {
      const answers = [text(JSON.stringify({ id: 'batch_1', object: 'batch', endpoint: '/v1/responses', status: 'completed', output_file_id: 'file-out', request_counts: { total: 1, completed: 1, failed: 0 } })), text(row(usage))];
      let index = 0;
      const binaryTransport: HttpBinaryTransport = () => Promise.resolve({ status: 200, headers: {}, bytes: answers[Math.min(index++, answers.length - 1)]! } as HttpBinaryResponse);
      return (await Prism.batch().using('openai', { apiKey: 'k', binaryTransport }).getResults('batch_1'))[0]!.toObject();
    };
    expect((await results()).usage_missing).toBe(true);
    expect(await results({ input_tokens: 3, output_tokens: 4 })).not.toHaveProperty('usage_missing');
  });
});
