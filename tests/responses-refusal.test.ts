import { describe, expect, it } from 'vitest';
import { ErrorEvent, ObjectSchema, Prism, StreamEndEvent, StringSchema, TextDeltaEvent, ToolCallEvent, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, StreamEvent } from '../src/index.js';

// OpenAI Responses: a reply in which the model declines says so, with its
// words, and an error keeps the code and message the provider gave.
//
// Assertions read only the response, the serialised events and the bytes sent.

const usage = { input_tokens: 1, output_tokens: 1 };
const message = (...content: JsonObject[]): JsonObject => ({ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content });
const refusal = (words: string): JsonObject => ({ type: 'refusal', refusal: words });
const CALL: JsonObject = { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'f', arguments: '{}', status: 'completed' };
const reply = (...output: JsonObject[]): JsonObject => ({ id: 'r', model: 'm', status: 'completed', output, usage });

function answering(...bodies: JsonObject[]): { transport: HttpTransport; sent: JsonObject[] } {
  const sent: JsonObject[] = [];
  return { sent, transport: (request) => { sent.push(JSON.parse(String(request.body)) as JsonObject); const body = bodies[sent.length - 1]!; return Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) }); } };
}

async function streamed(...events: JsonObject[]): Promise<JsonObject[]> {
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const out: JsonObject[] = [];
  for await (const event of Prism.text().using('openai', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) {
    const seen = event.toObject();
    if (event instanceof StreamEndEvent) out.push({ finish_reason: seen.finish_reason!, ...('refusal' in seen ? { refusal: seen.refusal! } : {}) });
    if (event instanceof ErrorEvent) out.push({ code: event.code, message: event.message });
    if (event instanceof TextDeltaEvent) out.push({ text: event.delta });
    if (event instanceof ToolCallEvent) out.push({ call: event.toolCall.id });
  }
  return out;
}

describe('a reply that is not streamed', () => {
  it.each([
    ['a refusal', [message(refusal('I cannot help.'))], ''],
    ['a refusal in two parts', [message(refusal('I cannot '), refusal('help.'))], ''],
    ['text, then a refusal', [message({ type: 'output_text', text: 'Well,' }, refusal('I cannot help.'))], 'Well,'],
    ['a refusal, then a tool call', [message(refusal('I cannot help.')), CALL], ''],
  ] as [string, JsonObject[], string][])('%s: finishes with refusal, and keeps its words', async (_label, output, text) => {
    const { transport } = answering(reply(...output));
    const response = await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').asText();
    expect({ finish: response.finishReason, text: response.text, words: response.additionalContent.refusal }).toEqual({ finish: 'refusal', text, words: 'I cannot help.' });
  });

  it('a refusal of structured output: the same, and no value', async () => {
    const { transport } = answering(reply(message(refusal('I cannot help.'))));
    const response = await Prism.structured().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).asStructured();
    expect({ finish: response.finishReason, text: response.text, words: response.additionalContent.refusal, structured: response.structured }).toEqual({ finish: 'refusal', text: '', words: 'I cannot help.', structured: null });
  });

  it('an ordinary answer holds no refusal', async () => {
    const { transport } = answering(reply(message({ type: 'output_text', text: 'ok' })));
    const response = await Prism.text().using('openai', 'm', { apiKey: 'k', transport }).withPrompt('q').asText();
    expect({ finish: response.finishReason, text: response.text, has: 'refusal' in response.additionalContent }).toEqual({ finish: 'stop', text: 'ok', has: false });
  });

  it('a conversation goes on after a refusal, which is sent back as received', async () => {
    const { transport, sent } = answering(reply(message(refusal('I cannot help.'))), reply(message({ type: 'output_text', text: 'ok' })));
    const using = (): ReturnType<typeof Prism.text> => Prism.text().using('openai', 'm', { apiKey: 'k', transport });
    const first = await using().withPrompt('q').asText();
    await using().withMessages([...first.messages, new UserMessage('next')]).asText();
    expect((sent[1]!.input as JsonObject[]).filter((item) => item.type === 'message')).toEqual([message(refusal('I cannot help.'))]);
  });
});

describe('a streamed reply', () => {
  const at = { item_id: 'msg_1', output_index: 0, content_index: 0 };
  const completed = (...output: JsonObject[]): JsonObject => ({ type: 'response.completed', response: reply(...output) });
  const DECLINED = [{ finish_reason: 'refusal', refusal: 'I cannot help.' }];

  it.each([
    ['in deltas and a done event', [{ type: 'response.refusal.delta', ...at, delta: 'I cannot ' }, { type: 'response.refusal.delta', ...at, delta: 'help.' }, { type: 'response.refusal.done', ...at, refusal: 'I cannot help.' }, completed(message(refusal('I cannot help.')))], DECLINED],
    ['in deltas only', [{ type: 'response.refusal.delta', ...at, delta: 'I cannot ' }, { type: 'response.refusal.delta', ...at, delta: 'help.' }, completed()], DECLINED],
    ['in the completed response only', [completed(message(refusal('I cannot help.')))], DECLINED],
  ] as [string, JsonObject[], JsonObject[]][])('a refusal %s: ends with refusal and its words', async (_label, events, expected) => {
    expect(await streamed(...events)).toEqual(expected);
  });

  it('an ordinary answer ends with stop and no refusal', async () => {
    expect(await streamed({ type: 'response.output_text.delta', ...at, delta: 'ok' }, completed(message({ type: 'output_text', text: 'ok' })))).toEqual([{ text: 'ok' }, { finish_reason: 'stop' }]);
  });

  const error = { code: 'rate_limit_exceeded', message: 'Slow down.' };
  it.each([
    ['an error event with its fields in the event', { type: 'error', ...error, param: null, sequence_number: 3 }, error],
    ['an error event with an error object', { type: 'error', error }, error],
    ['response.failed with the error in the response', { type: 'response.failed', response: { id: 'r', status: 'failed', error } }, error],
    ['response.failed with no error', { type: 'response.failed', response: { id: 'r', status: 'failed', error: null } }, { code: 'unknown_error', message: 'The provider reported an error mid-stream.' }],
  ] as [string, JsonObject, JsonObject][])('%s: the code and message are kept', async (_label, event, expected) => {
    expect(await streamed(event)).toEqual([expected]);
  });
});
