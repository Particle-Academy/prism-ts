import { describe, expect, it } from 'vitest';
import { FinishReason, ObjectSchema, Prism, PrismError, UserMessage, StreamEndEvent, StringSchema, TextDeltaEvent, parseBatchResults } from '../src/index.js';
import type { HttpTransport, JsonObject, JsonValue } from '../src/index.js';

/** An OpenAI Responses answer may come in several text parts and in several messages. */
const part = (text: JsonValue): JsonObject => ({ type: 'output_text', text, annotations: [] });
const message = (content: JsonValue[], more: JsonObject = {}): JsonObject => ({ type: 'message', status: 'completed', role: 'assistant', content, ...more });
const final = (...texts: string[]): JsonObject => message(texts.map(part), { phase: 'final_answer' });
const commentary = (text: string): JsonObject => message([part(text)], { phase: 'commentary' });
const other = (...content: JsonValue[]): JsonObject => ({ type: 'a_new_kind', status: 'completed', content });

const answering = (output: JsonValue[], more: JsonObject = {}): HttpTransport => {
  const body: JsonObject = { id: 'resp_1', model: 'gpt-4o', status: 'completed', output, usage: { input_tokens: 1, output_tokens: 1 }, ...more };
  return () => Promise.resolve({ status: 200, headers: {}, body, rawBody: JSON.stringify(body) });
};
const ask = (output: JsonValue[], more: JsonObject = {}) =>
  Prism.text().using('openai', 'gpt-4o', { apiKey: 'sk-test', transport: answering(output, more) }).withPrompt('Hi').asText();
const askStructured = (output: JsonValue[]) =>
  Prism.structured().using('openai', 'gpt-4o', { apiKey: 'sk-test', transport: answering(output) })
    .withSchema(new ObjectSchema('person', 'A person', [new StringSchema('name', 'Their name')], { requiredFields: ['name'] }))
    .withPrompt('Who?').asStructured();

describe('the text of an OpenAI Responses answer', () => {
  it.each<[string, JsonValue[], string]>([
    ['every part of the message', [message([part('One. '), part('Two. '), part('Three.')])], 'One. Two. Three.'],
    ['every message when none says its phase', [message([part('One. ')]), message([part('Two.')])], 'One. Two.'],
    ['the final answer without the commentary', [commentary('Let me look.'), final('One. ', 'Two.')], 'One. Two.'],
    ['every message of the final answer', [final('One. '), commentary('More to come.'), final('Two.')], 'One. Two.'],
    ['the final answer in front of commentary', [final('One.'), commentary('Done.')], 'One.'],
    ['commentary when there is nothing else', [commentary('One. '), commentary('Two.')], 'One. Two.'],
    ['the message behind a reasoning item', [{ type: 'reasoning', id: 'rs_1', summary: [] }, message([part('One. '), part('Two.')])], 'One. Two.'],
    ['the message in front of another item', [message([part('One. '), part('Two.')]), other(part('no'))], 'One. Two.'],
    ['the last item when there is no message', [other(part('no')), other(part('One. '), part('Two.'))], 'One. Two.'],
    ['only parts that are text', [message([part('One. '), { type: 'a_new_part', text: 'no' }, part(null), 'no', part('Two.')])], 'One. Two.'],
  ])('is %s', async (_name, output, text) => {
    expect((await ask(output)).text).toBe(text);
  });

  it('is what the model wrote beside a refusal', async () => {
    const response = await ask([message([part('One. '), { type: 'refusal', refusal: 'No.' }, part('Two.')])]);

    expect(response.text).toBe('One. Two.');
    expect(response.finishReason).toBe(FinishReason.Refusal);
  });

  it('is every part of a response that a filter cut off', async () => {
    const response = await ask([message([part('One. '), part('Two.')], { status: 'incomplete' })], { status: 'incomplete', incomplete_details: { reason: 'content_filter' } });

    expect(response.text).toBe('One. Two.');
    expect(response.finishReason).toBe(FinishReason.ContentFilter);
  });
});

describe('an OpenAI Responses reply that ends with a tool call', () => {
  const item = (type: string, more: JsonObject = {}): JsonObject => ({ type, id: 'x_1', status: 'completed', ...more });
  const ending = async (output: JsonValue[], more: JsonObject = {}): Promise<string> =>
    ask(output, more).then((response) => `${response.finishReason}: ${response.text}`, (error: unknown) => (error instanceof PrismError ? error.code : String(error)));

  it.each(['web_search_call', 'file_search_call', 'code_interpreter_call', 'image_generation_call', 'mcp_call'])('a %s, which OpenAI ran itself: the answer is finished', async (type) => {
    expect(await ending([message([part('One.')]), item(type)])).toBe('stop: One.');
    expect(await ending([item(type)])).toBe('stop: ');
  });

  it.each(['function_call', 'computer_call', 'custom_tool_call', 'local_shell_call', 'a_new_call'])('a %s, which the app has to run: refused, as Prism runs no tools here', async (type) => {
    expect(await ending([message([part('One.')]), item(type, { call_id: 'call_1', name: 'lookup', arguments: '{}' })])).toBe('tool_loop_not_supported');
  });

  it.each(['function_call', 'computer_call', 'custom_tool_call', 'local_shell_call', 'apply_patch_call', 'a_new_call', 'mcp_approval_request'])('a %s in front of a tool OpenAI ran still has to be run', async (type) => {
    const call = item(type, { call_id: 'call_1', name: 'lookup', arguments: '{}' });

    expect(await ending([call, item('web_search_call', { id: 'ws_1' })])).toBe('tool_loop_not_supported');
    expect(await ending([call, message([part('One.')]), item('web_search_call', { id: 'ws_1' })])).toBe('tool_loop_not_supported');
  });

  it('a tool OpenAI ran does not finish a response that failed', async () => {
    expect(await ending([message([part('One.')]), item('web_search_call')], { status: 'failed' })).toBe('error: One.');
  });

  it('several tools OpenAI ran leave nothing to run', async () => {
    expect(await ending([item('mcp_call'), item('web_search_call', { id: 'ws_1' })])).toBe('stop: ');
  });
});

it.each<[string, JsonValue[]]>([
  ['every part of the message', [message([part('One. '), part('Two.')])]],
  ['the final answer without the commentary', [commentary('Let me look.'), final('One. ', 'Two.'), commentary('Done.')]],
  ['the last message of the final answer', [final('Wait.'), final('One. ', 'Two.')]],
  ['the last message when none says its phase', [message([part('Let me look.')]), message([part('One. '), part('Two.')])]],
])('the text of a batch result is %s', (_name, output) => {
  const [result] = parseBatchResults(JSON.stringify({ custom_id: 'a', response: { body: { output } } }));

  expect(result?.text).toBe('One. Two.');
});

describe('a structured OpenAI Responses answer', () => {
  it.each<[string, JsonValue[]]>([
    ['every part of the message', [message([part('{"name":'), part('"Ada"}')])]],
    ['the final answer, not the commentary behind it', [final('{"name":', '"Ada"}'), commentary('Done.')]],
    ['the last message of the final answer', [final('{"name":"Bob"}'), final('{"name":"Ada"}')]],
    ['the last message when none says its phase', [message([part('{"name":"Bob"}')]), message([part('{"name":"Ada"}')])]],
  ])('is read from %s', async (_name, output) => {
    const response = await askStructured(output);

    expect(response.text).toBe('{"name":"Ada"}');
    expect(response.structured).toEqual({ name: 'Ada' });
  });
});

const streaming = async (payloads: JsonObject[]) => {
  const chunks = payloads.map((payload) => `data: ${JSON.stringify(payload)}\n\n`);
  const events = [];
  const stream = Prism.text().using('openai', 'gpt-4o', {
    apiKey: 'sk-test',
    streamTransport: () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { for (const chunk of chunks) yield await Promise.resolve(chunk); })() }),
  }).withPrompt('Hi').asStream();
  for await (const one of stream) events.push(one);
  return events;
};
const created: JsonObject = { type: 'response.created', response: { model: 'gpt-4o' } };
const completed = (output: JsonValue[]): JsonObject => ({ type: 'response.completed', response: { status: 'completed', output, usage: { input_tokens: 1, output_tokens: 1 } } });

it('a streamed answer gives the text of every part', async () => {
  const events = await streaming([
    created,
    { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 0, content_index: 0, delta: 'One. ' },
    { type: 'response.output_text.done', item_id: 'msg_1', output_index: 0, content_index: 0, text: 'One. ' },
    { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 0, content_index: 1, delta: 'Two.' },
    { type: 'response.output_text.done', item_id: 'msg_1', output_index: 0, content_index: 1, text: 'Two.' },
    completed([message([part('One. '), part('Two.')], { id: 'msg_1' })]),
  ]);

  expect(events.filter((one) => one instanceof TextDeltaEvent).map((one) => one.delta).join('')).toBe('One. Two.');
  expect(events.at(-1)).toBeInstanceOf(StreamEndEvent);
});

it('a stream starts a text for a message only, under the id its text has', async () => {
  const items: JsonObject[] = [
    { type: 'reasoning', id: 'rs_1', summary: [] },
    { type: 'web_search_call', id: 'ws_1', status: 'completed' },
    message([part('One.')], { id: 'msg_1' }),
    { type: 'function_call', id: 'fc_1', call_id: 'call_1', name: 'lookup', arguments: '{}', status: 'completed' },
  ];
  const text = { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 2, content_index: 0, delta: 'One.' };
  const events = await streaming([
    created,
    ...items.flatMap((item, output_index) => [
      { type: 'response.output_item.added', output_index, item },
      ...(item.type === 'message' ? [text] : []),
      { type: 'response.output_item.done', output_index, item },
    ]),
    completed(items),
  ]);

  expect(events.map((one) => [one.type(), ...('messageId' in one ? [one.messageId] : [])])).toEqual([
    ['stream_start'], ['text_start', 'msg_1'], ['text_delta', 'msg_1'], ['tool_call', 'fc_1'], ['stream_end'],
  ]);
});

describe('the phase of an OpenAI Responses answer', () => {
  const output = [commentary('Let me look.'), final('One. ', 'Two.'), commentary('Done.')];

  it('is that of the last message, on the response, its step and its message', async () => {
    const response = await ask(output);

    for (const one of [response, response.steps[0], response.messages.at(-1)]) expect(one).toMatchObject({ additionalContent: { phase: 'commentary', output_items: output } });
    expect(Object.keys(response.additionalContent)).toEqual(['reasoningSummaries', 'output_items', 'phase']);
    expect(response.toObject()).toMatchObject({ additional_content: { phase: 'commentary' } });
  });

  it('stands in front of the words of a refusal', async () => {
    const response = await ask([message([{ type: 'refusal', refusal: 'No.' }], { phase: 'final_answer' })]);

    expect(Object.keys(response.additionalContent)).toEqual(['reasoningSummaries', 'output_items', 'phase', 'refusal']);
  });

  it('is given for a structured answer', async () => {
    expect((await askStructured([final('{"name":"Ada"}')])).additionalContent).toMatchObject({ phase: 'final_answer' });
  });

  it.each<[string, JsonObject]>([['says none', {}], ['says null', { phase: null }], ['says no text', { phase: 1 }]])('is left out when the last message %s', async (_name, more) => {
    const output = [final('One.'), message([part('Two.')], more)];

    expect((await ask(output)).additionalContent).not.toHaveProperty('phase');
    expect((await streaming([created, completed(output)])).at(-1)?.toObject()).not.toHaveProperty('phase');
  });

  it('is given at the end of a stream', async () => {
    expect((await streaming([created, completed(output)])).at(-1)?.toObject()).toMatchObject({ type: 'stream_end', finish_reason: 'stop', phase: 'commentary' });
  });

  it('is sent back with each message in the next turn, and only there', async () => {
    const sent: JsonValue[] = [];
    const transport: HttpTransport = (request) => {
      sent.push(JSON.parse(request.body as string) as JsonValue);
      return answering([final('Ok.')])(request);
    };
    await Prism.text().using('openai', 'gpt-4o', { apiKey: 'sk-test', transport }).withMessages([...(await ask(output)).messages, new UserMessage('More')]).asText();

    expect(sent).toMatchObject([{ input: [{ role: 'user' }, ...output, { role: 'user' }] }]);
    expect(sent[0]).not.toHaveProperty('phase');
  });
});

it('a streamed refusal keeps the phase at the end of the stream', async () => {
  const refused = message([{ type: 'refusal', refusal: 'No.' }], { id: 'msg_2', phase: 'final_answer' });
  const events = await streaming([
    created,
    { type: 'response.output_text.delta', item_id: 'msg_1', output_index: 0, content_index: 0, delta: 'One.' },
    { type: 'response.refusal.delta', item_id: 'msg_2', output_index: 1, content_index: 0, delta: 'No.' },
    { type: 'response.refusal.done', item_id: 'msg_2', output_index: 1, content_index: 0, refusal: 'No.' },
    completed([commentary('One.'), refused]),
  ]);

  expect(events.at(-1)).toMatchObject({ finishReason: FinishReason.Refusal, additionalContent: { phase: 'final_answer', refusal: 'No.' } });
});
