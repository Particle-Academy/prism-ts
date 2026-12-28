import { expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, TextDeltaEvent, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, JsonValue, StreamEvent, ToolCall } from '../src/index.js';

// An Anthropic stream may give a tool call's input whole where its block
// starts, or as text after it. Text that arrives is the input; without any,
// it is what the block started with. Input that is not an object cannot be
// read, and is never read as no input.
//
// Assertions read only the arguments of the calls a stream gives, or the code
// they are refused with, the text it gives, and the bytes of the next request.

const ID = 'toolu_1';

/** The calls of a stream with one tool block; `input` undefined leaves the field out. */
async function received(input: JsonValue | undefined, text: string[], finish = 'tool_use'): Promise<ToolCall[]> {
  return (await streamed(input, text, finish)).calls;
}

/** A piece at the tool block: a string is input text, `{ text }` a text piece. */
type Piece = string | { text: string };

/** The calls, the error codes and the text of a stream with one tool block; `beside` adds a text block after it. */
async function streamed(input: JsonValue | undefined, text: Piece[], finish = 'tool_use', beside?: string): Promise<{ calls: ToolCall[]; errors: string[]; texts: string[] }> {
  const events: JsonObject[] = [
    { type: 'message_start', message: { id: 'msg', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'tool_use', id: ID, name: 'lookup', ...(input === undefined ? {} : { input }) } },
    ...text.map((part) => ({ type: 'content_block_delta', index: 0, delta: typeof part === 'string' ? { type: 'input_json_delta', partial_json: part } : { type: 'text_delta', text: part.text } })),
    { type: 'content_block_stop', index: 0 },
    ...(beside === undefined ? [] : [
      { type: 'content_block_start', index: 1, content_block: { type: 'text', text: '' } },
      { type: 'content_block_delta', index: 1, delta: { type: 'text_delta', text: beside } },
      { type: 'content_block_stop', index: 1 },
    ]),
    { type: 'message_delta', delta: { stop_reason: finish }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ];
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events.map((event) => `data: ${JSON.stringify(event)}\n\n`).join(''); })() });
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  const texts: string[] = [];
  for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) errors.push(event.code);
    if (event instanceof TextDeltaEvent) texts.push(event.delta);
  }
  return { calls, errors, texts };
}

const read = (calls: ToolCall[]): string[] => calls.map((call) => {
  try {
    return JSON.stringify(call.parsedArguments());
  } catch (error) {
    return error instanceof PrismError ? error.code : `raw:${String(error)}`;
  }
});

it.each([
  ['with no text after it', [], 'tool_use'],
  ['with only empty text after it', [''], 'tool_use'],
  ['in a reply cut off by the limit', [], 'max_tokens'],
] as [string, string[], string][])('input given at the start, %s, is the input', async (_label, text, finish) => {
  expect(read(await received({ path: 'x' }, text, finish))).toEqual(['{"path":"x"}']);
});

it.each([['an object', { path: 'x' }], ['a list', [1]]] as [string, JsonValue][])('input at the start that is %s, with text after it: the stream fails, with no call', async (_label, input) => {
  const { calls, errors } = await streamed(input, ['{"path":', '"y"}']);
  expect({ calls: read(calls), errors }).toEqual({ calls: [], errors: ['stream_decode_error'] });
});

it.each([
  ['the whole input as one piece of text', ['{"path":"y"}']],
  ['one piece of text that is only a space', [' ']],
  ['an empty piece, then the whole input as text', ['', '{"path":"y"}']],
] as [string, string[]][])('input at the start that is an object, then %s: the stream fails, with no call', async (_label, text) => {
  const { calls, errors } = await streamed({ path: 'x' }, text);
  expect({ calls: read(calls), errors }).toEqual({ calls: [], errors: ['stream_decode_error'] });
});

it.each([
  ['input left out', undefined, [{ text: '{"path":"y"}' }]],
  ['input given at the start', { path: 'x' }, [{ text: '{"path":"y"}' }]],
  ['then input text', undefined, [{ text: '{"path":' }, '"y"}']],
  ['that is empty', undefined, [{ text: '' }]],
] as [string, JsonValue | undefined, Piece[]][])("a text piece at the call's block, %s: the stream fails, with no call and no text", async (_label, input, text) => {
  const { calls, errors, texts } = await streamed(input, text);
  expect({ calls: read(calls), errors, texts }).toEqual({ calls: [], errors: ['stream_decode_error'], texts: [] });
});

it("control: a text block beside the call gives its text, and the call is given", async () => {
  const { calls, errors, texts } = await streamed(undefined, [], 'tool_use', 'hi');
  expect({ calls: read(calls), errors, texts }).toEqual({ calls: ['{}'], errors: [], texts: ['hi'] });
});

it.each([['a list', [1]], ['text', 'x'], ['a number', 0], ['false', false]] as [string, JsonValue][])('input at the start that is %s cannot be read', async (_label, input) => {
  expect(read(await received(input, []))).toEqual(['malformed_tool_call_arguments']);
});

it.each([['empty text', ''], ['an empty list', []]] as [string, JsonValue][])('input at the start that is %s, with text after it: the text is the input', async (_label, input) => {
  expect(read(await received(input, ['{"path":', '"y"}']))).toEqual(['{"path":"y"}']);
});

it.each([['left out', undefined], ['null', null], ['empty text', ''], ['an empty list', []]] as [string, JsonValue | undefined][])('input at the start that is %s is none', async (_label, input) => {
  expect(read(await received(input, []))).toEqual(['{}']);
});

it('input given at the start is sent back with the call', async () => {
  const bodies: JsonObject[] = [];
  const reply = { id: 'x', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
  const transport: HttpTransport = (request) => { bodies.push(JSON.parse(String(request.body)) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  await Prism.text().using('anthropic', 'm', { apiKey: 'k', transport }).withMessages([new UserMessage('q'), new AssistantMessage('', await received({ path: 'x' }, [])), new ToolResultMessage([new ToolResult(ID, 'lookup', {}, 'r')]), new UserMessage('next')]).asText();
  expect((bodies[0]!.messages as JsonObject[]).flatMap((message) => message.content as JsonObject[]).filter((block) => block.type === 'tool_use').map((block) => JSON.stringify(block.input))).toEqual(['{"path":"x"}']);
});
