import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// Anthropic reads a tool result only directly after the turn that called the
// tool. A stored conversation may hold a result after a message the person sent
// in between: the one result of the one call with its id is then sent directly
// after its call, before that message. Nothing else moves, no word changes, and
// the stored messages stay as they are. What is checked is the bytes sent.

const WAYS = ['text', 'structured', 'stream'] as const;
type Way = (typeof WAYS)[number];

async function send(way: Way, messages: Message[]): Promise<{ code: string | null; requests: number; sent: string[] }> {
  const requests: HttpRequest[] = [];
  const reply = { id: 'm', model: 'm', type: 'message', role: 'assistant', stop_reason: 'end_turn', content: [{ type: 'text', text: '{"v":"x"}' }], usage: { input_tokens: 1, output_tokens: 1 } } as unknown as JsonObject;
  const events = [
    { type: 'message_start', message: { id: 'm', model: 'm', usage: { input_tokens: 1, output_tokens: 1 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'text_delta', text: 'ok' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'message_delta', delta: { stop_reason: 'end_turn' }, usage: { output_tokens: 1 } },
    { type: 'message_stop' },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const transport: HttpTransport = (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
  const streamTransport: HttpStreamTransport = (request) => { requests.push(request); return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield events; })() }); };
  const options = { apiKey: 'k', transport, streamTransport };
  let code: string | null = null;
  try {
    if (way === 'text') await Prism.text().using('anthropic', 'm', options).withMessages(messages).asText();
    else if (way === 'structured') await Prism.structured().using('anthropic', 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).asStructured();
    else for await (const event of Prism.text().using('anthropic', 'm', options).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) if (event instanceof ErrorEvent) code = String(event.toObject().code);
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    code = error.code;
  }
  const body = requests[0] === undefined ? null : JSON.parse(String(requests[0].body)) as { messages: { role: string; content: JsonObject[] }[] };
  const read = (role: string, block: JsonObject): string => {
    if (block.type === 'tool_use') return `call ${String(block.id)} ${JSON.stringify(block.input)}`;
    return block.type === 'tool_result' ? `result ${String(block.tool_use_id)} ${String(block.content)}` : `${role} ${String(block.text)}`;
  };
  return { code, requests: requests.length, sent: (body?.messages ?? []).flatMap(({ role, content }) => content.map((block) => read(role, block))) };
}

const U = (text: string): Message => new UserMessage(text);
const T = (text: string): Message => new AssistantMessage(text);
const C = (...ids: string[]): Message => new AssistantMessage('', ids.map((id) => new ToolCall(id, 'lookup', { q: id })));
const R = (...ids: string[]): Message => new ToolResultMessage(ids.map((id) => new ToolResult(id, 'lookup', {}, `found ${id}`)));
const call = (id: string): string => `call ${id} {"q":"${id}"}`;
const LATER = '  Stop,\n\twait — é \u{1F600} "a" ';

describe.each(WAYS)('anthropic, %s: a stored result after a user message', (way) => {
  it.each([
    ['one call', [U('q'), C('a'), U(LATER), R('a'), U('e')], ['user q', call('a'), 'result a found a', `user ${LATER}`, 'user e']],
    ['two user messages between them', [U('q'), C('a'), U('one'), U('two'), R('a'), U('e')], ['user q', call('a'), 'result a found a', 'user one', 'user two', 'user e']],
    ['two calls of the turn, one result before the message and one after it', [U('q'), C('a', 'b'), R('a'), U('n'), R('b'), U('e')], ['user q', call('a'), call('b'), 'result a found a', 'result b found b', 'user n', 'user e']],
    ['two calls of the turn, both results after it', [U('q'), C('a', 'b'), U('n'), R('b', 'a'), U('e')], ['user q', call('a'), call('b'), 'result b found b', 'result a found a', 'user n', 'user e']],
    ['the last message of the conversation', [U('q'), C('a'), U('n'), R('a')], ['user q', call('a'), 'result a found a', 'user n']],
    ['arguments nobody can read', [U('q'), new AssistantMessage('', [new ToolCall('a', 'lookup', '{"q":')]), U('n'), R('a'), U('e')], ['user q', 'call a {}', 'result a found a', 'user n', 'user e']],
    ['another call of the turn that still waits', [U('q'), C('a', 'b'), U('n'), R('a'), U('e')], ['user q', call('a'), call('b'), 'result a found a', 'user n', 'user e']],
    ['a later turn with its own result', [U('q'), C('a'), U('n'), R('a'), C('b'), R('b'), U('e')], ['user q', call('a'), 'result a found a', 'user n', call('b'), 'result b found b', 'user e']],
  ] as [string, Message[], string[]][])('%s: sent directly after its call, and the stored messages are unchanged', async (_label, messages, expected) => {
    const before = JSON.stringify(messages.map((message) => message.toObject()));
    expect(await send(way, messages)).toEqual({ code: null, requests: 1, sent: expected });
    expect(JSON.stringify(messages.map((message) => message.toObject()))).toBe(before);
  });

  it.each([
    ['a second result after it', 'duplicate_tool_call_id', [U('q'), C('a'), R('a'), U('n'), R('a'), U('e')]],
    ['two results after the message', 'duplicate_tool_call_id', [U('q'), C('a'), U('n'), R('a', 'a'), U('e')]],
    ['an assistant message between them too', 'unresolved_tool_result', [U('q'), C('a'), U('n'), T('t'), R('a'), U('e')]],
    ['an id two calls hold', 'duplicate_tool_call_id', [U('q'), C('a'), U('n'), R('a'), C('a'), R('a'), U('e')]],
    ['a result that names no call', 'unresolved_tool_result', [U('q'), C('a'), R('a'), U('n'), R('b'), U('e')]],
  ] as [string, string, Message[]][])('%s: refused, sending nothing', async (_label, code, messages) => {
    expect(await send(way, messages)).toEqual({ code, requests: 0, sent: [] });
  });

  it('a call nothing answers: sent as before, and no result is made up', async () => {
    expect(await send(way, [U('q'), C('a'), U('n')])).toEqual({ code: null, requests: 1, sent: ['user q', call('a'), 'user n'] });
  });
});
