import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AssistantMessage, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpStreamTransport, JsonObject, Message, StreamEvent } from '../src/index.js';

// A stored turn that switched models partway, with its calls held beside the
// content blocks and no tool_use among them, does not say which calls the
// serving model made. It is refused, and nothing is sent.
//
// The stored forms below are recorded, and read as fixtures.

const fixture = (name: string): Buffer => readFileSync(new URL(`./fixtures/${name}`, import.meta.url));
const PINS: Record<string, string> = {
  'fallback-stored-v0130.json': 'f14db341c3b3afa936b51042b97dfcdbb6a8814a257ccfb47b7ad8a77088fa70',
  'fallback-stored-v091.json': '6e5ed0f6e190d77af21676760d6fa50017d529574be1f154017e7944f012a951',
  'fallback-replay-head-2492603.json': '08fd2c86b01a6c8d661340028c91357d133235f475f273c634652c13219faca9',
};

type Published = { version: string; shapes: Record<string, { stored: JsonObject; replay: { body: string | null } }> };
const published = (name: string): Published => JSON.parse(fixture(name).toString('utf8')) as Published;
const before = JSON.parse(fixture('fallback-replay-head-2492603.json').toString('utf8')) as { bodies: Record<string, string> };

const OK = { id: 'msg_2', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
const R1X = [
  { type: 'thinking', thinking: 'a', signature: 's1' },
  { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: { q: 'a' } },
  { type: 'fallback' },
  { type: 'text', text: 'again' },
  { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: { q: 'b' } },
];

const UNPLACED = 'A stored reply switched models partway, and a tool call stored with it cannot be placed after the switch, so it cannot be told apart from a call of the model that declined the turn. Nothing was sent.';

async function replay(messages: Message[]): Promise<{ code: string | null; requests: number; body: string | null; message?: string }> {
  const sent: HttpRequest[] = [];
  try {
    await Prism.text().using('anthropic', 'm', {
      apiKey: 'k',
      transport: (request: HttpRequest) => { sent.push(request); return Promise.resolve({ status: 200, headers: {}, body: OK, rawBody: JSON.stringify(OK) }); },
    }).withMessages(messages).asText();
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, requests: sent.length, body: null, message: error.message };
  }
  return { code: null, requests: sent.length, body: String(sent[0]!.body) };
}

const answered = (stored: JsonObject, ids?: string[]): Message[] => {
  const turn = AssistantMessage.fromObject(stored);
  const calls = turn.toolCalls.filter((call) => ids === undefined || ids.includes(call.id));
  return [
    new UserMessage('q'),
    turn,
    ...(calls.length > 0 ? [new ToolResultMessage(calls.map((call) => new ToolResult(call.id, call.name, {}, `r ${call.id}`)))] : []),
    new UserMessage('e'),
  ];
};

describe('the fixtures are the bytes recorded', () => {
  it.each(Object.keys(PINS))('%s', (name) => {
    expect(createHash('sha256').update(fixture(name)).digest('hex')).toBe(PINS[name]);
  });
});

describe.each([['0.13.0', 'fallback-stored-v0130.json', 'v0130'], ['0.9.1', 'fallback-stored-v091.json', 'v091']] as const)('a stored turn, recorded form %#', (version, file, key) => {
  const shapes = published(file).shapes;

  it('is the version it says', () => {
    expect(published(file).version).toBe(version);
  });

  it('a reply that switched models partway, both calls answered: refused, sending nothing', async () => {
    expect(await replay(answered(shapes.R1x!.stored))).toEqual({ code: 'unreplayable_stored_content', requests: 0, body: null, message: UNPLACED });
  });

  it('a reply that switched models partway, only the serving call answered: refused, sending nothing', async () => {
    expect(await replay(answered(shapes.R1x!.stored, ['toolu_2']))).toEqual({ code: 'unreplayable_stored_content', requests: 0, body: null, message: UNPLACED });
  });

  it('control: a reply that switched models and made no call is sent byte for byte as before', async () => {
    expect(await replay(answered(shapes.fallbackNoCalls!.stored))).toEqual({ code: null, requests: 1, body: before.bodies[`${key} fallbackNoCalls`] });
  });

  it('control: a turn with no fallback is sent byte for byte as before', async () => {
    expect(await replay(answered(shapes.noFallback!.stored))).toEqual({ code: null, requests: 1, body: before.bodies[`${key} noFallback`] });
  });
});

describe('a reply that switched models partway, stored by this version', () => {
  const stored = async (): Promise<JsonObject> => {
    const first = { id: 'msg_1', model: 'm', content: R1X, stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };
    const response = await Prism.text().using('anthropic', 'm', {
      apiKey: 'k',
      transport: () => Promise.resolve({ status: 200, headers: {}, body: first, rawBody: JSON.stringify(first) }),
    }).withMessages([new UserMessage('q')]).asText();
    // Through JSON, as a store would keep it.
    return JSON.parse(JSON.stringify(response.messages.at(-1)!.toObject())) as JsonObject;
  };

  it('records where the serving call sits, and holds no declined call', async () => {
    const turn = await stored();
    const blocks = (turn.additional_content as JsonObject).content_blocks as JsonObject[];
    expect(blocks.map((block) => (block.type === 'tool_use' ? `tool_use:${String(block.id)}` : String(block.type))))
      .toEqual(['thinking', 'fallback', 'text', 'tool_use:toolu_2']);
    expect((turn.tool_calls as JsonObject[]).map((call) => call.id)).toEqual(['toolu_2']);
  });

  it('replays with only the serving call and its result', async () => {
    const outcome = await replay(answered(await stored()));
    expect(outcome.code).toBeNull();
    const messages = (JSON.parse(outcome.body!) as JsonObject).messages as JsonObject[];
    expect(messages[1]).toEqual({ role: 'assistant', content: [{ type: 'fallback' }, { type: 'text', text: 'again' }, { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: { q: 'b' } }] });
    expect(messages[2]).toEqual({ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_2', content: 'r toolu_2' }] });
  });
});

describe('a streamed reply that switched models partway', () => {
  const frames = (): string => [
    { type: 'message_start', message: { id: 'msg_1', model: 'm', usage: { input_tokens: 1, output_tokens: 0 } } },
    { type: 'content_block_start', index: 0, content_block: { type: 'thinking', thinking: '', signature: '' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'thinking_delta', thinking: 'a' } },
    { type: 'content_block_delta', index: 0, delta: { type: 'signature_delta', signature: 's1' } },
    { type: 'content_block_stop', index: 0 },
    { type: 'content_block_start', index: 1, content_block: { type: 'tool_use', id: 'toolu_1', name: 'lookup', input: {} } },
    { type: 'content_block_delta', index: 1, delta: { type: 'input_json_delta', partial_json: '{"q":"a"}' } },
    { type: 'content_block_stop', index: 1 },
    { type: 'content_block_start', index: 2, content_block: { type: 'fallback' } },
    { type: 'content_block_stop', index: 2 },
    { type: 'content_block_start', index: 3, content_block: { type: 'text', text: '' } },
    { type: 'content_block_delta', index: 3, delta: { type: 'text_delta', text: 'again' } },
    { type: 'content_block_stop', index: 3 },
    { type: 'content_block_start', index: 4, content_block: { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: {} } },
    { type: 'content_block_delta', index: 4, delta: { type: 'input_json_delta', partial_json: '{"q":"b"}' } },
    { type: 'content_block_stop', index: 4 },
    { type: 'message_delta', delta: { stop_reason: 'tool_use' }, usage: { output_tokens: 5 } },
    { type: 'message_stop' },
  ].map((event) => `event: ${event.type}\ndata: ${JSON.stringify(event)}\n\n`).join('');
  const events = async (): Promise<StreamEvent[]> => {
    const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield frames(); })() });
    const out: StreamEvent[] = [];
    for await (const event of Prism.text().using('anthropic', 'm', { apiKey: 'k', streamTransport }).withPrompt('q').asStream() as AsyncIterable<StreamEvent>) out.push(event);
    return out;
  };

  it('never yields the declined call, in any event, the end included', async () => {
    const all = await events();
    expect(all.map((event) => JSON.stringify(event.toObject())).filter((text) => text.includes('toolu_1'))).toEqual([]);
    expect(all.filter((event) => event instanceof ToolCallEvent).map((event) => (event as ToolCallEvent).toolCall.id)).toEqual(['toolu_2']);
  });

  it('a turn built from its events replays as its text and the serving call, with that call\'s result only', async () => {
    const all = await events();
    const text = all.map((event) => event.toObject()).filter((event) => event.type === 'text_complete').map((event) => String(event.text)).join('');
    const calls: ToolCall[] = all.filter((event): event is ToolCallEvent => event instanceof ToolCallEvent).map((event) => event.toolCall);
    const outcome = await replay(answered(new AssistantMessage(text, calls).toObject()));
    expect(outcome.code).toBeNull();
    const messages = (JSON.parse(outcome.body!) as JsonObject).messages as JsonObject[];
    expect(messages[1]).toEqual({ role: 'assistant', content: [{ type: 'text', text: 'again' }, { type: 'tool_use', id: 'toolu_2', name: 'lookup', input: { q: 'b' } }] });
    expect(messages[2]).toEqual({ role: 'user', content: [{ type: 'tool_result', tool_use_id: 'toolu_2', content: 'r toolu_2' }] });
  });
});

// A turn a caller builds, holding the fallback block, with a result for the
// declined call as well as the serving one: no result may go out without its
// call, and no declined call may go out at all, on any way of sending.
describe('a built turn that switched models, with a result for the declined call too', () => {
  const use = (id: string, q: string): JsonObject => ({ type: 'tool_use', id, name: 'lookup', input: { q } });
  const t1 = new ToolCall('toolu_1', 'lookup', { q: 'a' });
  const t2 = new ToolCall('toolu_2', 'lookup', { q: 'b' });
  const after: JsonObject[] = [{ type: 'fallback' }, { type: 'text', text: 'again' }];

  async function sent(way: 'text' | 'structured' | 'stream', calls: ToolCall[], blocks: JsonObject[]): Promise<{ code: string | null; requests: number }> {
    let requests = 0;
    const ok = { ...OK, content: [{ type: 'text', text: '{"v":"x"}' }] };
    const options = {
      apiKey: 'k',
      transport: () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, body: ok, rawBody: JSON.stringify(ok) }); },
      streamTransport: () => { requests += 1; return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield 'event: message_stop\ndata: {"type":"message_stop"}\n\n'; })() }); },
    };
    const messages: Message[] = [
      new UserMessage('q'),
      new AssistantMessage('again', calls, { content_blocks: blocks }),
      new ToolResultMessage([new ToolResult('toolu_1', 'lookup', {}, 'r1'), new ToolResult('toolu_2', 'lookup', {}, 'r2')]),
      new UserMessage('e'),
    ];
    try {
      if (way === 'text') await Prism.text().using('anthropic', 'm', options).withMessages(messages).asText();
      else if (way === 'structured') await Prism.structured().using('anthropic', 'm', options).withSchema(new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] })).withMessages(messages).asStructured();
      else for await (const event of Prism.text().using('anthropic', 'm', options).withMessages(messages).asStream() as AsyncIterable<StreamEvent>) void event;
    } catch (error) {
      if (!(error instanceof PrismError)) throw error;
      return { code: error.code, requests };
    }
    return { code: null, requests };
  }

  describe.each(['text', 'structured', 'stream'] as const)('%s', (way) => {
    it('both calls held, the blocks placing the serving call: refused, sending nothing', async () => {
      expect(await sent(way, [t1, t2], [...after, use('toolu_2', 'b')])).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
    });

    it('both calls held, the blocks placing neither: refused, sending nothing', async () => {
      expect(await sent(way, [t1, t2], after)).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
    });

    it('both calls held, the declined one ahead of the fallback block: refused, sending nothing', async () => {
      expect(await sent(way, [t1, t2], [use('toolu_1', 'a'), ...after, use('toolu_2', 'b')])).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
    });

    it('only the serving call held: the declined call\'s result answers no call, and is refused, sending nothing', async () => {
      expect(await sent(way, [t2], [...after, use('toolu_2', 'b')])).toEqual({ code: 'unresolved_tool_result', requests: 0 });
    });
  });
});
