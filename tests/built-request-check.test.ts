import { describe, expect, it, vi } from 'vitest';
import {
  AssistantMessage,
  Prism,
  PrismError,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';
import { refuseUnansweredStandIns } from '../src/providers/anthropic/maps/message-map.js';

/** An answer to a call whose arguments cannot be read: one of the texts Prism packages write for it. */
const RECORDED = (name: string): string => `Tool call arguments for tool ${name} are not valid JSON`;

// The checks on the BUILT request are a second line: they must refuse a
// request whose pairing is wrong on the wire even when the conversation-level
// rule (replayableMessages) is wrong. Here that rule is replaced by one that
// treats EVERY call as answered (the b7a50b0 audit's M01, and worse), so each
// refusal below can only come from the check on the request built.
vi.mock('../src/value-objects/messages/replayable-messages.js', async () => {
  const { AssistantMessage: Assistant } = await import('../src/value-objects/messages/assistant-message.js');
  return {
    replayableMessages: (messages: readonly Message[]): Message[] => messages.map((message) => (message.type === 'assistant'
      ? new Assistant(message.content, message.toolCalls.map((call) => call.withoutMalformedArguments()), message.additionalContent, message.toolApprovalRequests)
      : message)),
  };
});

type Route = 'openai' | 'anthropic' | 'mistral' | 'chat_completions';
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'c1', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
  chat_completions: { id: 'c1', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};
const BAD = '{bad';

async function send(route: Route, messages: Message[]): Promise<{ code: string | null; requests: number }> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => {
    sent.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: BODIES[route], rawBody: JSON.stringify(BODIES[route]) });
  };
  const pending = route === 'chat_completions'
    ? Prism.text().using('openai', 'm', { apiKey: 'sk-test', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : Prism.text().using(route, 'm', { apiKey: 'k', transport });
  try {
    await pending.withMessages(messages).asText();
  } catch (error) {
    return { code: error instanceof PrismError ? error.code : String(error), requests: sent.length };
  }
  return { code: null, requests: sent.length };
}

describe('the pairing is checked on the request built, whatever the conversation-level rule decided', () => {
  for (const route of ['openai', 'anthropic', 'mistral', 'chat_completions'] as const) {
    it(`${route}: O2, a malformed call whose only result comes before it is refused, sending nothing`, async () => {
      expect(await send(route, [
        new UserMessage('q'), new ToolResultMessage([new ToolResult('a', 'f', {}, 'early')]),
        new AssistantMessage('', [new ToolCall('a', 'f', BAD)]), new UserMessage('end'),
      // On Anthropic and OpenAI Responses the result is resolved first: it answers no call sent before it (on
      // Anthropic, no call of its own step).
      ])).toEqual({ code: route === 'openai' || route === 'anthropic' ? 'unresolved_tool_result' : 'malformed_tool_call_arguments', requests: 0 });
    });

    it(`${route}: a malformed call no result answers at all is refused, sending nothing`, async () => {
      expect(await send(route, [
        new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]), new UserMessage('end'),
      ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
    });

    it(`${route}: a malformed call answered after it is still sent`, async () => {
      expect(await send(route, [
        new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]),
        new ToolResultMessage([new ToolResult('a', 'f', {}, RECORDED('f'))]), new UserMessage('end'),
      ])).toEqual({ code: null, requests: 1 });
    });
  }

  it('anthropic: a result answering no call is refused as unresolved, before the malformed call beside it', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'an ordinary answer'), new ToolResult('ghost', 'f', {}, 'r')]), new UserMessage('end'),
    ])).toEqual({ code: 'unresolved_tool_result', requests: 0 });
  });

  it('anthropic: a tool_result inside a later ASSISTANT message (stored blocks) does not answer the call', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]),
      new UserMessage('next'),
      new AssistantMessage('t', [], { content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_result', tool_use_id: 'a', content: 'x' }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('anthropic: a stored tool_use with malformed input and no tool_result after it is refused', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'), new ToolResultMessage([new ToolResult('toolu_x', 'f', {}, 'early')]),
      new AssistantMessage('t', [], { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_x', name: 'f', input: BAD }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
  });
});

describe('anthropic: the built-request check itself (refuseUnansweredStandIns)', () => {
  const use = (id: string): JsonObject => ({ type: 'tool_use', id, name: 'f', input: {} });
  const answer = (id: string): JsonObject => ({ type: 'tool_result', tool_use_id: id, content: RECORDED('f') });
  const code = (items: JsonObject[], block: JsonObject): string | null => {
    try {
      refuseUnansweredStandIns(items, new Map([[block, new ToolCall('a', 'f', BAD)]]));
    } catch (error) {
      return error instanceof PrismError ? error.code : String(error);
    }
    return null;
  };

  it('passes a stand-in answered by a tool_result naming its id in a later user message', () => {
    const block = use('a');
    expect(code([{ role: 'assistant', content: [block] }, { role: 'user', content: [answer('a')] }], block)).toBeNull();
  });

  it('A02: refuses a stand-in when the only later tool_result names another id', () => {
    const block = use('a');
    expect(code([{ role: 'assistant', content: [block, use('b')] }, { role: 'user', content: [answer('b')] }], block)).toBe('malformed_tool_call_arguments');
  });

  it('A04: refuses a stand-in whose id a later tool_use takes before the tool_result naming it', () => {
    const block = use('a');
    expect(code([
      { role: 'assistant', content: [block] },
      { role: 'assistant', content: [use('a')] },
      { role: 'user', content: [answer('a')] },
    ], block)).toBe('malformed_tool_call_arguments');
  });

  it('A08: refuses a stand-in that is not in the request built', () => {
    expect(code([{ role: 'assistant', content: [use('a')] }, { role: 'user', content: [answer('a')] }], use('a'))).toBe('malformed_tool_call_arguments');
  });

  it('refuses a stand-in answered only in an earlier message', () => {
    const block = use('a');
    expect(code([{ role: 'user', content: [answer('a')] }, { role: 'assistant', content: [block] }], block)).toBe('malformed_tool_call_arguments');
  });
});

describe('anthropic: stored blocks are stand-ins, whatever the conversation-level rule decided', () => {
  it('A07: a stored tool_use with malformed input and no tool_result is refused', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [], { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_x', name: 'f', input: BAD }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('A09: a stored tool_use with input {} holding a malformed call nothing answers is refused', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('toolu_x', 'f', BAD)], { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_x', name: 'f', input: {} }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
  });

  it('a stored tool_use with input {} holding a malformed call that a later tool_result answers is sent', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('t', [new ToolCall('toolu_x', 'f', BAD)], { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_x', name: 'f', input: {} }] }),
      new ToolResultMessage([new ToolResult('toolu_x', 'f', {}, RECORDED('f'))]), new UserMessage('end'),
    ])).toEqual({ code: null, requests: 1 });
  });
});
