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
      ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
    });

    it(`${route}: a malformed call no result answers at all is refused, sending nothing`, async () => {
      expect(await send(route, [
        new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]), new UserMessage('end'),
      ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
    });

    it(`${route}: a malformed call answered after it is still sent`, async () => {
      expect(await send(route, [
        new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]),
        new ToolResultMessage([new ToolResult('a', 'f', {}, 'answer')]), new UserMessage('end'),
      ])).toEqual({ code: null, requests: 1 });
    });
  }

  it('anthropic: a tool_result inside a later ASSISTANT message (stored blocks) does not answer the call', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'), new AssistantMessage('', [new ToolCall('a', 'f', BAD)]),
      new UserMessage('next'),
      new AssistantMessage('t', [], { content_blocks: [{ type: 'text', text: 't' }, { type: 'tool_result', tool_use_id: 'a', content: 'x' }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
  });

  it('anthropic: a stored tool_use with malformed input and no tool_result after it is refused', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'), new ToolResultMessage([new ToolResult('toolu_x', 'f', {}, 'early')]),
      new AssistantMessage('t', [], { content_blocks: [{ type: 'fallback' }, { type: 'tool_use', id: 'toolu_x', name: 'f', input: BAD }] }),
      new UserMessage('end'),
    ])).toEqual({ code: 'malformed_tool_call_arguments', requests: 0 });
  });
});
