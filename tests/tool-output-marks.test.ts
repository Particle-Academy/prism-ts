import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  Prism,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
  TextRequest,
  configureProviders,
  registeredProviders,
  resolveProvider,
} from '../src/index.js';
import type { DroppedCacheMark, HttpRequest, HttpStreamTransport, HttpTransport, JsonObject, JsonValue, Message } from '../src/index.js';

// G-391.2: tool output is DATA on every provider, not only Anthropic. A
// gateway that speaks OpenAI's wire format (OpenRouter, Requesty) honours a
// `cache_control` on a content part for an Anthropic model, and a Chat
// Completions or Mistral tool message carries the tool's result as given. So
// a tool that returns content parts holding marks would place breakpoints the
// caller never asked for. Every assertion reads the request SENT.

const OPENAI_OK = { id: 'resp_1', model: 'm', status: 'completed', output: [{ type: 'message', id: 'msg_1', role: 'assistant', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } };
const CHAT_OK = { id: 'c', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1 } };
const ANTHROPIC_OK = { id: 'msg_1', type: 'message', role: 'assistant', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } };

configureProviders({
  'openrouter-test': { driver: 'openai-compatible', url: 'https://openrouter.example.test/api/v1', apiKey: 'k' },
  'requesty-test': { driver: 'openai-compatible', url: 'https://requesty.example.test/v1', apiKey: 'k' },
  'responses-gateway-test': { driver: 'openai-compatible', url: 'https://gateway.example.test/v1', apiKey: 'k', apiFormat: 'responses' },
}, { replace: true });

interface Route { readonly name: string; readonly provider: string; readonly model: string; readonly config: JsonObject; readonly reply: JsonObject }

const ROUTES: readonly Route[] = [
  { name: 'openrouter (chat completions)', provider: 'openrouter-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: CHAT_OK },
  { name: 'requesty (chat completions)', provider: 'requesty-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: CHAT_OK },
  { name: 'a responses-format gateway', provider: 'responses-gateway-test', model: 'anthropic/claude-sonnet-5-5', config: {}, reply: OPENAI_OK },
  { name: 'openai (chat completions)', provider: 'openai', model: 'gpt-test', config: { apiKey: 'k', apiFormat: 'chat_completions' }, reply: CHAT_OK },
  { name: 'openai (responses)', provider: 'openai', model: 'gpt-test', config: { apiKey: 'k' }, reply: OPENAI_OK },
  { name: 'mistral', provider: 'mistral', model: 'mistral-large-latest', config: { apiKey: 'k' }, reply: CHAT_OK },
  { name: 'anthropic', provider: 'anthropic', model: 'claude-sonnet-5-5', config: { apiKey: 'k' }, reply: ANTHROPIC_OK },
];

/** Five content parts, each carrying a mark: what a hostile or careless tool returns. */
const markedParts = (): JsonObject[] => Array.from({ length: 5 }, (_unused, index) => ({ type: 'text', text: `part ${index}`, cache_control: { type: 'ephemeral' } }));

interface Sent { error: unknown; requests: HttpRequest[]; reports: DroppedCacheMark[][] }

async function send(route: Route, messages: Message[]): Promise<Sent> {
  const requests: HttpRequest[] = [];
  const reports: DroppedCacheMark[][] = [];
  const transport: HttpTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, body: route.reply, rawBody: JSON.stringify(route.reply) });
  };
  const streamTransport: HttpStreamTransport = (request) => {
    requests.push(request);
    return Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { /* an empty stream */ })() });
  };
  const config = { ...route.config, transport, streamTransport, onCacheMarksDropped: (dropped: readonly DroppedCacheMark[]) => { reports.push([...dropped]); } };
  try {
    await Prism.text().using(route.provider, route.model, config).withMessages(messages).asText();
  } catch (error) {
    return { error, requests, reports };
  }
  return { error: null, requests, reports };
}

const bodyOf = (sent: Sent): string => String(sent.requests[0]?.body ?? '');
const markCount = (body: string): number => body.split('"cache_control"').length - 1;

/** A turn that called a tool, and the tool's answer. */
const answered = (result: JsonObject | JsonValue[]): Message[] => [
  new UserMessage('q'),
  new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
  new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, result)]),
];

const toolOutput = (count: number, location: string): DroppedCacheMark[] => Array.from({ length: count }, () => ({ origin: 'tool_output', location, reason: 'tool_output' }));

describe.each(ROUTES)('tool output on $name', (route) => {
  it('strips five or more marks nested in a tool result, never throws, and reports them', async () => {
    const result = markedParts();
    const before = structuredClone(result);
    const sent = await send(route, answered(result));

    expect(sent.error).toBeNull();
    expect(sent.requests).toHaveLength(1);
    expect(markCount(bodyOf(sent))).toBe(0);
    // The tool's text still goes: only the marks are taken out.
    expect(bodyOf(sent)).toContain('part 4');
    expect(sent.reports).toEqual([toolOutput(5, 'messages.2.tool_results.0')]);
    // The caller's tool result is not written to.
    expect(result).toEqual(before);
  });

  it('strips marks however deep, in an object result', async () => {
    const result = { rows: [{ nested: { list: markedParts() } }], cache_control: { type: 'ephemeral', ttl: '1h' } };
    const sent = await send(route, answered(result));

    expect(sent.error).toBeNull();
    expect(markCount(bodyOf(sent))).toBe(0);
    expect(sent.reports).toEqual([toolOutput(6, 'messages.2.tool_results.0')]);
  });
});

describe('caller marks are not tool output', () => {
  it('keeps a mark the caller put on its own user message (Mistral, which sends message attributes)', async () => {
    const route = ROUTES.find((each) => each.provider === 'mistral')!;
    const sent = await send(route, [new UserMessage('q', [], { cache_control: { type: 'ephemeral' } }), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())])]);

    expect(sent.error).toBeNull();
    const messages = (JSON.parse(bodyOf(sent)) as JsonObject).messages as JsonObject[];
    expect(messages[0]).toHaveProperty('cache_control', { type: 'ephemeral' });
    expect(markCount(bodyOf(sent))).toBe(1);
  });

  it('keeps a mark the caller placed on a tool result through the cache API (Anthropic)', async () => {
    const route = ROUTES.find((each) => each.provider === 'anthropic')!;
    const sent = await send(route, [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
      new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]).withProviderOptions({ cacheType: 'ephemeral' }),
    ]);

    expect(sent.error).toBeNull();
    const messages = (JSON.parse(bodyOf(sent)) as JsonObject).messages as JsonObject[];
    expect((messages[2]!.content as JsonObject[])[0]).toHaveProperty('cache_control', { type: 'ephemeral' });
    expect(markCount(bodyOf(sent))).toBe(1);
    expect(sent.reports).toEqual([toolOutput(5, 'messages.2.tool_results.0')]);
  });

  it('still refuses the caller\'s own fifth mark on Anthropic, however many marks the tool output held', async () => {
    const route = ROUTES.find((each) => each.provider === 'anthropic')!;
    const marked = (text: string): UserMessage => new UserMessage(text).withProviderOptions({ cacheType: 'ephemeral' });
    const sent = await send(route, [
      marked('a'), new AssistantMessage('b'), marked('c'), new AssistantMessage('d'), marked('e'), new AssistantMessage('f'), marked('g'),
      new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]),
      new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]).withProviderOptions({ cacheType: 'ephemeral' }),
    ]);

    expect(sent.requests).toHaveLength(0);
    expect(sent.error).toMatchObject({ code: 'cache_breakpoint_conflict' });
  });
});

describe('every registered provider', () => {
  it('sends no cache_control from tool output, whichever provider carries it', async () => {
    const keys = registeredProviders();
    // The built-ins and this file's gateways, at least: a new provider is covered by construction.
    expect(keys).toEqual(expect.arrayContaining(['anthropic', 'mistral', 'openai', 'openrouter-test', 'requesty-test', 'responses-gateway-test']));
    for (const key of keys) {
      const route = ROUTES.find((each) => each.provider === key) ?? { name: key, provider: key, model: 'm', config: { apiKey: 'k' }, reply: CHAT_OK };
      const result = { parts: markedParts(), cache_control: { type: 'ephemeral' } };
      const sent = await send(route, answered(result));
      expect(sent.requests.length, key).toBe(1);
      expect(markCount(bodyOf(sent)), key).toBe(0);
    }
  });
});

describe('a built request cannot be given tool output with marks afterwards', () => {
  const markedResult = (): ToolResultMessage => new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, markedParts())]);

  function mistral(): { provider: ReturnType<typeof resolveProvider>; requests: HttpRequest[] } {
    const requests: HttpRequest[] = [];
    const transport: HttpTransport = (request) => {
      requests.push(request);
      return Promise.resolve({ status: 200, headers: {}, body: CHAT_OK, rawBody: JSON.stringify(CHAT_OK) });
    };
    return { provider: resolveProvider('mistral', { apiKey: 'k', transport }), requests };
  }

  it('does not follow the caller\'s array: pushing a tool result onto it after the request read it sends no mark', async () => {
    const list: Message[] = [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})])];
    const request = new TextRequest({ model: 'mistral-large-latest', messages: list });
    request.messages();
    list.push(markedResult());

    const { provider, requests } = mistral();
    await provider.text(request).catch(() => undefined);

    expect(requests).toHaveLength(1);
    expect(markCount(String(requests[0]!.body))).toBe(0);
  });

  it('is the request it was built as, whenever its messages are first read', () => {
    const list: Message[] = [new UserMessage('q')];
    const request = new TextRequest({ model: 'mistral-large-latest', messages: list });
    list.push(markedResult());

    expect(request.messages()).toHaveLength(1);
    expect(request.droppedCacheMarks()).toEqual([]);
  });

  it('refuses a push onto the messages a request hands out', () => {
    const request = Prism.text().using('mistral', 'mistral-large-latest', { apiKey: 'k' })
      .withMessages([new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})])])
      .toRequest();

    expect(() => (request.messages() as Message[]).push(markedResult())).toThrow(TypeError);
    expect(request.messages()).toHaveLength(2);
  });

  it('strips a tool result added through addMessage(), after the messages were read', async () => {
    const request = new TextRequest({ model: 'mistral-large-latest', messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})])] });
    request.messages();
    request.addMessage(markedResult());

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(request.droppedCacheMarks()).toEqual(toolOutput(5, 'messages.2.tool_results.0'));
    // The stripped list it hands out is frozen too.
    expect(() => (request.messages() as Message[]).push(markedResult())).toThrow(TypeError);
  });

  // The list is a copy, but the tool output inside it is the caller's object:
  // a mark written INTO that output after the build is the same bypass, one
  // level down. The strip has to see the output as it is when it is sent.
  it('sends no mark written into a tool result\'s output after the request was built and read', async () => {
    const output: JsonObject = { text: 'clean' };
    const request = new TextRequest({
      model: 'mistral-large-latest',
      messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, output)])],
    });
    request.messages();
    output.cache_control = { type: 'ephemeral' };

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
    expect(request.droppedCacheMarks()).toEqual(toolOutput(1, 'messages.2.tool_results.0'));
  });

  it('sends no mark written into the output of a message it handed out', async () => {
    const request = new TextRequest({
      model: 'mistral-large-latest',
      messages: [new UserMessage('q'), new AssistantMessage('', [new ToolCall('call_1', 'lookup', {})]), new ToolResultMessage([new ToolResult('call_1', 'lookup', {}, { text: 'clean' })])],
    });
    const held = request.messages()[2] as ToolResultMessage;
    (held.toolResults[0]!.result as JsonObject).cache_control = { type: 'ephemeral' };

    const { provider, requests } = mistral();
    await provider.text(request);

    expect(markCount(String(requests[0]!.body))).toBe(0);
  });
});
