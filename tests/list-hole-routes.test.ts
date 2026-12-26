import { describe, expect, it } from 'vitest';
import {
  AssistantMessage,
  EnumSchema,
  Prism,
  PrismError,
  Tool,
  ToolCall,
  ToolResult,
  ToolResultMessage,
  UserMessage,
} from '../src/index.js';
import type { HttpTransport, JsonObject, Message, TextPendingRequest } from '../src/index.js';

// A list the host built with a hole in it is never sent with the hole
// rewritten to null. Checked on every route, for a value placed in the request
// being built and for one in the history being replayed: the code, the exact
// message with its path, and that no request left. A stored call whose
// arguments hold such a list is sent with {} beside its one result, as every
// call whose arguments cannot be read, and refused while it has none.

type Route = 'openai' | 'anthropic' | 'mistral' | 'chat_completions' | 'compatible';
const ROUTES: Route[] = ['openai', 'anthropic', 'mistral', 'chat_completions', 'compatible'];

/** A provider option each route copies into its body. */
const OPTION: Record<Route, string> = {
  openai: 'metadata',
  anthropic: 'metadata',
  mistral: 'reasoning_effort',
  chat_completions: 'text_verbosity',
  compatible: 'text_verbosity',
};
const OPTION_KEY: Record<Route, string> = {
  openai: 'metadata',
  anthropic: 'metadata',
  mistral: 'reasoning_effort',
  chat_completions: 'verbosity',
  compatible: 'verbosity',
};
const SCHEMA_AT: Record<Route, string> = {
  openai: '$.tools[0].parameters',
  anthropic: '$.tools[0].input_schema',
  mistral: '$.tools[0].function.parameters',
  chat_completions: '$.tools[0].function.parameters',
  compatible: '$.tools[0].function.parameters',
};
/** Responses and Anthropic encode a structured result into a string on its own; Chat formats carry it in the body. */
const RESULT_AT: Record<Route, string> = {
  openai: '$.v[1]',
  anthropic: '$.v[1]',
  mistral: '$.messages[2].content.v[1]',
  chat_completions: '$.messages[2].content.v[1]',
  compatible: '$.messages[2].content.v[1]',
};

/** ['x', <hole>, 'z']: index 1 was never assigned. */
function holed(): string[] {
  const list: string[] = ['x'];
  list[2] = 'z';
  return list;
}

const unencodable = (path: string): { code: string; message: string; requests: number } => ({
  code: 'canonical_json_unencodable',
  message: `Cannot canonically encode undefined at ${path}: JSON.stringify would drop or rewrite it. Use an explicit null if the key should carry null, or omit the key entirely.`,
  requests: 0,
});

/** The tool calls and tool results of a request, in order: the arguments as sent, and the result. */
function callsAndResults(route: Route, body: JsonObject): unknown[] {
  if (route === 'openai') return (body.input as JsonObject[]).flatMap((item): unknown[] => (item.type === 'function_call' ? [{ call: item.call_id, args: item.arguments }] : item.type === 'function_call_output' ? [{ result: item.call_id, text: item.output }] : []));
  const messages = body.messages as JsonObject[];
  if (route === 'anthropic') return messages.flatMap((message) => (Array.isArray(message.content) ? message.content as JsonObject[] : [])).flatMap((block): unknown[] => (block.type === 'tool_use' ? [{ call: block.id, args: JSON.stringify(block.input) }] : block.type === 'tool_result' ? [{ result: block.tool_use_id, text: block.content }] : []));
  return messages.flatMap((message): unknown[] => (message.role === 'tool' ? [{ result: message.tool_call_id, text: message.content }] : ((message.tool_calls ?? []) as { id: string; function: JsonObject }[]).map((call) => ({ call: call.id, args: call.function.arguments }))));
}

async function send(route: Route, shape: (pending: TextPendingRequest) => TextPendingRequest, bodies: JsonObject[] = []): Promise<{ code: string; message: string; requests: number } | { sent: number }> {
  let requests = 0;
  const transport: HttpTransport = (request) => {
    requests += 1;
    bodies.push(JSON.parse(String(request.body)) as JsonObject);
    return Promise.reject(new Error('a request left'));
  };
  const pending = route === 'compatible'
    ? Prism.text().using('openai', 'm', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', transport })
    : route === 'chat_completions'
      ? Prism.text().using('openai', 'm', { apiKey: 'k', apiFormat: 'chat_completions', transport })
      : Prism.text().using(route, 'm', { apiKey: 'k', transport });
  try {
    await shape(pending).asText();
  } catch (error) {
    if (error instanceof PrismError) return { code: error.code, message: error.message, requests };
  }
  return { sent: requests };
}

describe('control: the same lists with every index assigned are sent', () => {
  const full = ['x', 'y', 'z'];
  it.each(ROUTES)('%s', async (route) => {
    const tool = new Tool().as('f').for('d').withParameter(new EnumSchema('e', 'd', full)).using(() => 'ok');
    const history: Message[] = [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: full })]),
      new ToolResultMessage([new ToolResult('a', 'f', {}, { v: full })]),
      new UserMessage('e'),
    ];

    expect(await send(route, (pending) => pending.withPrompt('q').withProviderOptions({ [OPTION[route]]: full }))).toEqual({ sent: 1 });
    expect(await send(route, (pending) => pending.withPrompt('q').withTools([tool]))).toEqual({ sent: 1 });
    expect(await send(route, (pending) => pending.withMessages(history))).toEqual({ sent: 1 });
  });
});

describe('a host-built list with a hole is refused on every route, sending nothing', () => {
  for (const route of ROUTES) {
    it(`${route}: build, in a provider option`, async () => {
      expect(await send(route, (pending) => pending.withPrompt('q').withProviderOptions({ [OPTION[route]]: holed() })))
        .toEqual(unencodable(`$.${OPTION_KEY[route]}[1]`));
    });

    it(`${route}: build, in a tool's schema`, async () => {
      const tool = new Tool().as('f').for('d').withParameter(new EnumSchema('e', 'd', holed())).using(() => 'ok');

      expect(await send(route, (pending) => pending.withPrompt('q').withTools([tool])))
        .toEqual(unencodable(`${SCHEMA_AT[route]}.properties.e.enum[1]`));
    });

    it(`${route}: replay, in a tool result`, async () => {
      const history: Message[] = [
        new UserMessage('q'),
        new AssistantMessage('', [new ToolCall('a', 'f', {})]),
        new ToolResultMessage([new ToolResult('a', 'f', {}, { v: holed() })]),
        new UserMessage('e'),
      ];

      expect(await send(route, (pending) => pending.withMessages(history))).toEqual(unencodable(RESULT_AT[route]));
    });

    it(`${route}: replay, in a tool call's arguments: sent with {} beside its one result, refused without one`, async () => {
      const call = new ToolCall('a', 'f', { q: holed() });
      const unreadable = { code: 'malformed_tool_call_arguments', message: 'Tool call arguments for tool f are not valid JSON.' };
      // What an application reads before it runs the tool: nothing to run it with.
      expect(() => call.parsedArguments()).toThrow(expect.objectContaining(unreadable));

      const waiting: Message[] = [new UserMessage('q'), new AssistantMessage('', [call])];
      expect(await send(route, (pending) => pending.withMessages([...waiting, new UserMessage('e')]))).toEqual({ ...unreadable, requests: 0 });

      const bodies: JsonObject[] = [];
      const answered = [...waiting, new ToolResultMessage([new ToolResult('a', 'f', {}, 'ok')]), new UserMessage('e')];
      expect(await send(route, (pending) => pending.withMessages(answered), bodies)).toEqual({ sent: 1 });
      expect(bodies.map((body) => callsAndResults(route, body))).toEqual([[{ call: 'a', args: '{}' }, { result: 'a', text: 'ok' }]]);
    });
  }
});
