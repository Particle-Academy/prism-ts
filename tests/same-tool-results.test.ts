import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject } from '../src/index.js';

// Two calls of one tool in one turn: each keeps its own result in the request
// sent, whichever result is stored first. Read from the bytes sent: every call
// by its arguments, with the text of the result that carries its id.

type Route = 'anthropic' | 'responses' | 'chat_completions' | 'mistral';
const ROUTES: Route[] = ['anthropic', 'responses', 'chat_completions', 'mistral'];

async function sentBody(route: Route, results: ToolResult[], calls: ToolCall[]): Promise<JsonObject> {
  const sent: HttpRequest[] = [];
  const transport: HttpTransport = (request) => { sent.push(request); return Promise.reject(new Error('stop')); };
  const config = { apiKey: 'k', transport, ...(route === 'chat_completions' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {}) };
  await expect(Prism.text().using(route === 'anthropic' || route === 'mistral' ? route : 'openai', 'm', config)
    .withMessages([new UserMessage('q'), new AssistantMessage('', calls), new ToolResultMessage(results), new UserMessage('next')]).asText()).rejects.toThrow();
  expect(sent).toHaveLength(1);

  return JSON.parse(String(sent[0]!.body)) as JsonObject;
}

/** The calls and the results of a body, as the provider reads them: [tool, id, arguments] and [id, text]. */
function read(route: Route, body: JsonObject): { calls: [unknown, unknown, unknown][]; results: [unknown, unknown][] } {
  const items = (body.messages ?? body.input) as JsonObject[];
  if (route === 'responses') {
    return {
      calls: items.filter((item) => item.type === 'function_call').map((item) => [item.name, item.call_id, JSON.parse(String(item.arguments))]),
      results: items.filter((item) => item.type === 'function_call_output').map((item) => [item.call_id, item.output]),
    };
  }
  if (route === 'anthropic') {
    const blocks = items.flatMap((item) => item.content as JsonObject[]);
    return {
      calls: blocks.filter((block) => block.type === 'tool_use').map((block) => [block.name, block.id, block.input]),
      results: blocks.filter((block) => block.type === 'tool_result').map((block) => [block.tool_use_id, block.content]),
    };
  }
  return {
    calls: items.flatMap((item) => (item.tool_calls ?? []) as { id: string; function: JsonObject }[]).map((call) => [call.function.name, call.id, JSON.parse(String(call.function.arguments))]),
    results: items.filter((item) => item.role === 'tool').map((item) => [item.tool_call_id, item.content]),
  };
}

describe.each(ROUTES)('%s: two calls of one tool in one turn', (route) => {
  it.each([['in the order of the calls', false], ['in the other order', true]])('results stored %s: each call has its own', async (_label, turned) => {
    const resultId = (id: string): string | null => (route === 'responses' ? `call_${id}` : null);
    const calls = ['abcDEF123', 'xyzXYZ789'].map((id, at) => new ToolCall(id, 'lookup', { city: at === 0 ? 'Paris' : 'Rome' }, resultId(id)));
    const results = calls.map((call, at) => new ToolResult(call.id, 'lookup', { city: at === 0 ? 'Paris' : 'Rome' }, at === 0 ? 'rain in Paris' : 'sun in Rome', call.resultId));

    const wire = read(route, await sentBody(route, turned ? results.reverse() : results, calls));
    expect(wire.results).toHaveLength(2);
    expect(wire.calls.map(([tool, id, args]) => [tool, args, wire.results.filter(([of]) => of === id).map(([, text]) => text)])).toEqual([
      ['lookup', { city: 'Paris' }, ['rain in Paris']],
      ['lookup', { city: 'Rome' }, ['sun in Rome']],
    ]);
  });
});
