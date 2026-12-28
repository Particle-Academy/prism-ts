import { describe, expect, it } from 'vitest';
import { ErrorEvent, Prism, Tool, ToolCallEvent } from '../src/index.js';
import type { HttpStreamTransport, JsonObject, StreamEvent } from '../src/index.js';

// A streamed reply whose first tool call fragment has no name, and that never
// gives one, names no tool: the app gets an error and no call, so nothing runs
// and nobody is asked to approve anything.
//
// This package runs no tools itself. The app here runs the calls it allows
// without asking, and asks a person about every other call it is given, one
// with no name included. Assertions read only what ran, what was asked and the
// error codes.

type Provider = 'openai' | 'mistral';
type Fragment = { index?: number; id?: string; function: { name?: string; arguments: string } };

async function app(provider: Provider, fragments: Fragment[]): Promise<{ ran: string[]; asked: string[]; errors: string[] }> {
  const got = { ran: [] as string[], asked: [] as string[], errors: [] as string[] };
  const lookup = new Tool().as('lookup').for('Look it up').withStringParameter('q', 'What').using((args) => { got.ran.push(`lookup ${JSON.stringify(args)}`); return 'found'; });
  const remove = new Tool().as('delete_all').for('Delete it').withStringParameter('q', 'What').using((args) => { got.ran.push(`delete_all ${JSON.stringify(args)}`); return 'gone'; });

  const chunk = (delta: JsonObject, finish: string | null = null): string => `data: ${JSON.stringify({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const body = `${fragments.map((fragment) => chunk({ tool_calls: [{ type: 'function', ...fragment }] })).join('')}${chunk({}, 'tool_calls')}data: [DONE]\n\n`;
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const options = provider === 'openai' ? { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' } : {};

  for await (const event of Prism.text().using(provider, 'm', { apiKey: 'k', streamTransport, ...options }).withPrompt('p').withTools([lookup, remove]).asStream() as AsyncIterable<StreamEvent>) {
    if (event instanceof ErrorEvent) got.errors.push(event.code);
    if (!(event instanceof ToolCallEvent)) continue;
    if (event.toolCall.name === 'lookup') await lookup.handle(event.toolCall.parsedArguments());
    else got.asked.push(event.toolCall.name);
  }

  return got;
}

const ID = 'call0000a';
describe.each(['openai', 'mistral'] as const)('%s: the first fragment of the reply has no name, and none follows', (provider) => {
  it.each([
    ['with an index', { index: 0, id: ID }, { index: 0 }],
    ['with an id and no index', { id: ID }, { id: ID }],
    ['with neither', {}, {}],
  ] as [string, Omit<Fragment, 'function'>, Omit<Fragment, 'function'>][])('%s: no tool runs and nobody is asked', async (_label, first, next) => {
    const call = (name?: string): Fragment[] => [{ ...first, function: { ...(name === undefined ? {} : { name }), arguments: '{"q":' } }, { ...next, function: { arguments: '"a"}' } }];

    // Control: the same fragments with a name run the one tool, and ask about the other.
    expect(await app(provider, call('lookup'))).toEqual({ ran: ['lookup {"q":"a"}'], asked: [], errors: [] });
    expect(await app(provider, call('delete_all'))).toEqual({ ran: [], asked: ['delete_all'], errors: [] });

    expect(await app(provider, call())).toEqual({ ran: [], asked: [], errors: ['invalid_tool_call_id'] });
  });
});
