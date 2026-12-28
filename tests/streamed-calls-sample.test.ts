import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { AssistantMessage, ErrorEvent, Prism, PrismError, Tool, ToolCallEvent, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpStreamTransport, HttpTransport, JsonObject, ToolCall } from '../src/index.js';

// A fixed sample of every way a server can cut up to four pieces of tool calls
// into a stream, shared with the other languages. The generator knows which
// call each piece was meant for; the assertions read only what comes out.

interface Piece { index?: number; id?: string; name?: string; arguments: string }
interface Call { id?: string | null; name: string; arguments: string }
interface Stream { chunks: Piece[][]; meant: Call[]; exceptions: string[]; expected: { error?: string; calls?: Call[] } }
const fixture = JSON.parse(readFileSync(new URL('./fixtures/streamed-calls-sample.json', import.meta.url), 'utf8')) as { streams: Stream[]; exception_rows: (Omit<Stream, 'exceptions'> & { name: string })[] };

type Format = 'chat_completions' | 'mistral';
const pending = (format: Format, transports: { transport?: HttpTransport; streamTransport?: HttpStreamTransport }) => format === 'mistral'
  ? Prism.text().using('mistral', 'm', { apiKey: 'k', ...transports })
  : Prism.text().using('openai', 'm', { apiKey: 'k', url: 'https://llm.example.test/v1', apiFormat: 'chat_completions', ...transports });

async function received(format: Format, chunks: Piece[][]): Promise<{ calls: ToolCall[]; errors: string[] }> {
  const data = (delta: object, finish: string | null): string => `data: ${JSON.stringify({ id: 'c', model: 'm', choices: [{ index: 0, delta, finish_reason: finish }] })}\n\n`;
  const body = chunks.map((pieces) => data({ tool_calls: pieces.map(({ name, arguments: args, ...marks }) => ({ ...marks, type: 'function', function: { ...(name === undefined ? {} : { name }), arguments: args } })) }, null)).join('')
    + data({}, 'tool_calls') + 'data: [DONE]\n\n';
  const streamTransport: HttpStreamTransport = () => Promise.resolve({ status: 200, headers: {}, chunks: (async function* () { yield body; })() });
  const calls: ToolCall[] = [];
  const errors: string[] = [];
  for await (const event of pending(format, { streamTransport }).withPrompt('q').asStream()) {
    if (event instanceof ToolCallEvent) calls.push(event.toolCall);
    if (event instanceof ErrorEvent) errors.push(event.code);
  }

  return { calls, errors };
}

/** As the sample writes an outcome. An id the server did not send is made by Prism, and reads as null; no argument text reads as `{}`. */
function outcome(chunks: Piece[][], { calls, errors }: { calls: ToolCall[]; errors: string[] }): Stream['expected'] {
  const sent = new Set(chunks.flat().map((piece) => piece.id));
  const read = calls.map((call) => ({ id: sent.has(call.id) ? call.id : null, name: call.name, arguments: (call.arguments as string) || '{}' }));
  if (errors.length > 0) return { error: errors.join(' '), ...(read.length > 0 ? { calls: read } : {}) };

  return { calls: read };
}

describe.each(['chat_completions', 'mistral'] as const)('%s', (format) => {
  it('every stream of the sample comes out as in the other languages', async () => {
    const wrong = [];
    for (const { chunks, expected } of fixture.streams) {
      const got = outcome(chunks, await received(format, chunks));
      if (JSON.stringify(got) !== JSON.stringify(expected)) wrong.push({ chunks: JSON.stringify(chunks), got, expected });
    }
    expect(wrong).toEqual([]);
  });

  it('a stream gives exactly the calls that were meant, or fails, unless it is a named exception', async () => {
    const wrong = [];
    let right = 0;
    for (const { chunks, meant, exceptions } of fixture.streams) {
      const { calls, errors } = await received(format, chunks);
      const got = calls.map((call) => ({ name: call.name, arguments: call.arguments }));
      if (exceptions.length > 0) continue;
      if (errors.length > 0 ? calls.length > 0 : JSON.stringify(got) !== JSON.stringify(meant)) wrong.push({ chunks: JSON.stringify(chunks), got, meant });
      else if (errors.length === 0) right += 1;
    }
    expect(wrong).toEqual([]);
    expect(right).toBe(fixture.streams.filter((one) => one.exceptions.length === 0 && one.expected.calls !== undefined).length);
    expect(right).toBeGreaterThan(50);
  });

  // The app here asks a person about every call, runs it on a yes, and sends
  // the conversation back. What was shown is compared with what ran and with
  // the input in the request.
  it.each(fixture.exception_rows.map((row) => [row.name, row] as const))('a person sees the input that runs: %s', async (_name, { chunks, expected }) => {
    const result = await received(format, chunks);
    const shown: string[] = [];
    const ran: string[] = [];
    const results: ToolResult[] = [];
    const tool = (name: string): Tool => new Tool().as(name).for(name).withStringParameter('q', 'q').using((args) => { ran.push(`${name} ${JSON.stringify(args)}`); return 'ok'; });
    const tools = [tool('f'), tool('g')];
    for (const call of result.calls) {
      let input: JsonObject;
      try {
        input = call.parsedArguments();
      } catch (error) {
        if (!(error instanceof PrismError) || error.code !== 'malformed_tool_call_arguments') throw error;
        results.push(new ToolResult(call.id, call.name, {}, `Tool call arguments for tool ${call.name} are not valid JSON`));
        continue;
      }
      shown.push(`${call.name} ${JSON.stringify(input)}`);
      expect(ran).toHaveLength(shown.length - 1);
      results.push(new ToolResult(call.id, call.name, input, await tools.find((one) => one.name() === call.name)!.handle(call.parsedArguments()) as string));
    }
    expect(outcome(chunks, result)).toEqual({ calls: expected.calls!.map((call) => ({ ...call, arguments: call.arguments || '{}' })) });
    expect(shown.length).toBeGreaterThan(0);
    expect(ran).toEqual(shown);

    const sent: JsonObject[] = [];
    const reply = { id: 'x', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } };
    const transport: HttpTransport = (request) => { sent.push(JSON.parse(request.body) as JsonObject); return Promise.resolve({ status: 200, headers: {}, body: reply, rawBody: JSON.stringify(reply) }); };
    await pending(format, { transport }).withTools(tools).withMessages([new UserMessage('q'), new AssistantMessage('', result.calls), new ToolResultMessage(results)]).asText();
    const calls = (sent[0]!.messages as { tool_calls?: { id: string; function: { name: string; arguments: string } }[] }[]).flatMap((message) => message.tool_calls ?? []);
    const answered = new Set(results.filter((one) => one.result === 'ok').map((one) => one.toolCallId));
    expect(calls.filter((call) => answered.has(call.id)).map((call) => `${call.function.name} ${call.function.arguments === '' ? '{}' : call.function.arguments}`)).toEqual(shown);
  });
});
