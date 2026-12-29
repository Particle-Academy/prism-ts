import { spawnSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';

// A value the application builds in memory can hold itself or nest without
// end. Every walk of a request, the search for cache marks among them, must
// come to an end on it: the request is refused, and nothing is sent.
//
// Each route and call runs in a process of its own with a time limit and a
// heap limit. A walk that never ends cannot be stopped from inside its own
// process, so a test timeout alone would hang with it.
const DIST = new URL('../dist/index.js', import.meta.url).href;
const HEAP_LIMIT_MB = 256;
const TIME_LIMIT_MS = 30_000;

const ROUTES = ['anthropic', 'openai', 'chat_completions', 'mistral'] as const;
const WAYS = ['text', 'structured', 'stream'] as const;

const TOO_DEEP = 'Cannot canonically encode a value nested more than 1000 levels deep.';
const REFUSED = { code: 'canonical_json_unencodable', message: TOO_DEEP, requests: 0 };
const SENT = { code: 'sent', message: '', requests: 1 };

const script = (route: string, way: string): string => `
  const { AssistantMessage, ObjectSchema, Prism, PrismError, StringSchema, ToolCall, ToolResult, ToolResultMessage, UserMessage } = await import(${JSON.stringify(DIST)});
  const route = ${JSON.stringify(route)};
  const way = ${JSON.stringify(way)};

  const nested = (levels, wrap) => {
    let value = 'x';
    for (let level = 0; level < levels; level += 1) value = wrap(value);
    return value;
  };
  const inObject = (inner) => ({ a: inner });
  const inList = (inner) => [inner];
  const selfObject = { a: 1 };
  selfObject.self = selfObject;
  const selfList = [1];
  selfList.push(selfList);
  const selfBelow = { list: [{ back: null }] };
  selfBelow.list[0].back = selfBelow;
  const shared = { a: [1, 2] };

  // Chat Completions sends no attribute of a user message, so the value goes
  // into a tool result there, which is sent as given and at the same level.
  const withValue = (value) => (route === 'chat_completions'
    ? [new UserMessage('q'), new AssistantMessage('', [new ToolCall('c1', 'f', {})]), new ToolResultMessage([new ToolResult('c1', 'f', {}, value)])]
    : [new UserMessage('q', [], { note: value })]);
  const cases = {
    selfObject: withValue(selfObject),
    selfList: withValue(selfList),
    selfBelow: withValue(selfBelow),
    hundredThousandObjects: withValue(nested(100000, inObject)),
    hundredThousandLists: withValue(nested(100000, inList)),
    shared: withValue([shared, shared, { again: shared }]),
    // The request, its list of messages and the message are three levels.
    atTheLimit: withValue(nested(997, inObject)),
    oneAbove: withValue(nested(998, inObject)),
    storedToolOutput: [
      new UserMessage('q'),
      new AssistantMessage('found', [], { content_blocks: [
        { type: 'server_tool_use', id: 'srvtoolu_1', name: 'web_search', input: { query: 'q' } },
        { type: 'web_search_tool_result', tool_use_id: 'srvtoolu_1', content: [selfObject] },
      ] }),
      new UserMessage('next'),
    ],
  };

  for (const [name, messages] of Object.entries(cases)) {
    if (name === 'storedToolOutput' && route !== 'anthropic') continue;
    let requests = 0;
    const count = () => { requests += 1; return Promise.reject(new Error('counted')); };
    const options = { apiKey: 'k', transport: count, streamTransport: count };
    const provider = route === 'chat_completions' ? 'openai' : route;
    if (route === 'chat_completions') Object.assign(options, { url: 'https://llm.example.test/v1', apiFormat: 'chat_completions' });
    let code = 'none';
    let message = '';
    try {
      if (way === 'structured') {
        const schema = new ObjectSchema('r', 'R', [new StringSchema('v', 'V')], { requiredFields: ['v'] });
        await Prism.structured().using(provider, 'm', options).withSchema(schema).withMessages(messages).asStructured();
      } else if (way === 'stream') {
        for await (const event of Prism.text().using(provider, 'm', options).withMessages(messages).asStream()) void event;
      } else {
        await Prism.text().using(provider, 'm', options).withMessages(messages).asText();
      }
    } catch (error) {
      if (error instanceof PrismError && requests === 0) { code = error.code; message = error.message; }
      else if (requests > 0) code = 'sent';
      else { code = 'other'; message = String(error); }
    }
    // One line per case, so that a case that never ends is the one missing.
    console.log(JSON.stringify([name, { code, message, requests }]));
  }
`;

describe('a value that holds itself, or nests past the limit, never reaches a provider and never hangs', () => {
  for (const route of ROUTES) {
    for (const way of WAYS) {
      it(`${route}, ${way}`, () => {
        const run = spawnSync(
          process.execPath,
          [`--max-old-space-size=${HEAP_LIMIT_MB}`, '--input-type=module', '-e', script(route, way)],
          { cwd: fileURLToPath(new URL('..', import.meta.url)), encoding: 'utf8', timeout: TIME_LIMIT_MS },
        );
        const seen: unknown = Object.fromEntries(run.stdout.split('\n').filter((line) => line !== '').map((line) => JSON.parse(line) as [string, unknown]));

        expect(seen).toMatchObject({
          selfObject: REFUSED,
          selfList: REFUSED,
          selfBelow: REFUSED,
          hundredThousandObjects: REFUSED,
          hundredThousandLists: REFUSED,
          shared: SENT,
          atTheLimit: SENT,
          oneAbove: REFUSED,
          ...(route === 'anthropic' ? { storedToolOutput: { code: 'unreplayable_stored_content', requests: 0 } } : {}),
        });
        expect(run.status).toBe(0);
      }, TIME_LIMIT_MS + 10_000);
    }
  }
});
