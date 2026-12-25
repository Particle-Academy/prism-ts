import { describe, expect, it } from 'vitest';
import { AssistantMessage, Prism, PrismError, ToolCall, ToolResult, ToolResultMessage, UserMessage } from '../src/index.js';
import type { HttpRequest, HttpTransport, JsonObject, Message } from '../src/index.js';
import { refuseAmbiguousStoredContent } from '../src/value-objects/messages/message-attributes.js';

// Keys are compared after case and compatibility folding: NFKC, full case
// folding (with the dotless and dotted i read as i), then NFKC again. A key
// that is pure ASCII is lower-cased, as before.

type Route = 'openai' | 'anthropic' | 'mistral' | 'chat_completions';
const ROUTES: readonly Route[] = ['openai', 'anthropic', 'mistral', 'chat_completions'];
const BODIES: Record<Route, JsonObject> = {
  openai: { id: 'r', model: 'm', status: 'completed', output: [{ type: 'message', status: 'completed', content: [{ type: 'output_text', text: 'ok' }] }], usage: { input_tokens: 1, output_tokens: 1 } },
  anthropic: { id: 'msg_1', model: 'm', content: [{ type: 'text', text: 'ok' }], stop_reason: 'end_turn', usage: { input_tokens: 1, output_tokens: 1 } },
  mistral: { id: 'c1', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
  chat_completions: { id: 'c1', object: 'chat.completion', model: 'm', choices: [{ index: 0, message: { role: 'assistant', content: 'ok' }, finish_reason: 'stop' }], usage: { prompt_tokens: 1, completion_tokens: 1, total_tokens: 2 } },
};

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

const FOLDED_RESERVED: readonly (readonly [string, string])[] = [
  ['dotless i (U+0131)', 'tool_call_ıd'],
  ['dotless i (U+0131) in input', 'ınput'],
  ['dotted capital I (U+0130)', 'tool_call_İd'],
  ['dotted capital I (U+0130) in function', 'functİon'],
  ['capital I with a combining dot above', 'İnput'],
  ['small i with a combining dot above', 'call_i̇d'],
  ['long s (U+017F)', 'tool_uſe_id'],
  ['fullwidth letters with a dotless i', 'ｆunctıon'],
  ['fullwidth letters with a dotted capital I', 'ｔｏｏｌ_ｕｓｅ_İd'],
  ['mathematical bold letters with a dotless i', '\u{1D41C}all_ıd'],
  // Compatibility forms of a capital letter with no lower-case mapping of
  // their own: only NFKC before case folding brings them to a lower-case key.
  ['script capital R (U+211B)', '\u211Bole'],
  ['black-letter capital R (U+211C)', '\u211Cole'],
  ['double-struck capital R (U+211D)', '\u211Dole'],
  ['modifier capital R (U+1D3F)', '\u1D3Fole'],
  ['mathematical bold capital R (U+1D411)', '\u{1D411}ole'],
  ['double-struck capital C (U+2102)', '\u2102ontent'],
  ['black-letter capital C (U+212D)', '\u212Dall_id'],
  ['modifier capital T (U+1D40)', '\u1D40ype'],
  ['mathematical script capital T (U+1D4AF)', '\u{1D4AF}ool_calls'],
  ['double-struck capital T (U+1D54B)', '\u{1D54B}ool_use_id'],
  ['script capital F (U+2131)', '\u2131unction'],
  ['modifier capital A (U+1D2C)', '\u1D2Crguments'],
  ['script capital I (U+2110)', '\u2110nput'],
  ['black-letter capital I (U+2111)', '\u2111nput'],
  ['modifier capital O (U+1D3C)', '\u1D3Cutput'],
  ['script capital I (U+2110) in an id', 'tool_call_\u2110d'],
];

describe('attribute keys are compared after case and compatibility folding', () => {
  for (const route of ROUTES) {
    it.each(FOLDED_RESERVED)(
      `${route}: an attribute key that matches a reserved key after case and compatibility folding is refused, sending nothing (%s)`,
      async (_label, key) => {
        expect(await send(route, [new UserMessage('q', [], { [key]: 'x' })])).toMatchObject({ code: 'reserved_message_attribute', requests: 0 });
      },
    );

    it.each([['Role'], ['TOOL_CALLS'], ['Input']])(`${route}: a pure-ASCII key in another case is still refused (%s)`, async (key) => {
      expect(await send(route, [new UserMessage('q', [], { [key]: 'x' })])).toMatchObject({ code: 'reserved_message_attribute', requests: 0 });
    });

    it.each([['ıd'], ['naïve'], ['Key'], ['Straße'], ['name'], ['cache_control']])(
      `${route}: an attribute key that folds to no reserved key is still accepted (%s)`,
      async (key) => {
        expect(await send(route, [new UserMessage('q', [], { [key]: 'x' })])).toMatchObject({ code: null, requests: 1 });
      },
    );
  }
});

describe('stored block and item keys are compared after case and compatibility folding', () => {
  const code = (object: JsonObject): string | null => {
    try {
      refuseAmbiguousStoredContent([object]);
    } catch (error) {
      return error instanceof PrismError ? error.code : String(error);
    }
    return null;
  };

  it.each([
    ['dotless i (U+0131)', { 'call_ıd': 'x' }],
    ['dotted capital I (U+0130)', { 'call_İd': 'x' }],
    ['dotted capital I (U+0130) beside id', { id: 'a', 'İd': 'b' }],
    ['small i with a combining dot above', { 'i̇d': 'x' }],
    ['long s (U+017F)', { 'tool_uſe_id': 'x' }],
    ['fullwidth letters with a dotless i', { 'ｃall_ıd': 'x' }],
    ['script capital I (U+2110)', { '\u2110d': 'x' }],
    ['modifier capital T (U+1D40)', { '\u1D40ype': 'x' }],
    ['script capital R (U+211B)', { '\u211Bole': 'x' }],
  ] as const)('a stored key that matches a structural key after case and compatibility folding is refused (%s)', (_label, keys) => {
    expect(code({ type: 'text', ...keys } as JsonObject)).toBe('unreplayable_stored_content');
  });

  it.each([
    ['Kelvin sign (U+212A) and k', { 'Key': 1, key: 2 }],
    ['sharp s and ss', { 'straße': 1, strasse: 2 }],
    ['capital sharp s (U+1E9E) and ss', { 'STRAẞE': 1, strasse: 2 }],
    ['final sigma and sigma', { 'xς': 1, 'xσ': 2 }],
    ['dotless i and i', { 'pın': 1, pin: 2 }],
    ['a precomposed letter and its dotless-i spelling', { 'í': 1, 'ı́': 2 }],
  ] as const)('two stored keys that fold alike after case and compatibility folding are refused (%s)', (_label, keys) => {
    expect(code({ type: 'text', ...keys } as JsonObject)).toBe('unreplayable_stored_content');
  });

  it.each([[{ 'ıtem': 'x' }], [{ 'naïve': 'x' }], [{ id: 'a', Status: 'x' }]])('a stored key that folds to no structural or other key is still accepted (%o)', (keys) => {
    expect(code({ type: 'text', ...keys } as JsonObject)).toBeNull();
  });

  it('anthropic: a stored tool_use with a dotted capital I id key is refused, sending nothing', async () => {
    expect(await send('anthropic', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('a', 'f', { q: 1 })], { content_blocks: [{ type: 'tool_use', id: 'a', 'İd': 'b', name: 'f', input: { q: 1 } }] }),
      new ToolResultMessage([new ToolResult('a', 'f', {}, 'x')]),
      new UserMessage('end'),
    ])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });

  it('openai: a stored function_call with a dotless i call id key is refused, sending nothing', async () => {
    expect(await send('openai', [
      new UserMessage('q'),
      new AssistantMessage('', [new ToolCall('fc_1', 'f', { q: 1 }, 'call_1')], { output_items: [{ type: 'function_call', id: 'fc_1', call_id: 'call_1', 'call_ıd': 'call_2', name: 'f', arguments: '{"q":1}' }] }),
      new ToolResultMessage([new ToolResult('fc_1', 'f', {}, 'x', 'call_1')]),
      new UserMessage('end'),
    ])).toMatchObject({ code: 'unreplayable_stored_content', requests: 0 });
  });
});
