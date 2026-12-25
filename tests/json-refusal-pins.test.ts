import { describe, expect, it } from 'vitest';
import { canonicalJson, PrismError, ToolCall } from '../src/index.js';

// What a caller sees when a value is refused: the code and the exact
// message, path included, captured from the release before the encoder's
// walk was rebuilt. A rebuilt walk must not change a byte of it.
const refusal = (refuse: () => unknown): { code: string; message: string } | null => {
  try {
    refuse();
    return null;
  } catch (error) {
    if (!(error instanceof PrismError)) throw error;
    return { code: error.code, message: error.message };
  }
};
const nested = (depth: number, wrap: (inner: unknown) => unknown): unknown => {
  let value: unknown = 1;
  for (let level = 0; level < depth; level += 1) value = wrap(value);
  return value;
};

describe('the refusals the encoder gives', () => {
  it('a value nested 1001 levels deep, in objects or lists', () => {
    const deep = { code: 'canonical_json_unencodable', message: 'Cannot canonically encode a value nested more than 1000 levels deep.' };
    expect(refusal(() => canonicalJson(nested(1001, (inner) => ({ a: inner })) as never))).toEqual(deep);
    expect(refusal(() => canonicalJson(nested(1001, (inner) => [inner]) as never))).toEqual(deep);
  });

  it('control: a value nested 1000 levels deep is encoded', () => {
    expect(refusal(() => canonicalJson(nested(1000, (inner) => ({ a: inner })) as never))).toBeNull();
  });

  it('a value that cannot be encoded, with its path', () => {
    expect(refusal(() => canonicalJson({ a: [1, { b: undefined }] } as never))).toEqual({
      code: 'canonical_json_unencodable',
      message: 'Cannot canonically encode undefined at $.a[1].b: JSON.stringify would drop or rewrite it. Use an explicit null if the key should carry null, or omit the key entirely.',
    });
    expect(refusal(() => canonicalJson({ x: { 'k.y': () => 1 } } as never))).toEqual({
      code: 'canonical_json_unencodable',
      message: 'Cannot canonically encode function at $.x.k.y: JSON.stringify would drop or rewrite it. Use an explicit null if the key should carry null, or omit the key entirely.',
    });
  });

  it('the first value that cannot be encoded, in order, is the one named', () => {
    expect(refusal(() => canonicalJson({ a: [undefined], b: Symbol('s') } as never))).toEqual({
      code: 'canonical_json_unencodable',
      message: 'Cannot canonically encode undefined at $.a[0]: JSON.stringify would drop or rewrite it. Use an explicit null if the key should carry null, or omit the key entirely.',
    });
  });

  it('tool call arguments holding a lone surrogate', () => {
    expect(refusal(() => new ToolCall('c', 't', { q: 'x\uD800' }).parsedArguments())).toEqual({
      code: 'malformed_tool_call_arguments',
      message: 'Tool call arguments for tool t are not valid JSON.',
    });
  });
});
