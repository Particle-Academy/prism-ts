import type { JsonObject, JsonValue } from '../json.js';
import { readNullableNumber, readNumber } from '../internal/filters.js';

export class Usage {
  constructor(
    readonly promptTokens: number,
    readonly completionTokens: number,
    readonly cacheWriteInputTokens: number | null = null,
    readonly cacheReadInputTokens: number | null = null,
    readonly thoughtTokens: number | null = null,
    readonly cost: number | null = null,
    /** Cache writes with a 5-minute TTL; Anthropic bills 1.25x base input price. */
    readonly cacheWrite5mInputTokens: number | null = null,
    /** Cache writes with a 1-hour TTL; Anthropic bills 2x base input price. */
    readonly cacheWrite1hInputTokens: number | null = null,
    /**
     * True when the provider sent no usage, or left out a count it always
     * sends (input or output tokens): the counts are then not real, and must
     * not be read as zero cost. A response carrying this usage serialises
     * `usage_missing: true` beside it.
     */
    readonly usageMissing: boolean = false,
  ) {}

  toObject(): JsonObject {
    return {
      prompt_tokens: this.promptTokens,
      completion_tokens: this.completionTokens,
      cache_write_input_tokens: this.cacheWriteInputTokens,
      cache_read_input_tokens: this.cacheReadInputTokens,
      thought_tokens: this.thoughtTokens,
      cost: this.cost,
      cache_write_5m_input_tokens: this.cacheWrite5mInputTokens,
      cache_write_1h_input_tokens: this.cacheWrite1hInputTokens,
    };
  }

  /** Usage read from a provider's two token counts: marked missing when either is not a number. */
  static fromCounts(input: JsonValue | undefined, output: JsonValue | undefined, rest: Partial<Pick<Usage, 'cacheWriteInputTokens' | 'cacheReadInputTokens' | 'thoughtTokens' | 'cacheWrite5mInputTokens' | 'cacheWrite1hInputTokens'>> = {}): Usage {
    return new Usage(
      readNumber(input, 0),
      readNumber(output, 0),
      rest.cacheWriteInputTokens ?? null,
      rest.cacheReadInputTokens ?? null,
      rest.thoughtTokens ?? null,
      null,
      rest.cacheWrite5mInputTokens ?? null,
      rest.cacheWrite1hInputTokens ?? null,
      typeof input !== 'number' || typeof output !== 'number',
    );
  }

  static fromObject(object: JsonObject): Usage {
    return new Usage(
      readNumber(object.prompt_tokens, 0),
      readNumber(object.completion_tokens, 0),
      readNullableNumber(object.cache_write_input_tokens),
      readNullableNumber(object.cache_read_input_tokens),
      readNullableNumber(object.thought_tokens),
      readNullableNumber(object.cost),
      readNullableNumber(object.cache_write_5m_input_tokens),
      readNullableNumber(object.cache_write_1h_input_tokens),
    );
  }
}

/** The `usage_missing: true` member a response serialises beside missing usage, else nothing. */
export function usageMissingMember(missing: boolean): JsonObject {
  return missing ? { usage_missing: true } : {};
}
