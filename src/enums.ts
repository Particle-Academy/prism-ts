/**
 * Why a finish reason has a wire value and a tool choice does not.
 *
 * `FinishReason` is a BACKED enum in the reference: its values reach `toArray()`
 * and therefore reach anything that persists a response. They are pinned here.
 *
 * `ToolChoice` is a PURE enum in the reference — the members carry no value at
 * all, and the mapping to a wire string lives in each provider (OpenAI turns
 * `Any` into `"required"`). Modelling it as a string enum here would invite a
 * port to serialize the member directly and send `"any"`, which OpenAI rejects.
 * The numeric backing keeps the members opaque, and it is also what lets
 * `withToolChoice()` tell a tool NAME (a string) from a choice (a number).
 */

export enum FinishReason {
  Stop = 'stop',
  Length = 'length',
  ContentFilter = 'content-filter',
  ToolCalls = 'tool-calls',
  Pause = 'pause',
  Refusal = 'refusal',
  Error = 'error',
  Other = 'other',
  Unknown = 'unknown',
}

export enum ToolChoice {
  Auto = 1,
  Any = 2,
  None = 3,
}

const FINISH_REASONS: readonly FinishReason[] = Object.values(FinishReason);

/** Rebuild a `FinishReason` from its wire value; unknown values become `Unknown`. */
export function finishReasonFromValue(value: unknown): FinishReason {
  return FINISH_REASONS.find((reason) => reason === value) ?? FinishReason.Unknown;
}

/** Rebuild a `ToolChoice` from its member NAME (`"Auto"`, `"Any"`, `"None"`). */
export function toolChoiceFromName(name: string): ToolChoice {
  switch (name) {
    case 'Auto':
      return ToolChoice.Auto;
    case 'Any':
      return ToolChoice.Any;
    case 'None':
      return ToolChoice.None;
    default:
      throw new TypeError(`Unknown ToolChoice case ${name}.`);
  }
}

/**
 * How to ask a provider for structured output.
 *
 * A PURE enum in the reference — the members carry no wire value, because each
 * provider decides what the mode means on its own API. Backed numerically here
 * for the same reason `ToolChoice` is: an opaque member cannot be serialized
 * into a request by accident.
 *
 * `Auto` lets the provider pick the strongest method it supports for the model
 * in hand. `Json` asks only for valid JSON. `Structured` demands the provider's
 * schema-enforcing mode and fails rather than degrading, which is the one to
 * choose when a malformed answer would be worse than no answer.
 */
export enum StructuredMode {
  Auto = 1,
  Json = 2,
  Structured = 3,
}

/**
 * Whether a part of a request is the same on the next turn: the portable half
 * of prompt caching, as in the reference. A provider that can act on it places
 * its own breakpoint (Anthropic: after the last stable message before the
 * first volatile one); one that cannot ignores it, and the bytes sent are the
 * same either way.
 */
export enum CacheStability {
  /** The same on the next turn: a manual, a system prompt, settled history. */
  Stable = 'stable',
  /** Different on the next turn: this turn's question, a timestamp, a search result. */
  Volatile = 'volatile',
}
