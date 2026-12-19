/**
 * Failures carry a stable CODE.
 *
 * The PHP reference identifies every failure by an English sentence and nothing
 * else, so any consumer that needs to branch on a failure ends up matching on
 * prose and every wording improvement becomes a silent breaking change. Here the
 * code is the contract and the message is not: treat `PrismError.code` as
 * stable and `PrismError.message` as free to change in any release.
 */

import type { StreamFailureUsage } from './value-objects/stream-failure-usage.js';

/**
 * The code for a provider tool option naming a key the tool itself sets, as
 * particle-academy/prism names it; one constant, so it follows the reference.
 */
export const RESERVED_PROVIDER_TOOL_OPTION = 'reserved_provider_tool_option';

export type UrlRefusalCode =
  | 'scheme_not_allowed'
  | 'private_address_refused'
  | 'host_did_not_resolve'
  | 'redirect_refused'
  | 'too_many_redirects'
  /** A per-call provider url host is not ASCII; give an international name in punycode. */
  | 'non_ascii_host_use_punycode'
  /** The answer was larger than `maxBytes` (G-90). */
  | 'media_too_large';

export type PrismErrorCode =
  | UrlRefusalCode
  /** `prompt` and `messages` were both set on the same pending request. */
  | 'prompt_and_messages'
  /** The provider stopped because it ran out of output tokens. */
  | 'max_tokens_exceeded'
  /** The provider returned a payload that is missing, empty or carries an error. */
  | 'provider_response_error'
  /** The provider does not implement the capability that was asked for. */
  | 'unsupported_provider_action'
  /** A tool call's `arguments` string is not valid JSON. */
  | 'malformed_tool_call_arguments'
  /** Two tool calls or two tool results in one request would be sent with the same id. */
  | 'duplicate_tool_call_id'
  /** The request declares provider tools, and the provider's request has no place for them. */
  | 'provider_tools_unsupported'
  /** A provider tool's options set a key the tool itself sets (`type`, and `name` on Anthropic). */
  | typeof RESERVED_PROVIDER_TOOL_OPTION
  /** A tool result does not name exactly one tool call of the request. */
  | 'unresolved_tool_result'
  /** A tool call's or tool result's id, or result id, is not a string (a result id may also be null), or is empty where an id is required. */
  | 'invalid_tool_call_id'
  /** A tool's output refers to itself, nests deeper than 480 levels, or would expand through shared values past what can be sent. */
  | 'invalid_tool_output'
  /** A message's additional attributes set a field the request's structure rests on (role, content, tool-call fields). */
  | 'reserved_message_attribute'
  /** Replayed stored provider content could be read as something other than what was checked (a key shadowing another, a type that is not one plain lower-case name, or a block that does not belong where it is). */
  | 'unreplayable_stored_content'
  /** A strict tool schema violates a provider's required root properties. */
  | 'invalid_tool_schema'
  /** A value in the message list is not a message this port knows how to map. */
  | 'unknown_message_type'
  /** A system message in the message list is where the provider refuses one (Anthropic: it must follow a user turn, and be last or followed by an assistant turn). */
  | 'misplaced_system_message'
  /** A system message in the message list cannot be sent as given (Anthropic: empty, carrying a cache mark, or an unknown `clearAt`). */
  | 'invalid_system_message'
  /** A `cache_control` mark is not one the provider accepts (Anthropic: `{type: 'ephemeral'}`, with an optional `ttl` of `5m` or `1h`, nothing else). */
  | 'invalid_cache_control'
  /** A provider option holds a value the provider refuses (`prompt_cache_key`, `prompt_cache_retention`). */
  | 'invalid_provider_option'
  /** The request's own cache marks cannot all be sent: more than the provider's limit, or a longer TTL after a shorter one. */
  | 'cache_breakpoint_conflict'
  /** The response finished on tool calls; the tool-execution loop is not ported. */
  | 'tool_loop_not_supported'
  /** A tool call's arguments hold an integer this language cannot carry exactly; the call is never handed on with a changed number. */
  | 'unsafe_integer'
  /** A value handed to the canonical encoder cannot survive a JSON round trip. */
  | 'canonical_json_unencodable'
  /** A structured request reached `toRequest()` with no schema set. */
  | 'missing_schema'
  /** The model cannot produce structured output at all, by name. */
  | 'unsupported_structured_model'
  /** An embeddings request reached `toRequest()` with no input. */
  | 'no_embedding_input'
  /** A provider embedding is neither a vector nor canonical finite float32 base64. */
  | 'invalid_embedding'
  /** `fromFile()` could not read the path it was given. */
  | 'unreadable_input_file'
  /** An images request reached `toRequest()` with no prompt. */
  | 'no_image_prompt'
  /** A moderation request reached `toRequest()` with no input. */
  | 'no_moderation_input'
  /** A media file could not be read from disk. */
  | 'unreadable_media_file'
  /** A media payload could not be fetched from its url. */
  | 'unfetchable_media'
  /** A provider was handed a media part in a form it cannot send. */
  | 'unsupported_media'
  /** An audio terminal was called with the input for the other direction. */
  | 'wrong_audio_input'
  /** A speech-to-text input carries no bytes to send. */
  | 'no_audio_content';

export interface PrismErrorOptions {
  cause?: unknown;
  httpStatus?: number | null;
  responseBody?: string | null;
}

export class PrismError extends Error {
  #streamFailureUsage: StreamFailureUsage | null = null;

  readonly code: PrismErrorCode;

  readonly httpStatus: number | null;

  readonly responseBody: string | null;

  /** The tool a tool call failure is about, for logs; never in the message. */
  toolName: string | null = null;

  constructor(code: PrismErrorCode, message: string, options: PrismErrorOptions = {}) {
    super(message, 'cause' in options ? { cause: options.cause } : undefined);

    this.name = 'PrismError';
    this.code = code;
    this.httpStatus = options.httpStatus ?? null;
    this.responseBody = options.responseBody ?? null;
  }

  streamFailureUsage(): StreamFailureUsage | null {
    return this.#streamFailureUsage;
  }

  withStreamFailureUsage(failureUsage: StreamFailureUsage | null): this {
    this.#streamFailureUsage = failureUsage;
    return this;
  }

  toJSON(): object {
    // Preserve the legacy enumerable fields; never expose private exception state.
    return { ...this, ...(this.#streamFailureUsage === null ? {} : {
      failure_usage: this.#streamFailureUsage.toObject(),
    }) };
  }

  static promptAndMessages(): PrismError {
    return new PrismError('prompt_and_messages', 'You can only use `prompt` or `messages`.');
  }

  /**
   * A structured request with no schema.
   *
   * Refused rather than defaulted. "Any object" would produce a response that
   * parses and means nothing, and the caller would discover that at the point
   * they read a field that was never asked for.
   */
  static missingSchema(): PrismError {
    return new PrismError(
      'missing_schema',
      'A structured request needs a schema. Call withSchema() before asStructured().',
    );
  }

  static unsupportedStructuredModel(model: string): PrismError {
    return new PrismError('unsupported_structured_model', `Structured output is not supported for ${model}`);
  }

  /**
   * An embeddings request with no input.
   *
   * Refused rather than sent. The call is billable, comes back with an empty
   * list, and reads to the caller as a provider that answered nothing.
   */
  static noEmbeddingInput(): PrismError {
    return new PrismError(
      'no_embedding_input',
      'An embeddings request needs at least one input. Call fromInput(), fromArray() or fromFile().',
    );
  }

  /**
   * A moderation request with no input.
   *
   * Refused rather than sent, and this matters more than the other empty-input
   * guards: an empty moderation call returns no results, `isFlagged()` is then
   * false, and a caller gating on it lets everything through. A safety check
   * that fails OPEN because it was called wrong is the worst shape here.
   */
  static wrongAudioInput(wanted: string, got: string): PrismError {
    return new PrismError('wrong_audio_input', `This call needs ${wanted}, and withInput() was given ${got}.`);
  }

  /**
   * A transcription input with nothing to upload.
   *
   * Reached when the `Audio` holds only a url, which this port does not fetch
   * implicitly — see `Media`. Says so rather than posting an empty file, which
   * a provider answers with a transcript of silence.
   */
  static noAudioContent(): PrismError {
    return new PrismError(
      'no_audio_content',
      'The audio input has no content to send. Build it from a file, bytes or base64, or call fetch() on a url payload first.',
    );
  }

  static unreadableMediaFile(path: string, cause?: unknown): PrismError {
    return new PrismError('unreadable_media_file', `Could not read the media file [${path}].`, { cause });
  }

  /**
   * Names the provider, the part, and WHAT IT WOULD ACCEPT.
   *
   * The reference says only that the provider "does not support the mediums
   * available" and points at the docs. The form a payload is in is the whole
   * question here — a url where bytes were needed, or the reverse — so the
   * accepted forms belong in the message rather than a page away.
   */
  static unsupportedMedia(provider: string, part: string, accepts: string): PrismError {
    return new PrismError(
      'unsupported_media',
      `${provider} cannot send this ${part}: it accepts ${accepts}.`,
    );
  }

  static unfetchableMedia(reason: string): PrismError {
    return new PrismError('unfetchable_media', `Could not fetch the media payload: ${reason}.`);
  }

  static noModerationInput(): PrismError {
    return new PrismError(
      'no_moderation_input',
      'A moderation request needs at least one input. Call withInput().',
    );
  }

  static noImagePrompt(): PrismError {
    return new PrismError('no_image_prompt', 'An images request needs a prompt. Call withPrompt().');
  }

  static unreadableInputFile(path: string, cause?: unknown): PrismError {
    return new PrismError('unreadable_input_file', `Could not read the embeddings input file [${path}].`, { cause });
  }

  static maxTokensExceeded(status: string, type: string): PrismError {
    return new PrismError(
      'max_tokens_exceeded',
      `The provider stopped before finishing because it ran out of output tokens (status: ${status || 'n/a'}, type: ${type || 'n/a'}). If you are using a reasoning model, raise max tokens to cover its internal reasoning tokens.`,
    );
  }

  static providerResponseError(
    message: string,
    options: { httpStatus?: number | null; responseBody?: string | null; cause?: unknown } = {},
  ): PrismError {
    return new PrismError('provider_response_error', message, options);
  }

  static unsupportedProviderAction(action: string, provider: string): PrismError {
    return new PrismError('unsupported_provider_action', `${action} is not supported by ${provider}.`);
  }

  /**
   * Unusable tool call arguments. The text is fixed and names no tool, byte for
   * byte the same in every language: a tool name is chosen by the model, and
   * this text can reach it. The name is kept on `toolName` for logs.
   */
  static malformedToolCallArguments(toolName: string, cause?: unknown): PrismError {
    const error = new PrismError('malformed_tool_call_arguments', 'The arguments of this tool call are not valid JSON.', { cause });
    error.toolName = toolName;

    return error;
  }

  static toolCallArgumentsNotAnObject(toolName: string): PrismError {
    return new PrismError(
      'malformed_tool_call_arguments',
      `Tool call arguments for tool ${toolName} are not a JSON object.`,
    );
  }

  /**
   * The request declares provider tools, and `provider` (or its API format)
   * has no mapping for them. Refused before anything is sent, rather than
   * sent without them. The text is particle-academy/prism's.
   */
  static providerToolsUnsupported(provider: string): PrismError {
    return new PrismError('provider_tools_unsupported', `${provider} has no mapping for provider tools, so the request was not sent.`);
  }

  /**
   * A provider tool option names `key`, which the tool itself sets: spread
   * after it, the option would replace it. The text is particle-academy/prism's.
   */
  static reservedProviderToolOption(key: string): PrismError {
    return new PrismError(RESERVED_PROVIDER_TOOL_OPTION, `A provider tool option may not set \`${key}\`; set it on the provider tool itself.`);
  }

  static duplicateToolCallId(): PrismError {
    return new PrismError(
      'duplicate_tool_call_id',
      'Two tool calls or two tool results in this request would be sent with the same id, so they could not be told apart.',
    );
  }

  static unresolvedToolResult(): PrismError {
    return new PrismError(
      'unresolved_tool_result',
      'A tool result in this request does not name exactly one of its tool calls, so it could not be sent under that call.',
    );
  }

  static invalidToolCallId(): PrismError {
    return new PrismError(
      'invalid_tool_call_id',
      'A tool call or tool result in this request has an id that is not a string, or is empty where an id is required, so it could not be paired.',
    );
  }

  static invalidToolOutput(maxDepth: number): PrismError {
    // PHP's message, for the cases it refuses (ToolOutputMarks::strip()).
    return new PrismError('invalid_tool_output', `Prism: tool output nests deeper than ${maxDepth} levels, or refers to itself, so it cannot be sent.`);
  }

  static toolOutputTooLarge(maxValues: number): PrismError {
    // PHP's message (ToolOutputMarks::counted()).
    return new PrismError('invalid_tool_output', `Prism: tool output would be more than ${maxValues} JSON values, so it cannot be sent.`);
  }

  static toolOutputLengthInvalid(): PrismError {
    // No PHP counterpart: only a JavaScript proxy can claim such a length.
    return new PrismError('invalid_tool_output', 'Prism: tool output holds a list whose length is not a whole number from 0 to 4294967295, so it cannot be sent.');
  }

  static toolOutputNotFinite(): PrismError {
    // PHP's message (ToolOutputMarks::jsonNode()).
    return new PrismError('invalid_tool_output', 'Prism: tool output holds INF or NAN, which JSON cannot send.');
  }

  static reservedMessageAttribute(): PrismError {
    return new PrismError(
      'reserved_message_attribute',
      "A message's additional attributes set its role, content or a tool-call field, which would rewrite the request's structure, so it was not sent.",
    );
  }

  static unreplayableStoredContent(): PrismError {
    return new PrismError(
      'unreplayable_stored_content',
      'Stored provider content in this request could be read as something other than what was checked (a key differing from another only in case or form, a type that is not one plain lower-case name, or a block or item that does not belong where it is), so it was not sent.',
    );
  }

  static unknownMessageType(description: string): PrismError {
    return new PrismError('unknown_message_type', `Could not map message type ${description}.`);
  }

  static misplacedSystemMessage(): PrismError {
    return new PrismError('misplaced_system_message', 'A system message in the message list must follow a user message, and be the last message or be followed by an assistant message.');
  }

  static invalidSystemMessage(reason: string): PrismError {
    return new PrismError('invalid_system_message', `A system message in the message list cannot be sent: ${reason}.`);
  }

  static invalidCacheControl(): PrismError {
    return new PrismError('invalid_cache_control', "A cache mark must be {type: 'ephemeral'} with an optional ttl of '5m' or '1h', and nothing else.");
  }

  static invalidProviderOption(option: string, accepts: string): PrismError {
    return new PrismError('invalid_provider_option', `The provider option ${option} must be ${accepts}.`);
  }

  static cacheBreakpointConflict(detail: string): PrismError {
    return new PrismError('cache_breakpoint_conflict', `The request's cache marks cannot be sent: ${detail}.`);
  }

  static toolLoopNotSupported(): PrismError {
    return new PrismError(
      'tool_loop_not_supported',
      'The response finished on tool calls. This port maps requests and parses text responses; it does not run the tool-execution loop.',
    );
  }

  static unsafeInteger(toolName: string): PrismError {
    return new PrismError(
      'unsafe_integer',
      `The arguments of the tool call "${toolName}" hold an integer that cannot be carried exactly here; the call is refused rather than handed on with a changed number.`,
    );
  }

  static canonicalJsonUnencodable(path: string, value: unknown): PrismError {
    return new PrismError(
      'canonical_json_unencodable',
      `Cannot canonically encode ${typeof value} at ${path}: JSON.stringify would drop or rewrite it. Use an explicit null if the key should carry null, or omit the key entirely.`,
    );
  }
}

/** A public-media fetch refusal; the code is stable and the message is not. */
export class PrismUrlRefused extends PrismError {
  constructor(override readonly code: UrlRefusalCode, message: string) {
    super(code, message);
    this.name = 'PrismUrlRefused';
  }
}
