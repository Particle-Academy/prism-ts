import { canonicalJson, canonicalKey, canonicalKeyOfText, isJsonObject, type JsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { readNullableNumber } from '../../internal/filters.js';
import { FinishReason } from '../../enums.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { Usage } from '../../value-objects/usage.js';
import type { StreamFailureUsage } from '../../value-objects/stream-failure-usage.js';
import { StreamFailureUsageTracker } from '../../streaming/failure-usage.js';
import {
  ErrorEvent,
  StreamEndEvent,
  type StreamEvent,
  StreamStartEvent,
  TextCompleteEvent,
  TextDeltaEvent,
  TextStartEvent,
  ToolCallEvent,
} from '../../streaming/events.js';
import { mapFinishReason } from './maps/finish-reason-map.js';
import { resolveToolCallId } from '../../internal/tool-call-id.js';

/**
 * Anthropic's stream, which needs MEMORY where OpenAI's does not.
 *
 * OpenAI repeats the identifiers on every event, so a payload can be mapped on
 * its own and the mapper is a pure function. Anthropic does not: a
 * `content_block_delta` carries only an INDEX, the message id arrived back at
 * `message_start`, the stop reason arrives at `message_delta` and the stream
 * ends at `message_stop`. Mapping one payload in isolation is impossible.
 *
 * So this is a class with state, and that difference is the provider's, not a
 * design choice worth hiding. The alternative — emitting events with empty ids,
 * or an end event with no reason — would keep the shape uniform by making the
 * contents wrong.
 */
export class AnthropicStreamMapper {
  readonly #failure = new StreamFailureUsageTracker('anthropic');
  #messageId = '';

  #stopReason: JsonObject = {};

  #usage: Usage | null = null;

  #messageStopped = false;

  #failed = false;

  #finished = false;

  #finalUsageReported = false;

  /** Accumulated text and tool JSON, per content-block index. */
  readonly #blocks = new Map<number, { type: string; text: string; id: string; name: string; input: JsonObject | null; deltas: boolean }>();

  /** The tool block whose argument deltas are arriving, until it stops. */
  #argumentsOf: number | null = null;

  /** Set once a received call is refused: the stream ends there. */
  #refused = false;

  /**
   * Zero or one event for this payload.
   *
   * `ping` and `content_block_start` for a text block produce nothing a
   * consumer can use; they are dropped rather than surfaced as noise.
   */
  map(payload: JsonObject): StreamEvent | null {
    this.#failure.record(payload);
    if (this.#refused) return null;
    switch (readString(payload.type)) {
      case 'message_start':
        return this.#messageStart(payload);

      case 'content_block_start':
        return this.#blockStart(payload);

      case 'content_block_delta':
        return this.#blockDelta(payload);

      case 'content_block_stop':
        return this.#blockStop(payload);

      case 'message_delta':
        this.#messageDelta(payload);

        return null;

      case 'message_stop':
        this.#messageStopped = true;

        return null;

      case 'error':
        this.#failed = true;

        return new ErrorEvent(
          readString(readObject(payload.error)?.type) || 'unknown_error',
          readString(readObject(payload.error)?.message) || 'The provider reported an error mid-stream.',
          undefined,
          undefined,
          false,
          this.failureUsage(),
        );

      default:
        // `ping`, and anything Anthropic adds later. Ignored rather than fatal,
        // for the same reason the OpenAI mapper ignores what it does not know:
        // a provider's additive change must not become an outage.
        return null;
    }
  }

  /** EOF is a terminal boundary even when the provider omitted message_stop. */
  finish(): StreamEvent[] {
    if (this.#finished) return [];
    this.#finished = true;
    const events: StreamEvent[] = [];

    if (!this.#messageStopped && !this.#failed) {
      this.#failed = true;
      events.push(new ErrorEvent('incomplete_stream', 'The stream ended before Anthropic finished the message.', undefined, undefined, false, this.failureUsage()));
    }

    for (const block of this.#blocks.values()) {
      if (block.type === 'text') events.push(new TextCompleteEvent(block.text, this.#messageId));
    }
    // Unfinished tool JSON is discarded, never promoted into a completed call.
    this.#blocks.clear();
    events.push(new StreamEndEvent(this.#finishReason(), this.#finalUsageReported ? this.#usage : null));

    return events;
  }

  failureUsage(): StreamFailureUsage | null {
    return this.#failure.snapshot();
  }

  decodeFailure(): ErrorEvent {
    this.#failed = true;
    return new ErrorEvent('stream_decode_error', 'The stream contained invalid JSON.', undefined, undefined, false, this.failureUsage());
  }

  #messageStart(payload: JsonObject): StreamEvent {
    const message = readObject(payload.message);

    this.#messageId = readString(message?.id);
    this.#usage = usage(readObject(message?.usage));

    return new StreamStartEvent(readString(message?.model));
  }

  #blockStart(payload: JsonObject): StreamEvent | null {
    const index = readNumber(payload.index);
    const block = readObject(payload.content_block);
    const type = readString(block?.type);

    const input = readObject(block?.input);
    this.#blocks.set(index, {
      type,
      text: '',
      id: readString(block?.id),
      name: readString(block?.name),
      // Input the start already carries, when it is not the empty object.
      input: input !== null && Object.keys(input).length > 0 ? input : null,
      deltas: false,
    });

    // A text block opening is worth announcing; a tool block opening is not,
    // because the tool call is only meaningful once its arguments have arrived.
    return type === 'text' ? new TextStartEvent(this.#messageId) : null;
  }

  #blockDelta(payload: JsonObject): StreamEvent | null {
    const index = readNumber(payload.index);
    const delta = readObject(payload.delta);
    const block = this.#blocks.get(index);

    if (block === undefined || delta === null) {
      return null;
    }

    // Text and tool arguments arrive through the same event with different
    // delta types. Both accumulate; only text is worth emitting per chunk,
    // because a half-parsed JSON fragment is not something a consumer can use.
    if (readString(delta.type) === 'text_delta') {
      const text = readString(delta.text);
      block.text += text;

      return new TextDeltaEvent(text, this.#messageId);
    }

    if (readString(delta.type) === 'input_json_delta') {
      // One call's arguments arrive before the next call's start arriving:
      // deltas of two calls interleaved cannot be told apart for certain.
      if (this.#argumentsOf !== null && this.#argumentsOf !== index) return this.#refuse(PrismError.malformedToolCallArguments(block.name));
      this.#argumentsOf = index;
      block.deltas = true;
      block.text = ToolCall.appendArgumentFragment(block.text, delta.partial_json);
    }

    return null;
  }

  #blockStop(payload: JsonObject): StreamEvent | null {
    const block = this.#blocks.get(readNumber(payload.index));

    if (block === undefined) {
      return null;
    }

    this.#blocks.delete(readNumber(payload.index));
    if (this.#argumentsOf === readNumber(payload.index)) this.#argumentsOf = null;

    if (block.type !== 'text' && block.input !== null) {
      // Arguments the start carried stand unless deltas say otherwise; deltas
      // that state other arguments contradict the start.
      if (!block.deltas) block.text = canonicalJson(block.input);
      else if (canonicalKeyOfTextOrNull(block.text) !== canonicalKeyOrNull(block.input)) return this.#refuse(PrismError.malformedToolCallArguments(block.name));
    }

    // Truthful because it was accumulated. Anthropic's `content_block_stop`
    // carries no text of its own, so emitting a complete event without the
    // memory above would mean emitting an empty one.
    return block.type === 'text'
      ? new TextCompleteEvent(block.text, this.#messageId)
      : new ToolCallEvent(new ToolCall(resolveToolCallId(block.id, 'anthropic'), block.name, block.text), this.#messageId);
  }

  /** Ends the stream with a refusal: nothing after it is mapped. */
  #refuse(error: PrismError): StreamEvent {
    this.#failed = true;
    this.#refused = true;
    this.#blocks.clear();

    return new ErrorEvent(error.code, error.message, undefined, undefined, false, this.failureUsage());
  }

  #messageDelta(payload: JsonObject): void {
    const delta = readObject(payload.delta);

    if (delta !== null) {
      this.#stopReason = delta;
    }

    // Anthropic reports output tokens here rather than at message_stop, and
    // reports them CUMULATIVELY, so the last one wins rather than summing.
    const tokens = readObject(payload.usage);

    if (tokens !== null) {
      if (typeof tokens.output_tokens === 'number') this.#finalUsageReported = true;
      // Restated counters replace cumulative values; sparse deltas retain the
      // earlier report, including cache lifetimes supplied at message_start.
      this.#usage = usage(tokens, this.#usage);
    }
  }

  #finishReason(): FinishReason {
    if (this.#failed) return FinishReason.Error;

    return this.#stopReason.stop_reason === undefined ? FinishReason.Stop : mapFinishReason(this.#stopReason);
  }
}

function usage(raw: JsonObject | null, previous: Usage | null = null): Usage | null {
  if (raw === null) {
    return null;
  }

  const cacheWriteTotal = readNullableNumber(raw.cache_creation_input_tokens) ?? previous?.cacheWriteInputTokens ?? null;
  const cacheWriteReport = cacheWriteTotal === previous?.cacheWriteInputTokens ? previous : null;

  return new Usage(
    readNullableNumber(raw.input_tokens) ?? previous?.promptTokens ?? 0,
    readNullableNumber(raw.output_tokens) ?? previous?.completionTokens ?? 0,
    cacheWriteTotal,
    readNullableNumber(raw.cache_read_input_tokens) ?? previous?.cacheReadInputTokens ?? null,
    readNullableNumber(readObject(raw.output_tokens_details)?.thinking_tokens) ?? previous?.thoughtTokens ?? null,
    previous?.cost ?? null,
    readNullableNumber(readObject(raw.cache_creation)?.ephemeral_5m_input_tokens) ?? cacheWriteReport?.cacheWrite5mInputTokens ?? null,
    readNullableNumber(readObject(raw.cache_creation)?.ephemeral_1h_input_tokens) ?? cacheWriteReport?.cacheWrite1hInputTokens ?? null,
  );
}

function readObject(value: unknown): JsonObject | null {
  return isJsonObject(value) ? value : null;
}

function readString(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

function readNumber(value: unknown): number {
  return typeof value === 'number' ? value : 0;
}

function canonicalKeyOrNull(value: JsonObject): string | null {
  try {
    return canonicalKey(value);
  } catch {
    return null;
  }
}

function canonicalKeyOfTextOrNull(text: string): string | null {
  try {
    return canonicalKeyOfText(text);
  } catch {
    return null;
  }
}
