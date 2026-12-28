import { argumentsReceived, givesNoReason } from '../../internal/cut-off-arguments.js';
import { receivedCallIds } from '../../internal/mint-call-id.js';
import { repeatedIdEvent, repeatedReceivedIds } from '../../internal/received-call-ids.js';
import { changedNumberEvent } from '../../internal/received-numbers.js';
import { unsendableReplyEvent } from '../../internal/reply-can-go-back.js';
import { namesATool } from '../../internal/tool-name.js';
import { isJsonObject, type JsonObject, type JsonValue } from '../../json.js';
import { readNullableNumber } from '../../internal/filters.js';
import { FinishReason } from '../../enums.js';
import { blockDeltaHidesAField, blockHidesAField, isMisspelled, respells } from '../../internal/hidden-fields.js';
import { isEmptyId } from '../../value-objects/messages/tool-call-ids.js';
import { ToolCall, UNUSABLE_ARGUMENTS, type ToolCallArguments } from '../../value-objects/tool-call.js';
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
import { isCompleteStop, mapFinishReason } from './maps/finish-reason-map.js';
import { mapMessages } from './maps/message-map.js';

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
  /** The tool call ids already in the request's history: a received id is none of them. */
  readonly #historyIds: readonly string[];

  constructor(historyIds: readonly string[] = []) {
    this.#historyIds = historyIds;
  }

  readonly #failure = new StreamFailureUsageTracker('anthropic');
  #messageId = '';

  #stopReason: JsonObject = {};

  /** The last stop reason given, whatever a later message_delta leaves out: a reply cut off stays cut off. */
  #reasonGiven: JsonValue | undefined;

  #usage: Usage | null = null;

  #messageStopped = false;
  /** Whether a content block was still open when message_stop arrived. */
  #openAtStop = false;

  #failed = false;

  #finished = false;

  #finalUsageReported = false;
  // The input count arrives at message_start; an end without it is marked missing.
  #inputUsageReported = false;

  /** Accumulated text and tool JSON, per content-block index, with the order each block arrived in. */
  readonly #blocks = new Map<number, { type: string; text: string; input: ToolCallArguments; given: boolean; id: string; name: string; arrival: number }>();

  /** Every index a block of this message has started under: an index names one block per message. */
  readonly #indices = new Set<number>();

  /** How many blocks have started so far. */
  #arrivals = 0;

  /**
   * Complete client tool calls (blocks of type exactly `tool_use`), by the
   * order their block arrived in, held until the message is complete: a call
   * may belong to a model that a later `fallback` block shows declined the turn.
   */
  readonly #calls = new Map<number, ToolCall>();

  /** The arrival order of the last `fallback` block seen, or -1. */
  #lastFallback = -1;

  /** For each message_start, how often each tool call id stands in it (counted()): so many have to arrive in block events. */
  readonly #startCalls: Map<string, number>[] = [];

  /**
   * Zero or one event for this payload.
   *
   * `ping` and `content_block_start` for a text block produce nothing a
   * consumer can use; they are dropped rather than surfaced as noise.
   */
  map(payload: JsonObject): StreamEvent | null {
    const type = readString(payload.type);
    // message_stop is terminal: the stream ends there and nothing after it is
    // read (see stopped()).
    if (this.#messageStopped || this.#failed) return null;
    this.#failure.record(payload);
    if (isMisspelled(payload, EVENTS) || respells(payload, ['index'])) return this.#malformedBlock();
    switch (type) {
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
        // A message that stops with a block still open is not complete.
        if (this.#blocks.size > 0) this.#openAtStop = true;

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

  /** Whether message_stop has arrived: the stream ends there, and the reader stops reading. */
  stopped(): boolean {
    return this.#messageStopped;
  }

  /** Whether the stream has reported an error: it then ends, with no call. */
  failed(): boolean {
    return this.#failed;
  }

  /**
   * The end of the stream, exactly once: at message_stop, the calls and the
   * end. A stream that ended without message_stop is truncated, and reports
   * one error; one that failed reports no call; either way it then ends, with
   * finish reason Error.
   */
  finish(): StreamEvent[] {
    if (this.#finished) return [];
    this.#finished = true;
    const events: StreamEvent[] = [];

    if (!this.#messageStopped && !this.#failed) {
      this.#failed = true;
      events.push(new ErrorEvent('incomplete_stream', 'The stream ended before Anthropic finished the message.', undefined, undefined, false, this.failureUsage()));
    }

    // A message that stops with a block still open is not complete: one that
    // holds a client call of the serving model, finished or not, fails, so no
    // call is lost without an error.
    const servesCall = [...this.#calls.keys(), ...[...this.#blocks.values()].filter((block) => block.type === 'tool_use').map((block) => block.arrival)].some((arrival) => arrival > this.#lastFallback);
    if (this.#openAtStop && !this.#failed && servesCall) {
      this.#failed = true;
      events.push(new ErrorEvent('incomplete_stream', 'The message stopped before every content block did.', undefined, undefined, false, this.failureUsage()));
    }

    // A tool call that stands in message_start and did not arrive in block
    // events, declined or not, would be lost without an error: the stream
    // fails.
    if (this.#messageStopped && !this.#failed) {
      const arrived = counted([...this.#calls.values(), ...[...this.#blocks.values()].filter((block) => block.type === 'tool_use')].map((call) => call.id));
      if (this.#startCalls.some((ids) => [...ids].some(([id, times]) => times > (arrived.get(id) ?? 0)))) events.push(this.#malformedBlock()!);
    }

    // The turn's tool calls, only once the message is complete and nothing
    // failed: the serving model's client calls, after the last fallback block,
    // in block order. A stream that failed, ended early, or stopped with a
    // block still open reports none.
    // A serving-model call that names no tool fails the stream: the error, no
    // call, and the end with finish reason error.
    if (this.#messageStopped && !this.#failed && !this.#openAtStop && [...this.#calls.entries()].some(([index, call]) => index > this.#lastFallback && !namesATool(call.name))) {
      this.#failed = true;
      events.push(new ErrorEvent('invalid_tool_call_id', 'A tool call the provider sent names no tool.', undefined, undefined, false, this.failureUsage()));
    }
    // So does one whose id repeats another of them or of the history.
    const repeated = repeatedReceivedIds([...this.#calls.entries()].filter(([index]) => index > this.#lastFallback).map(([, call]) => call.id), this.#historyIds);
    if (this.#messageStopped && !this.#failed && !this.#openAtStop && repeated !== null) {
      this.#failed = true;
      events.push(repeatedIdEvent(repeated, this.failureUsage()));
    }
    // So does one with a number that is not as the model wrote it.
    const changed = changedNumberEvent([...this.#calls.entries()].filter(([index]) => index > this.#lastFallback).map(([, call]) => call), this.failureUsage());
    if (this.#messageStopped && !this.#failed && !this.#openAtStop && changed !== null) {
      this.#failed = true;
      events.push(changed);
    }
    if (this.#messageStopped && !this.#failed && !this.#openAtStop) {
      const order = [...this.#calls.keys()].sort((a, b) => a - b);
      const last = order[order.length - 1];
      const serving = order.filter((index) => index > this.#lastFallback);
      // A call that came with no usable id is given one (receivedCallIds()).
      const ids = receivedCallIds(serving.map((index) => this.#calls.get(index)!.id), 'call_hex', this.#historyIds);
      const received = serving.map((index, at) => this.#received(this.#calls.get(index)!, ids[at]!, index === last));
      // So does a call that could not be sent back.
      const unsendable = unsendableReplyEvent(mapMessages, received, this.failureUsage());
      if (unsendable !== null) {
        this.#failed = true;
        events.push(unsendable);
      } else {
        for (const call of received) events.push(new ToolCallEvent(call, this.#messageId));
      }
    }
    this.#calls.clear();

    for (const block of this.#blocks.values()) {
      if (block.type === 'text') events.push(new TextCompleteEvent(block.text, this.#messageId));
    }
    // Unfinished tool JSON is discarded, never promoted into a completed call.
    this.#blocks.clear();
    // After a failure: finish reason Error, usage null and marked missing.
    events.push(this.#failed
      ? new StreamEndEvent(FinishReason.Error, null, undefined, undefined, true)
      : new StreamEndEvent(this.#finishReason(), this.#finalUsageReported ? this.#usage : null, undefined, undefined, !this.#finalUsageReported || !this.#inputUsageReported));

    return events;
  }

  /** A call as it is reported: cut off before its input arrived, it has unusable arguments (argumentsReceived()). */
  #received(call: ToolCall, id: string, isLast: boolean): ToolCall {
    const reason = this.#reasonGiven;
    const args = argumentsReceived(call.arguments, isLast, isCompleteStop(reason));

    return args === call.arguments && id === call.id ? call : new ToolCall(id, call.name, args);
  }

  /**
   * The key of the open block a delta or a stop is for: its index, or, when it
   * has none, the one block that is open. With no block open nothing can be
   * meant (-1, which no block has); with several, or an index that is not a
   * non-negative integer, it cannot be told (null).
   */
  #openBlockKey(payload: JsonObject): number | null {
    if (payload.index !== undefined) return blockIndex(payload);
    if (this.#blocks.size > 1) return null;

    return [...this.#blocks.keys()][0] ?? -1;
  }

  /**
   * A block event that cannot be matched to one block: an index that is not a
   * non-negative integer or was already used, no index while another block is
   * open, or tool input for a block that is not open or takes none; or one that cannot be
   * read, or gives a tool call something else than input text. The stream
   * fails, and reports no call.
   */
  #malformedBlock(): StreamEvent | null {
    if (this.#failed) return null;
    this.#failed = true;

    return new ErrorEvent('stream_decode_error', 'The stream sent a content block event that could not be matched to one block.', undefined, undefined, false, this.failureUsage());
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
    if (typeof readObject(message?.usage)?.input_tokens === 'number') this.#inputUsageReported = true;
    this.#startCalls.push(counted((Array.isArray(message?.content) ? message.content : []).filter(isJsonObject).filter((block) => block.type === 'tool_use').map((block) => readString(block.id))));

    return new StreamStartEvent(readString(message?.model));
  }

  #blockStart(payload: JsonObject): StreamEvent | null {
    const arrival = this.#arrivals;
    // A block with no index is accepted while no other is open: what follows
    // can only be for it. Its key is below every index and used once.
    const index = payload.index !== undefined ? blockIndex(payload) : this.#blocks.size === 0 ? -2 - arrival : null;
    if (index === null || this.#indices.has(index)) return this.#malformedBlock();
    this.#indices.add(index);
    this.#arrivals += 1;
    const block = readObject(payload.content_block);
    if (block === null || blockHidesAField(block)) return this.#malformedBlock();
    const type = readString(block.type);

    // A fallback counts from where it arrives: the calls that arrived before
    // it were declined, whether or not its block ever stops.
    if (type === 'fallback') this.#lastFallback = arrival;
    this.#blocks.set(index, {
      type,
      text: '',
      input: startInput(block.input),
      given: type === 'tool_use' && givesInput(block.input),
      id: readString(block.id),
      name: readString(block.name),
      arrival,
    });

    // A text block opening is worth announcing; a tool block opening is not,
    // because the tool call is only meaningful once its arguments have arrived.
    return type === 'text' ? new TextStartEvent(this.#messageId) : null;
  }

  #blockDelta(payload: JsonObject): StreamEvent | null {
    const index = this.#openBlockKey(payload);
    if (index === null) return this.#malformedBlock();
    const delta = readObject(payload.delta);
    const block = this.#blocks.get(index);

    // At a tool call's block, a delta that is not there may be input that is lost.
    if (delta === null) return block?.type === 'tool_use' || respells(payload, ['delta']) || (payload.delta ?? null) !== null ? this.#malformedBlock() : null;
    if (blockDeltaHidesAField(delta)) return this.#malformedBlock();
    if (block === undefined) {
      // Tool input that is dropped would leave a call without it.
      return holdsInput(delta) ? this.#malformedBlock() : null;
    }
    // Tool input at a block that takes none is some call's, which would be given without it.
    if (holdsInput(delta) && takesNoInput(block.type)) return this.#malformedBlock();
    // A tool call's block gets input text only: anything else could be input
    // that is dropped.
    if (block.type === 'tool_use' && (readString(delta.type) !== 'input_json_delta' || typeof delta.partial_json !== 'string')) return this.#malformedBlock();

    // Text and tool arguments arrive through the same event with different
    // delta types. Both accumulate; only text is worth emitting per chunk,
    // because a half-parsed JSON fragment is not something a consumer can use.
    if (readString(delta.type) === 'text_delta') {
      const text = readString(delta.text);
      block.text += text;

      return new TextDeltaEvent(text, this.#messageId);
    }

    if (readString(delta.type) === 'input_json_delta') {
      // A tool call whose start gave its input has it whole: input text after
      // it, anything but an empty piece, fails the stream rather than replace it.
      if (block.given && delta.partial_json !== '') return this.#malformedBlock();
      block.text = ToolCall.appendArgumentFragment(block.text, delta.partial_json);
    }

    return null;
  }

  #blockStop(payload: JsonObject): StreamEvent | null {
    const index = this.#openBlockKey(payload);
    if (index === null) return this.#malformedBlock();
    const block = this.#blocks.get(index);

    if (block === undefined) {
      return null;
    }

    this.#blocks.delete(index);

    // Truthful because it was accumulated. Anthropic's `content_block_stop`
    // carries no text of its own, so emitting a complete event without the
    // memory above would mean emitting an empty one.
    if (block.type === 'text') return new TextCompleteEvent(block.text, this.#messageId);
    // Only a client tool call is a tool call: a tool the provider runs
    // (server_tool_use, mcp_tool_use), its result, thinking and the fallback
    // marker are not. Calls are held until the message is complete (finish()).
    // Input that came as text is the input; otherwise it is what the block started with.
    if (block.type === 'tool_use') this.#calls.set(block.arrival, new ToolCall(block.id, block.name, block.text === '' ? block.input : block.text));
    return null;
  }

  #messageDelta(payload: JsonObject): void {
    const delta = readObject(payload.delta);

    if (delta !== null) {
      this.#stopReason = delta;
      if (!givesNoReason(delta.stop_reason)) this.#reasonGiven = delta.stop_reason;
    }

    // Anthropic reports output tokens here rather than at message_stop, and
    // reports them CUMULATIVELY, so the last one wins rather than summing.
    const tokens = readObject(payload.usage);

    if (tokens !== null) {
      if (typeof tokens.output_tokens === 'number') this.#finalUsageReported = true;
      if (typeof tokens.input_tokens === 'number') this.#inputUsageReported = true;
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

/** How often each id stands in the list. All that are not usable, missing, empty or invisible, count as one id. */
function counted(ids: readonly string[]): Map<string, number> {
  const times = new Map<string, number>();
  for (const id of ids.map((one) => (isEmptyId(one) ? '' : one))) times.set(id, (times.get(id) ?? 0) + 1);

  return times;
}

function readObject(value: unknown): JsonObject | null {
  return isJsonObject(value) ? value : null;
}

function readString(value: unknown): string {
  return typeof value === 'string' ? value : '';
}

/** The input a tool block starts with: an object as it is, none given as no arguments, anything else unusable. */
function startInput(input: JsonValue | undefined): ToolCallArguments {
  if (isJsonObject(input)) return input;

  return input === undefined || input === null || input === '' || (Array.isArray(input) && input.length === 0) ? '' : UNUSABLE_ARGUMENTS;
}

/** Whether a tool block's start gives input: anything but {}, [], '', null or no input at all. */
function givesInput(input: JsonValue | undefined): boolean {
  if (isJsonObject(input)) return Object.keys(input).length > 0;

  return input !== undefined && input !== null && input !== '' && !(Array.isArray(input) && input.length === 0);
}

/** The events that are read. Any other is ignored. */
const EVENTS = ['message_start', 'content_block_start', 'content_block_delta', 'content_block_stop', 'message_delta', 'message_stop', 'error'];

/** Whether a block takes no tool input: a tool's result, and the types named here. A type that is not known here may. */
const takesNoInput = (type: string): boolean => type.endsWith('tool_result') || ['text', 'thinking', 'redacted_thinking', 'fallback', 'container_upload', 'compaction', 'mcp_tool_listing', 'connector_text', 'image', 'document', 'search_result'].includes(type);

/** The deltas that hold something else than tool input. */
const OTHER_DELTAS = ['text_delta', 'thinking_delta', 'signature_delta', 'citations_delta'];

/** Whether a delta is tool input: by its type, or, when it has none or one that is not known here, by what it holds. */
function holdsInput(delta: JsonObject): boolean {
  const type = readString(delta.type);

  return type === 'input_json_delta' || (!OTHER_DELTAS.includes(type) && (delta.partial_json ?? '') !== '');
}

/** A block event's index: a non-negative integer, else null. */
function blockIndex(payload: JsonObject): number | null {
  const index = payload.index;

  return typeof index === 'number' && Number.isInteger(index) && index >= 0 ? index : null;
}

