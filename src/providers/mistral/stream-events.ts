import { argumentsReceived } from '../../internal/cut-off-arguments.js';
import { historyCallIds, receivedCallIds } from '../../internal/mint-call-id.js';
import { repeatedIdEvent, repeatedReceivedIds } from '../../internal/received-call-ids.js';
import { changedNumberEvent } from '../../internal/received-numbers.js';
import { unsendableReplyEvent } from '../../internal/reply-can-go-back.js';
import { namesATool } from '../../internal/tool-name.js';
import { isJsonObject, type JsonObject } from '../../json.js';
import { FinishReason } from '../../enums.js';
import { readChunk } from '../../internal/chat-chunk.js';
import { PrismError } from '../../errors.js';
import { StreamedCalls } from '../../internal/streamed-calls.js';
import { readArray, readObject, readString } from '../../internal/filters.js';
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
import type { Message } from '../../value-objects/messages/index.js';
import { openCallIdsSent } from '../../value-objects/messages/open-call-ids.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { Usage } from '../../value-objects/usage.js';
import type { StreamFailureUsage } from '../../value-objects/stream-failure-usage.js';
import { StreamFailureUsageTracker } from '../../streaming/failure-usage.js';
import { isCompleteFinish } from './maps/finish-reason-map.js';
import { mapMessages } from './maps/message-map.js';

/**
 * Mistral's chat-completions stream, which needs MEMORY.
 *
 * Every chunk is a `chat.completion.chunk` carrying a `delta` and nothing else
 * — no message id after the first chunk, no accumulated text, and tool-call
 * arguments arrive SPLIT ACROSS CHUNKS keyed only by an index. So a chunk
 * cannot be mapped in isolation, the way an OpenAI Responses event can.
 *
 * That puts this closer to the Anthropic mapper than to the OpenAI one, for a
 * different provider-side reason, and it carries the same consequence: one
 * instance per stream. A shared mapper would let two concurrent generations
 * read each other's accumulated text, which surfaces under load and looks like
 * the model hallucinating.
 */
export class MistralStreamMapper {
  /** The request's messages: a received id is none their calls hold open, and an id given here is none of theirs. */
  readonly #history: readonly Message[];

  constructor(history: readonly Message[] = []) {
    this.#history = history;
  }

  readonly #failure = new StreamFailureUsageTracker('mistral');
  #messageId = '';

  #model = '';

  #started = false;

  #textStarted = false;

  #text = '';

  #usage: Usage | null = null;

  /**
   * The finish reason, once it has arrived. It is terminal for calls and
   * content: after it only usage is read, and the end comes when the stream
   * closes.
   */
  #finishReason: string | null = null;

  #ended = false;

  /** Whether every choice so far was another reply's; null before any came. A stream that held nothing else is no empty reply. */
  #onlyAnother: boolean | null = null;

  /** Whether the stream has reported an error: then it reports no call. */
  #failed = false;

  /** The tool calls, joined from their pieces. */
  readonly #toolCalls = new StreamedCalls();

  /**
   * The events for one chunk — zero, one, or several.
   *
   * SEVERAL, unlike the other mappers' one-or-none, because a single Mistral
   * chunk can both start the stream and carry the first token, and the final
   * chunk can complete the text, flush a tool call and end the stream at once.
   * Returning only the first would drop the rest silently.
   */
  map(payload: JsonObject): StreamEvent[] {
    this.#failure.record(payload);
    const events: StreamEvent[] = [];

    if (this.#ended || this.#failed) {
      return events;
    }

    if (this.#finishReason !== null) {
      // After the finish reason only usage is read; anything else, a reported
      // error included, is ignored.
      const usage = readObject(payload.usage);
      if (usage !== null) this.#usage = Usage.fromCounts(usage.prompt_tokens, usage.completion_tokens);

      return events;
    }

    if (!this.#started) {
      this.#started = true;
      this.#messageId = readString(payload.id, '');
      this.#model = readString(payload.model, '');
      events.push(new StreamStartEvent(this.#model));
    }

    const error = streamErrorOf(payload);
    if (error !== null) {
      // A stream that reports an error anywhere reports no call.
      this.#failed = true;
      events.push(new ErrorEvent(readString(error.type, 'unknown_error'), readString(error.message, 'No error message provided'), undefined, undefined, false, this.failureUsage()));

      return events;
    }

    const usage = readObject(payload.usage);

    if (usage !== null) {
      // Usage arrives on the LAST chunk on Mistral, not alongside the deltas,
      // so it is stored rather than emitted and read again at stream end.
      this.#usage = Usage.fromCounts(usage.prompt_tokens, usage.completion_tokens);
    }

    const read = readChunk(payload);
    if (read === null) {
      this.#failed = true;
      events.push(new ErrorEvent('stream_decode_error', PrismError.hiddenField().message, undefined, undefined, false, this.failureUsage()));

      return events;
    }
    const { choice, delta } = read;
    if (choice === null) {
      if (readArray(payload.choices).length > 0) this.#onlyAnother ??= true;

      return events;
    }
    this.#onlyAnother = false;
    const text = deltaText(delta);

    if (text !== '') {
      if (!this.#textStarted) {
        this.#textStarted = true;
        events.push(new TextStartEvent(this.#messageId));
      }

      this.#text += text;
      events.push(new TextDeltaEvent(text, this.#messageId));
    }

    if (!this.#toolCalls.addChunk(readArray(delta.tool_calls).filter(isJsonObject))) {
      this.#failed = true;
      events.push(new ErrorEvent('stream_decode_error', 'The stream sent a piece of a tool call that does not fit one call.', undefined, undefined, false, this.failureUsage()));

      return events;
    }

    const finishReason = readString(choice.finish_reason, '');

    if (finishReason !== '') {
      // A call that names no tool fails the stream: the error, and no call.
      if (this.#toolCalls.all().some((call) => !namesATool(call.name))) {
        this.#failed = true;
        events.push(new ErrorEvent('invalid_tool_call_id', 'A tool call the provider sent names no tool.', undefined, undefined, false, this.failureUsage()));

        return events;
      }
      // So does a call whose id repeats another of the response, or one the history holds open.
      const repeated = repeatedReceivedIds(this.#toolCalls.all().map((call) => call.id), openCallIdsSent(this.#history));
      if (repeated !== null) {
        this.#failed = true;
        events.push(repeatedIdEvent(repeated, this.failureUsage()));

        return events;
      }
      // A call received with no usable id is given one (receivedCallIds()).
      const calls = this.#toolCalls.all();
      const ids = receivedCallIds(calls.map((call) => call.id), 'mistral', historyCallIds(this.#history));
      const received = calls.map((call, at) => new ToolCall(ids[at]!, call.name, argumentsReceived(call.args, at === calls.length - 1, isCompleteFinish(finishReason)) || '{}'));
      // So does a number that is not as the model wrote it.
      const changed = changedNumberEvent(received, this.failureUsage());
      if (changed !== null) {
        this.#failed = true;
        events.push(changed);

        return events;
      }
      // So does a call that could not be sent back.
      const unsendable = unsendableReplyEvent((messages) => mapMessages(messages, []), received, this.failureUsage());
      if (unsendable !== null) {
        this.#failed = true;
        events.push(unsendable);

        return events;
      }
      if (this.#textStarted) {
        events.push(new TextCompleteEvent(this.#text, this.#messageId));
      }

      this.#finishReason = finishReason;
      // Flushed at the finish reason, once the arguments are whole: emitting a
      // tool call while its JSON is still arriving hands a consumer a fragment
      // that will not parse.
      for (const call of received) events.push(new ToolCallEvent(call, this.#messageId));
    }

    return events;
  }

  /** Whether the finish reason has arrived: a failure after it is not an error. */
  finished(): boolean {
    return this.#finishReason !== null;
  }

  /** Whether the stream has reported an error: it then ends, with no call and no end event. */
  failed(): boolean {
    return this.#failed;
  }

  /**
   * The end, once the stream has closed: with the usage reported, or with
   * usage unknown (null) and marked missing. A stream that never reached its
   * finish reason is truncated, and reports one error with no end, unless it
   * said it is over (`done`, its `[DONE]`) and holds no tool call: that one
   * ends as Stop.
   */
  finish(done = false): StreamEvent[] {
    if (this.#ended) return [];
    this.#ended = true;
    // An error ends the stream: no end event after it.
    if (this.#failed) return [];
    if (this.#finishReason === null && (!done || this.#onlyAnother === true || this.#toolCalls.all().length > 0)) {
      // Truncated: one error, and no call and no end.
      this.#failed = true;

      return [new ErrorEvent('incomplete_stream', 'The stream ended before the response finished.', undefined, undefined, false, this.failureUsage())];
    }

    // Usage stays NULL when Mistral reported none, rather than becoming a
    // zeroed Usage — zero tokens claims the generation was free. The event's
    // third parameter is the event's own id, not the message id; passing the
    // message id there compiles fine and quietly renames every end event.
    return [new StreamEndEvent(this.#finishReason === null ? FinishReason.Stop : mapStreamFinishReason(this.#finishReason), this.#usage, undefined, undefined, this.#usage === null || this.#usage.usageMissing)];
  }

  failureUsage(): StreamFailureUsage | null {
    return this.#failure.snapshot();
  }

  decodeFailure(): ErrorEvent {
    this.#failed = true;
    return new ErrorEvent('stream_decode_error', 'The stream contained invalid JSON.', undefined, undefined, false, this.failureUsage());
  }
}

/**
 * A delta's text, from either shape.
 *
 * `content` is a string on ordinary models and an array of typed chunks on
 * reasoning ones. An array stringified is `[object Object]`, which reaches the
 * consumer as tokens the model never produced.
 */
function deltaText(delta: JsonObject): string {
  if (typeof delta.content === 'string') {
    return delta.content;
  }

  return readArray(delta.content)
    .filter(isJsonObject)
    .filter((chunk) => chunk.type === 'text')
    .map((chunk) => readString(chunk.text, ''))
    .join('');
}

function mapStreamFinishReason(reason: string): FinishReason {
  switch (reason) {
    case 'stop':
      return FinishReason.Stop;
    case 'tool_calls':
      return FinishReason.ToolCalls;
    case 'length':
    case 'model_length':
      return FinishReason.Length;
    case 'content_filter':
      return FinishReason.ContentFilter;
    default:
      return FinishReason.Unknown;
  }
}

/**
 * The error a chunk reports, if any: an `error` member (OpenAI and
 * compatible servers), or a chunk that is itself an error object (Mistral).
 */
function streamErrorOf(payload: JsonObject): JsonObject | null {
  if (payload.error !== undefined && payload.error !== null) return readObject(payload.error) ?? {};
  if (payload.object === 'error') return payload;

  return null;
}
