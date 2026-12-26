import { historyCallIds, receivedCallIds } from '../../../internal/mint-call-id.js';
import { repeatedIdEvent, repeatedReceivedIds } from '../../../internal/received-call-ids.js';
import { changedNumberEvent } from '../../../internal/received-numbers.js';
import { unsendableReplyEvent } from '../../../internal/reply-can-go-back.js';
import { namesATool } from '../../../internal/tool-name.js';
import { isJsonObject, type JsonObject } from '../../../json.js';
import { PrismError } from '../../../errors.js';
import { FinishReason } from '../../../enums.js';
import { readChunk } from '../../../internal/chat-chunk.js';
import { StreamedCalls } from '../../../internal/streamed-calls.js';
import { readArray, readObject, readString } from '../../../internal/filters.js';
import {
  ErrorEvent,
  StreamEndEvent,
  type StreamEvent,
  StreamStartEvent,
  TextCompleteEvent,
  TextDeltaEvent,
  TextStartEvent,
  ToolCallEvent,
} from '../../../streaming/events.js';
import { StreamFailureUsageTracker } from '../../../streaming/failure-usage.js';
import type { StreamFailureUsage } from '../../../value-objects/stream-failure-usage.js';
import type { Message } from '../../../value-objects/messages/index.js';
import { openCallIdsSent } from '../../../value-objects/messages/open-call-ids.js';
import { ToolCall } from '../../../value-objects/tool-call.js';
import type { Usage } from '../../../value-objects/usage.js';
import { mapChatFinishReason, mapChatMessages } from './maps.js';
import { chatUsage } from './parse-response.js';

/**
 * The OpenAI chat-completions stream, after the reference's
 * `ChatCompletions\Stream` handler.
 *
 * One instance per stream: it holds the text so far, the tool calls joined from
 * their pieces, and any refusal fragments.
 *
 * What it does NOT do is the reference's tool loop. A reply that holds calls and
 * finishes with `tool_calls` or `stop` emits each call once, whole, and ends the
 * stream with that reason; no tool runs and no second request is sent, as on
 * every other stream in this port.
 */
export class ChatCompletionsStreamMapper {
  readonly #failure = new StreamFailureUsageTracker('openai');

  readonly #model: string;

  #messageId = '';

  #started = false;

  #textStarted = false;

  #textCompleted = false;

  #text = '';

  #refusal = '';

  #finishReason: FinishReason | null = null;

  #usage: Usage | null = null;

  #ended = false;

  /**
   * Whether the finish reason has arrived. It is terminal for calls and
   * content: after it only a usage chunk is read, and the end comes when the
   * stream closes.
   */
  #finished = false;

  /** Whether every choice so far was another reply's; null before any came. A stream that held nothing else is no empty reply. */
  #onlyAnother: boolean | null = null;

  /** Whether the stream has reported an error: then it reports no call. */
  #failed = false;

  readonly #toolCalls = new StreamedCalls();

  /** The request's messages: a received id is none their calls hold open, and an id given here is none of theirs. */
  readonly #history: readonly Message[];

  constructor(model: string, history: readonly Message[] = []) {
    this.#model = model;
    this.#history = history;
  }

  /**
   * The events for one decoded chunk.
   *
   * @throws PrismError code `provider_response_error` for a refusal, once the
   *   chunk carrying a finish reason arrives (or the stream ends): earlier
   *   deltas are provisional, so a refusal is never completed as text.
   */
  map(payload: JsonObject): StreamEvent[] {
    this.#failure.record(payload);
    const events: StreamEvent[] = [];

    if (this.#ended || this.#failed) {
      return events;
    }

    if (this.#finished) {
      // After the finish reason only usage is read; anything else, a reported
      // error included, is ignored.
      const usage = readObject(payload.usage);
      if (usage !== null) this.#usage = chatUsage(usage);

      return events;
    }

    if (!this.#started) {
      this.#started = true;
      this.#messageId = readString(payload.id, '');
      events.push(new StreamStartEvent(this.#model));
    }

    const error = streamErrorOf(payload);
    if (error !== null) {
      // A stream that reports an error anywhere reports no call.
      this.#failed = true;
      events.push(this.#errorEvent(error));

      return events;
    }

    const usage = readObject(payload.usage);
    if (usage !== null) {
      this.#usage = chatUsage(usage);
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
    // Only a string that is not empty is a finish reason: some servers send ''
    // on every chunk until the last.
    const rawFinish = typeof choice.finish_reason === 'string' && choice.finish_reason !== '' ? choice.finish_reason : null;

    if (typeof delta.refusal === 'string') {
      this.#refusal += delta.refusal;
    }

    if (this.#refusal !== '' && rawFinish !== null) {
      throw this.#refused();
    }

    if (readArray(delta.tool_calls).length > 0) {
      if (!this.#toolCalls.addChunk(readArray(delta.tool_calls).filter(isJsonObject))) {
        this.#failed = true;
        events.push(new ErrorEvent('stream_decode_error', 'The stream sent a piece of a tool call that does not fit one call.', undefined, undefined, false, this.failureUsage()));

        return events;
      }

      // A chunk carrying fragments is read for those alone, as the reference
      // does -- UNLESS it also finishes the turn. Some servers put the last
      // fragment and `finish_reason: "tool_calls"` in one chunk; returning
      // here would drop every call and end the stream as a plain Stop. The
      // reference has that defect; this port does not copy it.
      if (rawFinish === null) {
        return events;
      }
    }

    const finishReason = mapChatFinishReason(rawFinish);

    // Some servers finish a reply that holds calls with `stop`; without streaming
    // those are given too. The end carries the reason the server sent.
    const givesCalls = finishReason === FinishReason.ToolCalls || (finishReason === FinishReason.Stop && this.#toolCalls.all().length > 0);

    if (givesCalls) {
      // A call that names no tool fails the stream: the error, and no call.
      if (this.#toolCalls.all().some((call) => !namesATool(call.name))) {
        this.#failed = true;
        events.push(new ErrorEvent('invalid_tool_call_id', 'A tool call the provider sent names no tool.', undefined, undefined, false, this.failureUsage()));

        return events;
      }
      // So does a call whose id repeats another of the response, or one the history holds open.
      const calls = this.#toolCalls.all();
      const sent = calls.map((call) => call.id);
      const repeated = repeatedReceivedIds(sent, openCallIdsSent(this.#history));
      if (repeated !== null) {
        this.#failed = true;
        events.push(repeatedIdEvent(repeated, this.failureUsage()));

        return events;
      }
      // A call received with no usable id is given one (receivedCallIds()).
      const ids = receivedCallIds(sent, 'call_hex', historyCallIds(this.#history));
      const received = calls.map((call, at) => new ToolCall(ids[at]!, call.name, call.args));
      // So does a number that is not as the model wrote it.
      const changed = changedNumberEvent(received, this.failureUsage());
      if (changed !== null) {
        this.#failed = true;
        events.push(changed);

        return events;
      }
      // So does a call that could not be sent back.
      const unsendable = unsendableReplyEvent((messages) => mapChatMessages(messages, []), received, this.failureUsage());
      if (unsendable !== null) {
        this.#failed = true;
        events.push(unsendable);

        return events;
      }
      if (finishReason === FinishReason.Stop) this.#addText(delta, events);
      this.#completeText(events);

      // Reported at the finish reason, once the arguments are whole, never as
      // fragments.
      for (const call of received) events.push(new ToolCallEvent(call, this.#messageId));
      this.#finishReason = finishReason;
      this.#finished = true;

      return events;
    }

    this.#addText(delta, events);

    if (rawFinish !== null) {
      this.#completeText(events);
      this.#finishReason = finishReason;
      this.#finished = true;
    }

    return events;
  }

  /** Whether the finish reason has arrived: a failure after it is not an error. */
  finished(): boolean {
    return this.#finished;
  }

  /** Whether the stream has reported an error: it then ends, with no call and no end event. */
  failed(): boolean {
    return this.#failed;
  }

  /**
   * The closing events once the transport is done: a refusal that never saw a
   * finish chunk is still refused, and otherwise the stream ends with the
   * finish reason it reported. Some servers report none: a stream that said it
   * is over (`done`, its `[DONE]`) and holds no tool call then ends as Stop.
   */
  finish(done = false): StreamEvent[] {
    if (this.#ended) {
      return [];
    }

    if (this.#failed) {
      // An error ends the stream: no end event after it.
      this.#ended = true;

      return [];
    }

    if (this.#refusal !== '' && !this.#finished) {
      throw this.#refused();
    }

    if (!this.#finished && (!done || this.#onlyAnother === true || this.#toolCalls.all().length > 0)) {
      // Truncated: a stream that only stops before its finish reason, or that
      // holds a tool call without one, reports one error, and no call and no end.
      this.#failed = true;
      this.#ended = true;

      return [new ErrorEvent('incomplete_stream', 'The stream ended before the response finished.', undefined, undefined, false, this.failureUsage())];
    }

    return [this.#end()];
  }

  failureUsage(): StreamFailureUsage | null {
    return this.#failure.snapshot();
  }

  decodeFailure(): ErrorEvent {
    this.#failed = true;
    return new ErrorEvent('stream_decode_error', 'The stream contained invalid JSON.', undefined, undefined, false, this.failureUsage());
  }

  #errorEvent(error: JsonObject): ErrorEvent {
    return new ErrorEvent(
      readString(error.type, 'unknown_error'),
      readString(error.message, 'No error message provided'),
      undefined,
      undefined,
      false,
      this.failureUsage(),
    );
  }

  #refused(): PrismError {
    return PrismError.providerResponseError(`OpenAI refused the request: ${this.#refusal}`)
      .withStreamFailureUsage(this.failureUsage());
  }

  #addText(delta: JsonObject, events: StreamEvent[]): void {
    if (typeof delta.content !== 'string' || delta.content === '') return;
    if (!this.#textStarted) {
      this.#textStarted = true;
      events.push(new TextStartEvent(this.#messageId));
    }
    this.#text += delta.content;
    events.push(new TextDeltaEvent(delta.content, this.#messageId));
  }

  #completeText(events: StreamEvent[]): void {
    if (this.#textStarted && !this.#textCompleted && this.#text !== '') {
      this.#textCompleted = true;
      events.push(new TextCompleteEvent(this.#text, this.#messageId));
    }
  }

  #end(): StreamEndEvent {
    this.#ended = true;

    // Usage stays null when the provider reported none, and is marked
    // missing: a zeroed Usage would claim the generation was free.
    return new StreamEndEvent(this.#finishReason ?? FinishReason.Stop, this.#usage, undefined, undefined, this.#usage === null || this.#usage.usageMissing);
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
