import { canonicalKeyOfText, isJsonObject, type JsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { finishReasonFromValue, FinishReason } from '../../enums.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { Usage } from '../../value-objects/usage.js';
import type { StreamFailureUsage } from '../../value-objects/stream-failure-usage.js';
import type {
  StreamEvent} from '../../streaming/events.js';
import {
  ErrorEvent,
  StreamEndEvent,
  StreamStartEvent,
  TextCompleteEvent,
  TextDeltaEvent,
  TextStartEvent,
  ToolCallEvent,
} from '../../streaming/events.js';
import { resolveToolCallId } from '../../internal/tool-call-id.js';

/**
 * Map one OpenAI Responses SSE payload to zero or one port events.
 *
 * RETURNS NULL FOR ANYTHING IT DOES NOT RECOGNISE, on purpose. OpenAI adds
 * event types without warning, and a mapper that threw on an unknown `type`
 * would turn a provider's additive change into an outage for every consumer.
 * A stream that silently ignores an event it cannot use still delivers the
 * text; one that throws delivers nothing.
 */
export function mapStreamEvent(payload: JsonObject, failureUsage: StreamFailureUsage | null = null): StreamEvent | null {
  const type = typeof payload.type === 'string' ? payload.type : '';

  switch (type) {
    case 'response.created':
      return new StreamStartEvent(readModel(payload));

    case 'response.output_item.added':
      return new TextStartEvent(readString(payload.item_id) || readString(payload.id));

    case 'response.output_text.delta':
      return new TextDeltaEvent(readString(payload.delta), readString(payload.item_id));

    case 'response.output_text.done':
      return new TextCompleteEvent(readString(payload.text), readString(payload.item_id));

    case 'response.output_item.done':
      return toolCallEvent(payload);

    case 'error':
    case 'response.failed':
      return new ErrorEvent(
        readString(readObject(payload.error)?.code) || 'unknown_error',
        readString(readObject(payload.error)?.message) || 'The provider reported an error mid-stream.',
        undefined, undefined, undefined, failureUsage,
      );

    case 'response.completed':
    case 'response.incomplete':
      return new StreamEndEvent(finishReason(payload), usage(payload));

    default:
      return null;
  }
}

function toolCallEvent(payload: JsonObject): StreamEvent | null {
  const item = readObject(payload.item);

  // Only function calls become tool-call events. `output_item.done` also closes
  // ordinary message items, and treating those as tool calls would invent one
  // per assistant turn.
  if (item === null || item.type !== 'function_call') {
    return null;
  }

  // As on a complete response: the call's id is its item id (its call_id
  // when the provider gave none), and it is answered under its call_id, a
  // fresh one when the provider sent none. The event carries the item id.
  const callId = resolveToolCallId(readString(item.call_id), 'openai');
  const itemId = readString(item.id) || readString(payload.item_id) || null;

  return new ToolCallEvent(
    new ToolCall(itemId ?? callId, readString(item.name), ToolCall.storableArguments(item.arguments), callId, null, null, itemId),
    itemId ?? callId,
  );
}

function finishReason(payload: JsonObject): FinishReason {
  const response = readObject(payload.response);
  const incomplete = readObject(response?.incomplete_details);

  // `incomplete` carries its own reason; the response status does not say why.
  if (incomplete !== null && readString(incomplete.reason) === 'max_output_tokens') {
    return FinishReason.Length;
  }

  return response === null ? FinishReason.Stop : finishReasonFromValue(mapStatus(readString(response.status)));
}

function mapStatus(status: string): string {
  return status === 'completed' ? 'stop' : status === 'incomplete' ? 'length' : 'unknown';
}

function usage(payload: JsonObject): Usage | null {
  const raw = readObject(readObject(payload.response)?.usage);

  if (raw === null) {
    return null;
  }

  return new Usage(readNumber(raw.input_tokens), readNumber(raw.output_tokens));
}

function readModel(payload: JsonObject): string {
  return readString(readObject(payload.response)?.model) || readString(payload.model);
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

/**
 * The parts of each streamed function call, checked against each other as
 * they arrive: the item an output_item.added opens, its argument deltas, and
 * the item its output_item.done closes. A call whose parts disagree is
 * refused before it is handed on: other arguments (or none) where its deltas
 * or its added item carried some, or deltas of two calls interleaved, as
 * malformed arguments; another name, id, call_id or type, as stored content.
 */
export class ResponsesStreamCalls {
  readonly #open = new Map<string, { item: JsonObject; deltas: string; hadDeltas: boolean }>();

  /** The call whose argument deltas are arriving, until its arguments are done. */
  #arguments: string | null = null;

  /** The refusal this payload makes, or null. */
  check(payload: JsonObject): PrismError | null {
    const type = readString(payload.type);
    const key = keyOf(payload);

    if (type === 'response.output_item.added') {
      const item = readObject(payload.item);
      if (item !== null && item.type === 'function_call') this.#open.set(key, { item, deltas: '', hadDeltas: false });
      return null;
    }

    if (type === 'response.function_call_arguments.delta') {
      const open = this.#open.get(key);
      if (open === undefined) return null;
      if (this.#arguments !== null && this.#arguments !== key) return PrismError.malformedToolCallArguments(readString(open.item.name));
      this.#arguments = key;
      open.deltas += readString(payload.delta);
      open.hadDeltas = true;
      return null;
    }

    if (type === 'response.function_call_arguments.done') {
      if (this.#arguments === key) this.#arguments = null;
      return null;
    }

    if (type !== 'response.output_item.done') return null;

    const open = this.#open.get(key);
    if (open === undefined) return null;
    this.#open.delete(key);
    if (this.#arguments === key) this.#arguments = null;
    const done = readObject(payload.item);
    if (done === null || done.type !== 'function_call') return PrismError.unreplayableStoredContent();
    for (const field of ['id', 'call_id', 'name']) {
      const added = open.item[field];
      if (typeof added === 'string' && added !== '' && done[field] !== added) return PrismError.unreplayableStoredContent();
    }
    const stated = open.hadDeltas ? open.deltas : readString(open.item.arguments);
    if (stated === '') return null;
    if (typeof done.arguments !== 'string' || !sameArguments(done.arguments, stated)) return PrismError.malformedToolCallArguments(readString(done.name));

    return null;
  }
}

/** A streamed call's key: its output index, else its item id. */
function keyOf(payload: JsonObject): string {
  if (typeof payload.output_index === 'number') return `#${payload.output_index}`;

  return `id:${readString(payload.item_id) || readString(readObject(payload.item)?.id)}`;
}

function sameArguments(left: string, right: string): boolean {
  if (left === right) return true;
  try {
    const key = canonicalKeyOfText(left);
    return key !== null && key === canonicalKeyOfText(right);
  } catch {
    return false;
  }
}
