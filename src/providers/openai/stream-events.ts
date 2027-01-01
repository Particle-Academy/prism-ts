import { namesATool } from '../../internal/tool-name.js';
import { isJsonObject, type JsonObject } from '../../json.js';
import { finishReasonFromValue, FinishReason } from '../../enums.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { refusalOf } from './maps/finish-reason-map.js';
import { phaseOf } from './output-text.js';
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

    case 'response.output_item.added': {
      // Only a message holds text: a reasoning item or a call starts none.
      const item = readObject(payload.item);

      return item?.type === 'message' ? new TextStartEvent(readString(item.id) || readString(payload.item_id)) : null;
    }

    case 'response.output_text.delta':
      return new TextDeltaEvent(readString(payload.delta), readString(payload.item_id));

    case 'response.output_text.done':
      return new TextCompleteEvent(readString(payload.text), readString(payload.item_id));

    case 'response.output_item.done':
      return toolCallEvent(payload, failureUsage);

    case 'error':
    case 'response.failed':
      return failedEvent(payload, failureUsage);

    case 'response.completed':
    case 'response.incomplete': {
      const reported = usage(payload);

      const response = readObject(payload.response);
      // The response's status decides, whatever reason stands beside it.
      if (type === 'response.incomplete' && response?.status === 'failed') return failedEvent(payload, failureUsage);
      if (type === 'response.incomplete' && response?.status === 'cancelled') return new ErrorEvent('incomplete_stream', 'The stream ended before the response completed.', undefined, undefined, false, failureUsage);
      const phase = response === null ? null : phaseOf(response);
      const refusal = type === 'response.completed' && response !== null ? refusalOf(response) : null;

      return new StreamEndEvent(refusal === null ? finishReason(payload) : FinishReason.Refusal, reported, undefined, undefined, reported === null || reported.usageMissing, { ...(phase === null ? {} : { phase }), ...(refusal === null ? {} : { refusal }) });
    }

    default:
      return null;
  }
}

function failedEvent(payload: JsonObject, failureUsage: StreamFailureUsage | null): ErrorEvent {
  const { code, message } = reportedError(payload);

  return new ErrorEvent(
    code || 'unknown_error',
    message || 'The provider reported an error mid-stream.',
    undefined, undefined, undefined, failureUsage,
  );
}

function toolCallEvent(payload: JsonObject, failureUsage: StreamFailureUsage | null): StreamEvent | null {
  const item = readObject(payload.item);

  // Only function calls become tool-call events. `output_item.done` also closes
  // ordinary message items, and treating those as tool calls would invent one
  // per assistant turn.
  if (item === null || item.type !== 'function_call') {
    return null;
  }

  // A call that names no tool fails the stream: the error, and no call.
  if (!namesATool(item.name)) return new ErrorEvent('invalid_tool_call_id', 'A tool call the provider sent names no tool.', undefined, undefined, false, failureUsage);

  // The call_id is the id, and there is no result id: the call names no item.
  // An empty call_id is kept, so that the reply is refused (hasNoId()).
  return new ToolCallEvent(
    new ToolCall(readString(item.call_id) || readString(item.id), item.name, ToolCall.storableArguments(item.arguments), item.call_id === '' ? '' : null),
    readString(payload.item_id) || readString(item.id),
  );
}

/** The error an event reports: in its `error`, in its response's, or in the event itself. */
function reportedError(payload: JsonObject): { code: string; message: string } {
  const error = readObject(payload.error) ?? readObject(readObject(payload.response)?.error) ?? payload;

  return { code: readString(error.code), message: readString(error.message) };
}

function finishReason(payload: JsonObject): FinishReason {
  const response = readObject(payload.response);
  const incomplete = readObject(response?.incomplete_details);

  // `incomplete` carries its own reason; the response status does not say why.
  if (incomplete !== null && readString(incomplete.reason) === 'max_output_tokens') {
    return FinishReason.Length;
  }

  // A completed event whose response says no status completed it.
  if (response === null || (payload.type === 'response.completed' && (response.status ?? null) === null)) return FinishReason.Stop;

  return finishReasonFromValue(mapStatus(readString(response.status)));
}

function mapStatus(status: string): string {
  return status === 'completed' ? 'stop' : status === 'incomplete' ? 'length' : 'unknown';
}

function usage(payload: JsonObject): Usage | null {
  const raw = readObject(readObject(payload.response)?.usage);

  if (raw === null) {
    return null;
  }

  return new Usage(readNumber(raw.input_tokens), readNumber(raw.output_tokens), null, null, null, null, null, null, typeof raw.input_tokens !== 'number' || typeof raw.output_tokens !== 'number');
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
