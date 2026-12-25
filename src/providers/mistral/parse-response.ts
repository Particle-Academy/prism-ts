import { historyCallIds, receivedCallIds } from '../../internal/mint-call-id.js';
import { refuseRepeatedReceivedIds } from '../../internal/received-call-ids.js';
import type { Message } from '../../value-objects/messages/index.js';
import { openCallIdsSent } from '../../value-objects/messages/open-call-ids.js';
import { chatMessageHidesAField, respells } from '../../internal/hidden-fields.js';
import { refuseChangedNumbers } from '../../internal/received-numbers.js';
import { refuseUnsendableReply } from '../../internal/reply-can-go-back.js';
import { receivedToolName } from '../../internal/tool-name.js';
import type { JsonObject } from '../../json.js';
import { isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { FinishReason } from '../../enums.js';
import { listAt, readArray, readNullableNumber, readNumber, readObject, readString, whereNotNull } from '../../internal/filters.js';
import type { TextRequest } from '../../text/request.js';
import { ResponseBuilder } from '../../text/response-builder.js';
import type { TextResponse } from '../../text/response.js';
import { TextStep } from '../../text/step.js';
import { Meta } from '../../value-objects/meta.js';
import type { ProviderRateLimit } from '../../value-objects/provider-rate-limit.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { Usage } from '../../value-objects/usage.js';
import { isCompleteFinish, mapFinishReason } from './maps/finish-reason-map.js';
import { mapMessages } from './maps/message-map.js';
import { argumentsReceived } from '../../internal/cut-off-arguments.js';

export interface ParseTextResponseOptions {
  rateLimits?: readonly ProviderRateLimit[];
}

/**
 * Turn a raw Mistral chat-completions payload into a `TextResponse`.
 *
 * No HTTP happens here, so a stored payload replays through exactly the code
 * path a live call takes.
 *
 * @throws PrismError code `provider_response_error` when the payload is
 *   missing, empty, or carries a `message` under an error shape.
 * @throws PrismError code `max_tokens_exceeded` when generation was cut short.
 * @throws PrismError code `tool_loop_not_supported` when the response stopped
 *   on tool calls. Running tools is outside this port's slice, and returning a
 *   half-formed response would be worse than saying so.
 */
export function parseTextResponse(
  request: TextRequest,
  rawBody: unknown,
  options: ParseTextResponseOptions = {},
): TextResponse {
  const data = validateResponse(rawBody);
  const finishReason = mapFinishReason(data);

  if (finishReason === FinishReason.ToolCalls) {
    throw PrismError.toolLoopNotSupported();
  }

  // A Length finish RETURNS the partial answer here, and does not throw.
  //
  // The reference's stance is per-PROVIDER rather than uniform, which is easy to
  // misread: Anthropic and Mistral return, OpenAI's Responses handler and its
  // structured handler throw, and Azure throws. This port previously threw for
  // all three providers, so it matched the reference on OpenAI and diverged on
  // the other two.
  //
  // Returning is the right behaviour to copy here. The model did write something
  // usable and you paid for the tokens, and running out of room is exactly when
  // the usage numbers matter most -- it is the expensive case and the unfinished
  // one at once, so throwing discards the reasoning-token count on the very call
  // where a caller most wants it.
  //
  // The cost is real and is the caller's to manage: code that ignores
  // finishReason will treat a truncated answer as a complete one. That is why
  // FinishReason.Length is on the response rather than implied.
  //
  // Found by prism-parity's anthropic-text-response suite (G-50). The existing
  // seventeen OpenAI rows never caught it because none of them sends a
  // max_tokens finish.

  const builder = new ResponseBuilder();

  builder.addStep(buildStep(data, request, finishReason, options.rateLimits ?? []));

  return builder.toResponse();
}

export function validateResponse(rawBody: unknown): JsonObject {
  if (!isJsonObject(rawBody) || Object.keys(rawBody).length === 0) {
    throw PrismError.providerResponseError('Mistral returned an empty or non-object response body.');
  }

  // Mistral reports failures two ways: an `object: "error"` envelope, and a
  // bare `{ message, type }` on validation errors. Both are checked, because
  // only the first carries a recognisable marker and the second is what a
  // malformed request actually gets back.
  const error = readObject(rawBody.error);

  if (error !== null) {
    throw PrismError.providerResponseError(
      `Mistral error [${readString(error.type, 'unknown')}]: ${readString(error.message, 'unknown')}`,
    );
  }

  if (rawBody.object === 'error' || (typeof rawBody.message === 'string' && rawBody.choices === undefined)) {
    throw PrismError.providerResponseError(
      `Mistral error [${readString(rawBody.type, 'unknown')}]: ${readString(rawBody.message, 'unknown')}`,
    );
  }

  return rawBody;
}

/** The first choice, or an empty object. Mistral returns one unless `n` was set. */
function firstChoice(data: JsonObject): JsonObject {
  const choice = readArray(data.choices)[0];

  return isJsonObject(choice) ? choice : {};
}

/** The first choice's message, or an empty object. */
export function firstChoiceMessage(data: JsonObject): JsonObject {
  if (respells(data, ['choices']) || listAt(data.choices) === null || respells(firstChoice(data), ['message'])) throw PrismError.hiddenField();

  return readObject(firstChoice(data).message) ?? {};
}

function buildStep(
  data: JsonObject,
  request: TextRequest,
  finishReason: FinishReason,
  rateLimits: readonly ProviderRateLimit[],
): TextStep {
  const message = firstChoiceMessage(data);
  const usage = readObject(data.usage) ?? {};

  return new TextStep({
    text: extractText(message),
    finishReason,
    toolCalls: mapToolCalls(message, request.messages(), isCompleteFinish(firstChoice(data).finish_reason)),
    usage: new Usage(
      readNumber(usage.prompt_tokens, 0),
      readNumber(usage.completion_tokens, 0),
      null,
      null,
      readNullableNumber(usage.reasoning_tokens),
      null,
      null,
      null,
      // Marked missing when the provider left out a count it always sends.
      typeof usage.prompt_tokens !== 'number' || typeof usage.completion_tokens !== 'number',
    ),
    meta: new Meta(readString(data.id, ''), readString(data.model, ''), rateLimits, null),
    messages: request.messages(),
    systemPrompts: request.systemPrompts(),
    additionalContent: whereNotNull({ thinking: extractThinking(message) }),
    raw: data,
  });
}

/**
 * The reply text, from either shape Mistral uses.
 *
 * `content` is usually a string, but reasoning models return an ARRAY of typed
 * chunks — and taking the array's `toString()` yields `[object Object]`, which
 * looks like a model that answered nonsense rather than a parser that failed.
 */
export function extractText(message: JsonObject): string {
  if (typeof message.content === 'string') {
    return message.content;
  }

  return readArray(message.content)
    .filter(isJsonObject)
    .filter((chunk) => chunk.type === 'text')
    .map((chunk) => readString(chunk.text, ''))
    .join('');
}

/** Reasoning chunks joined, or null when the model did not think. */
export function extractThinking(message: JsonObject): string | null {
  const parts = readArray(message.content)
    .filter(isJsonObject)
    .filter((chunk) => chunk.type === 'thinking')
    .flatMap((chunk) => readArray(chunk.thinking))
    .filter(isJsonObject)
    .map((part) => readString(part.text, ''))
    .filter((text) => text !== '');

  return parts.length > 0 ? parts.join('') : null;
}

function mapToolCalls(message: JsonObject, history: readonly Message[], complete: boolean): ToolCall[] {
  const calls = readArray(message.tool_calls).filter(isJsonObject);
  if (chatMessageHidesAField(message)) throw PrismError.hiddenField();
  const received = calls.map((call) => readString(call.id, ''));
  refuseRepeatedReceivedIds(received, openCallIdsSent(history));
  // A call received with no usable id is given one (receivedCallIds()).
  const ids = receivedCallIds(received, 'mistral', historyCallIds(history));

  const mapped = calls
    .map((call, at) => {
      const fn = readObject(call.function) ?? {};
      const args = argumentsReceived(ToolCall.storableArguments(fn.arguments), at === calls.length - 1, complete);

      return new ToolCall(
        ids[at]!,
        receivedToolName(fn.name),
        // A JSON STRING on the wire, like OpenAI's chat completions and unlike
        // Anthropic's decoded object. Kept as the string; `parsedArguments()`
        // is the one place it is decoded.
        fn.arguments === undefined && args === '' ? '{}' : args,
        null,
      );
    });
  refuseChangedNumbers(mapped);
  refuseUnsendableReply((messages) => mapMessages(messages, []), '', mapped, {});

  return mapped;
}
