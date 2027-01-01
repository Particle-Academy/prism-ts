import { argumentsReceived } from '../../internal/cut-off-arguments.js';
import { itemHidesAField, responseHidesAField } from '../../internal/hidden-fields.js';
import { hasNoId, repeatedIdError, repeatedResponsesIds } from '../../internal/received-call-ids.js';
import { refuseChangedNumbers } from '../../internal/received-numbers.js';
import { refuseUnsendableReply } from '../../internal/reply-can-go-back.js';
import { receivedToolName } from '../../internal/tool-name.js';
import { isCompleted } from './streamed-arguments.js';
import type { JsonObject, JsonValue } from '../../json.js';
import { isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import { FinishReason } from '../../enums.js';
import {
  isTruthyByReferenceRules,
  readArray,
  readNullableNumber,
  readNumber,
  readObject,
  readString,
  whereNotNull,
} from '../../internal/filters.js';
import type { TextRequest } from '../../text/request.js';
import { ResponseBuilder } from '../../text/response-builder.js';
import type { TextResponse } from '../../text/response.js';
import { TextStep } from '../../text/step.js';
import { GeneratedImage } from '../../value-objects/generated-image.js';
import { Meta } from '../../value-objects/meta.js';
import type { ProviderRateLimit } from '../../value-objects/provider-rate-limit.js';
import { isEmptyId } from '../../value-objects/messages/tool-call-ids.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { Usage } from '../../value-objects/usage.js';
import { lastOutputItem, mapFinishReason, refusalOf } from './maps/finish-reason-map.js';
import { mapMessages } from './maps/message-map.js';
import { responseReplayItems } from './replay.js';

export interface ParseTextResponseOptions {
  rateLimits?: readonly ProviderRateLimit[];
  /** Structured responses retain replay items rather than text-only summaries. */
  structured?: boolean;
}

/**
 * Turn a raw OpenAI Responses payload into a `TextResponse`.
 *
 * No HTTP happens here, so a stored payload can be replayed through exactly the
 * code path a live call takes.
 *
 * @throws PrismError code `provider_response_error` when the payload is missing,
 *   empty, or carries an `error`.
 * @throws PrismError code `max_tokens_exceeded` when generation was cut short.
 * @throws PrismError code `tool_loop_not_supported` when the response finished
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

  if (finishReason === FinishReason.Length) {
    const last = lastOutputItem(data) ?? {};

    throw PrismError.maxTokensExceeded(readString(last.status, ''), readString(last.type, ''));
  }

  const builder = new ResponseBuilder();

  builder.addStep(buildStep(data, request, finishReason, options.rateLimits ?? [], options.structured === true));

  return builder.toResponse();
}

function validateResponse(rawBody: unknown): JsonObject {
  if (!isJsonObject(rawBody) || Object.keys(rawBody).length === 0) {
    throw PrismError.providerResponseError('OpenAI returned an empty or non-object response body.');
  }

  if (isTruthyByReferenceRules(rawBody.error)) {
    const error = readObject(rawBody.error) ?? {};

    throw PrismError.providerResponseError(
      `OpenAI error [${readString(error.type, 'unknown')}]: ${readString(error.message, 'unknown')}`,
    );
  }
  if (responseHidesAField(rawBody)) throw PrismError.hiddenField();

  return rawBody;
}

function buildStep(
  data: JsonObject,
  request: TextRequest,
  finishReason: FinishReason,
  rateLimits: readonly ProviderRateLimit[],
  structured: boolean,
): TextStep {
  const output = readArray(data.output);
  const usage = readObject(data.usage) ?? {};
  const inputTokenDetails = readObject(usage.input_tokens_details) ?? {};
  const outputTokenDetails = readObject(usage.output_tokens_details) ?? {};
  const replay = responseReplayItems(output);
  if (output.filter(isJsonObject).some(itemHidesAField)) throw PrismError.hiddenField();
  // The model declined, or stopped at the token limit, which a completed response may say too.
  const stopped = finishReason === FinishReason.Refusal || readObject(data.incomplete_details)?.reason === 'max_output_tokens';
  const toolCalls = mapToolCalls(finishedCalls(data, output), request, !stopped);
  const text = outputText(data, structured);
  refuseUnsendableReply(mapMessages, text, toolCalls, replay.length > 0 ? { output_items: replay } : {});

  return new TextStep({
    text,
    finishReason,
    toolCalls,
    usage: new Usage(
      // Prompt tokens EXCLUDE the cache reads and writes — they are reported
      // separately so a caller can see what the cache saved instead of paying
      // for it twice. As in the reference, never below zero.
      Math.max(0, readNumber(usage.input_tokens, 0) - readNumber(inputTokenDetails.cached_tokens, 0) - readNumber(inputTokenDetails.cache_write_tokens, 0)),
      readNumber(usage.output_tokens, 0),
      readNullableNumber(inputTokenDetails.cache_write_tokens),
      readNullableNumber(inputTokenDetails.cached_tokens),
      readNullableNumber(outputTokenDetails.reasoning_tokens),
      null,
      null,
      null,
      // Marked missing when the provider left out a count it always sends.
      typeof usage.input_tokens !== 'number' || typeof usage.output_tokens !== 'number',
    ),
    meta: new Meta(
      readString(data.id, ''),
      readString(data.model, ''),
      rateLimits,
      typeof data.service_tier === 'string' ? data.service_tier : null,
    ),
    messages: request.messages(),
    systemPrompts: request.systemPrompts(),
    additionalContent: structured ? whereNotNull({
      refusal: refusalOf(data),
      output_items: replay.length > 0 ? replay : null,
    }) : whereNotNull({
      searchQueries: webSearchValues(output, 'search', 'query'),
      openPageUrls: webSearchValues(output, 'open_page', 'url'),
      findInPagePatterns: webSearchValues(output, 'find_in_page', 'pattern'),
      reasoningSummaries: reasoningSummaries(output),
      generatedImages: generatedImages(output),
      imageGenerationCalls: imageGenerationCalls(output),
      refusal: refusalOf(data),
      output_items: replay.length > 0 ? replay : null,
    }),
    raw: data,
  });
}

/**
 * The reply text, as the reference reads it: every text part, in order, of the
 * messages of the final answer, or of every message when none is labelled as
 * the final answer. Without a message, that of the last output item. A
 * structured answer is read from the last of those messages alone: two of them
 * joined would be no JSON.
 */
function outputText(data: JsonObject, lastMessageOnly: boolean): string {
  const messages = readArray(data.output).filter(isJsonObject).filter((item) => item.type === 'message');
  const answers = messages.filter((item) => item.phase === 'final_answer');
  const last = lastOutputItem(data);
  const read = answers.length > 0 ? answers : messages.length > 0 ? messages : last === null ? [] : [last];

  return (lastMessageOnly ? read.slice(-1) : read)
    .flatMap((item) => readArray(item.content).filter(isJsonObject))
    .filter((part) => part.type === 'output_text')
    .map((part) => readString(part.text, ''))
    .join('');
}

/**
 * The call items of a response that is finished. One that was cut off gives
 * none: a call in it may be half a call, and is not checked as one. What names
 * no status counts as completed, as in a stream.
 *
 * @throws PrismError code `provider_response_error` when a response that is
 *   neither completed nor incomplete holds a call, or a completed one holds
 *   a call that is not completed: it would be lost without a sign
 */
function finishedCalls(data: JsonObject, output: readonly JsonValue[]): JsonObject[] {
  const calls = output.filter(isJsonObject).filter((item) => item.type === 'function_call');
  if (calls.length === 0 || data.status === 'incomplete') return [];
  if (isCompleted(data.status) && calls.every((item) => isCompleted(item.status))) return calls;
  throw PrismError.providerResponseError('OpenAI did not complete the response or one of its tool calls, so your app got no tool call from it.');
}

function mapToolCalls(items: readonly JsonObject[], request: TextRequest, complete: boolean): ToolCall[] {
  const calls = items.map((item, at) => {
    const itemId = readString(item.id, '');
    const callId = typeof item.call_id === 'string' ? item.call_id : null;

    return new ToolCall(
      // A call whose item has no usable id goes under its call_id: two such
      // calls would otherwise reach the app under one id.
      isEmptyId(itemId) && callId !== null ? callId : itemId,
      receivedToolName(item.name),
      argumentsReceived(ToolCall.storableArguments(item.arguments), at === items.length - 1, complete),
      callId,
    );
  });
  if (calls.some(hasNoId)) throw PrismError.toolCallWithoutId();
  const repeated = repeatedResponsesIds(calls, request.messages());
  if (repeated !== null) throw repeatedIdError(repeated);
  refuseChangedNumbers(calls);
  return calls;
}

/**
 * The distinct, non-empty values of one field across every web-search call of a
 * given action, or `null` when there were none — the not-null filter above then
 * drops the key rather than reporting an empty search.
 */
function webSearchValues(
  output: readonly JsonValue[],
  actionType: string,
  field: string,
): string[] | null {
  const values = output
    .filter(isJsonObject)
    .filter((item) => item.type === 'web_search_call')
    .map((item) => readObject(item.action) ?? {})
    .filter((action) => action.type === actionType)
    .map((action) => action[field])
    .filter((value): value is string => typeof value === 'string' && value !== '');

  const unique = [...new Set(values)];

  return unique.length > 0 ? unique : null;
}

/**
 * The images a HOSTED image tool generated, or null when there were none.
 *
 * Every other hosted tool here hands its output back through
 * `additionalContent`, and a turn that generated an image had nowhere to put
 * the bytes but `raw` — the untyped escape hatch, not a surface. So a caller
 * using `web_search` was served and a caller using `image_generation` was not.
 *
 * Built as the same `GeneratedImage` the images endpoint returns and then
 * SERIALISED, because `additionalContent` here is typed `JsonValue` and cannot
 * hold a class instance. The reference keeps the object; both ports emit its
 * serialised form, which is byte-identical once the step is serialised — so the
 * cross-language corpora agree and only the in-process ergonomics differ. That
 * difference is general to `additionalContent` in the ports rather than
 * anything about images.
 *
 * Constructed through the value object rather than assembling the literal by
 * hand, so the key names and the revised-prompt handling come from one place
 * and cannot drift from the images endpoint's shape.
 */
function generatedImages(output: readonly JsonValue[]): JsonObject[] | null {
  const images = output
    .filter(isJsonObject)
    .filter((item) => item.type === 'image_generation_call')
    .filter((item) => typeof item.result === 'string' && item.result !== '')
    .map((item) =>
      new GeneratedImage(
        null,
        readString(item.result, ''),
        typeof item.revised_prompt === 'string' ? item.revised_prompt : null,
      ).toObject(),
    );

  return images.length > 0 ? images : null;
}

/**
 * What the provider ACTUALLY drew, as opposed to what was asked for.
 *
 * Separate from the images because this is the part a caller reconciles against
 * its own request: a provider that silently served a different size or quality
 * is visible only here.
 */
function imageGenerationCalls(output: readonly JsonValue[]): JsonObject[] | null {
  const calls = output
    .filter(isJsonObject)
    .filter((item) => item.type === 'image_generation_call')
    .map((item) =>
      whereNotNull({
        id: typeof item.id === 'string' ? item.id : null,
        status: typeof item.status === 'string' ? item.status : null,
        revised_prompt: typeof item.revised_prompt === 'string' ? item.revised_prompt : null,
        size: typeof item.size === 'string' ? item.size : null,
        quality: typeof item.quality === 'string' ? item.quality : null,
        background: typeof item.background === 'string' ? item.background : null,
        output_format: typeof item.output_format === 'string' ? item.output_format : null,
      }),
    );

  return calls.length > 0 ? calls : null;
}

/** Always present, even when empty — the reference does not drop this one. */
function reasoningSummaries(output: readonly JsonValue[]): string[] {
  return output
    .filter(isJsonObject)
    .filter((item) => item.type === 'reasoning')
    .flatMap((item) => readArray(item.summary))
    .filter(isJsonObject)
    .map((summary) => summary.text)
    .filter((text): text is string => typeof text === 'string' && text !== '');
}
