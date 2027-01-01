import { argumentsReceived } from '../../internal/cut-off-arguments.js';
import { eventOf } from '../../internal/filters.js';
import { eventHidesAField, itemHidesAField } from '../../internal/hidden-fields.js';
import { hasNoId, repeatedIdEvent, repeatedResponsesIds } from '../../internal/received-call-ids.js';
import { readJson, replyBody } from '../../internal/exact-numbers.js';
import { changedNumberEvent } from '../../internal/received-numbers.js';
import { unsendableReplyEvent } from '../../internal/reply-can-go-back.js';
import { withWayOut } from '../../internal/open-call-hint.js';
import { mapMessages } from './maps/message-map.js';
import { randomUUID } from 'node:crypto';
import { canonicalJson, isJsonObject } from '../../json.js';
import type { JsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import type { StructuredRequest } from '../../structured/request.js';
import type { StructuredResponse } from '../../structured/response.js';
import { structuredFromTextResponse } from '../../structured/from-text.js';
import { buildStructuredBody } from './build-structured-body.js';
import type { EmbeddingsRequest } from '../../embeddings/request.js';
import type { EmbeddingsResponse } from '../../embeddings/response.js';
import { buildEmbeddingsBody, parseEmbeddingsResponse } from './embeddings.js';
import type { ImagesRequest } from '../../images/request.js';
import type { ImagesResponse } from '../../images/response.js';
import { buildImagesBody, parseImagesResponse } from './images.js';
import type { ModerationRequest } from '../../moderation/request.js';
import type { ModerationResponse } from '../../moderation/response.js';
import { buildModerationBody, parseModerationResponse } from './moderation.js';
import type { SpeechToTextRequest, TextToSpeechRequest } from '../../audio/request.js';
import type { AudioResponse, AudioTextResponse } from '../../audio/response.js';
import {
  buildSpeechBody,
  buildTranscriptionForm,
  parseSpeechResponse,
  parseTranscriptionResponse,
} from './audio.js';
import type { DeleteFileRequest, GetFileMetadataRequest, ListFilesRequest } from '../../files/request.js';
import type { DeleteFileResult, FileData, FileListResult } from '../../files/file-data.js';
import { DownloadFileRequest, UploadFileRequest } from '../../files/request.js';
import {
  buildListQuery,
  buildUploadForm,
  parseDeleteResponse,
  parseFileData,
  parseFileListResponse,
} from './files.js';
import type {
  BatchRequest,
  CancelBatchRequest,
  GetBatchResultsRequest,
  ListBatchesRequest,
} from '../../batch/request.js';
import { RetrieveBatchRequest } from '../../batch/request.js';
import type { BatchJob, BatchListResult, BatchResultItem } from '../../batch/batch-job.js';
import {
  buildBatchBody,
  buildBatchInputFile,
  buildBatchListQuery,
  parseBatchJob,
  parseBatchListResponse,
  parseBatchResults,
} from './batch.js';
import type { HttpTransport } from '../../http/transport.js';
import { headerKey, headerSetting } from '../../http/header-values.js';
import { fetchTransport, fetchStreamTransport } from '../../http/transport.js';
import type { HttpBinaryTransport, HttpStreamTransport, MultipartBody } from '../../http/transport.js';
import { fetchBinaryTransport } from '../../http/transport.js';
import type { StreamEvent } from '../../streaming/events.js';
import { sseData, sseDataWithDone } from '../../streaming/sse.js';
import { FinishReason } from '../../enums.js';
import { ToolCall } from '../../value-objects/tool-call.js';
import { ErrorEvent, StreamEndEvent, ToolCallEvent } from '../../streaming/events.js';
import { failureAwareSse, StreamFailureUsageTracker } from '../../streaming/failure-usage.js';
import { TOOL_RESULT_PAIRING, type ToolResultPairing } from '../../value-objects/messages/tool-call-ids.js';
import { chatFormatStream } from '../../streaming/chat-format.js';
import { mapStreamEvent } from './stream-events.js';
import { isCompleted, isCompletedCall, lastCallOf, StreamedCalls } from './streamed-arguments.js';
import type { TextRequest } from '../../text/request.js';
import type { TextResponse } from '../../text/response.js';
import { Provider } from '../provider.js';
import { buildRequestBody } from './build-request-body.js';
import { parseTextResponse } from './parse-response.js';
import { parseRateLimits } from './rate-limits.js';
import { withoutTrailingSlashes } from '../../internal/url.js';
import { assertCleanUrl, configuredString, configuredUrl, inheritsEnvironmentCredentials, scopedNullableString, scopedString } from '../../internal/provider-config.js';
import { buildChatStreamBody, buildChatStructuredBody, buildChatTextBody } from './chat-completions/build-request-body.js';
import { parseChatTextResponse } from './chat-completions/parse-response.js';
import { ChatCompletionsStreamMapper } from './chat-completions/stream-events.js';

export interface OpenAIConfig {
  apiKey?: string | null;
  url?: string;
  organization?: string | null;
  project?: string | null;
  /**
   * `'responses'` (the default) or `'chat_completions'`, which posts text,
   * structured and stream calls to `<url>/chat/completions`. Any other value
   * is refused when one of those calls is made.
   */
  apiFormat?: string | null;
  /**
   * Read nothing from the environment: no `OPENAI_API_KEY`, `OPENAI_URL`,
   * `OPENAI_ORGANIZATION`, `OPENAI_PROJECT` or `OPENAI_API_FORMAT`. Only the
   * values passed here are used, a missing key sends no `Authorization`
   * header, and `url` is required. Set by `configureProviders()` for every
   * compatible provider, so its requests carry only its own credentials.
   */
  ignoreEnvironment?: boolean;
  transport?: HttpTransport;
  streamTransport?: HttpStreamTransport;
  binaryTransport?: HttpBinaryTransport;
}

/** @internal Read by the registry's per-call url policy. */
export const DEFAULT_URL = 'https://api.openai.com/v1';

/**
 * The OpenAI provider: the Responses API by default, chat completions when
 * `apiFormat` is `'chat_completions'`.
 *
 * Configuration is explicit first and environment second, so a test can pin
 * every field and a deployment can set none of them.
 */
export class OpenAI extends Provider {
  override readonly providerName = 'OpenAI';

  /** A system message in the list is sent in place, on every model. */
  override acceptsSystemMessagesInConversation(_model: string): boolean {
    return true;
  }

  readonly apiKey: string;

  readonly url: string;

  readonly organization: string | null;

  readonly project: string | null;

  readonly apiFormat: string;

  readonly #transport: HttpTransport;

  readonly #streamTransport: HttpStreamTransport;

  readonly #binaryTransport: HttpBinaryTransport;

  constructor(config: OpenAIConfig = {}) {
    super();

    if (config.ignoreEnvironment === true) {
      if (typeof config.url !== 'string') {
        throw new TypeError('That is not a valid provider url: a provider that ignores the environment needs a url.');
      }
      assertCleanUrl(config.url);
      this.url = config.url;
      this.apiKey = explicitString(config.apiKey, 'apiKey') ?? '';
      this.organization = explicitString(config.organization, 'organization');
      this.project = explicitString(config.project, 'project');
      this.apiFormat = explicitString(config.apiFormat, 'apiFormat') ?? 'responses';
    } else {
      this.url = configuredUrl(config.url, 'OPENAI_URL', DEFAULT_URL);
      // Environment credentials belong to the environment's endpoint only.
      const inherit = config.url === undefined || inheritsEnvironmentCredentials(this.url, 'OPENAI_URL', DEFAULT_URL);
      this.apiKey = scopedString(config.apiKey, 'OPENAI_API_KEY', inherit, '', '');
      this.organization = scopedNullableString(config.organization, 'OPENAI_ORGANIZATION', inherit);
      this.project = scopedNullableString(config.project, 'OPENAI_PROJECT', inherit);
      this.apiFormat = configuredString(config.apiFormat, 'OPENAI_API_FORMAT', 'responses', 'responses');
    }
    this.#transport = config.transport ?? fetchTransport;
    this.#streamTransport = config.streamTransport ?? fetchStreamTransport;
    this.#binaryTransport = config.binaryTransport ?? fetchBinaryTransport;
  }

  override async text(request: TextRequest): Promise<TextResponse> {
    if (this.#format('text') === 'chat_completions') {
      return this.#sendChat(request, buildChatTextBody(request), false);
    }

    return this.#send('text', request, buildRequestBody(request));
  }

  override async structured(request: StructuredRequest): Promise<StructuredResponse> {
    if (this.#format('structured') === 'chat_completions') {
      return structuredFromTextResponse(await this.#sendChat(request, buildChatStructuredBody(request), true), {
        parsedStep: true,
        assistantAdditionalContent: false,
      });
    }

    // The response is parsed by the TEXT parser and then given its structured
    // reading, so finish reasons, token-limit failures, usage and rate limits
    // behave identically on both paths by construction.
    return structuredFromTextResponse(await this.#send('structured', request, buildStructuredBody(request)), {
      parsedStep: true,
    });
  }

  /**
   * The same generation, delivered as it arrives.
   *
   * `stream: true` is set here rather than in `buildRequestBody`, so the body a
   * streamed call sends is provably the non-streamed body plus one key — the
   * two cannot drift apart into different requests that happen to look alike.
   */
  override async *stream(request: TextRequest): AsyncGenerator<StreamEvent> {
    if (this.#format('stream') === 'chat_completions') {
      yield* this.#streamChat(request);

      return;
    }

    const response = await this.#streamTransport({
      url: `${withoutTrailingSlashes(this.url)}/responses`,
      method: 'POST',
      headers: { ...this.headers(), Accept: 'text/event-stream' },
      body: canonicalJson({ ...buildRequestBody(request), stream: true }),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      // Read the body before failing: an error response is not an event stream,
      // and the message inside it is the only useful thing about this call.
      throw PrismError.providerResponseError(
        withWayOut(describeHttpFailure(this.providerName, response.status, await collectJson(response.chunks)), response.status, request.messages()),
        { httpStatus: response.status },
      );
    }

    const failure = new StreamFailureUsageTracker('openai');
    // The stream ends at its terminal event. At `response.completed` the
    // function calls and the end are released and nothing after it is read: a
    // connection held open, an error or a failure after it changes nothing.
    // A response that fails, is incomplete, reports an error or stops without
    // completing reports no call: one error, and no end after it.
    const held: ToolCallEvent[] = [];
    const streamed = new StreamedCalls();
    // The words the model declined with, per content part: the end then says so, whatever else it wrote.
    const refusal = new Map<string, string>();
    const failed = (error: ErrorEvent): StreamEvent[] => [error];
    for await (const payload of failureAwareSse(sseData(response.chunks), () => failure.snapshot())) {
      if (payload instanceof ErrorEvent) { held.length = 0; yield payload; continue; }
      const parsed = parsePayload(payload);
      if (parsed === null) {
        for (const event of failed(new ErrorEvent('stream_decode_error', 'The stream contained invalid JSON.', undefined, undefined, false, failure.snapshot()))) yield event;
        return;
      }
      failure.record(parsed);
      if (eventHidesAField(parsed) || streamedItems(parsed).some(itemHidesAField)) {
        for (const event of failed(new ErrorEvent('stream_decode_error', PrismError.hiddenField().message, undefined, undefined, false, failure.snapshot()))) yield event;
        return;
      }
      if (streamed.record(parsed)) continue;
      // The done event holds a part's whole text, in place of its deltas.
      const part = `${String(parsed.item_id)}:${String(parsed.content_index)}`;
      if (parsed.type === 'response.refusal.delta' && typeof parsed.delta === 'string') refusal.set(part, (refusal.get(part) ?? '') + parsed.delta);
      if (parsed.type === 'response.refusal.done' && typeof parsed.refusal === 'string') refusal.set(part, parsed.refusal);
      let event = mapStreamEvent(parsed, failure.snapshot());

      if (event instanceof ToolCallEvent) {
        held.push(event);
        continue;
      }
      if (event instanceof ErrorEvent) { for (const end of failed(event)) yield end; return; }
      if (event instanceof StreamEndEvent) {
        const response = isJsonObject(parsed.response) ? parsed.response : null;
        const undecodable = (): StreamEvent[] => failed(new ErrorEvent('stream_decode_error', 'The stream did not finish a tool call, described one call in ways that differ, or gave arguments for no call it named.', undefined, undefined, false, failure.snapshot()));
        // A completed event whose response was cut off gives no call, and its end says so. With any other status it may hold none.
        if (parsed.type === 'response.completed' && !isCompleted(response?.status) && response?.status !== 'incomplete' && streamed.calls(response)?.length !== 0) { for (const end of undecodable()) yield end; return; }
        if (parsed.type === 'response.completed' && isCompleted(response?.status)) {
          // The model declined, in the stream or in the response itself (mapStreamEvent()), or stopped at the token limit.
          const stopped = refusal.size > 0 || event.finishReason === FinishReason.Refusal || event.finishReason === FinishReason.Length;
          const calls = streamed.calls(response, stopped);
          // A call that is not completed would be lost without a sign.
          if (calls === null || !calls.every(isCompletedCall)) { for (const end of undecodable()) yield end; return; }
          // The finished items come first in calls(), as they do here.
          for (const call of calls.slice(held.length)) {
            const mapped = mapStreamEvent({ type: 'response.output_item.done', item: call.source }, failure.snapshot());
            if (mapped instanceof ErrorEvent) { for (const end of failed(mapped)) yield end; return; }
            if (mapped instanceof ToolCallEvent) held.push(mapped);
          }
          // A finished item may leave out the call_id its opened item gave: the call keeps it.
          const named = held.map(({ toolCall }, at) => {
            const { callId, source } = calls[at]!;
            return callId !== '' && typeof source.call_id !== 'string' ? new ToolCall(callId, toolCall.name, toolCall.arguments, toolCall.resultId) : toolCall;
          });
          if (named.some(hasNoId)) {
            const { code, message } = PrismError.toolCallWithoutId();
            for (const end of failed(new ErrorEvent(code, message, undefined, undefined, false, failure.snapshot()))) yield end;
            return;
          }
          const repeated = repeatedResponsesIds(named, request.messages());
          if (repeated !== null) {
            for (const end of failed(repeatedIdEvent(repeated, failure.snapshot()))) yield end;
            return;
          }
          const given = streamed.argumentsOf(calls);
          if (given === null) { for (const end of undecodable()) yield end; return; }
          const last = lastCallOf(calls);
          const received = named.map((toolCall, at) => new ToolCall(toolCall.id, toolCall.name, argumentsReceived(ToolCall.storableArguments(given[at]), calls[at] === last, !stopped), toolCall.resultId));
          const changed = changedNumberEvent(received, failure.snapshot());
          if (changed !== null) { for (const end of failed(changed)) yield end; return; }
          const unsendable = unsendableReplyEvent(mapMessages, received, failure.snapshot());
          if (unsendable !== null) { for (const end of failed(unsendable)) yield end; return; }
          for (const [at, { messageId, id, timestamp }] of held.entries()) {
            yield new ToolCallEvent(received[at]!, messageId || calls[at]!.itemId, id, timestamp);
          }
          if (refusal.size > 0) event = new StreamEndEvent(FinishReason.Refusal, event.usage, event.id, event.timestamp, event.usageMissing, { ...event.additionalContent, refusal: [...refusal.values()].join('') });
        }
        yield event;
        return;
      }
      if (event !== null) yield event;
    }
    for (const event of failed(new ErrorEvent('incomplete_stream', 'The stream ended before the response completed.', undefined, undefined, false, failure.snapshot()))) yield event;
  }

  /**
   * Vectors for one or more inputs.
   *
   * A different endpoint from the rest of this provider, so it does not go
   * through `#send`: that helper posts to `/responses` and parses a text reply,
   * and bending it to also mean `/embeddings` would make both harder to read
   * than two short methods.
   */
  override async embeddings(request: EmbeddingsRequest): Promise<EmbeddingsResponse> {
    const response = await this.#transport({
      url: `${withoutTrailingSlashes(this.url)}/embeddings`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(buildEmbeddingsBody(request)),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, response.body), {
        httpStatus: response.status,
        responseBody: response.rawBody,
      });
    }

    return parseEmbeddingsResponse(response.body);
  }

  override async images(request: ImagesRequest): Promise<ImagesResponse> {
    const response = await this.#transport({
      url: `${withoutTrailingSlashes(this.url)}/images/generations`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(buildImagesBody(request)),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, response.body), {
        httpStatus: response.status,
        responseBody: response.rawBody,
      });
    }

    return parseImagesResponse(response.body, request.model());
  }

  override async moderation(request: ModerationRequest): Promise<ModerationResponse> {
    const response = await this.#transport({
      url: `${withoutTrailingSlashes(this.url)}/moderations`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(buildModerationBody(request)),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, response.body), {
        httpStatus: response.status,
        responseBody: response.rawBody,
      });
    }

    return parseModerationResponse(response.body, request.model());
  }

  override async textToSpeech(request: TextToSpeechRequest): Promise<AudioResponse> {
    const response = await this.#binaryTransport({
      url: `${withoutTrailingSlashes(this.url)}/audio/speech`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(buildSpeechBody(request)),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      // An error is JSON even on an endpoint that answers with audio, so the
      // bytes are decoded as text to get the message out.
      throw PrismError.providerResponseError(
        describeHttpFailure(this.providerName, response.status, decodeJson(response.bytes)),
        { httpStatus: response.status },
      );
    }

    return parseSpeechResponse(response.bytes, response.headers['content-type'] ?? null, request);
  }

  override async speechToText(request: SpeechToTextRequest): Promise<AudioTextResponse> {
    const response = await this.#binaryTransport({
      url: `${withoutTrailingSlashes(this.url)}/audio/transcriptions`,
      method: 'POST',
      headers: this.headers(),
      body: '',
      multipart: buildTranscriptionForm(request),
      clientOptions: request.clientOptions(),
    });

    const decoded = decodeJson(response.bytes);

    if (response.status >= 400) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, decoded), {
        httpStatus: response.status,
      });
    }

    return parseTranscriptionResponse(decoded);
  }

  override async uploadFile(request: UploadFileRequest): Promise<FileData> {
    return parseFileData(
      await this.#file('POST', 'files', request.clientOptions(), buildUploadForm(request)),
    );
  }

  override async listFiles(request: ListFilesRequest): Promise<FileListResult> {
    const query = new URLSearchParams(buildListQuery(request)).toString();
    const path = query === '' ? 'files' : `files?${query}`;

    return parseFileListResponse(await this.#file('GET', path, request.clientOptions()));
  }

  override async getFileMetadata(request: GetFileMetadataRequest): Promise<FileData> {
    return parseFileData(
      await this.#file('GET', `files/${encodeURIComponent(request.fileId)}`, request.clientOptions()),
    );
  }

  override async deleteFile(request: DeleteFileRequest): Promise<DeleteFileResult> {
    return parseDeleteResponse(
      await this.#file('DELETE', `files/${encodeURIComponent(request.fileId)}`, request.clientOptions()),
    );
  }

  /**
   * The file's bytes, returned WITHOUT being decoded.
   *
   * The only file operation that does not go through `#file`, because that
   * helper's job is to decode JSON and this one must not: a downloaded PDF run
   * through a JSON parse comes back as null, and the failure would look like an
   * empty file rather than a decode that should never have happened.
   */
  override async downloadFile(request: DownloadFileRequest): Promise<Uint8Array> {
    const response = await this.#binaryTransport({
      url: `${withoutTrailingSlashes(this.url)}/files/${encodeURIComponent(request.fileId)}/content`,
      method: 'GET',
      headers: this.headers(),
      body: '',
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(
        describeHttpFailure(this.providerName, response.status, decodeJson(response.bytes)),
        { httpStatus: response.status },
      );
    }

    return response.bytes;
  }

  override async batch(request: BatchRequest): Promise<BatchJob> {
    // Either/or, checked here rather than on the request, because it is a
    // PROVIDER rule: a provider that accepted inline items would have nothing
    // to complain about.
    if (request.inputFileId !== null && request.items !== null) {
      throw PrismError.providerResponseError(
        'OpenAI batch takes either an input file id or items, not both.',
      );
    }

    if (request.inputFileId === null && request.items === null) {
      throw PrismError.providerResponseError('OpenAI batch needs either an input file id or items.');
    }

    const inputFileId =
      request.inputFileId ??
      (
        await this.uploadFile(
          new UploadFileRequest({
            providerKey: 'openai',
            filename: `prism-batch-${randomUUID()}.jsonl`,
            content: new TextEncoder().encode(buildBatchInputFile(request.items ?? [])),
            mimeType: 'application/jsonl',
            clientOptions: request.clientOptions(),
            // `purpose` MUST be `batch` for a file the batch endpoint will
            // read, so it is set here rather than inherited from whatever the
            // caller passed for the batch itself.
            providerOptions: { purpose: 'batch' },
          }),
        )
      ).id;

    return parseBatchJob(
      await this.#file(
        'POST',
        'batches',
        request.clientOptions(),
        undefined,
        buildBatchBody(inputFileId, request.providerOptions('completion_window')),
      ),
    );
  }

  override async retrieveBatch(request: RetrieveBatchRequest): Promise<BatchJob> {
    return parseBatchJob(
      await this.#file('GET', `batches/${encodeURIComponent(request.batchId)}`, request.clientOptions()),
    );
  }

  override async listBatches(request: ListBatchesRequest): Promise<BatchListResult> {
    const query = new URLSearchParams(buildBatchListQuery(request)).toString();
    const path = query === '' ? 'batches' : `batches?${query}`;

    return parseBatchListResponse(await this.#file('GET', path, request.clientOptions()));
  }

  override async cancelBatch(request: CancelBatchRequest): Promise<BatchJob> {
    return parseBatchJob(
      await this.#file(
        'POST',
        `batches/${encodeURIComponent(request.batchId)}/cancel`,
        request.clientOptions(),
      ),
    );
  }

  /**
   * Every result in a batch, from the files it wrote.
   *
   * BOTH files are read, output and error, because a batch where some requests
   * succeeded and others failed writes to both — reading only the output file
   * would silently drop every failure and report a clean run.
   *
   * An unfinished batch has neither, and answers with an empty list rather than
   * an error: nothing went wrong, there is just nothing yet.
   */
  override async getBatchResults(request: GetBatchResultsRequest): Promise<readonly BatchResultItem[]> {
    const batch = await this.retrieveBatch(
      new RetrieveBatchRequest({
        providerKey: request.providerKey(),
        batchId: request.batchId,
        clientOptions: request.clientOptions(),
        providerOptions: request.providerOptions(),
      }),
    );

    const fileIds = [batch.outputFileId, batch.errorFileId].filter((id): id is string => id !== null);
    const items: BatchResultItem[] = [];

    for (const fileId of fileIds) {
      const bytes = await this.downloadFile(
        new DownloadFileRequest({
          providerKey: request.providerKey(),
          fileId,
          clientOptions: request.clientOptions(),
        }),
      );

      // One at a time: a results file has a line per request, and a spread throws past ~150k.
      for (const item of parseBatchResults(new TextDecoder().decode(bytes))) items.push(item);
    }

    return items;
  }

  /**
   * One round trip for every file and batch operation that answers with JSON.
   *
   * They go through the BINARY transport rather than the JSON one, even though
   * their replies are JSON, because upload sends multipart and only that
   * transport carries a form. Routing them together keeps their headers, error
   * mapping and url building decided once — the alternative was upload on one
   * transport and its siblings on another, which is how two paths that should
   * agree stop agreeing.
   *
   * Batch joined them rather than growing a second copy: it has the same
   * `error`-inside-a-200 behaviour, and creating a batch uploads a file.
   */
  async #file(
    method: string,
    path: string,
    clientOptions: Readonly<Record<string, unknown>>,
    multipart?: MultipartBody,
    jsonBody?: JsonObject,
  ): Promise<unknown> {
    const response = await this.#binaryTransport({
      url: `${withoutTrailingSlashes(this.url)}/${path}`,
      method,
      headers: this.headers(),
      body: jsonBody === undefined ? '' : canonicalJson(jsonBody),
      ...(multipart === undefined ? {} : { multipart }),
      clientOptions,
    });

    const decoded = decodeJson(response.bytes);

    if (response.status >= 400) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, decoded), {
        httpStatus: response.status,
      });
    }

    // OpenAI reports some file failures with a 200 and an `error` object, so
    // the status alone is not the verdict.
    if (isJsonObject(decoded) && isJsonObject(decoded.error)) {
      throw PrismError.providerResponseError(describeHttpFailure(this.providerName, response.status, decoded));
    }

    return decoded;
  }

  /**
   * The key a result pairs by, as the api format the sends use: the call_id
   * on Responses, the call id on Chat Completions.
   *
   * @throws PrismError code `unsupported_provider_action` for an api format
   *   this port does not implement, as a send would
   */
  override toolResultPairing(): ToolResultPairing {
    return this.#format('tool result pairing') === 'chat_completions' ? TOOL_RESULT_PAIRING.BY_ID : TOOL_RESULT_PAIRING.BY_CALL_ID;
  }

  /**
   * The api format for a text, structured or stream call. Only the two this
   * port implements are accepted; anything else is refused before a request.
   */
  #format(action: string): 'responses' | 'chat_completions' {
    if (this.apiFormat === 'responses' || this.apiFormat === 'chat_completions') {
      return this.apiFormat;
    }

    throw PrismError.unsupportedProviderAction(`${action} in the ${this.apiFormat} api format`, this.providerName);
  }

  async #sendChat(request: TextRequest, body: JsonObject, structured: boolean): Promise<TextResponse> {
    const response = await this.#transport({
      url: `${withoutTrailingSlashes(this.url)}/chat/completions`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(body),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(withWayOut(describeHttpFailure(this.providerName, response.status, response.body), response.status, request.messages()), {
        httpStatus: response.status,
        responseBody: response.rawBody,
      });
    }

    return parseChatTextResponse(request, replyBody(response), {
      rateLimits: parseRateLimits(response.headers),
      structured,
    });
  }

  async *#streamChat(request: TextRequest): AsyncGenerator<StreamEvent> {
    const response = await this.#streamTransport({
      url: `${withoutTrailingSlashes(this.url)}/chat/completions`,
      method: 'POST',
      headers: { ...this.headers(), Accept: 'text/event-stream' },
      body: canonicalJson(buildChatStreamBody(request)),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(
        withWayOut(describeHttpFailure(this.providerName, response.status, await collectJson(response.chunks)), response.status, request.messages()),
        { httpStatus: response.status },
      );
    }

    const mapper = new ChatCompletionsStreamMapper(request.model(), request.messages());

    yield* chatFormatStream(failureAwareSse(sseDataWithDone(response.chunks), () => mapper.failureUsage()), mapper);
  }

  async #send(action: string, request: TextRequest, body: JsonObject): Promise<TextResponse> {
    const response = await this.#transport({
      url: `${withoutTrailingSlashes(this.url)}/responses`,
      method: 'POST',
      headers: this.headers(),
      body: canonicalJson(body),
      clientOptions: request.clientOptions(),
    });

    if (response.status >= 400) {
      throw PrismError.providerResponseError(withWayOut(describeHttpFailure(this.providerName, response.status, response.body), response.status, request.messages()), {
        httpStatus: response.status,
        responseBody: response.rawBody,
      });
    }

    return parseTextResponse(request, replyBody(response), {
      rateLimits: parseRateLimits(response.headers),
      structured: action === 'structured',
    });
  }

  /** Optional headers are OMITTED rather than sent empty when unconfigured. */
  headers(): Record<string, string> {
    const headers: Record<string, string> = { 'Content-Type': 'application/json' };

    const organization = headerSetting(this.organization ?? '', 'OpenAI', 'organization');
    if (organization !== '') headers['OpenAI-Organization'] = organization;

    const project = headerSetting(this.project ?? '', 'OpenAI', 'project');
    if (project !== '') headers['OpenAI-Project'] = project;

    const apiKey = headerKey(this.apiKey, 'OpenAI');
    if (apiKey !== '') headers.Authorization = `Bearer ${apiKey}`;

    return headers;
  }
}

/** A credential passed straight through: a string, or null/undefined for none. */
function explicitString(value: unknown, name: string): string | null {
  if (value === undefined || value === null) return null;
  if (typeof value !== 'string') throw new TypeError(`Invalid string configuration for ${name}.`);

  return value;
}

function describeHttpFailure(provider: string, status: number, body: unknown): string {
  const error =
    typeof body === 'object' && body !== null && 'error' in body ? (body as { error: unknown }).error : undefined;

  const detail =
    typeof error === 'object' && error !== null && 'message' in error && typeof error.message !== 'object'
      ? String(error.message)
      : 'Unknown error';

  return `${provider} error [${status}]: ${detail}`;
}

/** Recognized malformed JSON is an observable stream failure. */
function parsePayload(payload: string): JsonObject | null {
  try {
    return eventOf(readJson(payload));
  } catch {
    return null;
  }
}

/** Drain a non-stream body so an HTTP failure can still report what it said. */
async function collectJson(chunks: AsyncIterable<string>): Promise<unknown> {
  let text = '';

  for await (const chunk of chunks) {
    text += chunk;
  }

  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}


/** An audio endpoint answers with bytes; its ERRORS are still JSON. */
function decodeJson(bytes: Uint8Array): unknown {
  try {
    return JSON.parse(Buffer.from(bytes).toString('utf8'));
  } catch {
    return null;
  }
}

/** The output items a stream event holds: the one it opens or finishes, or those of the response it ends with. */
function streamedItems(event: JsonObject): JsonObject[] {
  if (event.type === 'response.output_item.added' || event.type === 'response.output_item.done') return isJsonObject(event.item) ? [event.item] : [];
  const output = event.type === 'response.completed' && isJsonObject(event.response) ? event.response.output : null;

  return Array.isArray(output) ? output.filter(isJsonObject) : [];
}
