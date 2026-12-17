import { PrismError } from '../errors.js';
import { warnDroppedCacheMarks, withSteps } from '../cache-marks.js';
import type { CacheMarkReport, DroppedCacheMarkInput } from '../cache-marks.js';
import { ENTER_SEND } from '../text/request.js';
import type { TextRequest } from '../text/request.js';
import type { TextResponse } from '../text/response.js';
import type { EmbeddingsRequest } from '../embeddings/request.js';
import type { ImagesRequest } from '../images/request.js';
import type { SpeechToTextRequest, TextToSpeechRequest } from '../audio/request.js';
import type { AudioResponse, AudioTextResponse } from '../audio/response.js';
import type { ModerationRequest } from '../moderation/request.js';
import type {
  DeleteFileRequest,
  DownloadFileRequest,
  GetFileMetadataRequest,
  ListFilesRequest,
  UploadFileRequest,
} from '../files/request.js';
import type { DeleteFileResult, FileData, FileListResult } from '../files/file-data.js';
import type {
  BatchRequest,
  CancelBatchRequest,
  GetBatchResultsRequest,
  ListBatchesRequest,
  RetrieveBatchRequest,
} from '../batch/request.js';
import type { BatchJob, BatchListResult, BatchResultItem } from '../batch/batch-job.js';
import type { FimRequest } from '../fim/request.js';
import type { FimResponse } from '../fim/response.js';
import type { ModerationResponse } from '../moderation/response.js';
import type { ImagesResponse } from '../images/response.js';
import type { EmbeddingsResponse } from '../embeddings/response.js';
import type { StreamEvent } from '../streaming/events.js';
import type { StructuredRequest } from '../structured/request.js';
import type { StructuredResponse } from '../structured/response.js';

/**
 * The provider contract.
 *
 * Every capability has a default that THROWS with a stable code, so a provider
 * implements only what it actually supports and asking for anything else fails
 * the same way everywhere instead of returning a plausible-looking empty result.
 *
 * `text` and `structured` are part of this port's slice. The remaining capabilities keep
 * their place in the contract but take `unknown` requests, because their request
 * and response types are not ported.
 */
export abstract class Provider {
  /** The name that appears in `unsupported_provider_action` failures. */
  abstract readonly providerName: string;

  /**
   * Every provider, a later one included, starts a send the same way: each
   * outermost text(), stream() or structured() call is one send of its
   * request, whose messages are read once for it (the body and the
   * dropped-marks report share that read) and read again by the next send.
   */
  constructor() {
    for (const name of ['text', 'stream', 'structured'] as const) {
      const method = this[name] as (request: TextRequest) => unknown;
      const sending = (request: TextRequest): unknown => {
        const enter = (request as Partial<Record<typeof ENTER_SEND, () => () => void>>)[ENTER_SEND];
        if (typeof enter !== 'function') return method.call(this, request);
        const end = enter.call(request);
        try {
          const result = method.call(this, request);
          if (result instanceof Promise) return result.finally(end);
          end();
          return result;
        } catch (error) {
          end();
          throw error;
        }
      };
      Object.defineProperty(this, name, { value: sending, writable: true, configurable: true, enumerable: false });
    }
  }

  /**
   * Where this provider reports the cache marks a request dropped. A provider
   * that takes an `onCacheMarksDropped` config sets it; otherwise each drop is
   * a process warning.
   */
  protected cacheMarkReport: CacheMarkReport = warnDroppedCacheMarks;

  /**
   * Report what a request dropped, when it dropped anything. Called for every
   * provider before a request is sent, with the marks stripped from its tool
   * output (TextRequest.droppedCacheMarks()), so a provider added later
   * reports them too. A mark handed in without a `step` is delivered with
   * step 0.
   */
  reportCacheMarksDropped(dropped: readonly DroppedCacheMarkInput[]): void {
    if (dropped.length > 0) this.cacheMarkReport(withSteps(dropped));
  }

  /**
   * Whether `model` takes a system message in the message list (not only as a
   * system prompt). Ask before placing one there. False here, for a provider
   * that does not say: unknown is treated as no.
   */
  acceptsSystemMessagesInConversation(_model: string): boolean {
    return false;
  }

  text(_request: TextRequest): Promise<TextResponse> {
    throw PrismError.unsupportedProviderAction('text', this.providerName);
  }

  stream(_request: TextRequest): AsyncGenerator<StreamEvent> {
    throw PrismError.unsupportedProviderAction('stream', this.providerName);
  }

  structured(_request: StructuredRequest): Promise<StructuredResponse> {
    throw PrismError.unsupportedProviderAction('structured', this.providerName);
  }

  embeddings(_request: EmbeddingsRequest): Promise<EmbeddingsResponse> {
    throw PrismError.unsupportedProviderAction('embeddings', this.providerName);
  }

  images(_request: ImagesRequest): Promise<ImagesResponse> {
    throw PrismError.unsupportedProviderAction('images', this.providerName);
  }

  moderation(_request: ModerationRequest): Promise<ModerationResponse> {
    throw PrismError.unsupportedProviderAction('moderation', this.providerName);
  }

  textToSpeech(_request: TextToSpeechRequest): Promise<AudioResponse> {
    throw PrismError.unsupportedProviderAction('textToSpeech', this.providerName);
  }

  speechToText(_request: SpeechToTextRequest): Promise<AudioTextResponse> {
    throw PrismError.unsupportedProviderAction('speechToText', this.providerName);
  }

  fim(_request: FimRequest): Promise<FimResponse> {
    throw PrismError.unsupportedProviderAction('fim', this.providerName);
  }

  batch(_request: BatchRequest): Promise<BatchJob> {
    throw PrismError.unsupportedProviderAction('batch', this.providerName);
  }

  retrieveBatch(_request: RetrieveBatchRequest): Promise<BatchJob> {
    throw PrismError.unsupportedProviderAction('retrieveBatch', this.providerName);
  }

  listBatches(_request: ListBatchesRequest): Promise<BatchListResult> {
    throw PrismError.unsupportedProviderAction('listBatches', this.providerName);
  }

  getBatchResults(_request: GetBatchResultsRequest): Promise<readonly BatchResultItem[]> {
    throw PrismError.unsupportedProviderAction('getBatchResults', this.providerName);
  }

  cancelBatch(_request: CancelBatchRequest): Promise<BatchJob> {
    throw PrismError.unsupportedProviderAction('cancelBatch', this.providerName);
  }

  uploadFile(_request: UploadFileRequest): Promise<FileData> {
    throw PrismError.unsupportedProviderAction('uploadFile', this.providerName);
  }

  listFiles(_request: ListFilesRequest): Promise<FileListResult> {
    throw PrismError.unsupportedProviderAction('listFiles', this.providerName);
  }

  getFileMetadata(_request: GetFileMetadataRequest): Promise<FileData> {
    throw PrismError.unsupportedProviderAction('getFileMetadata', this.providerName);
  }

  deleteFile(_request: DeleteFileRequest): Promise<DeleteFileResult> {
    throw PrismError.unsupportedProviderAction('deleteFile', this.providerName);
  }

  /** Bytes, not a string. See `FilesPendingRequest.download`. */
  downloadFile(_request: DownloadFileRequest): Promise<Uint8Array> {
    throw PrismError.unsupportedProviderAction('downloadFile', this.providerName);
  }
}
