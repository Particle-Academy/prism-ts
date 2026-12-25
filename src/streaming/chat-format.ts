import { eventOf } from '../internal/filters.js';
import type { JsonObject } from '../json.js';
import { ErrorEvent, type StreamEvent } from './events.js';

/** A mapper for a Chat-format stream (OpenAI Chat Completions, Mistral). */
export interface ChatFormatMapper {
  map(payload: JsonObject): StreamEvent[];
  /** The closing events. `done`: the stream said it is over (`[DONE]`), rather than only stopping. */
  finish(done: boolean): StreamEvent[];
  /** Whether the finish reason has arrived. */
  finished(): boolean;
  /** Whether the stream has reported an error. */
  failed(): boolean;
  decodeFailure(): ErrorEvent;
}

/**
 * A Chat-format stream, read to its end.
 *
 * The finish reason is terminal for calls and content: the mapper releases
 * the calls there. After it only a usage chunk is read, and the end, with
 * usage, comes when the stream closes ([DONE] or the end of the body). A
 * failure after the finish reason (a transport failure, invalid JSON, a
 * reported error) is not an error: the stream ends there, with usage unknown
 * when none had arrived. Before the finish reason a failure reports one
 * error, and no call and no end. A stream that closes with no finish reason is
 * the mapper's to judge: it is told whether [DONE] came.
 */
export async function* chatFormatStream(source: AsyncIterable<string | ErrorEvent>, mapper: ChatFormatMapper): AsyncGenerator<StreamEvent> {
  const iterator = source[Symbol.asyncIterator]();
  let open = true;
  let done = false;
  try {
    while (true) {
      // Only a failure of the SOURCE is caught here: a consumer's throw into
      // this generator arrives at a yield below, outside this try.
      let next: IteratorResult<string | ErrorEvent>;
      try {
        next = await iterator.next();
      } catch (error) {
        open = false;
        if (!mapper.finished() || mapper.failed()) throw error;
        break;
      }
      if (next.done === true) { open = false; break; }
      const payload = next.value;
      if (payload instanceof ErrorEvent) { if (!mapper.finished()) yield payload; continue; }
      // The stream closes with a literal `[DONE]`, which is not JSON.
      if (payload === '[DONE]') { done = true; break; }

      const parsed = parsePayload(payload);
      if (parsed === null) {
        if (!mapper.finished()) yield mapper.decodeFailure();
        break;
      }

      for (const event of mapper.map(parsed)) yield event;
      if (mapper.failed()) break;
    }
  } finally {
    if (open) await iterator.return?.();
  }

  for (const event of mapper.finish(done)) yield event;
}

function parsePayload(payload: string): JsonObject | null {
  try {
    return eventOf(JSON.parse(payload));
  } catch {
    return null;
  }
}
