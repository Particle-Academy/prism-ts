import type { JsonObject } from '../../../json.js';
import { isJsonObject } from '../../../json.js';
import { readArray, readString } from '../../../internal/filters.js';
import { FinishReason } from '../../../enums.js';

/**
 * The LAST item of `output`, or `null` when there isn't one.
 *
 * The reference reads `output.{last}`, which means exactly this. An empty
 * `output` array yields nothing at all rather than an error — worth stating,
 * because "the last element of an empty list" is where a port can quietly
 * produce `undefined` and map it to the wrong finish reason.
 */
export function lastOutputItem(data: JsonObject): JsonObject | null {
  const output = data.output;

  if (!Array.isArray(output) || output.length === 0) {
    return null;
  }

  const last = output.at(-1);

  return isJsonObject(last) ? last : null;
}

/** The tools OpenAI runs itself: behind such a call nothing is left to run. */
const RUN_BY_OPENAI: readonly string[] = ['web_search_call', 'file_search_call', 'code_interpreter_call', 'image_generation_call', 'mcp_call'];

/** Map an output item's status and type onto a finish reason. */
export function mapFinishReasonFromOutput(status: string, type: string): FinishReason {
  switch (status) {
    case 'incomplete':
    case 'length':
      return FinishReason.Length;
    case 'failed':
      return FinishReason.Error;
    case 'completed':
      if (type === 'function_call') {
        return FinishReason.ToolCalls;
      }

      if (type === 'message' || RUN_BY_OPENAI.includes(type)) {
        return FinishReason.Stop;
      }

      // Every other tool ends in `_call` too, so an unrecognised `*_call` type
      // is a tool call rather than an unknown finish.
      return type.endsWith('_call') ? FinishReason.ToolCalls : FinishReason.Unknown;
    default:
      return FinishReason.Unknown;
  }
}

/** The words of the output's refusal, or null when no message of it holds one: the model declined, whatever else it wrote. */
export function refusalOf(data: JsonObject): string | null {
  const parts = readArray(data.output).filter(isJsonObject)
    .filter((item) => item.type === 'message')
    .flatMap((item) => readArray(item.content).filter(isJsonObject))
    .filter((part) => part.type === 'refusal');

  return parts.length > 0 ? parts.map((part) => readString(part.refusal, '')).join('') : null;
}

/**
 * Map a whole response payload onto a finish reason.
 *
 * A TOP-LEVEL `incomplete` status wins over anything the output items say,
 * because it is the response as a whole that was cut short.
 */
export function mapFinishReason(data: JsonObject): FinishReason {
  if (readString(data.status, '') === 'incomplete') {
    const details = isJsonObject(data.incomplete_details) ? data.incomplete_details : {};

    return details.reason === 'content_filter' ? FinishReason.ContentFilter : FinishReason.Length;
  }

  if (readString(data.status, '') !== 'failed' && refusalOf(data) !== null) return FinishReason.Refusal;

  const last = lastOutputItem(data) ?? {};
  const type = readString(last.type, '');
  const reason = mapFinishReasonFromOutput(readString(last.status, ''), type);

  if (reason !== FinishReason.Stop || !RUN_BY_OPENAI.includes(type)) return reason;
  // A call in front of a tool OpenAI ran is still for the app to answer.
  if (readArray(data.output).filter(isJsonObject).some((item) => isForTheApp(readString(item.type, '')))) return FinishReason.ToolCalls;

  // The tool may have finished in a response that failed.
  return data.status === 'failed' ? FinishReason.Error : reason;
}

/** Whether an item of this type is a call, or a question about one, that OpenAI leaves to the app. */
function isForTheApp(type: string): boolean {
  return type === 'mcp_approval_request' || (type.endsWith('_call') && !RUN_BY_OPENAI.includes(type));
}
