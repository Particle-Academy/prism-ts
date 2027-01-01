import { readArray, readString } from '../../internal/filters.js';
import { isJsonObject, type JsonObject } from '../../json.js';
import { lastOutputItem } from './maps/finish-reason-map.js';

/**
 * The reply text, as the reference reads it: every text part, in order, of the
 * messages of the final answer, or of every message when none is labelled as
 * the final answer. Without a message, that of the last output item. With
 * `lastMessageOnly`, that of the last of those messages alone: a structured
 * answer (two joined would be no JSON) and a batch result. The
 * reference does not read a batch result this way yet (prism 0.157.2).
 */
export function outputText(data: JsonObject, lastMessageOnly = false): string {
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

/** The phase the last message of the output says it is in, or null when it says none. */
export function phaseOf(data: JsonObject): string | null {
  const phase = readArray(data.output).filter(isJsonObject).filter((item) => item.type === 'message').at(-1)?.phase;

  return typeof phase === 'string' ? phase : null;
}
