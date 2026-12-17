import { phpTrim } from '../../internal/php-trim.js';

/**
 * The Anthropic models that take a system message in the message list (a
 * mid-conversation system message). Any other model answers one with a 400
 * (`role 'system' is not supported on this model`), so a system message in
 * the list is refused locally for it, as it always was.
 *
 * The reference's allowlist: these ids, optionally followed by a `-YYYYMMDD`
 * date, read after trimming the characters PHP's trim() removes, as the
 * reference reads it. A prefixed or unknown id is not assumed to take one, since a wrong
 * yes costs a failed request and a wrong no only keeps the refusal this port
 * has always made. Claude Sonnet 5 is left out on purpose: Anthropic's
 * documentation omits it. No model numbered 4 is listed: they are retired in
 * this ecosystem, even where the API would take one.
 */
const ACCEPTS_SYSTEM_MESSAGES: ReadonlySet<string> = new Set([
  'claude-opus-5',
  'claude-opus-5-5',
  'claude-sonnet-5-5',
  'claude-haiku-5-5',
  'claude-fable-5',
  'claude-fable-5-1',
  'claude-fable-5-2',
  'claude-mythos-5',
  'claude-mythos-5-1',
  'claude-mythos-5-2',
]);

/** Whether `model` takes a system message in the message list on Anthropic. */
export function anthropicAcceptsSystemMessages(model: string): boolean {
  return ACCEPTS_SYSTEM_MESSAGES.has(phpTrim(model).replace(/-[0-9]{8}$/, ''));
}
