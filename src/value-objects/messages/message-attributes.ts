import { PrismError } from '../../errors.js';
import type { JsonObject } from '../../json.js';
import type { Message, SystemMessage } from './index.js';

/**
 * The fields a message's additional attributes may never set: the ones every
 * provider's request reads its structure from (a message's role and content,
 * an item's type, and the fields that carry tool calls and pair results with
 * them, in any of the shapes the mappers send). Attributes are spread beside
 * these fields, so one of them would turn a user turn into an assistant turn
 * with tool calls, or a tool result, that the pairing checks never saw.
 */
const RESERVED = new Set([
  'role',
  'content',
  'type',
  'tool_calls',
  'tool_call_id',
  'tool_use_id',
  'call_id',
  'function',
  'arguments',
  'input',
  'output',
]);

/**
 * Refuses anything but a system message in the system-prompt slot. That slot
 * is mapped ahead of the conversation and outside its checks, so a user,
 * assistant or tool-result message there (only reachable past the types)
 * could carry attributes or tool calls no pairing check ever saw.
 *
 * @throws PrismError code `unknown_message_type`
 */
export function refuseNonSystemPrompts(systemPrompts: readonly SystemMessage[]): void {
  for (const prompt of systemPrompts as readonly { type?: unknown }[]) {
    if (prompt?.type !== 'system') throw PrismError.unknownMessageType(`${typeof prompt?.type === 'string' ? `a ${prompt.type}` : 'a non-system'} message among the system prompts; pass it in the message list`);
  }
}

/**
 * A key as a lenient decoder may read it: compatibility-normalised (NFKC maps
 * the long s to s and the Kelvin sign to K, as Go's case-insensitive field
 * matching folds them) and lower-cased.
 */
const folded = (key: string): string => key.normalize('NFKC').toLowerCase();

/**
 * Refuses a message whose additional attributes set a reserved field, before
 * anything is mapped or sent, matching keys after case folding (`Role`,
 * `ROLE` and `TOOL_CALLſ` are reserved too: a decoder matching keys without
 * regard to case would read them as the field). The error names no field or
 * value.
 *
 * @throws PrismError code `reserved_message_attribute`
 */
export function refuseReservedAttributes(messages: readonly Message[]): void {
  for (const message of messages) {
    if (message.type !== 'user') continue;
    if (Object.keys(message.additionalAttributes).some((key) => RESERVED.has(folded(key)))) throw PrismError.reservedMessageAttribute();
  }
}

/** The keys a replayed block or item is paired and typed by, on any provider. */
const STRUCTURAL = new Set(['id', 'call_id', 'type', 'input', 'arguments', 'name', 'tool_use_id', 'content', 'output', 'role', 'cache_control']);

/** The structural keys, for the shared fixture's check (tests/fixtures/stored-content-keys.json). */
export const STRUCTURAL_KEYS: ReadonlySet<string> = STRUCTURAL;

/**
 * The block and item types that carry a tool call or result id the pairing
 * reads, or that hold or answer a call: Anthropic `tool_use`, `tool_result`,
 * `server_tool_use`, `mcp_tool_use`, `mcp_tool_result` and every server
 * tool's `*_tool_result`; OpenAI Responses `function_call` and
 * `function_call_output`.
 */
const STRUCTURAL_TYPES = [
  'tool_use',
  'tool_result',
  'server_tool_use',
  'mcp_tool_use',
  'mcp_tool_result',
  'web_search_tool_result',
  'web_fetch_tool_result',
  'code_execution_tool_result',
  'bash_code_execution_tool_result',
  'text_editor_code_execution_tool_result',
  'function_call',
  'function_call_output',
];

/** A type as a decoder binding it to an enum without regard to case or separators may read it. */
const bare = (type: string): string => type.replace(/[_-]/g, '');
const STRUCTURAL_BARE = new Set(STRUCTURAL_TYPES.map(bare));

/**
 * Whether a replayed block's or item's `type` is one only one decoder reading
 * can give: a string of lower-case letters, digits and underscores starting
 * with a letter, and not a variant of a structural type (one that becomes a
 * structural type once underscores are dropped, or ends like `tool_use` or
 * `tool_result` without their underscores, without being it). Decoders that
 * bind `type` to an enum (System.Text.Json with a string-enum converter)
 * read `ToolUse`, `tooluse`, ` tool_use` and `1` alike, as the one type the
 * checks here compare exactly.
 */
function unambiguousType(type: unknown): boolean {
  if (typeof type !== 'string' || !/^[a-z][a-z0-9_]*$/.test(type)) return false;
  if (STRUCTURAL_TYPES.includes(type)) return true;
  const stripped = bare(type);
  if (STRUCTURAL_BARE.has(stripped)) return false;
  if (stripped.endsWith('tooluse') && !type.endsWith('_tool_use')) return false;
  if (stripped.endsWith('toolresult') && !type.endsWith('_tool_result')) return false;
  return true;
}

/**
 * `key` with A-Z alone lower-cased; null when it holds a non-ASCII code point.
 * The stored-content key rule shared by all three languages: no Unicode fold
 * is guessed at, as there is no list of the folds decoders use (a decoder
 * ignoring case as Java does reads a dotless-i `\u0131d` as `ID`). A
 * character scan, no pattern over untrusted text.
 */
function asciiKey(key: string): string | null {
  let form = '';
  for (let at = 0; at < key.length; at += 1) {
    const unit = key.charCodeAt(at);
    if (unit > 0x7f) return null;
    form += unit >= 0x41 && unit <= 0x5a ? String.fromCharCode(unit + 0x20) : key[at]!;
  }

  return form;
}

/**
 * Refuses replayed stored blocks or items (Anthropic content and thinking
 * blocks, OpenAI output items) that a lenient decoder could read differently
 * from what the checks here read:
 *   - a key holding any non-ASCII code point; two keys of one object equal
 *     once A-Z alone is lower-cased (`id` and `ID`, where a case-insensitive
 *     decoder takes the last); an ASCII key whose A-Z-lower-cased form is a
 *     structural key without being it (`ID`, `CALL_ID`, `Type`);
 *   - a `type` that is not a plain lower-case name, or is a variant of a
 *     structural type (see unambiguousType());
 *   - on an OpenAI message item, a `role` other than `assistant`: stored
 *     output is the model's, and any other role would add a turn the
 *     conversation never had.
 * Checked on the top level of each block or item, which is where every id,
 * type and input that pairing reads lives. Nested values (a tool's input, a
 * reasoning summary, a message's text parts) are data: no pairing check reads
 * them, so a shadowed key or variant type there changes nothing the checks
 * decided. Ids are free strings, never bound to an enum, so they are compared
 * exactly as they are.
 *
 * @throws PrismError code `unreplayable_stored_content`
 */
export function refuseAmbiguousStoredContent(objects: readonly JsonObject[]): void {
  for (const object of objects) {
    const seen = new Set<string>();
    for (const key of Object.keys(object)) {
      const form = asciiKey(key);
      if (form === null || seen.has(form) || (STRUCTURAL.has(form) && key !== form)) throw PrismError.unreplayableStoredContent();
      seen.add(form);
    }
    if (!unambiguousType(object.type)) throw PrismError.unreplayableStoredContent();
    if (object.type === 'message' && 'role' in object && object.role !== 'assistant') throw PrismError.unreplayableStoredContent();
  }
}

/**
 * Refuses a request whose stored provider content (`key`: Anthropic
 * `content_blocks`, OpenAI `output_items`) holds, in any assistant message, a
 * value that is not an object, when the request also answers a call whose
 * arguments cannot be used. Such a call is sent with no arguments only where
 * no stored record could vouch for other ones; a stored list that cannot be
 * read is no proof of that, so the call cannot be sent as it would be.
 *
 * @throws PrismError code `unreplayable_stored_content`
 */
export function refuseUnreadableStoredContentBesideUnusableCalls(messages: readonly Message[], key: 'content_blocks' | 'output_items'): void {
  const unreadable = messages.some((message) => {
    if (message.type !== 'assistant') return false;
    const stored = message.additionalContent[key];
    return Array.isArray(stored) && stored.some((entry) => entry === null || typeof entry !== 'object' || Array.isArray(entry));
  });
  if (!unreadable) return;
  const answered = new Set<string>();
  for (const message of messages) {
    if (message.type !== 'tool_result') continue;
    for (const result of message.toolResults) {
      answered.add(result.toolCallId);
      if (result.toolCallResultId !== null) answered.add(result.toolCallResultId);
    }
  }
  for (const message of messages) {
    if (message.type !== 'assistant') continue;
    for (const call of message.toolCalls) {
      if (call.hasMalformedArguments() && (answered.has(call.id) || (call.resultId !== null && answered.has(call.resultId)))) throw PrismError.unreplayableStoredContent();
    }
  }
}
