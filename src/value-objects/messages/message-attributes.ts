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
 * Where full case folding differs from toLowerCase(), or Turkic casing keeps a
 * letter apart from i: the dotted capital I and the dotless i, the long s, the
 * sharp s in both cases, and the final sigma.
 */
const FULL_FOLD: Readonly<Record<string, string>> = {
  '\u0130': 'i',
  '\u0131': 'i',
  '\u017f': 's',
  '\u00df': 'ss',
  '\u1e9e': 'ss',
  '\u03c2': '\u03c3',
};
const FULL_FOLD_PATTERN = /[\u0130\u0131\u017f\u00df\u1e9e\u03c2]/g;
const fullFold = (text: string): string => text.replace(FULL_FOLD_PATTERN, (letter) => FULL_FOLD[letter] ?? letter);

/**
 * A key as a decoder matching keys without regard to case or form may read
 * it. A pure-ASCII key is lower-cased. Any other key is put in NFKC (the long
 * s to s, the Kelvin sign to K, fullwidth letters to ASCII), fully case folded
 * (toLowerCase() and FULL_FOLD, with an i followed by a combining dot above
 * read as i) and put in NFKC again, so a key that differs from another only by
 * case or compatibility form folds onto it.
 */
export function foldKey(key: string): string {
  // eslint-disable-next-line no-control-regex
  if (/^[\u0000-\u007f]*$/.test(key)) return key.toLowerCase();
  const folded = fullFold(fullFold(key.normalize('NFKC')).toLowerCase()).replace(/i\u0307/g, 'i');
  return folded.normalize('NFKC');
}

/** Each user message's additional attributes, as checked and as sent. */
export type CheckedAttributes = ReadonlyMap<Message, Readonly<JsonObject>>;

/**
 * Refuses a message whose additional attributes set a reserved field, before
 * anything is mapped or sent, matching keys after foldKey() (`Role`,
 * `ROLE` and `TOOL_CALLſ` are reserved too: a decoder matching keys without
 * regard to case would read them as the field). The error names no field or
 * value.
 *
 * Each user message's attributes are read once, into a frozen copy, and that
 * copy is both what is checked here and what the mappers send (see
 * attributesToSend()), so the keys checked are the keys sent.
 *
 * @throws PrismError code `reserved_message_attribute`
 */
export function refuseReservedAttributes(messages: readonly Message[]): CheckedAttributes {
  const checked = new Map<Message, Readonly<JsonObject>>();
  for (const message of messages) {
    if (message.type !== 'user' || checked.has(message)) continue;
    const attributes: Readonly<JsonObject> = Object.freeze({ ...message.additionalAttributes });
    if (Object.keys(attributes).some((key) => RESERVED.has(foldKey(key)))) throw PrismError.reservedMessageAttribute();
    checked.set(message, attributes);
  }
  return checked;
}

/** The attributes refuseReservedAttributes() checked for `message`, and nothing it did not check. */
export function attributesToSend(checked: CheckedAttributes, message: Message): Readonly<JsonObject> {
  return checked.get(message) ?? {};
}

/** The keys a replayed block or item is paired and typed by, on any provider. */
const STRUCTURAL = new Set(['id', 'call_id', 'type', 'input', 'arguments', 'name', 'tool_use_id', 'content', 'output', 'role']);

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
 * Refuses replayed stored blocks or items (Anthropic content and thinking
 * blocks, OpenAI output items) that a lenient decoder could read differently
 * from what the checks here read:
 *   - two keys of one object that fold alike (see foldKey(); `id` and
 *     `ID`, where a case-insensitive decoder takes the last), or a key that
 *     folds to a structural key without being it (`ID`, `CALL_ID`, `Type`);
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
      const form = foldKey(key);
      if (seen.has(form) || (STRUCTURAL.has(form) && key !== form)) throw PrismError.unreplayableStoredContent();
      seen.add(form);
    }
    if (!unambiguousType(object.type)) throw PrismError.unreplayableStoredContent();
    if (object.type === 'message' && 'role' in object && object.role !== 'assistant') throw PrismError.unreplayableStoredContent();
  }
}
