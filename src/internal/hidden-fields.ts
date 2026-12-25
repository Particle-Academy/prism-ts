import { isJsonObject, type JsonObject } from '../json.js';
import { isPrintableAscii } from '../value-objects/messages/message-attributes.js';
import { listAt, readString } from './filters.js';

/** A key as a loose reader may take it: lower case, letters and digits only. */
const loose = (key: string): string => key.toLowerCase().replace(/[^a-z0-9]/g, '');

const isListOrObject = (value: unknown): boolean => typeof value === 'object' && value !== null;

/**
 * Whether a key of a received object could be read as a field it is not: a key
 * with a character outside printable ASCII, always; or, when a field this
 * package reads is not there or null, a key that is that field but for case, spaces or
 * separators. Such an object would otherwise be read without what the
 * provider sent. A field that is simply not there, and any other key beside
 * the fields, is nothing to refuse. Only the object's own keys are read, never
 * what a tool's input or result holds. A `type` that is a list or an object
 * names nothing, and hides what the object is.
 */
function hidesAField(object: JsonObject, fields: readonly string[]): boolean {
  return isListOrObject(object.type) || Object.keys(object).some((key) => !isPrintableAscii(key)) || respells(object, fields);
}

/** Whether one of these fields is not there or null, and a key is that field but for case, spaces or separators. */
export function respells(object: JsonObject, fields: readonly string[]): boolean {
  const missing = new Set(fields.filter((field) => (object[field] ?? null) === null).map(loose));

  return Object.keys(object).some((key) => !fields.includes(key) && missing.has(loose(key)));
}

/** The fields read from a call: an OpenAI Responses item, an Anthropic block, a chat-format call and its function. */
const RESPONSES_CALL = ['type', 'id', 'call_id', 'name', 'arguments', 'status'];
const ANTHROPIC_CALL = ['type', 'id', 'name', 'input'];
const CHAT_CALL = ['type', 'index', 'id', 'function'];
const CHAT_FUNCTION = ['name', 'arguments'];

/** Whether an OpenAI Responses output item hides a field: any of a call's, or the type, the status or the content of another item, or the words in that content. */
export const itemHidesAField = (item: JsonObject): boolean => hidesAField(item, item.type === 'function_call' ? RESPONSES_CALL : ['type', 'status', 'content'])
  || (Array.isArray(item.content) && item.content.filter(isJsonObject).some((part) => respells(part, ['type', 'text', 'refusal'])));

/** Whether an OpenAI Responses response spells its status or its output another way, or has an output that is no list. */
export const responseHidesAField = (response: JsonObject): boolean => respells(response, ['status', 'output']) || listAt(response.output) === null;

/** Whether a stream event is one of those read, but for the spelling of its `type` or of the word `type`: it would be ignored, with what it holds. */
export const isMisspelled = (event: JsonObject, read: readonly unknown[]): boolean => respells(event, ['type'])
  || (!read.includes(event.type) && read.some((type) => loose(String(type)) === loose(JSON.stringify(event.type ?? null))));

/** The fields read from the OpenAI Responses stream events that carry an item or a call's arguments. */
const RESPONSES_EVENTS = new Map<unknown, readonly string[]>([
  ['response.output_item.added', ['item', 'output_index', 'item_id']],
  ['response.output_item.done', ['item', 'output_index', 'item_id']],
  ['response.function_call_arguments.delta', ['delta', 'output_index', 'item_id', 'call_id']],
  ['response.function_call_arguments.done', ['arguments', 'output_index', 'item_id', 'call_id']],
]);

/** The field read from the other OpenAI Responses stream events that carry words or the response. */
const RESPONSES_WORDS = new Map<unknown, string>([
  ['response.output_text.delta', 'delta'],
  ['response.output_text.done', 'text'],
  ['response.refusal.delta', 'delta'],
  ['response.refusal.done', 'refusal'],
  ['response.completed', 'response'],
  ['response.incomplete', 'response'],
]);
const RESPONSES_READ = [...RESPONSES_EVENTS.keys(), ...RESPONSES_WORDS.keys(), 'response.created', 'response.failed', 'error'];

/** Whether an OpenAI Responses stream event names its item or its part with a list or an object, or hides its type or a field read from it or from its response. */
export function eventHidesAField(event: JsonObject): boolean {
  const fields = RESPONSES_EVENTS.get(event.type);
  const words = RESPONSES_WORDS.get(event.type);
  if (isMisspelled(event, RESPONSES_READ) || (words !== undefined && respells(event, [words]))) return true;
  if (isJsonObject(event.response) && responseHidesAField(event.response)) return true;

  return isListOrObject(event.item_id) || isListOrObject(event.content_index) || (fields !== undefined && hidesAField(event, fields));
}

/** Whether an Anthropic content block hides a field: any of a call's, or the type or the text of another block. */
export const blockHidesAField = (block: JsonObject): boolean => hidesAField(block, ['tool_use', 'server_tool_use', 'mcp_tool_use'].includes(readString(block.type, '')) ? ANTHROPIC_CALL : ['type', 'text']);

/** Whether a streamed piece of an Anthropic content block hides a field. */
export const blockDeltaHidesAField = (delta: JsonObject): boolean => hidesAField(delta, ['type', 'partial_json', 'text']);

/** Whether a chat-format message, or a streamed piece of one, hides a field: in itself, in a content block, or in a call or its function. Calls that are no list of objects hide what they hold. */
export function chatMessageHidesAField(message: JsonObject): boolean {
  if (hidesAField(message, ['tool_calls', 'content', 'refusal'])) return true;
  if (Array.isArray(message.content) && message.content.filter(isJsonObject).some((block) => hidesAField(block, ['type', 'text']))) return true;
  const calls = listAt(message.tool_calls);
  if (calls === null || !calls.every(isJsonObject)) return true;

  return calls.some((call) => hidesAField(call, CHAT_CALL) || (isJsonObject(call.function) && hidesAField(call.function, CHAT_FUNCTION)));
}
