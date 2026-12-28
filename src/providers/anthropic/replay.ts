import { readString } from '../../internal/filters.js';
import { isJsonObject, type JsonObject, type JsonValue } from '../../json.js';

const thinkingTypes = ['thinking', 'redacted_thinking'];

export function thinkingBlocks(blocks: readonly JsonValue[]): JsonObject[] {
  const objects = blocks.filter(isJsonObject);
  const fallback = lastFallbackIndex(objects);
  return objects.slice(fallback + 1).filter((block) => thinkingTypes.includes(readString(block.type, '')));
}

/**
 * Only content whose tools were answered can be stored as completed replay state.
 *
 * A client tool_use is not stored, except in a reply that switched models
 * partway: there each tool_use after the last `fallback` block is kept where
 * it sits, so replay can place the serving model's calls. A tool_use before
 * it belongs to the model that declined the turn and is never stored.
 */
export function responseContentBlocks(blocks: readonly JsonValue[], keepServerToolUse = false): JsonObject[] {
  const objects = blocks.filter(isJsonObject);
  const answered = resultIds(objects);
  const fallback = lastFallbackIndex(objects);
  return objects.filter((block, index) => (block.type === 'tool_use' ? fallback !== -1 && index > fallback
    : keepServerToolUse || !['server_tool_use', 'mcp_tool_use'].includes(readString(block.type, '')) || answered.has(block.id)));
}

/** Whether stored blocks hold a `fallback` block: a reply that switched models partway. */
export function holdsFallback(blocks: readonly JsonValue[]): boolean {
  return lastFallbackIndex(blocks.filter(isJsonObject)) !== -1;
}

/** Follow the reference's fallback echo rules without interpreting signed data. */
export function replayContentBlocks(blocks: readonly JsonValue[]): JsonObject[] {
  const objects = blocks.filter(isJsonObject);
  const dropped = droppedBeforeFallback(objects);
  return objects.filter((_block, index) => !dropped.has(index)).map(withObjectInput);
}

/**
 * The positions of the blocks the fallback echo rules drop: before the last
 * `fallback` block, thinking, redacted thinking, connector text, client
 * tool_use, and a server_tool_use no result in the turn answers. They belong
 * to a model that declined the turn, and are never sent.
 */
export function droppedBeforeFallback(objects: readonly JsonObject[]): Set<number> {
  const fallback = lastFallbackIndex(objects);
  const answered = resultIds(objects);
  const dropped = new Set<number>();
  objects.forEach((block, index) => {
    if (index >= fallback) return;
    if (['thinking', 'redacted_thinking', 'connector_text', 'tool_use'].includes(readString(block.type, ''))
      || (block.type === 'server_tool_use' && !answered.has(block.id))) dropped.add(index);
  });
  return dropped;
}

/**
 * A block whose input is an empty list, as a language with no distinct empty
 * map stores an empty input, with that input as {}; for a tool the provider
 * ran, an empty text too. The one form the replay and both checks of a stored
 * call read: that its input can be sent, and that a tool_use is the turn's call.
 */
export function withObjectInput(block: JsonObject): JsonObject {
  const empty = (Array.isArray(block.input) && block.input.length === 0) || (block.input === '' && isProviderRun(block));
  return empty ? { ...block, input: {} } : block;
}

/** Whether a block is the call of a tool the provider ran itself. */
export function isProviderRun(block: JsonObject): boolean {
  return block.type === 'server_tool_use' || block.type === 'mcp_tool_use';
}

function resultIds(blocks: readonly JsonObject[]): Set<JsonValue | undefined> {
  return new Set(blocks.filter((block) => typeof block.type === 'string' && block.type.endsWith('_tool_result'))
    .map((block) => block.tool_use_id).filter((id) => id !== undefined && id !== null));
}

function lastFallbackIndex(blocks: readonly JsonObject[]): number {
  let index = -1;
  for (const [candidate, block] of blocks.entries()) {
    if (block.type === 'fallback') index = candidate;
  }
  return index;
}
