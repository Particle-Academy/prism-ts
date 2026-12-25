import { PrismError } from '../errors.js';
import { isEmptyId } from '../value-objects/messages/tool-call-ids.js';

/**
 * Whether a tool name a provider sent names a tool: a string with at least one
 * codepoint outside the invisible set. It is kept exactly as sent.
 */
export function namesATool(value: unknown): value is string {
  return typeof value === 'string' && !isEmptyId(value);
}

/**
 * A tool's name as the request sends it, read once and sent exactly as read;
 * one that names no tool is refused with invalid_tool_name, before anything
 * is sent. Every request body maps its tools through this, so a tool that
 * reaches a request without as(), or whose name changes after registration,
 * is refused here too.
 */
export function sentToolName(value: unknown): string {
  if (!namesATool(value)) throw PrismError.invalidToolName();

  return value;
}

/** A received tool call's name, exactly as sent; one that names no tool is refused. */
export function receivedToolName(value: unknown): string {
  if (!namesATool(value)) throw PrismError.unnamedToolCall();

  return value;
}
