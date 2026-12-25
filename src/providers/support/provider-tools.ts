import type { JsonObject } from '../../json.js';
import { isJsonObject } from '../../json.js';
import { PrismError } from '../../errors.js';
import type { TextRequest } from '../../text/request.js';
import type { ProviderTool } from '../../value-objects/provider-tool.js';

/**
 * Provider tools (`withProviderTools()`) are sent as asked, or not at all.
 */

/**
 * Refuse a request carrying provider tools for a provider (or API format)
 * with no mapping for them, before anything is sent: without them it would be
 * a different request from the one asked for.
 *
 * @throws PrismError code `provider_tools_unsupported`
 */
export function refuseProviderTools(request: TextRequest, provider: string): void {
  if (request.providerTools().length > 0) throw PrismError.providerToolsUnsupported(provider);
}

/**
 * A provider tool's options, refused when one names a key the tool's own
 * fields set (`reserved`): spread after them, it would replace the declared
 * value. Keys are compared exactly, as JSON compares them, so `Type` is a key
 * of its own and cannot replace `type`.
 *
 * @throws PrismError code `reserved_provider_tool_option`
 */
export function providerToolOptions(tool: ProviderTool, reserved: readonly string[]): JsonObject {
  const options: JsonObject = isJsonObject(tool.options) ? tool.options : {};
  for (const key of reserved) {
    if (Object.hasOwn(options, key)) throw PrismError.reservedProviderToolOption(key);
  }

  return options;
}

/**
 * The request's provider tools as Anthropic takes them, as the reference sends
 * them: `{type, name, ...options}`.
 *
 * @throws PrismError code `reserved_provider_tool_option`
 */
export function mapAnthropicProviderTools(request: TextRequest): JsonObject[] {
  return request.providerTools().map((tool) => ({ type: tool.type, name: tool.name, ...providerToolOptions(tool, ['type', 'name']) }));
}
