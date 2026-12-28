import type { JsonObject } from '../../../json.js';
import { sentToolName } from '../../../internal/tool-name.js';
import type { Tool } from '../../../tool.js';
import { cacheControlOf } from '../cache-control.js';

/**
 * Map tools onto Anthropic's `tools` array.
 *
 * Anthropic names the schema field `input_schema`, not `parameters`, and it is
 * NOT optional the way OpenAI's is: a tool without one is rejected. So a
 * parameterless tool sends an empty object schema rather than omitting the key.
 *
 * Declaration order is preserved. Tool order reaches the model and influences
 * which tool it picks.
 */
export function mapTools(tools: readonly Tool[]): JsonObject[] {
  return tools.map((tool) => {
    const control = cacheControlOf(tool);

    return {
      name: sentToolName(tool.name()),
      description: tool.description(),
      input_schema: tool.parametersAsSchema(),
      // A tool's `cacheType` (and `cacheTtl`), where the reference puts it.
      ...(control === null ? {} : { cache_control: control }),
      ...(tool.providerOptions('strict') ? { strict: true } : {}),
    };
  });
}
