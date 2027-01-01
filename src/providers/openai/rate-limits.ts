import { ProviderRateLimit } from '../../value-objects/provider-rate-limit.js';
import { foldHeaderNames } from '../../http/header-names.js';

const BUCKETS = ['requests', 'tokens'] as const;

/** Read OpenAI's `x-ratelimit-*` headers into rate-limit value objects. */
export function parseRateLimits(headers: Readonly<Record<string, string>>): ProviderRateLimit[] {
  const rateLimits: ProviderRateLimit[] = [];

  // Folded first: HTTP field names are case-insensitive (RFC 9110 §5.1) and
  // these are exact key lookups, so a title-casing gateway used to erase every
  // rate limit here without a word.
  const found = foldHeaderNames(headers);

  for (const bucket of BUCKETS) {
    const limit = found[`x-ratelimit-limit-${bucket}`];
    const remaining = found[`x-ratelimit-remaining-${bucket}`];

    if (limit === undefined || remaining === undefined) {
      continue;
    }

    rateLimits.push(
      new ProviderRateLimit(
        bucket,
        toInteger(limit),
        toInteger(remaining),
        parseResetTime(found[`x-ratelimit-reset-${bucket}`]),
      ),
    );
  }

  return rateLimits;
}

const UNITS = { ms: 1, s: 1_000, m: 60_000, h: 3_600_000 } as const;

/**
 * OpenAI reports a reset as a DURATION from now, in one or more parts (`20ms`,
 * `30s`, `1m30s`, `1h2m3.5s`), not as an instant. Anything else, or a time no
 * date can hold, is reported as no known reset rather than as an invalid date.
 */
function parseResetTime(resetTime: string | undefined, now: number = Date.now()): Date | null {
  if (resetTime === undefined || !/^(?:\d+(?:\.\d+)?(?:ms|h|m|s))+$/.test(resetTime)) {
    return null;
  }

  let milliseconds = 0;

  for (const [, value, unit] of resetTime.matchAll(/(\d+(?:\.\d+)?)(ms|h|m|s)/g)) {
    milliseconds += Number(value) * UNITS[unit as keyof typeof UNITS];
  }

  const resetsAt = new Date(now + Math.round(milliseconds));

  return Number.isNaN(resetsAt.getTime()) ? null : resetsAt;
}

function toInteger(value: string): number {
  const parsed = Number.parseInt(value, 10);

  return Number.isNaN(parsed) ? 0 : parsed;
}
