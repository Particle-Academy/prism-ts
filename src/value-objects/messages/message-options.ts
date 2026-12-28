import type { JsonObject, JsonValue } from '../../json.js';
import { getByPath } from '../../json.js';
import type { CacheStability } from '../../enums.js';

/**
 * Provider options and a cache hint, carried by every message.
 *
 * The reference gives each message `withProviderOptions()`,
 * `copyWithProviderOptions()` and `withCacheHint()`; this is the same surface.
 * None of it reaches `toObject()`, as in the reference: options say how ONE
 * request is sent, not what the conversation said, so a stored message never
 * carries a breakpoint into a later request.
 *
 * `withProviderOptions()` replaces the options in place and returns the same
 * message, as on a tool and in the reference. `copyWithProviderOptions()`
 * returns a copy with the options merged over the ones it already carries, and
 * leaves the original alone: mark the newest message of each request with it,
 * or the marks pile up on messages kept across requests.
 */
export abstract class MessageOptions {
  #providerOptions: JsonObject = {};

  #cacheStability: CacheStability | null = null;

  #cacheTtl: string | null = null;

  /** Replace this message's provider options, in place. */
  withProviderOptions(options: Readonly<JsonObject> = {}): this {
    this.#providerOptions = { ...options };

    return this;
  }

  /** A copy with `options` merged (shallowly) over the ones this message carries. */
  copyWithProviderOptions(options: Readonly<JsonObject>): this {
    const copy = this.copy();
    copy.#providerOptions = { ...this.#providerOptions, ...options };
    copy.#cacheStability = this.#cacheStability;
    copy.#cacheTtl = this.#cacheTtl;

    return copy;
  }

  providerOptions(): JsonObject;
  providerOptions(path: string): JsonValue | undefined;
  providerOptions(path?: string): JsonObject | JsonValue | undefined {
    return path === undefined ? this.#providerOptions : getByPath(this.#providerOptions, path);
  }

  /**
   * Declare this message stable or volatile across turns, in place. Stability
   * is a fact about the content, so it stays with the message, unlike a
   * breakpoint (see the reference's `HasCacheHint`).
   */
  withCacheHint(stability: CacheStability, ttl: string | null = null): this {
    this.#cacheStability = stability;
    this.#cacheTtl = ttl;

    return this;
  }

  cacheStability(): CacheStability | null {
    return this.#cacheStability;
  }

  cacheTtl(): string | null {
    return this.#cacheTtl;
  }

  /**
   * Carry this message's options and hint onto `target`, a rebuilt copy of it
   * (a replay that replaced its tool calls, for example), so rebuilding a
   * message never drops what the caller set on it.
   *
   * @internal
   */
  carryOptionsTo<T extends MessageOptions>(target: T): T {
    target.#providerOptions = { ...this.#providerOptions };
    target.#cacheStability = this.#cacheStability;
    target.#cacheTtl = this.#cacheTtl;

    return target;
  }

  /** The same message, without options or hint. */
  protected abstract copy(): this;
}

/**
 * `to`, a rebuilt copy of `from`, with the options and hint `from` carries. A
 * message given as a plain object carries none.
 *
 * @internal
 */
export function withOptionsOf<T extends MessageOptions>(from: unknown, to: T): T {
  return from instanceof MessageOptions ? from.carryOptionsTo(to) : to;
}
