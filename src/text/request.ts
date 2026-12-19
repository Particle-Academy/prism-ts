import type { JsonObject, JsonValue } from '../json.js';
import { getByPath } from '../json.js';
import { ToolChoice } from '../enums.js';
import type { Tool } from '../tool.js';
import type { Message } from '../value-objects/messages/index.js';
import { withoutToolOutputMarks, withSteps } from '../cache-marks.js';
import type { CacheMarkReport, DroppedCacheMark, DroppedCacheMarkInput } from '../cache-marks.js';
import type { SystemMessage } from '../value-objects/messages/index.js';
import type { ProviderTool } from '../value-objects/provider-tool.js';

export interface TextRequestOptions {
  model: string;
  providerKey?: string | null;
  systemPrompts?: readonly SystemMessage[];
  prompt?: string | null;
  messages?: readonly Message[];
  maxSteps?: number;
  maxTokens?: number | null;
  temperature?: number | null;
  topP?: number | null;
  topK?: number | null;
  tools?: readonly Tool[];
  clientOptions?: Readonly<Record<string, unknown>>;
  toolChoice?: string | ToolChoice | null;
  providerOptions?: Readonly<JsonObject>;
  providerTools?: readonly ProviderTool[];
  reasoningEnabled?: boolean | null;
}

/**
 * A resolved text request: everything the provider needs, and nothing that only
 * the builder needed.
 *
 * Accessors are methods rather than properties so the shape mirrors the
 * reference exactly, and so `messages()` can stay a method while `addMessage()`
 * mutates the list beneath it.
 */
/** Starts a send of a request; see TextRequest[ENTER_SEND](). Internal: not exported from the package. */
export const ENTER_SEND: unique symbol = Symbol('prism.enterSend');

export class TextRequest {
  readonly #model: string;

  readonly #providerKey: string | null;

  readonly #systemPrompts: readonly SystemMessage[];

  readonly #prompt: string | null;

  #messages: readonly Message[];

  /** This send's report, heard once, with every mark the send's body drops. */
  #report: CacheMarkReport | null = null;

  #reported = false;

  readonly #maxSteps: number;
  /** Marks held for one report, while a provider settles the body; null when not holding. */
  #held: DroppedCacheMark[] | null = null;
  /** Everything this request's call has reported. */
  #delivered: readonly DroppedCacheMark[] = [];
  /** Whether a send has started (a provider called with this request): its first read is then its only one. */
  #callStarted = false;
  /** The send's one read of the messages, shared by the body, the report and every later read. */
  #callRead: { messages: readonly Message[]; dropped: readonly DroppedCacheMark[] } | null = null;
  /** How many provider calls with this request are in progress; a send made inside another is part of it. */
  #sendDepth = 0;

  readonly #maxTokens: number | null;

  readonly #temperature: number | null;

  readonly #topP: number | null;

  readonly #topK: number | null;

  readonly #tools: readonly Tool[];

  readonly #clientOptions: Readonly<Record<string, unknown>>;

  #toolChoice: string | ToolChoice | null;

  #providerOptions: JsonObject;

  readonly #providerTools: readonly ProviderTool[];

  readonly #reasoningEnabled: boolean | null;

  constructor(options: TextRequestOptions) {
    this.#model = options.model;
    this.#providerKey = options.providerKey ?? null;
    this.#systemPrompts = options.systemPrompts ?? [];
    this.#prompt = options.prompt ?? null;
    // A frozen copy: the caller's array cannot change this request after it
    // is built, and the list handed out cannot be pushed onto.
    this.#messages = Object.freeze([...(options.messages ?? [])]);
    this.#maxSteps = options.maxSteps ?? 1;
    this.#maxTokens = options.maxTokens ?? null;
    this.#temperature = options.temperature ?? null;
    this.#topP = options.topP ?? null;
    this.#topK = options.topK ?? null;
    this.#tools = options.tools ?? [];
    this.#clientOptions = options.clientOptions ?? {};
    this.#toolChoice = options.toolChoice ?? null;
    this.#providerOptions = { ...(options.providerOptions ?? {}) };
    this.#providerTools = options.providerTools ?? [];
    this.#reasoningEnabled = options.reasoningEnabled ?? null;
  }

  model(): string {
    return this.#model;
  }

  provider(): string | null {
    return this.#providerKey;
  }

  systemPrompts(): readonly SystemMessage[] {
    return this.#systemPrompts;
  }

  prompt(): string | null {
    return this.#prompt;
  }

  /**
   * The messages, as every provider reads them: each tool result without the
   * `cache_control` marks its output carried. Tool output is data on
   * every provider, so the strip happens here, where all of them read, rather
   * than in each provider's mapping; see droppedCacheMarks() for what went.
   *
   * Each tool result's log line is written the first time any read strips it
   * (once, however often it is read or sent). The report set with
   * reportCacheMarksTo() hears this request's complete list, on its first
   * read after being set: the read its body is built from.
   *
   * @throws PrismError code `invalid_tool_output` when a tool's output refers
   *   to itself, nests deeper than 480 levels, or cannot be expanded to send.
   */
  messages(): readonly Message[] {
    const prepared = this.#prepare(true);
    if (this.#report !== null && !this.#reported) {
      this.#reported = true;
      if (this.#held !== null) this.#held = [...prepared.dropped];
      else this.#deliver(prepared.dropped);
    }

    return prepared.messages;
  }

  /**
   * Holds this request's report until reportHeldCacheMarks(), so a provider
   * whose body adds drops of its own (a breakpoint budget) reports the
   * request's marks in ONE call. False, holding nothing, when no report is
   * set or the request has already reported.
   */
  holdCacheMarkReport(): boolean {
    if (this.#report === null || this.#reported) return false;
    this.#held = [];

    return true;
  }

  /**
   * Reports what was held, with `more` after it, in one call; see
   * holdCacheMarkReport(). A mark in `more` without a `step` is delivered
   * with step 0.
   */
  reportHeldCacheMarks(more: readonly DroppedCacheMarkInput[]): void {
    const marks = [...(this.#held ?? []), ...withSteps(more)];
    this.#held = null;
    this.#reported = true;
    this.#deliver(marks);
  }

  #deliver(marks: readonly DroppedCacheMark[]): void {
    this.#delivered = [...this.#delivered, ...marks];
    if (marks.length > 0 && this.#report !== null) this.#report(marks);
  }

  /**
   * Every mark this request's call reported, in step order (a breakpoint
   * budget's drops included), complete on every read; before anything is
   * reported, the marks messages() takes out of tool output. Reading them
   * reports and logs nothing.
   */
  droppedCacheMarks(): readonly DroppedCacheMark[] {
    return this.#reported ? [...this.#delivered] : this.#prepare(false).dropped;
  }

  /**
   * Where this request's tool output drops are reported, complete, on the
   * next read of messages() (the read a provider builds its body from). A
   * pending request sets its provider's report on the request it sends.
   */
  reportCacheMarksTo(report: CacheMarkReport): this {
    this.#report = report;
    this.#reported = false;
    this.#held = null;
    this.#delivered = [];

    return this;
  }

  /**
   * A provider starts sending this request (see Provider): returns the
   * function that ends it. The outermost send reads the messages afresh, and
   * its first read is its only one (the body, the report and any later read
   * in the send share it); the report hears this send's marks. Not for
   * callers: providers call it.
   */
  [ENTER_SEND](): () => void {
    if (this.#sendDepth === 0) {
      this.#callStarted = true;
      this.#callRead = null;
      this.#reported = false;
      this.#held = null;
      this.#delivered = [];
    }
    this.#sendDepth += 1;
    let ended = false;

    return () => {
      if (ended) return;
      ended = true;
      this.#sendDepth -= 1;
    };
  }

  // Stripped on every read, never cached: the list is a frozen copy, but the
  // tool output inside it is still an object someone else may hold, and a mark
  // written into it after the build must be stripped too. Reading is where the
  // wire body comes from, so it is where the strip has to happen.
  //
  // Within a send (once a provider was called with this request), the first
  // read that logs is the send's only one: the body, the report and any later
  // read share it, so each tool result's output is read once per send and the
  // report names exactly what the body was built without. The next send reads
  // again. The copy shared is
  // plain, so nothing written into the output after it can reach the wire.
  #prepare(log: boolean): { messages: readonly Message[]; dropped: readonly DroppedCacheMark[] } {
    if (this.#callRead !== null) return this.#callRead;
    const prepared = withoutToolOutputMarks(this.#messages, log);

    // Frozen too, so what providers read cannot be added to in place.
    const read = { messages: Object.isFrozen(prepared.messages) ? prepared.messages : Object.freeze([...prepared.messages]), dropped: prepared.dropped };
    if (log && this.#callStarted) this.#callRead = read;

    return read;
  }

  maxSteps(): number {
    return this.#maxSteps;
  }

  maxTokens(): number | null {
    return this.#maxTokens;
  }

  temperature(): number | null {
    return this.#temperature;
  }

  topP(): number | null {
    return this.#topP;
  }

  topK(): number | null {
    return this.#topK;
  }

  tools(): readonly Tool[] {
    return this.#tools;
  }

  clientOptions(): Readonly<Record<string, unknown>> {
    return this.#clientOptions;
  }

  toolChoice(): string | ToolChoice | null {
    return this.#toolChoice;
  }

  providerTools(): readonly ProviderTool[] {
    return this.#providerTools;
  }

  reasoningEnabled(): boolean | null {
    return this.#reasoningEnabled;
  }

  providerOptions(): JsonObject;
  providerOptions(path: string): JsonValue | undefined;
  providerOptions(path?: string): JsonObject | JsonValue | undefined {
    return path === undefined ? this.#providerOptions : getByPath(this.#providerOptions, path);
  }

  withProviderOptions(options: Readonly<JsonObject> = {}): this {
    this.#providerOptions = { ...options };

    return this;
  }

  addMessage(message: Message): this {
    this.#messages = Object.freeze([...this.#messages, message]);
    this.#callRead = null;

    return this;
  }

  setMessages(messages: readonly Message[]): this {
    this.#messages = Object.freeze([...messages]);
    this.#callRead = null;

    return this;
  }

  /**
   * After a tool has been called once, a forced choice must relax to `Auto` or
   * the model would be pinned to that tool for every remaining step.
   */
  resetToolChoice(): this {
    if (typeof this.#toolChoice === 'string' || this.#toolChoice === ToolChoice.Any) {
      this.#toolChoice = ToolChoice.Auto;
    }

    return this;
  }
}
