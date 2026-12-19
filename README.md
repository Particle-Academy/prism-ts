# @particle-academy/prism

A TypeScript port of [Prism](https://github.com/Particle-Academy/prism), the
PHP/Laravel unified API layer over LLM providers.

Real TypeScript: promises, discriminated unions, strict null checking. What it
is *not* is a transliteration — the idioms are this language's. The corpus
records where provider behavior agrees and where it differs.

> **Working on this package?** Read **[`AGENTS.md`](AGENTS.md)** first — the boundary
> this package has to hold, the gates that must be green, and the traps that have
> already caught someone.
> `@link AGENTS.md`

## Scope

Streams from Anthropic, OpenAI and Mistral retain provider-reported usage when
an attempt fails. Read the immutable `StreamFailureUsage` from
`ErrorEvent.failureUsage`, or `PrismError.streamFailureUsage()` for an SDK-owned
read exception. Its `usage` includes all eight usage fields; `reportedFields`
distinguishes a reported zero from an unknown counter. These snapshots are
provisional, cover only the failed attempt and exclude completed steps.
`failure_usage` is omitted from serialization when no counter was reported.

Recognized malformed stream JSON now emits one `stream_decode_error`, including
when usage is unknown. Anthropic then ends with Error; OpenAI and Mistral emit no
fabricated terminal event. A foreign transport failure with reported usage emits
one error event before rethrowing the original exception. Successful accounting,
exception identity/cause and the serialized fields of pre-existing errors
without usage remain unchanged. Native multi-step stream/tool continuation is
still unsupported.

Stored assistant messages retain provider replay state in `additionalContent`:
OpenAI Responses uses `output_items`; Anthropic uses ordered `content_blocks`,
with `thinking_blocks` as a fallback. Keep that metadata when sending history
back. Signatures, redacted thinking and encrypted reasoning remain opaque and
unchanged; avoid logging these values. The legacy thinking/signature pair still
works when full replay metadata is absent.

In 0.5.0, Anthropic EOF before `message_stop` emits non-recoverable
`incomplete_stream` and a terminal Error event. Provider errors close unfinished
text and still end with Error; later stop/usage events cannot erase the error.
Terminal usage stays null unless a final usage delta arrived. Consumers should
handle these newly observable terminal events. Native event vocabulary and
payload differences are tracked separately in the
[stream comparison contract](https://github.com/Particle-Academy/prism-parity/blob/main/docs/streaming-conformance.md).

**Every capability the reference has**, and three of its eighteen providers.
That is the shape of the remaining drift: one axis, not two.

- **Capabilities — all of them.** `text`, `structured`, `stream`, `embeddings`,
  `images`, `moderation`, `audio` (`textToSpeech` and `speechToText`), `files`,
  `batch`, `fim`. A user message carries images and documents, and each provider
  spells them its own way.
- **Providers — `anthropic`, `mistral`, `openai`.** The OpenAI provider speaks
  the **Responses API** by default and **chat completions** with
  `apiFormat: 'chat_completions'`; Mistral brings its own chat-completions
  mapping. Any OpenAI-compatible server can be added by name with
  `configureProviders()`.

Not included, and not stubbed: **the tool-execution loop** — a response that
finishes on tool calls is refused with `tool_loop_not_supported` rather than
half-executed — and the fifteen providers the reference has and this port does
not. Asking for one fails with the `unsupported_provider_action` code rather
than returning something plausible.

Not every capability reaches every provider, because not every provider has one.
`images`, `moderation`, `textToSpeech`, `files` and `batch` are OpenAI-only
here, and `fim` is Mistral-only because Mistral is the only provider that
implements it at all — in the reference as well. See the envelope's port gaps
register for which of those are work someone could do and which are facts about
the provider.

Every value object serialises **and rebuilds** — `toObject()` and a static
`fromObject()`. The PHP package has only the first half, which left each consumer
to invent the second; one of those inventions shipped a defect that corrupted
stored assistant messages. Both halves ship here, and the rebuild direction is
pinned by fixtures.

Failures carry a stable `code` (`PrismError.code`). The prose is not part of the
contract and will change; the code will not.

Tools with `.withProviderOptions({ strict: true })` send a closed root object
schema for OpenAI Responses and Anthropic, including tools without parameters.
OpenAI requires every root parameter to be required; an optional root field
raises `PrismError` with code `invalid_tool_schema` before HTTP. Make that field
required (and nullable if needed), or turn strict off. Anthropic retains declared
optional fields. Nested schemas remain exactly as declared: callers must make
those schemas valid for their provider. Mistral's mapping is unchanged.

Structured responses retain `structured`, `steps`, `raw`, and the tool carrier
arrays when serialized with `toObject()`. Each exported `StructuredStep` also
retains its completed `messages` and per-step parsed value. Preserve that
conversation state when continuing a conversation. Anthropic uses native schema
output by default: `text` is empty while the original JSON remains in the
assistant message. Explicit structured tool mode is currently refused with
`unsupported_provider_action` before HTTP; it does not run tools.

## Install

```sh
npm install @particle-academy/prism
```

Node 22 or newer.

## Usage

```ts
import { Prism } from '@particle-academy/prism';

const response = await Prism.text()
  .using('openai', 'gpt-4o')
  .withSystemPrompt('You are terse.')
  .withPrompt('Who are you?')
  .asText();

console.log(response.text);
console.log(response.usage.promptTokens, response.usage.completionTokens);
```

Configuration is explicit first, environment second — `OPENAI_API_KEY`,
`OPENAI_URL`, `OPENAI_ORGANIZATION`, `OPENAI_PROJECT`, `OPENAI_API_FORMAT`:

```ts
Prism.text().using('openai', 'gpt-4o', { apiKey: 'sk-…', transport });
```

Omitting a field (`undefined`) reads its environment value, then the provider
default. An explicit empty string stays empty. Explicit `null` has the PHP
reference's field-specific behavior:

| Field | Explicit `null` |
| --- | --- |
| OpenAI `apiKey` / `apiFormat` | `''` / `'responses'` |
| OpenAI `organization` / `project`; Anthropic `betaFeatures` | Remains `null`; environment is ignored |
| Anthropic `url` | Default Anthropic URL |
| Anthropic `apiKey` / `apiVersion`; OpenAI `url`; Mistral `apiKey` / `url` | Refused with `TypeError` (also excluded by the TypeScript types) |

Environment strings follow Laravel's reserved spellings: case-insensitive
`null`, `true`, `false`, `empty` and their parenthesized forms become scalars;
matching surrounding quotes are removed. Direct constructor strings remain
literal. A non-string environment scalar is refused for a string-only field.
OpenAI's `apiFormat` is `'responses'` (the default) or `'chat_completions'`,
which sends text, structured and stream calls to `<url>/chat/completions`.
Any other format raises `unsupported_provider_action` before HTTP.

Credentials are scoped to their configured endpoint. Environment credentials
(`*_API_KEY`, and OpenAI's `OPENAI_ORGANIZATION` / `OPENAI_PROJECT`) are used
only when the effective URL is the environment's URL (`OPENAI_URL`,
`ANTHROPIC_URL`, `MISTRAL_URL`) or, when that is unset, the provider default. A
per-call `url` elsewhere must supply its own key:

```ts
Prism.text().using('openai', 'gpt-4o', { url: 'https://gateway.example/v1', apiKey: gatewayKey });
```

A trailing slash, or a difference in the case of the scheme or host, is the same
endpoint. A different scheme, host, port, path or query is not.

`registerProvider()` refuses a key that is already registered — a built-in such
as `openai`, or one registered earlier — unless `{ replace: true }` is passed.
Keys are compared case-insensitively, so `OpenAI` collides with `openai`. A key
must start with an ASCII letter or digit, contain only ASCII letters, digits,
`.`, `_` and `-`, and be at most 64 characters long; any other key throws, even
with `{ replace: true }`, so a look-alike such as `openai` spelled with a
Cyrillic `о`, a full-width `ｏｐｅｎａｉ` or a padded `openai ` cannot be
registered. The key is not trimmed.

A `url`, per call or from `OPENAI_URL` / `ANTHROPIC_URL` / `MISTRAL_URL`, that
contains whitespace or a control character anywhere, including at either end,
is refused with a `TypeError` before any request is made. It is not trimmed.

#### Per-call urls may not choose a private address

A configured url (`OPENAI_URL`, `ANTHROPIC_URL`, `MISTRAL_URL`, the provider
default, a `configureProviders()` entry's `url`) may point anywhere, including
`127.0.0.1`. A `url` passed with ONE call — `using(provider, model, { url })` —
may not point at a loopback, private, link-local or metadata address. It is
checked before the provider is built, so before any request, for built-in,
compatible and `registerProvider()` providers alike, and refused with
`PrismUrlRefused`:

- `private_address_refused` for a loopback, RFC 1918, link-local, CGNAT,
  unique-local, IPv4-mapped, documentation, multicast or reserved address
  written as a literal, including the shortened and numeric forms (`127.1`,
  `2130706433`, `0x7f000001`, `0177.0.0.1`, `[::ffff:127.0.0.1]`, an address
  inside a NAT64, 6to4 or ISATAP one, and the IPv4-translated range
  `::ffff:0:0:0/96`; a dotted IPv4 tail such as `[2606:4700::8.8.8.8]` is
  judged like its hex spelling), and for `localhost`, `*.localhost`,
  `*.localhost.localdomain`, the loopback and local names of the stock hosts
  files (`localhost.localdomain`, `localhost4`, `localhost6` and their
  `.localdomainN` forms, `ip6-localhost`, `ip6-loopback`, `ipv6-localhost`,
  `broadcasthost` and similar), `metadata`, `metadata.google.internal` and
  `instance-data`. Trailing dots are ignored, so
  `localhost.` is refused like `localhost`;
- `private_address_refused` also for a host, as written, that holds anything
  other than letters, digits, `-` and `.` (or an IPv6 address in brackets). A
  percent escape is refused, not decoded, and so is a backslash before the
  path. Invisible and formatting characters (zero-width joiners, soft
  hyphens and the like) and `ß`, `ẞ` and `ς`, which IDNA converters handle
  differently, are refused anywhere before the path;
- `non_ascii_host_use_punycode` for any other non-ASCII host. **Give an
  international name in its punycode form**: `https://xn--bcher-kva.example/v1`,
  not `https://bücher.example/v1`. IDNA converters do not agree on which name
  some characters spell, so the check does not convert one; the punycode form
  is sent unchanged and checked like any other name;
- `scheme_not_allowed` for anything that is not an absolute `http://` or
  `https://` url with a host.

The message never contains the url or the address. **The check does not resolve
DNS**: a public hostname that resolves to a private address (a wildcard-DNS name
such as `127.0.0.1.nip.io`, for example) is not refused. It stops mistakes and
literal addresses, not someone who can choose the hostname. If a per-call url
can come from a user, allow only known hosts or restrict outbound traffic at the
network level as well.

A per-call url that is the configured endpoint itself (the same endpoint by the
rule above) is not checked. To let per-call urls reach private addresses, opt out
in CONFIGURATION — never per call; an `allowPrivatePerCallUrl` passed with a
call is ignored:

| Provider | Opt-out |
| --- | --- |
| `openai`, `anthropic`, `mistral` | `OPENAI_ALLOW_PRIVATE_PER_CALL_URL`, `ANTHROPIC_ALLOW_PRIVATE_PER_CALL_URL`, `MISTRAL_ALLOW_PRIVATE_PER_CALL_URL` set to `true` (or `(true)`, any case); any other value is off |
| a `configureProviders()` entry | `allowPrivatePerCallUrl: true` in the entry |
| `registerProvider(key, factory, options)` | `{ allowPrivatePerCallUrl: true }` |

The opt-out allows private addresses only. With it on, a per-call url must still
be an absolute `http` or `https` url, and its host may still hold only ASCII
letters, digits, hyphens and dots, or an IPv6 address in brackets: a percent
escape, a backslash, an underscore, an IPv6 zone id, an invisible character or a
non-ASCII character is still refused.

### Tool call ids on the wire

A provider pairs each tool result with its call by id, so a request never sends
two calls under one id. When an id repeats (a server that numbers every
response's calls from `0` or `call_0`, two calls with one id in a single step),
the first occurrence is sent as it is and each later one under an id of its own
(`call_0_1`, or on Mistral nine letters and digits), with its result under the
same id. What a provider stored with a turn keeps its ids ahead of anything
appended to it. Only the request is rewritten; your stored messages keep their
ids.

A result answers the latest assistant turn with tool calls before it (on OpenAI
Responses, the latest run of calls no result came between). When that turn
repeats a call id, its results are sent in the order of its calls where each
result's id, or its id and tool name, names exactly one call; otherwise they
keep the order you gave them. Results naming one id then answer that id's calls
strictly in order. When which call a result
answers cannot be known (an id with fewer results than calls, or more, a result
whose tool name or arguments are not those of the call it pairs with where that
call's id appears more than once in the request, or a result for an earlier
turn) the request is refused with `duplicate_tool_call_id` before anything is
sent. A tool call or result with an empty id is refused with
`invalid_tool_call_id`.

A streamed OpenAI Responses tool call has a different shape from a complete
one, and from the PHP reference's streamed call. Read whole, a call's `id` is
its item id and its `resultId` is its `call_id`. Streamed, the `ToolCall`'s
`id` is its `call_id` and it has no `resultId`; the item id is the
`ToolCallEvent`'s `messageId`. The reference gives a streamed call the
complete shape. Both shapes are sent and paired by their `call_id`.

Provider tools (`withProviderTools()`) are sent on Anthropic and OpenAI
Responses. Mistral and OpenAI Chat Completions have no mapping for them and
refuse such a request with `provider_tools_unsupported`. An option that would
replace a provider tool's own `type` (or, on Anthropic, `name`) is refused with
`reserved_provider_tool_option`.

### Prompt caching

Caching is declared on the request; what reaches the wire is each provider's
business.

```ts
import { CacheStability, Prism, SystemMessage, UserMessage } from '@particle-academy/prism';

// Anthropic: explicit marks, in the reference's option names.
const manual = new SystemMessage(handbook).withProviderOptions({ cacheType: 'ephemeral', cacheTtl: '1h' });
const tool = myTool.withProviderOptions({ cacheType: 'ephemeral' });
const newest = latest.copyWithProviderOptions({ cacheType: 'ephemeral' }); // a copy: `latest` stays unmarked

await Prism.text()
  .using('anthropic', 'claude-opus-5-5')
  .withSystemPrompts([manual, new SystemMessage(volatileContext)])
  .withMessages([...history, newest])
  .withProviderOptions({ cache_control: { type: 'ephemeral' } }) // the top-level automatic mark
  .asText();

// Portable: say what is stable, and Anthropic places one breakpoint itself.
history[0].withCacheHint(CacheStability.Stable, '1h');
```

On Anthropic:

- System prompts go as one text block each once any of them carries a mark
  (`cacheType`, or a derived one from `withCacheHint`); otherwise they go as
  the joined string they always did.
- A message's mark goes on its final block that can carry one (never a
  thinking block); a tool result message's on its last result. A tool's goes
  on the tool. `tool_result_cache_type` marks the last tool result.
- `withCacheHint()` derives ONE mark: on the last stable message (and,
  separately, the last stable system prompt) before the first volatile one,
  unless that block already carries a mark. A hint TTL over five minutes is
  sent as `1h`; five minutes or less as the default.
- Every mark in the request built is counted, stored content included.
  Anthropic allows four, and longer TTLs must come first (tools, system,
  messages, then the automatic mark). The automatic mark, then derived marks,
  are dropped to fit; the caller's own marks never are. A request whose own
  marks cannot all be sent is refused with `cache_breakpoint_conflict` before
  anything is sent.
- Tool output is data, on EVERY provider. A `cache_control` anywhere in a
  tool result is stripped before any provider maps the request
  (`TextRequest.messages()`), so Chat Completions, Mistral and every gateway
  speaking their format (OpenRouter, Requesty, any `configureProviders()`
  entry), which send a tool's result as returned, never pass one on; a
  provider registered later reads the same messages. On Anthropic a
  `cache_control` inside a replayed `*_tool_result` block is stripped too.
  The strip runs on every read, and reads each value once into the plain
  copy that is sent, so a mark written into tool output after the request
  was built, or output that reads differently a second time, gets none
  through. A null `cache_control` goes too. A tool's string output is text
  and is sent as it is, whatever JSON it holds. None is counted against the
  four or refused, and the caller's messages are not modified. Tool output
  that refers to itself, nests deeper than 480 containers (as
  particle-academy/prism counts them; `toJSON` results included), or would
  be more than 1,000,000 JSON values (a shared value counted once per place;
  an array judged by its length before anything is allocated for it),
  or holds `Infinity` or `NaN`,
  is refused with `invalid_tool_output` before anything is sent. A value
  shared by several references is copied once per read, and every reference
  gets the stripped copy. A mark on the tool result itself is kept only when you placed
  it through the cache API (`cacheType` on a tool result message, or
  `tool_result_cache_type`, on Anthropic). In tool output the key is a mark
  in any ASCII case (`Cache_Control`, `CACHE_CONTROL`), and each one is
  removed and counted; only A-Z is folded, so a key with any other character
  is data. A replayed Anthropic block is a tool result when it holds a
  top-level `tool_use_id`, or its type is `tool_result` or ends in
  `_tool_result`, so a stored block cannot carry a mark through by naming its
  type something new. A tool call (`tool_use`, or a type ending in `_use` such
  as `server_tool_use` and `mcp_tool_use`) has its `input` value sent exactly
  as stored; every other key of it is tool output, its marks stripped and
  reported like a tool result's. Marks are reported under the block's
  `tool_use_id`, or its `id` when it has none, and a block that answers a call
  has its own mark reported too. Any other replayed block loses
  only its own `cache_control`. Each tool result's output is read once per
  send: the body and the report are built from that one read, and sending the
  same request again reads, strips and reports it again. Replayed stored content
  (Anthropic `content_blocks` and `thinking_blocks`, OpenAI `output_items`)
  whose `type` is not one plain lower-case name, or that holds a key with a
  non-ASCII code point, two keys equal once A-Z alone is lower-cased, or a
  case variant of a structural key (`ID`, `Call_Id`, `Cache_Control`), is refused with
  `unreplayable_stored_content` before anything is sent.
  A replayed reply is sent without the `cache_control` it was stored with
  (only that key, at the top of each block; the rest as stored).
- Every mark dropped or stripped is reported before the request is sent, in
  ONE call per request with drops (never with an empty list): to the pending
  request's `withOnCacheMarksDropped(hook)` when set, else the provider's
  `onCacheMarksDropped` hook (Anthropic, OpenAI, Mistral, and per call on a
  compatible provider; one entry per mark, complete for every send, the same
  tool result's marks again on a second send), else as process warnings with
  code `PRISM_CACHE_MARK_DROPPED`. A hook that throws stops the request:
  nothing is sent, and the error reaches the caller as thrown. Each mark
  carries `step`, the request of the call it came from; it is always 0 here,
  because the core runs no tool loop (see "Not included" under Scope), so
  each call is one request and a caller's own loop sees each call reported
  separately. `TextRequest.droppedCacheMarks()` is everything the call
  reported, a breakpoint budget's drops included. A
  stripped mark is `{origin: 'tool_output', reason: 'tool_output', type, id, step}`,
  reported as its request is read for sending (a stream's on its first
  iteration). Whether or not a hook is set, each tool result (and each
  replayed tool result, per stored turn, type and id) is also warned
  ONCE, however often it is read or sent, as the same line
  particle-academy/prism logs:
  `Prism: dropped 2 tool_output cache breakpoint(s) from "tool_result" "call_1" (tool output is data and never places a breakpoint).`
  The type and id are JSON strings with `"` and the backslash escaped, and
  C0, DEL, C1, U+061C, U+2028/2029, the bidi controls and U+FEFF written as
  `\uXXXX` (a tab too: no short forms), so an id cannot break, forge
  or visually reorder the line. A
  dropped breakpoint names its origin (`automatic` or `derived`), location
  and reason, warned one line per origin, location and reason with a
  `count`. Marks stripped from tool results and breakpoints the budget
  dropped may arrive in separate calls.

```ts
Prism.text().using('anthropic', 'claude-sonnet-5-5', {
  onCacheMarksDropped: (dropped) => metrics.count('cache_marks_dropped', dropped.length),
});
```
- A mark Anthropic would refuse (anything but `{type: 'ephemeral'}` with an
  optional `ttl` of `5m` or `1h`) is refused with `invalid_cache_control`.

A system message may also go in the message list, where the provider takes
one. Ask first: `provider.acceptsSystemMessagesInConversation(model)` (true on
OpenAI and Mistral; on Anthropic, only on models that take a mid-conversation
system message; false for any other provider). On Anthropic it must follow a
user message and be last or be followed by an assistant message, so per-turn
context goes AFTER the newest user message; anything else is refused with
`misplaced_system_message`. It carries no cache mark, and `clearAt:
'next_user_message'` sends it for one turn (its beta header is added for you).

OpenAI takes `prompt_cache_key` (1 to 64 characters) and
`prompt_cache_retention` (`in_memory` or `24h`) as provider options, Mistral
takes `prompt_cache_key`; anything else is refused with
`invalid_provider_option` before anything is sent. A cache key is a routing
hint shared by every request that uses it, so never put a secret or a user
identifier in one.

### OpenAI-compatible providers

`configureProviders()` registers named OpenAI-compatible servers (vLLM, LM
Studio, a gateway) and `using(name, model)` reaches them:

```ts
import { configureProviders, Prism } from '@particle-academy/prism';

configureProviders({
  'my-vllm': { driver: 'openai-compatible', url: 'http://10.0.0.5:8000/v1', apiKey: vllmKey },
  'lm-studio': { driver: 'openai-compatible', url: 'http://localhost:1234/v1' },
});

await Prism.text().using('my-vllm', 'qwen3').withPrompt('Hi').asText();
```

An entry takes `driver` (only `'openai-compatible'`), `url`, and optionally
`apiKey`, `apiFormat` (`'chat_completions'`, the default, or `'responses'`),
`organization`, `project` and `allowPrivatePerCallUrl` (a boolean; see below).

- **Only the entry's own credentials are sent.** Nothing is read from the
  environment: not `OPENAI_API_KEY`, `OPENAI_ORGANIZATION`, `OPENAI_PROJECT`,
  `OPENAI_URL` or `OPENAI_API_FORMAT`. An entry with no key sends no
  `Authorization` header at all.
- **A per-call `url` that names a different endpoint drops the entry's key,
  organization and project**; pass `apiKey` with it if that endpoint needs one.
- **`url` must be an absolute `http://` or `https://` url with a host.**
  Private, loopback and link-local addresses are allowed in the ENTRY, because
  the entry is your configuration, not user input. A per-call url gets the same
  check and is then refused for a private address unless the entry sets
  `allowPrivatePerCallUrl: true` (see "Per-call urls may not choose a private
  address" above).
- **Names follow `registerProvider()`'s rules**: the same ASCII allow-list,
  never trimmed, and refused when they match a built-in (`openai`, `OpenAI`,
  `ANTHROPIC`) or an earlier registration case-insensitively, unless
  `{ replace: true }` is passed. A mixed-case name that collides with nothing,
  such as `My-VLLM`, is used exactly as written.
- **Every entry is checked before any is registered**, so one bad entry leaves
  the registry unchanged.

Refusals are thrown as `Error` / `TypeError` with messages containing
`not a valid provider name`, `already registered`, `not a supported provider
driver`, `not a valid provider url` or `not a valid api format`. No message
contains the url, a key or a header value.

The chat-completions format follows the reference's request bodies exactly. A
reply that finishes on tool calls is refused with `tool_loop_not_supported`
(the tool never runs), a model refusal is a `provider_response_error`, and a
user message carrying a document, audio or video is refused with
`unsupported_media`, where the reference drops the part without a word.

Anthropic reads `ANTHROPIC_API_KEY`, `ANTHROPIC_URL`, `ANTHROPIC_API_VERSION`
and canonical `ANTHROPIC_BETA`. The old `ANTHROPIC_BETA_FEATURES` is used only
when neither explicit `betaFeatures` nor canonical `ANTHROPIC_BETA` is present.
Consuming that fallback emits one value-free deprecation warning per process.
An explicit `null` or empty canonical value prevents fallback consumption.

`defaultThinkingBudget` overrides `ANTHROPIC_DEFAULT_THINKING_BUDGET` (default
1024). The configured scalar is cast as in PHP. An integer per-request thinking
budget takes precedence; a string or fractional per-request budget uses the
configured fallback. No extra minimum budget is imposed by this port.

Default fetch transports use seconds: a nonstream request has a **30-second
total deadline**, including its body. A stream has a **30-second connection and
header deadline**, followed by Prism's **60-second idle limit per pending body
read**. It has no overall stream lifetime deadline. Request client options
`timeout` and `read_timeout` override those respective limits; zero disables
that limit. `signal` accepts caller cancellation through headers and body.
Injected transports own their timeout and cancellation behavior.

`fetchPublic({ timeout, signal })` applies its total budget across address
checks, redirects and body consumption. Its existing address policy and body
cap still apply; Node fetch does not pin the checked DNS answers to a connection.

Stream event timestamps now default to **Unix seconds**, including serialized
events. To construct a JavaScript date, use `new Date(event.timestamp * 1000)`.
An explicitly supplied timestamp is retained, including zero. See
[CHANGELOG.md](CHANGELOG.md) for the compatibility change.

`transport` is the seam between the provider and the network. Pass one and no
test ever touches a socket:

```ts
import type { HttpTransport } from '@particle-academy/prism';

const transport: HttpTransport = async (request) => ({
  status: 200,
  headers: {},
  body: recordedPayload,
  rawBody: JSON.stringify(recordedPayload),
});
```

Build a request without sending it, or parse a stored payload without HTTP:

```ts
import { buildRequestBody, canonicalJson, parseTextResponse } from '@particle-academy/prism';

const request = Prism.text().using('openai', 'gpt-4o').withPrompt('hi').toRequest();

canonicalJson(buildRequestBody(request)); // exactly the bytes that would be POSTed
parseTextResponse(request, recordedPayload); // the same parse a live call performs
```

## Parity

This port's behaviour is not defined by its own tests. It is pinned by
[**prism-parity**](https://github.com/Particle-Academy/prism-parity) — a
language-independent conformance corpus generated by executing the PHP
reference, which states the rules once so three implementations cannot each
drift into their own reading of them.

The corpus and its loader install as `@particle-academy/prism-conformance`. The
runner lives in [`conformance/runner.mjs`](conformance/runner.mjs) and implements
prism-parity's subprocess contract, so `scripts/cross-check.mjs` can run this
port and the others side by side and require **identical verdicts** — a stronger
claim than three suites that each went green alone.

```sh
git clone https://github.com/Particle-Academy/prism-parity .parity
npm install ./.parity/loaders/ts
npm run conformance                       # every suite
node conformance/runner.mjs --suite openai-text-request
node conformance/runner.mjs --probe omit-null-keys
```

Two rows diverge from the reference on purpose, and the corpus says which and
why: `trq-0021` and `trq-0022`, where the reference drops a prompt of `""` or
`"0"` and this port sends it. Read the corpus for the rest — restating its rules
here would only give them somewhere to drift.

### Probes

`--probe` runs the port with one deliberate defect injected, from the corpus's
`probes/probes.json`. Each probe declares the exact set of case ids it must fail,
and [`tests/probes.test.ts`](tests/probes.test.ts) asserts the observed set
*equals* it — not that it is non-empty. A table every plausible implementation
passes measures nothing.

The mutants live in [`conformance/mutations.mjs`](conformance/mutations.mjs),
outside `src/`: a defect you can switch on in production is a defect.

## Development

```sh
npm run build       # tsc → dist/
npm run typecheck
npm run lint
npm test
npm run conformance
```

## License

MIT. See [LICENSE](LICENSE).
