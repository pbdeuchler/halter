# halter-providers

`halter-providers` adapts model providers to the halter runtime.

It is the transport and normalization layer between provider-native APIs and halter's canonical protocol.

If the runtime asks for "stream a turn using this model role", the provider crate is what turns that request into OpenAI, Anthropic, OpenRouter, or fake/test traffic.

---

## Who this crate is for

### Primary: programmers integrating or extending model backends

Use this crate when you need to:

- instantiate providers from config
- register providers in a model registry
- understand capability differences between providers
- add a new provider implementation
- test runtime behavior without a real remote model

### Secondary: advanced CLI and operations users

If you only run the CLI, you still care about this crate because provider choice affects:

- which credential source you need
- whether streaming is supported
- whether compaction is supported
- tool-call replay semantics
- model routing for default vs subagent workloads

---

## Public API at a glance

Core exports include:

- `Provider` trait
- `ProviderCapabilities`
- `ProviderRequest`
- `ProviderChunk`
- `ProviderError`
- `ModelRegistry`
- `ModelDefinition`
- `ModelReference`
- `ConfiguredProvider`
- `ProviderKind`
- `ApiKind`
- provider implementations:
  - `OpenAiProvider`
  - `OpenAiOAuthCredentials`
  - `AnthropicProvider`
  - `OpenRouterProvider`
  - `FakeProvider`
  - `UnsupportedProvider`

There is also a `responses_provider` adapter layer used by the OpenAI/OpenRouter side of the implementation.

Provider resilience is exposed through:

- `ProviderErrorKind`
- `ProviderTimeouts`
- `RetryPolicy`
- `ResiliencePolicy`
- `ProviderErrorClassifier`
- `ResilientProvider`

OpenAI, OpenRouter, and Anthropic all wrap their transport core in
`ResilientProvider` internally, so every constructor — including plain
`new(...)` — yields bounded retries with exponential backoff for transient
failures (rate limits, 5xx/overload, network faults) on both `stream(...)` and
`compact(...)`. Pass a custom policy and classifier with
`new_with_headers_and_resilience(...)`, which for OpenAI and OpenRouter also
takes [`ResponsesOptions`](#responses-request-options); the higher-level
builder only supplies the options and the policy from config. Retryability is decided by one shared classifier
across provider families, server-supplied backoff hints (`Retry-After`,
"try again in …") are honored, and jitter stays within `max_backoff`.
Deterministic setup failures (wrong api kind, unencodable request) are fatal
and never retried, and a stream that has already emitted content is never
retried. The HTTP client bounds only the connect; request setup, stream-idle
liveness and whole compactions are bounded by `ResilientProvider`'s timers,
and OpenAI rate-limit admission runs before the setup timer starts.
`Provider::resilience_policy` exposes a provider's policy, and
`ResiliencePolicy::recovery_window` gives the shortest outer deadline that
still lets the provider detect a stall and retry once.

---

## Mental model

A provider implementation is responsible for four things:

1. advertise capabilities
2. accept a normalized halter request
3. stream normalized halter chunks back
4. optionally support session compaction

The runtime should not need to know whether the backend is OpenAI, Anthropic, or a fake test provider.

That is the core abstraction boundary.

### Reasoning effort mapping

The canonical reasoning levels are `none`, `minimal`, `low`, `medium`,
`high`, `xhigh`, and `max`. OpenAI-compatible request bodies preserve the
configured value. Anthropic uses adaptive thinking for every model when reasoning
is requested. It disables thinking for `none`, maps `minimal` to `low`, and
transmits every other level verbatim — the effort ladder is model-independent,
matching adaptive thinking's own contract. Callers are responsible for
requesting only levels their model supports.

Token-budget thinking is deprecated. To use it, set
`DEPRECATED_ANTHROPIC_THINKING_BUDGET=1` before constructing the provider.
The flag also accepts `true`, `yes`, and `on`, ignoring case and surrounding
whitespace. Unset, empty, and all other values select adaptive thinking.
This opt-in applies to every Anthropic model and emits a deprecation warning.
Legacy budgets remain capped at 8,192 tokens and below `max_output_tokens`;
thinking is omitted when that limit is unset or at most 1,024. Adaptive thinking
does not require an explicit token budget. Models or endpoints that require
the older API must use the flag; Halter does not automatically fall back.

---

## The `Provider` trait

At the center of the crate is the `Provider` trait.

Important methods:

- `capabilities()`
- `stream(request, cancel)`
- `compact(request, cancel)` — optional, with a default error implementation

### `capabilities()`

Returns a `ProviderCapabilities` descriptor used by the rest of the system.

This tells the runtime things like:

- whether streaming is supported
- whether compaction is supported
- whether assistant content must be non-empty
- how tool-call IDs should be handled during replay

### `stream(...)`

Streams a model turn as canonical halter chunks.

### `compact(...)`

If supported, compacts session history for context management.

Adapters report a safety or classifier block as `MessageEnd` with `StopReason::Refusal(Refusal { category, explanation })`, never as text or as a provider error: Anthropic's `stop_reason: "refusal"` with its `stop_details`; OpenAI Responses refusal parts, `content_filter` incompletes and policy-coded errors (in `response.failed`, an in-stream `error`, or the HTTP body); OpenRouter's moderation 403 and upstream reasons such as Gemini `SAFETY`. A refusal is never retried. A custom adapter should do the same so the runtime can end the turn without running the reply's tool calls.

This is the transport primitive behind the runtime's `ProviderDefault`
strategy (`context.compaction = "provider_default"`). The strategy decides which
messages a rewrite may replace from `ProviderCapabilities::compaction_strategy`
— everything before the latest assistant block for a dedicated endpoint; for
an inline request, everything before the latest assistant block of the current
turn, with the latest user message kept verbatim at the head of the window —
and the adapter encodes the request it is handed. Inline adapters apply only a
summary the model finished: the Anthropic adapter rejects any `stop_reason`
other than `end_turn` or `stop_sequence`, and the OpenRouter adapter any
`status` other than `completed`. A rejection was still billed, so it returns a
`halter_protocol::ProviderCompactionRejected` carrying the response's text and
`usage`; the retry layer passes it through untouched (it is never retried) and
the runtime counts its usage. Return the same error from a custom adapter that
declines a response it paid for. The Anthropic transcript leaves out thinking
blocks, and the OpenRouter request carries the instructions as the final user
input rather than as top-level `instructions`. When it runs is decided by the runtime's
session token ledger, never by the provider: an adapter must not enable
server-side auto-compaction. That is why the Anthropic adapter sends an
ordinary summarization request rather than the `compact_20260112` context
edit, which only fires on the server's own token trigger.


The default behavior is an error:

> `failed to compact session: provider does not support compaction`

This means compaction support is explicit, not assumed.

---

## Model registry

`ModelRegistry` is the runtime-facing index of:

- model role definitions
- model aliases/handles
- provider instances

Important methods include:

- `new`
- `set_default_model`
- `default_model`
- `set_small_model`
- `small_model`
- `set_subagent_model`
- `subagent_model`
- `model`
- `register_provider`
- `provider`

### Typical usage

A runtime builder will:

1. create a `ModelRegistry`
2. register provider instances
3. register model role definitions from config
4. ask for default or subagent models later during session execution

Example sketch:

```rust
use halter_providers::{ModelRegistry, OpenAiProvider};

let mut registry = ModelRegistry::new();
registry.register_provider(
    "openai".into(),
    std::sync::Arc::new(OpenAiProvider::new("sk-...", "https://api.openai.com")?),
)?;

// then register model definitions and set logical roles
```

The higher-level `halter` crate does this assembly for you.

---

## Built-in providers

## OpenAI

`OpenAiProvider::new(api_key, base_url)`

Characteristics:

- uses the Responses API pathing/semantics
- supports compaction
- suitable as a default provider for both primary and subagent models

Typical usage:

```rust
use halter_providers::OpenAiProvider;

let provider = OpenAiProvider::new(
    std::env::var("OPENAI_API_KEY")?,
    "https://api.openai.com",
)?;
```

OAuth usage:

```rust
use halter_providers::{OpenAiOAuthCredentials, OpenAiProvider};

let credentials = OpenAiOAuthCredentials::new(
    client_id,
    access_token,
    id_token,
    refresh_token,
);
let provider = OpenAiProvider::new_with_oauth(credentials, "https://api.openai.com")?;
```

OAuth mode sends `access_token` as bearer auth, but Responses traffic does not
use the public OpenAI Platform route. The transport rewrites `/v1/responses`,
every path below that prefix such as `/v1/responses/compact`, and
`/chat/completions` to `https://chatgpt.com/backend-api/codex/responses`;
`base_url` is ignored for those paths. OAuth mode also sends the assembled
system prompt as top-level `instructions` instead of a developer/system input
item, and forces `store: false`.

---

## OpenRouter

`OpenRouterProvider::new(api_key, base_url)`

Characteristics:

- also uses the Responses-style adapter path
- supports streaming
- supports inline compaction through the regular Responses endpoint

OpenRouter does not expose OpenAI's dedicated `/v1/responses/compact` endpoint,
so the provider selects a conservative window: messages through the latest user
prompt stay verbatim, and only the post-user tail is summarized. Runtime treats
that window the same way it treats other provider-selected windows.

Typical use:

```rust
use halter_providers::OpenRouterProvider;

let provider = OpenRouterProvider::new(
    std::env::var("OPENROUTER_API_KEY")?,
    None,
)?;
```

---

## Anthropic

`AnthropicProvider::new(api_key, base_url)`

Notable reported capabilities:

- `supports_streaming: true`
- `supports_prompt_cache: true`
- `supports_reasoning: true`
- `supports_interleaved_reasoning: true`
- `supports_compaction: true`
- `requires_non_empty_assistant_content: true`
- `tool_call_id_policy: StableReplayNormalized`

Anthropic uses the Messages API rather than the Responses-style adapter path.
It has feature parity at the runtime capability level, but its replay and
compaction wire shapes remain Anthropic-native. Its compaction window preserves
messages through the latest user prompt and summarizes only the post-user tail.

Typical use:

```rust
use halter_providers::AnthropicProvider;

let provider = AnthropicProvider::new(
    std::env::var("ANTHROPIC_API_KEY")?,
    None,
)?;
```

### Practical implication

If you switch a session to Anthropic, parts of your assumptions may need to change:

- do not assume streaming output behavior matches OpenAI
- do not assume compaction is available
- be aware of assistant-content normalization rules

---

## HTTP header overrides

All three built-in providers expose a
`new_with_headers(api_key, base_url, &[(name, value)], temperature)`
constructor — OpenRouter's takes one further `Option<OpenRouterRouting>`
argument (see [Upstream routing](#upstream-routing-openrouter)). OpenAI also
exposes `new_with_oauth_and_headers(...)` for OAuth credentials. The supplied overrides are applied per request with insert
semantics: entries replace any default or hardcoded header (`Authorization`,
`x-api-key`, `anthropic-version`, `Content-Type`) case-insensitively, and any
unrelated header names are forwarded as-is.

```rust
use halter_providers::OpenAiProvider;

let provider = OpenAiProvider::new_with_headers(
    std::env::var("OPENAI_API_KEY")?,
    "https://api.openai.com",
    &[
        ("Authorization".into(), "Bearer org-specific-token".into()),
        ("X-Trace-Id".into(), "halter-dev".into()),
    ],
    None,
)?;
```

Config-driven use goes through `[providers.<name>.headers]` in `halter-config`.

---

## Upstream routing (OpenRouter)

OpenRouter serves most models from several upstream providers and picks one per
request. `OpenRouterRouting` states a preference; it is sent verbatim as the
`provider` object of every request body the provider emits, streaming turns and
compaction alike. `None` leaves the choice to OpenRouter.

```rust
use halter_protocol::OpenRouterRouting;
use halter_providers::OpenRouterProvider;

let provider = OpenRouterProvider::new_with_headers(
    std::env::var("OPENROUTER_API_KEY")?,
    "https://openrouter.ai/api",
    &[],
    None,
    Some(OpenRouterRouting {
        // Most preferred upstream first; slugs are OpenRouter's.
        order: vec!["anthropic".into(), "google-vertex".into()],
        // `None` lets OpenRouter fall back to any other upstream. `Some(false)`
        // makes `order` an exact allowlist and fails the request otherwise.
        allow_fallbacks: Some(false),
    }),
)?;
```

The constructor applies `OpenRouterRouting::normalized` before storing the
value, so slugs are trimmed and a preference that names nothing, blanks a slug,
or repeats one fails construction rather than reaching a request body.
Config-driven use goes through `[providers.openrouter.routing]` in
`halter-config`, which applies the same rules while resolving the config.

---

## Responses request options

`ResponsesOptions` carries the Responses-request settings that
`OpenAiProvider::new_with_headers_and_resilience`,
`OpenAiProvider::new_with_oauth_headers_and_resilience`, and
`OpenRouterProvider::new_with_headers_and_resilience` take; the shorter
constructors use `ResponsesOptions::default()`.

- `strict_tools` (default `false`) is sent as `strict` on every function tool.
  It is always sent, because the Responses API treats an omitted `strict` as
  `true`. `true` makes the upstream enforce each schema, which requires every
  object to list all of its properties in `required` (optional ones become
  nullable) and to set `"additionalProperties": false`. Halter does not rewrite
  schemas: one that does not qualify fails the request with the upstream's
  invalid-request error, which is not retried. Halter's built-in tools have
  optional properties and do not qualify.
- `include_encrypted_reasoning` (default `true`) adds
  `include: ["reasoning.encrypted_content"]` to requests for models with a
  reasoning effort.

Config-driven use goes through the same keys in `[providers.openai]` and
`[providers.openrouter]`.

For an OpenAI-compatible Responses server, pass a JSON object to
`OpenAiProvider::with_extra_body` after construction:

```rust
let provider = OpenAiProvider::new(api_key, base_url)?
    .with_extra_body(
        [("thinking_budget".into(), 2048.into())]
            .into_iter()
            .collect(),
    )?;
```

This adds a vendor-specific token budget to streamed requests. Each call
replaces the previous extension map. Halter rejects overrides of the
model, input, tools, streaming, output limit, reasoning and conversation
state, including `context_management` and `truncation`. An explicit temperature
conflicts with the same field in the map. Dedicated compaction requests use
their own schema and receive no extra fields.

### Reasoning replay

The Responses stream decoder stores each `reasoning` output item, serialized
whole, as the signature of the thinking block it produces. Request encoding
sends those items back as input items, so a stateless request (`store: false`)
still carries the model's earlier reasoning, as pi and rig do:

```json
{"type":"reasoning","id":"rs_…","summary":[],"content":[],"encrypted_content":"…"}
{"type":"reasoning","id":"rs_…","summary":[{"type":"summary_text","text":"…"}],"status":"completed"}
```

The first shape is an OpenAI model's, the second GLM's on Fireworks. For each
history assistant message the input holds its reasoning items in part order,
then its text message, then its function calls. An item is replayed only when:

- the message's `replay_meta` names the request's provider and upstream model
  (`wire_model`, not the configured alias), since another model's encrypted
  content is rejected;
- on OpenAI with `store: false`, the item carries `encrypted_content`: OpenAI
  stores no item to resolve an id-only reference against. OpenRouter, which is
  stateless and reads the item's own content, and stored OpenAI requests
  replay id-only items too;
- the message also has text or a tool call, since the API rejects a reasoning
  item without the item that followed it;
- the signature parses as a `reasoning` item. Anthropic signatures and the bare
  `encrypted_content` strings older halter versions stored are skipped.

The encoding depends only on the stored message and the request model, so a
request's input stays a byte prefix of the next request's. A
`previous_response_id` request sends no reasoning items, because the chained
response already holds them, and compaction input omits them.

Anthropic requests replay a thinking block, with its signature if it has one,
only when the message's `replay_meta` names the request's provider. Blocks
from another provider (a Responses reasoning item, or unsigned reasoning) are
dropped and that turn's text and tool calls kept. The model is not compared:
the API itself drops blocks from another Claude model. Empty user text parts
are dropped as well, since the API rejects an empty text block.

---

## Fake provider

`FakeProvider` is for tests and local verification.

Characteristics:

- deterministic/test-oriented behavior
- supports compaction
- removes dependency on external API credentials or network availability

This is useful for:

- runtime integration tests
- hook tests
- transcript/persistence tests
- CI environments where you want full control

---

## Unsupported provider

`UnsupportedProvider::new(kind)` is a deliberate stub used when a provider kind is recognized logically, but the transport is not wired into the current build.

It returns a provider error stating the transport is not wired in this build.

This is better than silently pretending support exists.

---

## Capability differences matter

A technically correct provider integration requires capability-aware code.

### Streaming

OpenAI, OpenRouter, Anthropic, and Fake stream canonical halter chunks.

### Compaction

Do not assume every provider supports compaction.

- OpenAI: yes
- OpenRouter: yes, provider-selected inline window
- Anthropic: yes, provider-selected inline window
- Fake: yes

### Tool-call replay rules

Providers may have different tool-call ID expectations. The `tool_call_id_policy` capability exists for a reason.

### Assistant content constraints

Some providers require non-empty assistant content. The runtime and protocol layers normalize accordingly.

### System messages and the prompt cache

Every codec keeps appends cache-friendly: adding a message to the history
never changes the encoded tools, system prompt, or earlier messages. System
messages before the first other message join the system prompt. A later one
(a hook's message, a compaction reminder, a resume notice) is encoded in
place:

| API | Later system message |
| --- | --- |
| Responses | `developer` input item, also when chaining with `previous_response_id` |
| Chat Completions | `system` message |
| Anthropic Messages | user turn, text wrapped in `<system-reminder>` tags |

One appended inside a tool batch (by a `PreToolUse` or `PostToolUse` hook)
moves to just after the batch's results, since no API accepts other content
between tool calls and their results. Empty system messages are dropped. The
property test in `src/prefix_stability_tests.rs` checks this for every
codec; a new codec should join it.

---

## Realistic assembly example

If you were assembling a registry yourself:

```rust
use std::sync::Arc;
use halter_providers::{
    ApiKind, ConfiguredProvider, ModelDefinition, ModelRegistry, OpenAiProvider, ProviderKind,
};

fn build_registry() -> anyhow::Result<ModelRegistry> {
    let mut registry = ModelRegistry::new();

    registry.register_provider(
        "openai".into(),
        Arc::new(OpenAiProvider::new(
            std::env::var("OPENAI_API_KEY")?,
            "https://api.openai.com",
        )?),
    )?;

    registry.set_default_model(ModelDefinition {
        name: "default".into(),
        provider: ConfiguredProvider::OpenAi,
        provider_name: "openai".into(),
        provider_kind: ProviderKind::OpenAi,
        api_kind: ApiKind::Responses,
        model: "gpt-5".into(),
        reasoning: Some("high".into()),
        max_input_tokens: None,
        max_output_tokens: None,
        tokens_per_minute: Some(500_000),
    });

    Ok(registry)
}
```

In practice, the `halter` crate builds this from `HarnessConfig`, but this shows the conceptual layering.

---

## Implementing a new provider

If you want to add a provider backend, the rough checklist is:

1. implement `Provider`
2. define correct `ProviderCapabilities`
3. translate halter requests to your provider's API
4. translate provider responses/chunks back into canonical protocol chunks
5. handle cancellation correctly
6. decide whether compaction is supported
7. add tests for streaming, tool calls, failures, and replay behavior
8. add the codec to the prefix-stability property test

### Design advice

- Normalize provider-native weirdness inside the provider crate, not in the runtime.
- Be conservative and accurate with capabilities.
- If a feature is not implemented, advertise that honestly rather than approximating.
- Add a fake or fixture-driven test path before hitting the real API repeatedly.

---

## Error handling

Provider code is where many time-sensitive or network-sensitive failures surface.

Typical classes of failure:

- authentication errors
- invalid base URLs
- rate limiting
- request timeouts
- unsupported provider features
- schema mismatches during chunk translation
- replay normalization issues

If a provider doesn't support compaction and the runtime asks anyway, you will see an error like:

> `failed to compact session: provider does not support compaction`

That is expected, not necessarily a bug.

---

## Operational guidance for CLI users

Even if you never import this crate directly, you should choose providers intentionally.

### Choose OpenAI when you want

- straightforward default behavior
- streaming-friendly usage
- provider-backed compaction support

### Choose OpenRouter when you want

- alternative model routing
- Responses-style integration
- broad upstream model access

But remember: compaction is inline/lossy rather than dedicated endpoint backed,
so OpenRouter selects a narrower compaction window.

### Choose Anthropic when you want

- Anthropic-native backend behavior
- Messages API streaming
- prompt caching and interleaved thinking

But remember:

- compaction is inline/lossy rather than dedicated endpoint backed
- Anthropic selects a narrower compaction window
- some additional replay and content-normalization constraints

---

## Testing recommendations

When building on this crate:

- use `FakeProvider` for runtime contract tests
- run one small set of smoke tests against real providers
- verify capability-sensitive branches explicitly
- test replay and tool-call stability if your workload uses tools heavily

A common mistake is to test only "assistant text comes back" and ignore:

- chunk ordering
- tool call IDs
- cancellation
- compaction support
- provider-specific content constraints

---

## Related docs

- `../halter-config/README.md` — provider selection and credential resolution
- `../halter-runtime/README.md` — where providers are used in sessions
- `../halter-protocol/README.md` — canonical request/chunk/event types
- `../halter/README.md` — top-level harness assembly from config
