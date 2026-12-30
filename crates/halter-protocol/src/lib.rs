//! Shared wire types and runtime contracts for the halter workspace.
//!
//! This crate contains the serializable protocol structs that the runtime,
//! providers, hooks, tools, and session stores exchange. It intentionally
//! stays dependency-light and mostly data-oriented so higher-level crates can
//! agree on event, message, provider, and resource shapes without depending on
//! each other.
// pattern: Functional Core

use std::borrow::Cow;
use std::collections::BTreeSet;
use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use bytes::Bytes;
use chrono::{DateTime, Utc};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::ser::SerializeStruct;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use thiserror::Error;
use uuid::Uuid;

pub mod fold;
pub mod token_ledger;

pub use token_ledger::{
    CharHeuristicEstimator, TokenEstimator, TokenLedger, estimate_compacted_prefix_tokens,
    estimate_json_tokens, estimate_message_tokens, estimate_messages_tokens,
    estimate_request_tokens, estimate_segment_tokens, estimate_text_tokens,
    estimate_tool_spec_tokens, stable_json,
};

/// Shared string payloads stay as `String` for now; this is the swap point for any future `Arc<str>` migration.
pub type SharedStr = String;

/// MIME/media type label used for binary message parts.
pub type MediaType = String;
/// Provider-issued signature attached to replayable reasoning blocks.
pub type ReplaySignature = String;
/// Stable hash of prompt, resource, file-view, or context content.
pub type ContentHash = String;
/// UTC timestamp used throughout session and event records.
pub type Timestamp = DateTime<Utc>;

macro_rules! id_type {
    ($name:ident) => {
        #[derive(
            Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
        )]
        #[doc = concat!("Opaque identifier for a protocol `", stringify!($name), "`.")]
        pub struct $name(pub String);

        impl $name {
            /// Generate a new random identifier.
            #[must_use]
            pub fn new() -> Self {
                Self(Uuid::new_v4().to_string())
            }
        }

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }
    };
}

macro_rules! string_wrapper {
    ($name:ident) => {
        #[derive(
            Debug,
            Clone,
            PartialEq,
            Eq,
            PartialOrd,
            Ord,
            Hash,
            Default,
            Serialize,
            Deserialize,
            JsonSchema,
        )]
        #[doc = concat!("String newtype for a protocol `", stringify!($name), "`.")]
        pub struct $name(pub String);

        impl fmt::Display for $name {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str(&self.0)
            }
        }

        impl From<&str> for $name {
            fn from(value: &str) -> Self {
                Self(value.to_owned())
            }
        }

        impl From<String> for $name {
            fn from(value: String) -> Self {
                Self(value)
            }
        }
    };
}

id_type!(MessageId);
id_type!(BlockId);
id_type!(ToolCallId);
id_type!(PromptId);
id_type!(PromptSegmentId);
id_type!(SessionId);
id_type!(TurnId);
id_type!(SkillId);
id_type!(PluginId);
id_type!(AgentId);

string_wrapper!(Revision);
string_wrapper!(ModelId);
string_wrapper!(ToolName);
string_wrapper!(ToolAlias);
string_wrapper!(SkillName);
string_wrapper!(AgentName);
string_wrapper!(ProviderName);

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, JsonSchema,
)]
#[serde(rename_all = "snake_case")]
/// Logical model slot selected by a turn or subagent request.
pub enum ModelRole {
    /// General model used for normal turn execution.
    Default,
    /// Planning model.
    Plan,
    /// Model used by spawned subagents.
    Subagent,
    /// Cheaper or faster model for small supporting tasks.
    Small,
}

impl ModelRole {
    /// Role used when no role-specific override is requested.
    #[must_use]
    pub const fn default_role() -> Self {
        Self::Default
    }

    /// Planning role.
    #[must_use]
    pub const fn plan() -> Self {
        Self::Plan
    }

    /// Subagent role.
    #[must_use]
    pub const fn subagent() -> Self {
        Self::Subagent
    }

    /// Small-task role.
    #[must_use]
    pub const fn small() -> Self {
        Self::Small
    }

    /// Stable config and wire-format spelling for the role.
    #[must_use]
    pub const fn as_str(&self) -> &'static str {
        match self {
            Self::Default => "default",
            Self::Plan => "plan",
            Self::Subagent => "subagent",
            Self::Small => "small",
        }
    }
}

impl Default for ModelRole {
    fn default() -> Self {
        Self::default_role()
    }
}

impl std::str::FromStr for ModelRole {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "default" => Ok(Self::Default),
            "plan" => Ok(Self::Plan),
            "subagent" => Ok(Self::Subagent),
            "small" => Ok(Self::Small),
            other => Err(format!(
                "unknown ModelRole '{other}'; expected one of: default, plan, subagent, small"
            )),
        }
    }
}

impl fmt::Display for ModelRole {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    PartialOrd,
    Ord,
    Hash,
    Serialize,
    Deserialize,
    JsonSchema,
)]
#[serde(rename_all = "snake_case")]
/// Controls whether child subagent events are forwarded into the parent stream.
pub enum SubagentEventForwarding {
    /// Keep subagent events in the subagent session only.
    #[default]
    Off,
    /// Forward subagent events into the parent session event stream.
    All,
}

impl SubagentEventForwarding {
    /// Whether forwarding is active.
    #[must_use]
    pub const fn is_enabled(self) -> bool {
        matches!(self, Self::All)
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Hash)]
#[serde(rename_all = "snake_case")]
/// Provider family used for capability selection and registry lookup.
pub enum ProviderKind {
    /// Anthropic Messages API.
    Anthropic,
    /// OpenAI APIs.
    OpenAi,
    /// OpenRouter passthrough APIs.
    OpenRouter,
    /// Google Gemini GenerateContent API.
    Google,
    /// Deterministic local test provider.
    Fake,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Wire API shape a resolved model expects its provider to use.
pub enum ApiKind {
    /// Anthropic `/v1/messages`.
    AnthropicMessages,
    /// OpenAI-compatible Responses API.
    OpenAiResponses,
    /// OpenAI-compatible Chat Completions API.
    OpenAiChat,
    /// Google Gemini `generateContent` / `streamGenerateContent` API.
    GoogleGenerateContent,
    /// Local fake provider.
    Fake,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Preference for which upstream provider OpenRouter routes a request to.
///
/// OpenRouter serves most models from several upstream providers and picks one
/// per request. This type is the `provider` object of an OpenRouter request
/// body verbatim: its serde form *is* the wire form, so the same value
/// configures a provider and is sent on every request it makes.
pub struct OpenRouterRouting {
    /// Upstream provider slugs to try, most preferred first (for example
    /// `"anthropic"`, `"openai"`, `"google-vertex"`). Slugs are OpenRouter's,
    /// not Halter's provider names.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub order: Vec<String>,
    /// Whether OpenRouter may fall back to an upstream provider outside
    /// [`Self::order`]. `None` defers to OpenRouter's own default (`true`);
    /// `Some(false)` makes [`Self::order`] an exact allowlist and fails the
    /// request when none of its providers can serve the model.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_fallbacks: Option<bool>,
}

impl OpenRouterRouting {
    /// Trim the slugs and reject the preferences that would silently do
    /// nothing or name an upstream OpenRouter cannot match.
    ///
    /// This is the single door for the routing invariant: `halter-config`
    /// applies it while resolving `[providers.openrouter.routing]` and
    /// `OpenRouterProvider`'s constructors apply it to values supplied
    /// directly, so nothing unchecked reaches a request body.
    pub fn normalized(&self) -> Result<Self, InvalidOpenRouterRouting> {
        let mut order = Vec::with_capacity(self.order.len());
        for slug in &self.order {
            let slug = slug.trim();
            if slug.is_empty() {
                return Err(InvalidOpenRouterRouting::EmptySlug);
            }
            if order.iter().any(|seen: &String| seen == slug) {
                return Err(InvalidOpenRouterRouting::DuplicateSlug(slug.to_owned()));
            }
            order.push(slug.to_owned());
        }

        // `allow_fallbacks` alone cannot express a preference: `true` is
        // already OpenRouter's default and `false` would permit nothing. So
        // the whole invariant reduces to a non-empty order of distinct slugs.
        if order.is_empty() {
            return Err(InvalidOpenRouterRouting::EmptyOrder);
        }
        Ok(Self {
            order,
            allow_fallbacks: self.allow_fallbacks,
        })
    }
}

/// Why an [`OpenRouterRouting`] preference cannot be used.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum InvalidOpenRouterRouting {
    /// Routing to nothing is not a preference; omit it instead.
    #[error("order must name at least one upstream provider")]
    EmptyOrder,
    /// A blank slug matches no upstream provider.
    #[error("order entries must not be empty")]
    EmptySlug,
    /// A repeated slug states the same preference twice.
    #[error("order lists '{0}' more than once")]
    DuplicateSlug(String),
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Provider reasoning budget requested for a model.
pub enum ReasoningEffort {
    /// Disable reasoning when the provider exposes an explicit off value.
    None,
    /// Smallest non-zero reasoning budget exposed by some providers.
    Minimal,
    /// Low reasoning budget.
    Low,
    /// Medium reasoning budget.
    Medium,
    /// High reasoning budget.
    High,
    /// Extra-high reasoning budget, for providers that expose it.
    Xhigh,
    /// Provider-defined maximum reasoning budget beyond extra-high.
    Max,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// How a FullTurn model-judge panelist's sub-session is sandboxed while it runs
/// a complete agentic turn. Only meaningful for FullTurn judges; OneShot
/// panelists never execute tools.
pub enum PanelIsolation {
    /// Panelists share the parent working directory but get a tool set with
    /// every mutating tool (write/edit/shell/process/task) filtered out. They
    /// can read, search, and reason but cannot change the workspace. Safe under
    /// concurrency; the default.
    #[default]
    ReadOnly,
    /// Panelists share the parent working directory with the parent's full tool
    /// set. Maximum fidelity, but concurrent panelists can clobber each other's
    /// writes — the caller owns that risk.
    SharedFull,
    /// Each panelist runs in its own git worktree with the full tool set, so it
    /// can mutate freely without colliding. Requires a git repository; falls
    /// back to [`PanelIsolation::SharedFull`] (with a warning) otherwise.
    Worktree,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Token accounting reported by providers and accumulated by sessions.
pub struct Usage {
    /// Total input tokens for the request, **including** tokens served from
    /// or written to the prompt cache. Provider codecs normalize to this
    /// convention: OpenAI already reports the total, while Anthropic reports
    /// cache traffic separately and its decoder folds it in.
    pub input_tokens: u64,
    pub output_tokens: u64,
    /// Portion of `input_tokens` written to the prompt cache. A breakdown of
    /// `input_tokens`, not an addition to it.
    pub cache_creation_input_tokens: u64,
    /// Portion of `input_tokens` served from the prompt cache. A breakdown of
    /// `input_tokens`, not an addition to it.
    pub cache_read_input_tokens: u64,
}

impl Usage {
    /// Total tokens the model had in context when it produced this response:
    /// everything it read plus everything it wrote. This is the size the
    /// *next* request's input starts from, which is what context budgeting
    /// needs — as opposed to the per-request cost, which is what the
    /// individual fields report.
    #[must_use]
    pub const fn context_tokens(&self) -> u64 {
        self.input_tokens.saturating_add(self.output_tokens)
    }

    /// Accumulate `delta` into `self`, saturating at `u64::MAX` so lifetime
    /// counters can never overflow. Both the session runtime and the event
    /// fold ([`fold::apply_event`]) use this, keeping the persisted
    /// accumulator and the log-derived view arithmetically identical.
    pub fn saturating_accumulate(&mut self, delta: &Usage) {
        self.input_tokens = self.input_tokens.saturating_add(delta.input_tokens);
        self.output_tokens = self.output_tokens.saturating_add(delta.output_tokens);
        self.cache_creation_input_tokens = self
            .cache_creation_input_tokens
            .saturating_add(delta.cache_creation_input_tokens);
        self.cache_read_input_tokens = self
            .cache_read_input_tokens
            .saturating_add(delta.cache_read_input_tokens);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Why an assistant message ended.
pub enum StopReason {
    /// The model completed the turn normally.
    EndTurn,
    /// The model requested tool execution.
    ToolUse,
    /// The turn was interrupted before natural completion.
    Interrupted,
    /// The provider stopped after reaching the output-token limit.
    MaxTokens,
    /// The provider or runtime reported an error.
    Error,
    /// The provider's safety or policy layer declined to continue. Any
    /// partial output in the message is incomplete and must not be acted on.
    Refusal(Refusal),
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Details of a provider refusal, as far as the provider reports them.
pub struct Refusal {
    /// Provider-defined category, passed through verbatim (Anthropic
    /// `stop_details.category`, OpenAI `content_filter` or a policy error
    /// code, a Gemini finish reason such as `SAFETY`). Open-ended: unknown
    /// categories are preserved, not mapped.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub category: Option<String>,
    /// Human-readable explanation or refusal text from the provider.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub explanation: Option<String>,
}

/// A refusal is also an error value, so it can travel through `anyhow` and be
/// recovered with `downcast_ref::<Refusal>()`.
impl std::error::Error for Refusal {}

impl fmt::Display for Refusal {
    /// `provider refused the request (category: cyber): <explanation>`, with
    /// either clause omitted when the provider did not report it.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("provider refused the request")?;
        if let Some(category) = &self.category {
            write!(f, " (category: {category})")?;
        }
        match &self.explanation {
            Some(explanation) => write!(f, ": {explanation}"),
            None => Ok(()),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Provider metadata preserved on assistant messages for replay and diagnostics.
pub struct ReplayMeta {
    pub provider_name: Option<ProviderName>,
    /// The configured model alias ([`ResolvedModel::id`]). Repointing the
    /// alias at another upstream model keeps this value, so replay checks
    /// compare `wire_model` instead.
    pub model: Option<ModelId>,
    /// The model id sent upstream ([`ResolvedModel::model`]) on the request
    /// that produced the message. Absent on messages recorded before halter
    /// stored it, which therefore never replay model-bound reasoning.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wire_model: Option<String>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// Severity for non-fatal hook loading problems.
pub enum HookWarningSeverity {
    /// Warning that does not block resource compilation.
    #[default]
    Warning,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Warning emitted while loading plugin hook files.
pub struct HookWarning {
    pub severity: HookWarningSeverity,
    pub category: SharedStr,
    pub plugin_id: Option<PluginId>,
    pub plugin_name: Option<SharedStr>,
    pub source_path: Option<PathBuf>,
    pub message: SharedStr,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// System instruction message carried in the transcript.
///
/// Where it reaches the model depends on its position. System messages
/// before the first other message are the session's leading system content
/// and join the provider's system prompt. Any later one (a hook's message, a
/// compaction reminder, a resume notice) is encoded where it sits: a
/// `developer` item on the Responses API, a `system` message on Chat
/// Completions, and a user turn wrapped in `<system-reminder>` tags on
/// Anthropic Messages, which has no system role in its message list. One
/// appended inside a tool batch moves to just after the batch's results.
/// Appending a system message therefore never rewrites the cached prefix.
pub struct SystemMessage {
    pub id: MessageId,
    pub created_at: Timestamp,
    pub text: SharedStr,
}

/// Id prefix of every user-role message [`UserMessage::harness`] builds.
const HARNESS_MESSAGE_ID_PREFIX: &str = "harness-";

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// User message, including text and optional media parts.
pub struct UserMessage {
    pub id: MessageId,
    pub created_at: Timestamp,
    pub parts: Vec<UserPart>,
}

impl UserMessage {
    /// Build a text-only user message with a fresh id and current timestamp.
    #[must_use]
    pub fn text(text: impl Into<String>) -> Self {
        Self {
            id: MessageId::new(),
            created_at: Utc::now(),
            parts: vec![UserPart::Text { text: text.into() }],
        }
    }

    /// Build a text-only user-role message that the harness wrote itself,
    /// such as a notice, a reminder, or a hook's continuation, rather than a
    /// request from the user. The mark lives in the id, so it survives the
    /// event log and replay without a new field; see
    /// [`is_harness`](Self::is_harness).
    #[must_use]
    pub fn harness(text: impl Into<String>) -> Self {
        Self {
            id: MessageId(format!("{HARNESS_MESSAGE_ID_PREFIX}{}", Uuid::new_v4())),
            ..Self::text(text)
        }
    }

    /// Whether the harness wrote this message ([`harness`](Self::harness)),
    /// so it is not a user request.
    #[must_use]
    pub fn is_harness(&self) -> bool {
        self.id.0.starts_with(HARNESS_MESSAGE_ID_PREFIX)
    }

    /// Concatenate text parts with newlines, ignoring image and document parts.
    #[must_use]
    pub fn plain_text(&self) -> String {
        self.parts
            .iter()
            .filter_map(|part| match part {
                UserPart::Text { text } => Some(text.as_str()),
                UserPart::Image { .. } | UserPart::Document { .. } => None,
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Part of a user message.
pub enum UserPart {
    /// Plain text input.
    Text { text: SharedStr },
    /// Binary image payload plus media type.
    Image {
        media_type: MediaType,
        #[schemars(with = "Vec<u8>")]
        data: Bytes,
    },
    /// Binary document payload plus media type.
    Document {
        media_type: MediaType,
        #[schemars(with = "Vec<u8>")]
        data: Bytes,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Assistant message assembled from provider stream events.
pub struct AssistantMessage {
    pub id: MessageId,
    pub created_at: Timestamp,
    pub parts: Vec<AssistantPart>,
    pub stop_reason: Option<StopReason>,
    pub usage: Option<Usage>,
    pub replay_meta: ReplayMeta,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Part of an assistant message.
pub enum AssistantPart {
    /// Text visible to the user.
    Text { text: SharedStr },
    /// Reasoning or thinking content, optionally replay-signed.
    Thinking(ThinkingBlock),
    /// Tool invocation requested by the model.
    ToolCall(ToolCall),
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Provider thinking block with optional replay signature.
///
/// The signature is opaque provider replay state. Anthropic stores its
/// thinking signature and replays the block only to the same provider. The
/// Responses providers (OpenAI, OpenRouter) store the whole `reasoning` output
/// item as JSON (`id`, `summary`, and, when present, `encrypted_content`,
/// `content` and `status`) and send it back as an input item on later requests
/// to the same provider and upstream model ([`ReplayMeta::wire_model`]).
pub struct ThinkingBlock {
    pub text: SharedStr,
    pub signature: Option<ReplaySignature>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Tool invocation requested by an assistant message.
pub struct ToolCall {
    pub id: ToolCallId,
    pub name: ToolName,
    /// The model's arguments. Arguments that were not valid JSON are kept as
    /// a JSON string of the text received; the runtime answers such a call
    /// with an error and does not run the tool.
    pub arguments: Value,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Result message that answers a prior [`ToolCall`].
pub struct ToolResultMessage {
    pub id: MessageId,
    pub call_id: ToolCallId,
    pub content: ToolResult,
    pub error: Option<ToolError>,
    pub created_at: Timestamp,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "role", rename_all = "snake_case")]
/// A transcript item visible to providers and session stores.
pub enum Message {
    /// System instructions. See [`SystemMessage`] for where providers put them.
    System(SystemMessage),
    /// User input.
    User(UserMessage),
    /// Assistant output.
    Assistant(AssistantMessage),
    /// Tool result.
    Tool(ToolResultMessage),
}

impl Message {
    /// Build a text-only user message with a fresh id and current timestamp.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self::User(UserMessage::text(text))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Incremental provider output event.
pub enum StreamEvent {
    /// Start of an assistant message.
    MessageStart { id: MessageId },
    /// Start of a text block.
    TextStart { id: BlockId },
    /// Text block delta.
    TextDelta { id: BlockId, delta: SharedStr },
    /// End of a text block.
    TextEnd { id: BlockId },
    /// Start of a thinking block.
    ThinkingStart { id: BlockId },
    /// Thinking block delta.
    ThinkingDelta { id: BlockId, delta: SharedStr },
    /// End of a thinking block.
    ThinkingEnd {
        id: BlockId,
        signature: Option<ReplaySignature>,
    },
    /// Start of a tool call block.
    ToolCallStart {
        id: BlockId,
        tool_call_id: ToolCallId,
        name: ToolName,
    },
    /// Tool arguments delta, usually a JSON fragment.
    ToolArgsDelta { id: BlockId, delta: SharedStr },
    /// End of a tool call block.
    ToolCallEnd { id: BlockId },
    /// Provider token usage update.
    UsageUpdate { usage: Usage },
    /// End of an assistant message.
    MessageEnd {
        id: MessageId,
        stop_reason: StopReason,
        /// The provider's response ID, used for `previous_response_id` chaining.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        response_id: Option<String>,
    },
    /// Non-fatal warning surfaced by the provider adapter.
    ProviderWarning { message: SharedStr },
    /// Out-of-band annotations the provider attaches to the response —
    /// currently the OpenAI Responses `response.metadata` event, whose payload
    /// carries moderation scores and verification recommendations. Held as
    /// verbatim JSON text because nothing in the runtime interprets it;
    /// consumers that care parse it themselves.
    ProviderMetadata { metadata: SharedStr },
    /// Provider error surfaced through the stream.
    Error { error: ProviderError },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// User-submitted work unit for a session.
pub struct Turn {
    pub id: TurnId,
    pub user_message: UserMessage,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_model: Option<ModelId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subagent_model: Option<ModelId>,
}

impl Turn {
    /// Build a turn from a text-only user message.
    #[must_use]
    pub fn user(text: impl Into<String>) -> Self {
        Self {
            id: TurnId::new(),
            user_message: UserMessage::text(text),
            default_model: None,
            subagent_model: None,
        }
    }

    /// Override the default model for this turn.
    #[must_use]
    pub fn with_default_model(mut self, model: impl Into<ModelId>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Override the subagent model for subagents spawned during this turn.
    #[must_use]
    pub fn with_subagent_model(mut self, model: impl Into<ModelId>) -> Self {
        self.subagent_model = Some(model.into());
        self
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Runtime state of a spawned subagent.
pub enum SubagentState {
    /// The subagent is still executing.
    Running,
    /// The subagent finished successfully.
    Completed,
    /// The subagent failed.
    Failed,
    /// The subagent was cancelled.
    Cancelled,
    /// The subagent was closed by the parent.
    Closed,
}

impl SubagentState {
    /// Whether the state cannot transition back to running.
    #[must_use]
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            Self::Completed | Self::Failed | Self::Cancelled | Self::Closed
        )
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request payload for the `spawn_subagent` tool.
pub struct SpawnSubagentRequest {
    pub message: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_type: Option<AgentName>,
    #[serde(default)]
    pub fork_context: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<ModelId>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request payload for sending additional input to a subagent.
pub struct SendSubagentInputRequest {
    pub target: AgentId,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request payload for waiting on one or more subagents.
pub struct WaitSubagentRequest {
    pub targets: Vec<AgentId>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request payload for closing a subagent.
pub struct CloseSubagentRequest {
    pub target: AgentId,
    /// Bound the caller's wait for cancellation and cleanup. Omit to wait
    /// without a deadline. Expiry requests forced cleanup; settlement may
    /// continue after the timeout error.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub timeout_ms: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// A parent session's durable record of one subagent.
pub struct SubagentRecord {
    pub status: SubagentStatus,
    /// Turn counter that fences stale writes: every turn start and close
    /// increments it, and the fold ignores a record older than the one held.
    pub generation: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Snapshot of a subagent's visible state.
pub struct SubagentStatus {
    pub agent_id: AgentId,
    pub session_id: SessionId,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_type: Option<AgentName>,
    pub task: String,
    pub state: SubagentState,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_message: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
}

impl SubagentStatus {
    /// Whether the subagent is no longer running.
    #[must_use]
    pub fn is_terminal(&self) -> bool {
        self.state.is_terminal()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Response from a subagent wait operation.
///
/// `status` is populated when one requested subagent reaches a terminal state.
/// `target_statuses` is populated on timeout with the current state of every
/// requested target.
pub struct WaitSubagentResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub status: Option<SubagentStatus>,
    pub timed_out: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_statuses: Vec<SubagentStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Response returned after closing a subagent.
pub struct CloseSubagentResponse {
    pub previous_status: SubagentStatus,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Minimal subagent spec used by session commands.
pub struct SubagentSpecWire {
    pub role: Option<ModelRole>,
    pub task: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Command accepted by a session control plane.
pub enum SessionCommand {
    /// Submit a new turn.
    SubmitTurn { turn: Turn },
    /// Interrupt the active turn.
    InterruptTurn,
    /// Switch the active model role.
    SetModelRole { role: ModelRole },
    /// Switch to a concrete model id.
    SetModel { model: ModelId },
    /// Spawn a subagent.
    SpawnSubagent { spec: SubagentSpecWire },
    /// Reload resources before continuing.
    ReloadResources,
    /// Shut down the session.
    Shutdown,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Delivery semantics for committed session events.
pub enum Delivery {
    /// Must be persisted and delivered in order.
    Lossless,
    /// May be dropped under pressure.
    BestEffort,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Text delta emitted into the public session event stream.
pub struct DeltaItem {
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Completed tool execution paired with the original call.
pub struct ToolExecutionOutcome {
    pub call: ToolCall,
    pub result: Result<ToolResult, ToolError>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Backend used to execute a configured hook handler.
pub enum HookHandlerType {
    Command,
    Http,
    Prompt,
    Agent,
    Callback,
    Function,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Lifecycle state of one hook run.
pub enum HookRunStatus {
    Running,
    Completed,
    Failed,
    Blocked,
    Stopped,
    Cancelled,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Category assigned to a hook output entry.
pub enum HookOutputKind {
    Warning,
    Stop,
    Feedback,
    Context,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Human-readable hook output shown on a run summary.
pub struct HookOutputEntry {
    pub kind: HookOutputKind,
    pub text: String,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Source reason passed to session-start hooks.
pub enum HookSessionStartSource {
    Startup,
    Resume,
    Clear,
    /// The turn after a compaction rewrote the context, automatic or manual.
    Compact,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Public record of one hook handler execution.
pub struct HookRunSummary {
    pub run_id: String,
    pub event_name: String,
    pub handler_type: HookHandlerType,
    pub plugin_id: PluginId,
    pub plugin_root: PathBuf,
    pub status: HookRunStatus,
    pub status_message: Option<String>,
    pub started_at: Timestamp,
    pub completed_at: Option<Timestamp>,
    pub duration_ms: Option<u64>,
    pub entries: Vec<HookOutputEntry>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// State-complete effects of a compaction pass, carried on
/// [`SessionEventPayload::ContextCompacted`] so the committed event log alone
/// can reproduce the post-compaction context (see [`fold::apply_event`]).
/// Absent on events recorded before this field existed and on "nothing to
/// compact" marker events, where the fold treats the event as a no-op.
pub struct CompactionEventEffects {
    /// Message window that replaces [`SessionState::messages`].
    pub messages: Vec<Message>,
    /// Provider-native compacted items that replace
    /// [`SessionState::compacted_prefix`].
    pub compacted_prefix: Vec<Value>,
    /// Provider-native compaction usage not represented by an assistant
    /// `MessageItem` event.
    #[serde(default)]
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// State-complete record of a transcript window put back after a compaction
/// pass appended to it and then failed or found nothing to do. Carried on
/// [`SessionEventPayload::ContextRestored`]. The pass's own messages, tool
/// runs, and usage stay in the log exactly as they happened; this is the
/// transition that ends the pass.
pub struct RestoredContext {
    /// Message window that replaces [`SessionState::messages`].
    pub messages: Vec<Message>,
    /// Provider-native items that replace [`SessionState::compacted_prefix`].
    pub compacted_prefix: Vec<Value>,
    /// The ledger as it stood before the pass, which is exactly what the
    /// restored window is.
    pub token_ledger: TokenLedger,
}

/// Version of the session log encoding this build writes. Persistent stores
/// stamp it on each session and refuse to commit to a session stamped newer,
/// so an older build never appends to a log it cannot fully read. Bump it
/// once per release that adds an event kind or field an older fold would
/// misread.
pub const SESSION_LOG_FORMAT: u32 = 2;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// Current foreground activity of a live session driver. Not persisted.
pub enum SessionStatus {
    /// The driver is open and no foreground execution is active. Input may
    /// remain queued and background processes may still be running.
    #[default]
    Idle,
    /// The driver is executing accepted input or compacting the conversation.
    Running,
    /// The driver has stopped and its handles are closed.
    Closed,
}

/// Why accepted input is still queued rather than executing.
/// Deferral preserves the input and permits a later explicit retry.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum InputDeferredReason {
    Interrupted,
    /// This input's attempt failed before delivery. Resubmit the same ID to
    /// retry it; unrelated new input does not retry the failing entry, even
    /// when `retryable` is true. That flag classifies the failure and never
    /// schedules an automatic retry.
    ExecutionFailed {
        error: String,
        retryable: bool,
    },
    /// Earlier execution failed before this input was attempted. A later
    /// submission starts execution and makes these inputs eligible for delivery
    /// alongside the newly submitted message.
    ExecutionStopped,
    Shutdown,
    Resumed,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Event payload emitted by the session runtime.
pub enum SessionEventPayload {
    SessionStarted,
    /// The session was resumed from the store. Emitted so state-changing
    /// resume commits always advance the event log (head-sequence
    /// concurrency control relies on every mutation appending an event).
    SessionResumed,
    /// Input durably accepted into the session inbox. It enters the
    /// provider-facing transcript only when delivered as a `MessageItem`.
    /// Explicit retry of a queued ID emits another acceptance boundary with
    /// its original contents; replay adds that ID to the inbox at most once.
    InputAccepted {
        message: UserMessage,
    },
    /// Accepted input removed from the inbox without transcript delivery.
    InputRejected {
        message_id: MessageId,
        reason: String,
    },
    /// Accepted input entered the conversation history. Committed alongside
    /// its user `MessageItem`; subsequent work may continue indefinitely.
    InputDelivered {
        message_id: MessageId,
    },
    /// Input remains in the inbox for later execution.
    InputDeferred {
        message_id: MessageId,
        reason: InputDeferredReason,
    },
    /// Legacy durable events remain readable. Live activity uses status
    /// watches; a stream-local `Closed` event ends a clean session stream.
    /// That notification has sequence zero and is not written to the log.
    SessionStatusChanged {
        status: SessionStatus,
    },
    Warning {
        message: String,
    },
    TurnStarted {
        turn_id: TurnId,
        /// The turn's [`Turn::default_model`] override; `None` runs the
        /// blueprint's default.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        default_model: Option<ModelId>,
        /// The turn's [`Turn::subagent_model`] override.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        subagent_model: Option<ModelId>,
    },
    MessageItem {
        message: Message,
    },
    /// A message logged without entering the transcript, such as a
    /// compaction pass's own exchange with the model. The fold counts an
    /// assistant reply's usage and nothing else.
    MessageRecorded {
        message: Message,
    },
    /// Updates the non-transcript portion of the context projection. Emitted
    /// when prompt segments or tool declarations change, including the first
    /// request after loading a legacy snapshot.
    ContextProjectionUpdated {
        request_tokens: u64,
    },
    /// A compaction pass appended to the transcript and then failed or found
    /// nothing to compact. The window goes back to what it was; everything
    /// the pass did stays in the log.
    ContextRestored {
        reason: String,
        effects: Box<RestoredContext>,
    },
    DeltaItem {
        delta: DeltaItem,
    },
    /// Provider-emitted out-of-band annotations, forwarded verbatim as JSON
    /// text. See [`StreamEvent::ProviderMetadata`].
    ProviderMetadata {
        metadata: SharedStr,
    },
    ToolExecutionStarted {
        call: ToolCall,
    },
    ToolOutput {
        call_id: ToolCallId,
        tool_name: ToolName,
        chunk: SharedStr,
    },
    HookStarted {
        run: HookRunSummary,
    },
    HookCompleted {
        run: HookRunSummary,
    },
    ToolExecutionCompleted {
        outcome: ToolExecutionOutcome,
    },
    ApprovalRequested {
        tool_name: ToolName,
        reason: String,
    },
    ContextCompacted {
        summary: String,
        /// State-complete compaction effects. `None` on legacy events and on
        /// "nothing to compact" markers; `Some` whenever compaction actually
        /// rewrote session state, so the log can reproduce the rewrite.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        effects: Option<Box<CompactionEventEffects>>,
    },
    /// A clean wipe, with a recovery bootstrap and no retained conversation.
    ContextWindowRolledOver {
        summary: String,
        effects: Box<CompactionEventEffects>,
    },
    TurnCompleted {
        turn_id: TurnId,
        usage: Usage,
    },
    TurnFailed {
        turn_id: TurnId,
        error: String,
        /// Whether the failure came from explicit user/runtime cancellation.
        #[serde(default)]
        cancelled: bool,
        /// Whether the underlying provider error advertised itself as
        /// retryable. Defaults to `false` so historical replays without this
        /// field deserialize cleanly.
        #[serde(default)]
        retryable: bool,
        /// Set when the turn ended because the provider refused; the refused
        /// assistant message is logged as `MessageRecorded`, never entered
        /// into the transcript. Absent for every other failure.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        refusal: Option<Refusal>,
    },
    Lagged {
        dropped_events: u64,
    },
    SessionShutdownComplete,
    /// A subagent of this session changed state: a turn started (spawn or
    /// `send_input`), a turn finished, or the agent was closed. Folds into
    /// [`SessionState::subagents`].
    SubagentUpdated {
        record: SubagentRecord,
    },
    /// The compaction strategy's notification `id` was delivered in this
    /// context window; its message follows as a `MessageItem`. Folds into
    /// [`SessionState::compaction_notifications`].
    CompactionNotified {
        id: String,
    },
    /// An event kind this build does not know, written by a newer build.
    /// Read-only paths skip it; the store refuses writes to sessions stamped
    /// with a newer [`SESSION_LOG_FORMAT`], so it never folds into a commit.
    #[serde(other)]
    Unknown,
}

/// An event that has been committed to the session store and therefore has
/// been assigned a monotonic `sequence` by the commit boundary. Construct a
/// `SessionEvent` only via `PendingEvent::into_committed`, `SessionEvent::new_committed`,
/// or deserialization — the `sequence` field is intentionally not publicly
/// settable.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
pub struct SessionEvent {
    pub session_id: SessionId,
    pub(crate) sequence: u64,
    pub delivery: Delivery,
    pub payload: SessionEventPayload,
}

impl SessionEvent {
    /// Construct a committed event with an explicit sequence. This is the
    /// only public constructor that sets the `sequence` field; call sites
    /// outside commit boundaries must use `PendingEvent`.
    #[must_use]
    pub fn new_committed(
        session_id: SessionId,
        sequence: u64,
        delivery: Delivery,
        payload: SessionEventPayload,
    ) -> Self {
        Self {
            session_id,
            sequence,
            delivery,
            payload,
        }
    }

    /// Monotonic sequence assigned by the session store.
    #[must_use]
    pub fn sequence(&self) -> u64 {
        self.sequence
    }
}

/// An event produced during turn execution, before the session store has
/// assigned a sequence. Convert to `SessionEvent` via `into_committed` once
/// the store has allocated a sequence number. Holding `sequence`-less events
/// until commit makes the commit-then-publish invariant type-enforced.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
pub struct PendingEvent {
    pub session_id: SessionId,
    pub delivery: Delivery,
    pub payload: SessionEventPayload,
}

impl PendingEvent {
    /// Build an uncommitted event. The session store assigns its sequence.
    #[must_use]
    pub fn new(session_id: SessionId, delivery: Delivery, payload: SessionEventPayload) -> Self {
        Self {
            session_id,
            delivery,
            payload,
        }
    }

    /// Attach the commit sequence and convert into a committed event.
    #[must_use]
    pub fn into_committed(self, sequence: u64) -> SessionEvent {
        SessionEvent {
            session_id: self.session_id,
            sequence,
            delivery: self.delivery,
            payload: self.payload,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Scheduler hint for how tool calls may be batched.
pub enum ToolConcurrency {
    /// Run alone and preserve strict ordering.
    Exclusive,
    /// Can run with other non-mutating tools.
    ReadOnly,
    /// Can run concurrently with any other parallel-safe tool.
    ParallelSafe,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Capabilities exposed by a tool specification.
pub struct ToolCapabilities {
    pub mutating: bool,
    pub requires_approval: bool,
    pub cancellable: bool,
    pub long_running: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Provider-visible tool declaration.
pub struct ToolSpec {
    pub name: ToolName,
    pub description: SharedStr,
    pub input_schema: Value,
    pub concurrency: ToolConcurrency,
    pub capabilities: ToolCapabilities,
    pub provider_aliases: IndexMap<ProviderKind, ToolAlias>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(tag = "kind", rename_all = "snake_case")]
/// Output returned by a tool execution.
pub enum ToolResult {
    /// No content.
    Empty,
    /// Plain text content.
    Text { text: String },
    /// Structured JSON content. The model reads it as compact JSON.
    Json { value: Value },
    /// Structured content for hosts plus the exact text the model reads.
    /// The text is committed with the result, so replaying a session sends
    /// the same bytes without rendering again.
    Rendered {
        value: Value,
        model_text: String,
        /// Set when `model_text` is an elided view of a larger output.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        elision: Option<ToolOutputElision>,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// What the runtime's output budget removed from a tool result's model text.
pub struct ToolOutputElision {
    /// Size of the model text before elision.
    pub original_bytes: u64,
    /// File holding the full output. `None` when it could not be
    /// written. The file is not part of the session log and may be gone
    /// after a restore.
    pub spill_path: Option<PathBuf>,
}

impl ToolResult {
    /// The text a provider sends to the model for this result.
    #[must_use]
    pub fn to_model_string(&self) -> Cow<'_, str> {
        match self {
            Self::Empty => "".into(),
            Self::Text { text } => text.into(),
            Self::Json { value } => value.to_string().into(),
            Self::Rendered { model_text, .. } => model_text.into(),
        }
    }

    /// The structured value, for results that carry one.
    #[must_use]
    pub const fn structured(&self) -> Option<&Value> {
        match self {
            Self::Json { value } | Self::Rendered { value, .. } => Some(value),
            Self::Empty | Self::Text { .. } => None,
        }
    }
}

impl ToolResultMessage {
    /// The text a provider sends to the model for this message: the result,
    /// with the error appended when both are present. A failed call's text
    /// always carries an `error` marker, for dialects with no error flag on a
    /// tool result; a successful result is the result's text alone.
    #[must_use]
    pub fn to_model_string(&self) -> Cow<'_, str> {
        match (&self.content, &self.error) {
            (content, None) => content.to_model_string(),
            (ToolResult::Empty, Some(error)) => format!("error: {}", error.message).into(),
            // Written out so the key order does not follow serde_json's
            // `preserve_order` feature.
            (ToolResult::Json { value }, Some(error)) => {
                let error = Value::from(error.message.as_str());
                format!(r#"{{"error":{error},"result":{value}}}"#).into()
            }
            (content, Some(error)) => {
                format!("{}\n\nerror: {}", content.to_model_string(), error.message).into()
            }
        }
    }
}

#[derive(Debug, Clone, Error, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[error("{message}")]
/// Error returned by a tool execution.
pub struct ToolError {
    pub message: String,
}

impl ToolError {
    /// Build a tool error from a displayable message.
    #[must_use]
    pub fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
/// Provider error taxonomy used by retry policy and consumers.
pub enum ProviderErrorKind {
    /// 5xx, overload, transport, stream, timeout, and otherwise unknown
    /// provider failures that may succeed on a later attempt.
    Transient,
    /// Provider rate limiting. `ProviderError::backoff_hint` may carry a
    /// server-supplied retry-after value.
    RateLimited,
    /// Explicitly non-recoverable failures such as auth, malformed requests,
    /// unknown models, context-window errors, or policy refusals.
    #[default]
    Fatal,
    /// The provider rejected a cached response ID before generation. Only a
    /// new request with the local transcript can recover this failure.
    PreviousResponseNotFound,
    /// Runtime or user cancellation.
    Cancelled,
}

impl ProviderErrorKind {
    #[must_use]
    pub const fn retryable(self) -> bool {
        matches!(self, Self::Transient | Self::RateLimited)
    }
}

#[derive(Debug, Clone, Error, PartialEq, Eq)]
#[error("{message}")]
#[non_exhaustive]
/// Error surfaced by a provider adapter.
///
/// Serde and `JsonSchema` are hand-written so the published schema matches
/// the wire format exactly: serialization always emits `message`, `kind`,
/// and the legacy `retryable` flag (derived from `kind`), plus
/// `backoff_hint` when present; deserialization additionally accepts legacy
/// payloads that carry only `message`/`retryable`.
pub struct ProviderError {
    pub message: String,
    pub kind: ProviderErrorKind,
    pub backoff_hint: Option<Duration>,
}

impl ProviderError {
    /// Sentinel message produced by `ProviderError::cancelled` and recognized
    /// by `is_cancelled`. New consumers should prefer the constructor /
    /// predicate over inline message comparison.
    pub const CANCELLED_MESSAGE: &str = "failed to execute provider request: request cancelled";

    /// Build a provider error with an explicit retryability flag.
    ///
    /// Prefer [`ProviderError::with_kind`] in new code so the error's nature is
    /// preserved after a local retry budget is exhausted.
    #[must_use]
    pub fn new(message: impl Into<String>, retryable: bool) -> Self {
        let kind = if retryable {
            ProviderErrorKind::Transient
        } else {
            ProviderErrorKind::Fatal
        };
        Self::with_kind(message, kind)
    }

    /// Build a provider error with a typed classification and no backoff hint.
    #[must_use]
    pub fn with_kind(message: impl Into<String>, kind: ProviderErrorKind) -> Self {
        Self {
            message: message.into(),
            kind,
            backoff_hint: None,
        }
    }

    /// Attach a server-supplied or inferred backoff hint.
    #[must_use]
    pub fn with_backoff_hint(mut self, backoff_hint: Option<Duration>) -> Self {
        self.backoff_hint = backoff_hint;
        self
    }

    /// Whether this error represents a retryable provider condition.
    #[must_use]
    pub const fn retryable(&self) -> bool {
        self.kind.retryable()
    }

    /// Construct a non-retryable cancellation error with the canonical
    /// message. Existing consumers that match on message text continue to
    /// work; new consumers should use `is_cancelled()` to distinguish.
    #[must_use]
    pub fn cancelled() -> Self {
        Self {
            message: Self::CANCELLED_MESSAGE.to_owned(),
            kind: ProviderErrorKind::Cancelled,
            backoff_hint: None,
        }
    }

    /// Whether this error is the canonical cancellation sentinel.
    #[must_use]
    pub fn is_cancelled(&self) -> bool {
        self.kind == ProviderErrorKind::Cancelled || self.message == Self::CANCELLED_MESSAGE
    }
}

impl Serialize for ProviderError {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        let field_count = if self.backoff_hint.is_some() { 4 } else { 3 };
        let mut state = serializer.serialize_struct("ProviderError", field_count)?;
        state.serialize_field("message", &self.message)?;
        state.serialize_field("kind", &self.kind)?;
        state.serialize_field("retryable", &self.retryable())?;
        if let Some(backoff_hint) = self.backoff_hint {
            state.serialize_field("backoff_hint", &backoff_hint)?;
        }
        state.end()
    }
}

impl<'de> Deserialize<'de> for ProviderError {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        #[derive(Deserialize)]
        struct ProviderErrorWire {
            message: String,
            #[serde(default)]
            kind: Option<ProviderErrorKind>,
            #[serde(default)]
            backoff_hint: Option<Duration>,
            #[serde(default)]
            retryable: Option<bool>,
        }

        let wire = ProviderErrorWire::deserialize(deserializer)?;
        let kind = wire.kind.unwrap_or_else(|| {
            if wire.message == ProviderError::CANCELLED_MESSAGE {
                ProviderErrorKind::Cancelled
            } else if wire.retryable.unwrap_or(false) {
                ProviderErrorKind::Transient
            } else {
                ProviderErrorKind::Fatal
            }
        });
        Ok(Self {
            message: wire.message,
            kind,
            backoff_hint: wire.backoff_hint,
        })
    }
}

impl JsonSchema for ProviderError {
    fn schema_name() -> String {
        "ProviderError".to_owned()
    }

    // Mirrors the hand-written `Serialize` impl: `retryable` is always
    // emitted even though the struct has no such field.
    fn json_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
        use schemars::schema::{InstanceType, ObjectValidation, SchemaObject};

        let mut object = ObjectValidation::default();
        for (name, schema) in [
            ("message", generator.subschema_for::<String>()),
            ("kind", generator.subschema_for::<ProviderErrorKind>()),
            ("retryable", generator.subschema_for::<bool>()),
            ("backoff_hint", generator.subschema_for::<Duration>()),
        ] {
            object.properties.insert(name.to_owned(), schema);
        }
        for required in ["message", "kind", "retryable"] {
            object.required.insert(required.to_owned());
        }

        SchemaObject {
            instance_type: Some(InstanceType::Object.into()),
            object: Some(Box::new(object)),
            ..SchemaObject::default()
        }
        .into()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Prompt fragment assembled before provider encoding.
pub struct PromptSegment {
    pub id: PromptSegmentId,
    pub text: SharedStr,
    pub volatility: Volatility,
    pub cache_scope: CacheScope,
    pub content_hash: ContentHash,
    /// Logical section the segment belongs to. The prompt assembler groups
    /// segments by kind so the wire layout (system, then skills, then the
    /// turn) is independent of insertion order, and so codecs can emit
    /// cache breakpoints on stable boundaries.
    #[serde(default)]
    pub kind: PromptSegmentKind,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// Logical prompt section for cache breakpoint placement.
pub enum PromptSegmentKind {
    /// System prompt section.
    #[default]
    System,
    /// Loaded skill section.
    Skill,
    /// Runtime-appended context section.
    Append,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// How often a prompt segment is expected to change.
pub enum Volatility {
    /// Stable across all sessions for a given build/config.
    Static,
    /// Stable for the lifetime of a session.
    SessionStable,
    /// May change every turn.
    TurnDynamic,
    /// Always treated as dynamic.
    AlwaysDynamic,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Whether a segment can participate in prefix caching.
pub enum CacheScope {
    /// Eligible for provider prefix-cache placement.
    PrefixCacheable,
    /// Not eligible for prefix caching.
    Dynamic,
}

/// Marks the four section boundaries the runtime asks codecs to expose as
/// cache breakpoints when the underlying provider supports them.
///
/// The order is fixed: system prompt, tool descriptions, skills, then the
/// most recent user prompt. The "rest of the session" follows the last
/// breakpoint and is therefore the only window eligible for in-band
/// compaction by non-dedicated providers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
pub struct CacheBreakpoints {
    pub after_system: bool,
    pub after_tools: bool,
    pub after_skills: bool,
    pub after_user_prompt: bool,
}

impl CacheBreakpoints {
    /// All four breakpoints active. The prompt assembler emits this layout
    /// for any session that has a non-empty system prompt and at least one
    /// user message; codecs may downgrade as needed.
    #[must_use]
    pub fn all() -> Self {
        Self {
            after_system: true,
            after_tools: true,
            after_skills: true,
            after_user_prompt: true,
        }
    }

    /// Number of active breakpoints.
    #[must_use]
    pub fn count_active(&self) -> usize {
        usize::from(self.after_system)
            + usize::from(self.after_tools)
            + usize::from(self.after_skills)
            + usize::from(self.after_user_prompt)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Tool call that has been emitted but not yet answered.
pub struct PendingToolCall {
    pub call: ToolCall,
    pub submitted_at: Timestamp,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Active transcript window after pruning and compaction planning.
pub struct TranscriptWindow {
    pub messages: Vec<Message>,
    pub elided_message_count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(transparent)]
/// Provider-native compacted context items carried across turns.
pub struct CompactedContext(pub Vec<Value>);

impl CompactedContext {
    /// Wrap provider-native compacted context items.
    #[must_use]
    pub fn new(items: Vec<Value>) -> Self {
        Self(items)
    }

    /// Borrow the compacted context items.
    #[must_use]
    pub fn items(&self) -> &[Value] {
        &self.0
    }

    /// Consume the wrapper and return the raw items.
    #[must_use]
    pub fn into_items(self) -> Vec<Value> {
        self.0
    }

    /// Whether there are no compacted context items.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    /// Number of compacted context items.
    #[must_use]
    pub fn len(&self) -> usize {
        self.0.len()
    }
}

impl From<Vec<Value>> for CompactedContext {
    fn from(value: Vec<Value>) -> Self {
        Self(value)
    }
}

impl AsRef<[Value]> for CompactedContext {
    fn as_ref(&self) -> &[Value] {
        self.items()
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Marker describing content omitted from the active context.
pub struct ElisionMarker {
    pub kind: String,
    pub count: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Long-lived memory item available to context planning.
pub struct MemoryItem {
    pub key: String,
    pub text: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Link from a parent session to a spawned subagent session.
pub struct SubagentRef {
    pub session_id: SessionId,
    pub task: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Immutable session metadata created at session start.
pub struct SessionBlueprint {
    pub session_id: SessionId,
    pub parent_session_id: Option<SessionId>,
    pub default_model: ModelId,
    pub subagent_model: ModelId,
    #[serde(default)]
    pub subagent_event_forwarding: SubagentEventForwarding,
    pub snapshot_revision: Revision,
    pub working_dir: PathBuf,
    pub system_prompt_seed: Vec<PromptSegment>,
    pub max_turns: Option<u32>,
    pub subagent_depth: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Mutable state persisted for a session.
pub struct SessionState {
    pub messages: Vec<Message>,
    /// Durably accepted input awaiting delivery at a safe conversation
    /// boundary. Kept outside the replaceable transcript window so context
    /// compaction cannot discard it.
    #[serde(default)]
    pub pending_inputs: Vec<UserMessage>,
    #[serde(default)]
    pub compacted_prefix: Vec<Value>,
    /// Append-kind segments rendered after the system prompt and skills.
    /// The runtime no longer writes them: hook additional context is a
    /// transcript system message instead, so it cannot rewrite the cached
    /// prefix. Sessions recorded by earlier versions keep the segments they
    /// hold until a rollover clears them, so they encode as they did.
    pub appended_prompt_segments: Vec<PromptSegment>,
    pub pending_tool_calls: IndexMap<ToolCallId, PendingToolCall>,
    pub usage_so_far: Usage,
    pub lineage: Vec<SubagentRef>,
    pub fired_hook_ids: Vec<String>,
    pub pending_session_start_source: Option<HookSessionStartSource>,
    pub pending_warning_messages: Vec<HookWarning>,
    /// The OpenAI Responses API response ID from the last successful turn.
    /// Used for `previous_response_id` chaining to avoid re-sending full history.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_response_id: Option<String>,
    /// Number of messages the model has already seen via `previous_response_id`.
    /// Messages at indices `[0..messages_seen_by_provider)` don't need re-sending.
    #[serde(default)]
    pub messages_seen_by_provider: usize,
    /// Running context-size estimate, updated on every append through
    /// [`SessionState::append`] and rebuilt by compaction. Snapshots written
    /// before the current accounting format are rebuilt from their transcript
    /// before the next request.
    #[serde(default = "legacy_token_ledger")]
    pub token_ledger: TokenLedger,
    /// Logical context-window ordinal. Successful rewrites increment it;
    /// strategies use it to scope exactly-once boundary notifications.
    #[serde(default)]
    pub context_window: u64,
    /// Notification ids delivered in the current logical window.
    #[serde(default)]
    pub compaction_notifications: BTreeSet<String>,
    /// Turn whose `TurnStarted` is committed but whose `TurnCompleted` or
    /// `TurnFailed` is not. Still set when a session loads means the
    /// process stopped mid-turn; the runtime closes it with `TurnFailed`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub open_turn: Option<TurnId>,
    /// Subagents this session spawned, folded from `SubagentUpdated`.
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub subagents: IndexMap<AgentId, SubagentRecord>,
}

fn legacy_token_ledger() -> TokenLedger {
    TokenLedger {
        accounting_version: 0,
        ..TokenLedger::default()
    }
}

impl SessionState {
    /// Append a message to the transcript and account for it in the token
    /// ledger. The single door for transcript growth: the runtime and the
    /// event fold both go through it, so the ledger never drifts from the
    /// messages it describes. User messages also remove matching accepted
    /// input from the pending inbox as part of the delivery transition.
    pub fn append(&mut self, message: Message) {
        if let Message::User(user) = &message {
            self.pending_inputs.retain(|pending| pending.id != user.id);
        }
        self.token_ledger.record(&message);
        self.messages.push(message);
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Environment facts captured while building a context plan.
pub struct ObservedState {
    pub cwd: PathBuf,
    pub git_branch: Option<String>,
    pub git_dirty: Option<bool>,
    pub now_utc: Timestamp,
    pub env_facts: IndexMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Instruction file loaded into a resource snapshot.
pub struct InstructionFile {
    pub path: PathBuf,
    pub body: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Loaded skill definition made available to prompt assembly.
pub struct SkillDef {
    pub id: SkillId,
    pub name: String,
    pub description: String,
    pub body: String,
    /// Skill directory, so relative references in `body` resolve.
    #[serde(default)]
    pub root: PathBuf,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Loaded agent definition used by subagent tools.
pub struct AgentDef {
    pub id: AgentId,
    pub name: String,
    pub prompt: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Manifest data loaded from a plugin root.
pub struct PluginManifest {
    pub name: String,
    pub version: String,
    pub skills: Vec<String>,
    pub agents: Vec<String>,
    pub hooks: Option<String>,
    pub mcp_servers: Option<String>,
    pub lsp_servers: Option<String>,
    pub allowed_http_hosts: Vec<String>,
    pub allowed_env_vars: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
/// Named prompt segments loaded from resources.
pub struct PromptRegistry {
    pub prompts: IndexMap<String, Vec<PromptSegment>>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Complete resource set visible to a session runtime.
pub struct ResourceSnapshot {
    pub revision: Revision,
    pub tools: IndexMap<ToolName, ToolSpec>,
    pub skills: IndexMap<SkillName, SkillDef>,
    pub agents: IndexMap<AgentName, AgentDef>,
    pub prompts: PromptRegistry,
    pub plugins: IndexMap<PluginId, PluginManifest>,
    pub instruction_files: Vec<InstructionFile>,
}

impl ResourceSnapshot {
    /// Build an empty snapshot for tests and custom SDK assembly.
    #[must_use]
    pub fn empty() -> Self {
        Self {
            revision: Revision("empty".to_owned()),
            tools: IndexMap::new(),
            skills: IndexMap::new(),
            agents: IndexMap::new(),
            prompts: PromptRegistry::default(),
            plugins: IndexMap::new(),
            instruction_files: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Capability flags advertised by a provider adapter.
pub struct ProviderCapabilities {
    pub supports_tools: bool,
    pub supports_streaming: bool,
    pub supports_reasoning: bool,
    pub supports_interleaved_reasoning: bool,
    pub supports_images: bool,
    pub supports_documents: bool,
    pub supports_prompt_cache: bool,
    pub supports_compaction: bool,
    /// How the provider implements compaction. The runtime's
    /// provider-delegated strategy branches on this to decide which messages
    /// a rewrite may replace: a dedicated endpoint restores compacted context
    /// as provider-native items, so everything before the latest assistant
    /// block is eligible; an inline request summarizes everything before the
    /// current turn's latest assistant block and keeps the latest user
    /// message verbatim at the head of the window, so the summary stays ahead
    /// of it in the next request. `None` means the provider cannot compact.
    #[serde(default)]
    pub compaction_strategy: Option<ProviderCompactionStrategy>,
    pub supports_tool_result_media: bool,
    pub requires_non_empty_assistant_content: bool,
    pub tool_call_id_policy: ToolCallIdPolicy,
    pub max_input_tokens: u64,
    pub max_output_tokens: u64,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ProviderCompactionStrategy {
    /// A first-class compaction endpoint (e.g. OpenAI Responses
    /// `/v1/responses/compact`) that returns encrypted content for safe
    /// reinjection. The runtime can compact aggressively because the
    /// provider preserves anchor invariants.
    Dedicated,
    /// In-band compaction via the regular completions endpoint
    /// (e.g. OpenRouter's responses passthrough). Lossy: the runtime
    /// compacts everything before the current turn's latest assistant block,
    /// keeps the latest user message and that block verbatim, and wraps the
    /// result in explicit compaction tags so the model can distinguish it
    /// from authoritative system content.
    Inline,
}

impl Default for ProviderCapabilities {
    fn default() -> Self {
        Self {
            supports_tools: true,
            supports_streaming: true,
            supports_reasoning: false,
            supports_interleaved_reasoning: false,
            supports_images: false,
            supports_documents: false,
            supports_prompt_cache: false,
            supports_compaction: false,
            compaction_strategy: None,
            supports_tool_result_media: false,
            requires_non_empty_assistant_content: false,
            tool_call_id_policy: ToolCallIdPolicy::ProviderSupplied,
            max_input_tokens: 0,
            max_output_tokens: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// How provider tool-call ids are assigned and normalized.
pub enum ToolCallIdPolicy {
    /// Provider supplies ids and they can be used directly.
    ProviderSupplied,
    /// Runtime must synthesize ids when the provider omits them.
    RuntimeSynthesized,
    /// Runtime normalizes ids for stable replay across providers.
    StableReplayNormalized,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Fully resolved model and provider configuration.
pub struct ResolvedModel {
    pub role: ModelRole,
    pub id: ModelId,
    pub provider: ProviderName,
    pub provider_kind: ProviderKind,
    pub api_kind: ApiKind,
    pub model: String,
    pub max_input_tokens: Option<u32>,
    pub max_output_tokens: Option<u32>,
    pub reasoning: Option<ReasoningEffort>,
    #[serde(default)]
    pub tokens_per_minute: Option<u64>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Result of applying a compaction output to session state.
pub struct CompactionResult {
    /// Number of messages compacted into the raw prefix.
    pub compacted_count: usize,
    /// Human-readable summary for events and hooks.
    pub summary: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Context manager output consumed by prompt assembly and provider codecs.
pub struct ContextPlan {
    pub prompt_segments: Vec<PromptSegment>,
    pub transcript_window: TranscriptWindow,
    #[serde(default)]
    pub compacted_prefix: Vec<Value>,
    pub elided_tool_results: Vec<ElisionMarker>,
    pub memory_items: Vec<MemoryItem>,
    pub tool_specs: Vec<ToolSpec>,
    pub observed_state: ObservedState,
    pub projected_input_tokens: u64,
    pub cache_boundary_hash: ContentHash,
    pub messages: Vec<Message>,
    pub estimated_tokens: u64,
    /// When set, the codec should chain via `previous_response_id`.

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Index into `messages` where new messages start (for chained requests).
    #[serde(default)]
    pub new_messages_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Fully assembled prompt and transcript material ready for provider encoding.
pub struct AssembledPrompt {
    pub segments: Vec<PromptSegment>,
    pub transcript: Vec<Message>,
    pub ordered_segments: Vec<PromptSegment>,
    /// Fingerprint of `rendered_prefix`, the compacted prefix items, and the
    /// plan's cache boundary.
    pub prefix_cache_key: String,
    /// The ordered segments' text. Excludes the compacted prefix, which
    /// codecs send from [`ProviderRequest::compacted_prefix`].
    pub rendered_prefix: String,
    pub rendered_transcript: String,
    pub rendered: String,
    /// Section boundaries that the assembler asks the codec to expose as
    /// cache breakpoints. Codecs that do not support explicit breakpoints
    /// (e.g. OpenAI Responses, which uses prefix-prefix caching) ignore
    /// this; codecs that do (Anthropic) emit `cache_control` on the last
    /// content block of each marked section.
    #[serde(default)]
    pub cache_breakpoints: CacheBreakpoints,
    /// Index into `ordered_segments` after which the system-prompt
    /// breakpoint applies. `None` when there are no system segments.
    #[serde(default)]
    pub system_segment_count: usize,
    /// Number of segments at the head of `ordered_segments` that belong
    /// to the skills section. Always immediately follows the system block.
    #[serde(default)]
    pub skill_segment_count: usize,
}

impl AssembledPrompt {
    /// Slice of segments that constitute the system-prompt section.
    #[must_use]
    pub fn system_segments(&self) -> &[PromptSegment] {
        let end = self.system_segment_count.min(self.ordered_segments.len());
        &self.ordered_segments[..end]
    }

    /// Slice of segments that constitute the skills section.
    #[must_use]
    pub fn skill_segments(&self) -> &[PromptSegment] {
        let start = self.system_segment_count.min(self.ordered_segments.len());
        let end = (start + self.skill_segment_count).min(self.ordered_segments.len());
        &self.ordered_segments[start..end]
    }

    /// Slice of segments that follow both the system and skills sections:
    /// append-kind segments, such as `SessionState::appended_prompt_segments`.
    /// These never receive a cache breakpoint.
    #[must_use]
    pub fn append_segments(&self) -> &[PromptSegment] {
        let start =
            (self.system_segment_count + self.skill_segment_count).min(self.ordered_segments.len());
        &self.ordered_segments[start..]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request sent from the runtime to a provider for normal generation.
pub struct ProviderRequest {
    pub session_id: SessionId,
    pub turn_id: TurnId,
    pub model: ResolvedModel,
    pub prompt: AssembledPrompt,
    #[serde(default)]
    pub compacted_prefix: Vec<Value>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    /// When set, the provider can chain onto the previous response instead of
    /// re-sending the full conversation history. The codec should send only
    /// messages after `new_messages_start` when this is present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response_id: Option<String>,
    /// Index into `messages` where new (unseen-by-provider) messages begin.
    /// Only meaningful when `previous_response_id` is `Some`.
    #[serde(default)]
    pub new_messages_start: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Request sent to a provider for context compaction.
pub struct ProviderCompactionRequest {
    pub session_id: SessionId,
    pub model: ResolvedModel,
    #[serde(default)]
    pub compacted_prefix: Vec<Value>,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolSpec>,
    pub instructions: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Provider response containing compacted context items.
pub struct ProviderCompactionResponse {
    pub output: Vec<Value>,
    pub usage: Usage,
}

#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{reason}")]
/// A compaction response the provider returned, and billed, that cannot be
/// applied: refused, truncated, incomplete, or empty. A provider's `compact`
/// returns it as its error (through `anyhow`) instead of a bare message so
/// the tokens are not lost: the runtime finds it anywhere in the error's
/// chain, logs `text` and `usage` as a `MessageRecorded` assistant reply,
/// and counts `usage` in the session and turn totals. It is not retried, as
/// the provider did answer.
pub struct ProviderCompactionRejected {
    /// Why the response cannot be applied.
    pub reason: String,
    /// Whatever text the response carried, empty when it had none.
    pub text: String,
    /// What the provider reported for the request.
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
/// Final output returned from a completed subagent.
pub struct SubagentResult {
    pub session_id: SessionId,
    pub output: String,
    pub usage: Usage,
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use proptest::prelude::*;
    use serde_json::json;

    use super::*;

    /// Persisted logs carry the stop reason as a bare string; the refusal
    /// variant is an object. Old strings still decode, unknown categories
    /// survive a round trip, and absent details are omitted, not `null`.
    #[test]
    fn stop_reason_wire_shape_round_trips() {
        let refusal = |category: Option<&str>, explanation: Option<&str>| {
            StopReason::Refusal(Refusal {
                category: category.map(str::to_owned),
                explanation: explanation.map(str::to_owned),
            })
        };
        let cases = [
            (StopReason::EndTurn, json!("end_turn")),
            (StopReason::Error, json!("error")),
            (StopReason::MaxTokens, json!("max_tokens")),
            (refusal(None, None), json!({"refusal": {}})),
            (
                refusal(Some("cyber"), Some("why")),
                json!({"refusal": {"category": "cyber", "explanation": "why"}}),
            ),
            (
                refusal(Some("some_future_category"), None),
                json!({"refusal": {"category": "some_future_category"}}),
            ),
        ];
        for (stop_reason, wire) in cases {
            assert_eq!(serde_json::to_value(&stop_reason).unwrap(), wire);
            assert_eq!(
                serde_json::from_value::<StopReason>(wire).unwrap(),
                stop_reason
            );
        }
        // Providers may send explicit nulls; they read as absent.
        assert_eq!(
            serde_json::from_value::<StopReason>(
                json!({"refusal": {"category": null, "explanation": null}})
            )
            .unwrap(),
            refusal(None, None)
        );
        assert!(serde_json::from_value::<StopReason>(json!("refused")).is_err());
    }

    #[test]
    fn refusal_display_names_what_the_provider_reported() {
        let cases = [
            (None, None, "provider refused the request"),
            (
                Some("bio"),
                None,
                "provider refused the request (category: bio)",
            ),
            (None, Some("no"), "provider refused the request: no"),
            (
                Some("bio"),
                Some("no"),
                "provider refused the request (category: bio): no",
            ),
        ];
        for (category, explanation, expected) in cases {
            let refusal = Refusal {
                category: category.map(str::to_owned),
                explanation: explanation.map(str::to_owned),
            };
            assert_eq!(refusal.to_string(), expected);
            // It travels as an error value and comes back intact.
            let error: Box<dyn std::error::Error + Send + Sync> = Box::new(refusal.clone());
            assert_eq!(error.downcast_ref::<Refusal>(), Some(&refusal));
        }
    }

    /// `TurnFailed.refusal` is additive: historical events without it decode
    /// as `None`, and a `None` is not written.
    #[test]
    fn turn_failed_refusal_is_optional_on_the_wire() {
        let legacy = json!({
            "kind": "turn_failed",
            "turn_id": "t1",
            "error": "boom",
        });
        let decoded: SessionEventPayload = serde_json::from_value(legacy.clone()).unwrap();
        let SessionEventPayload::TurnFailed { refusal, .. } = &decoded else {
            panic!("decoded {decoded:?}");
        };
        assert_eq!(refusal, &None);
        let encoded = serde_json::to_value(&decoded).unwrap();
        assert!(encoded.get("refusal").is_none(), "{encoded}");

        let refused = SessionEventPayload::TurnFailed {
            turn_id: TurnId::from("t1"),
            error: "provider refused the request".to_owned(),
            cancelled: false,
            retryable: false,
            refusal: Some(Refusal {
                category: Some("cyber".to_owned()),
                explanation: None,
            }),
        };
        let encoded = serde_json::to_value(&refused).unwrap();
        assert_eq!(encoded["refusal"], json!({"category": "cyber"}));
        assert_eq!(
            serde_json::from_value::<SessionEventPayload>(encoded).unwrap(),
            refused
        );
    }

    #[test]
    fn harness_mark_survives_serialization_and_only_harness_messages_carry_it() {
        let cases = [
            (UserMessage::harness("Continue."), true),
            (UserMessage::text("Continue."), false),
            (
                UserMessage {
                    id: MessageId::from("harness"),
                    ..UserMessage::text("no prefix separator")
                },
                false,
            ),
        ];
        for (message, harness) in cases {
            let replayed: UserMessage =
                serde_json::from_value(serde_json::to_value(&message).unwrap()).unwrap();
            assert_eq!(replayed, message);
            assert_eq!(replayed.is_harness(), harness, "{message:?}");
            assert_eq!(replayed.plain_text(), message.plain_text());
        }
    }

    #[test]
    fn close_subagent_timeout_is_optional_and_defaults_to_unlimited() {
        for input in [
            serde_json::json!({ "target": "agent-1" }),
            serde_json::json!({ "target": "agent-1", "timeout_ms": null }),
        ] {
            let request: CloseSubagentRequest = serde_json::from_value(input).unwrap();
            assert_eq!(request.timeout_ms, None);
            assert_eq!(
                serde_json::to_value(request).unwrap(),
                serde_json::json!({ "target": "agent-1" })
            );
        }
        let schema = serde_json::to_value(schemars::schema_for!(CloseSubagentRequest)).unwrap();
        assert_eq!(schema["required"], serde_json::json!(["target"]));
        assert!(schema["properties"]["timeout_ms"].is_object());
    }

    proptest! {
        #[test]
        fn close_subagent_request_roundtrips_optional_deadlines(
            timeout_ms in proptest::option::of(any::<u64>())
        ) {
            let request = CloseSubagentRequest {
                target: AgentId::from("agent-1"),
                timeout_ms,
            };
            let encoded = serde_json::to_value(&request).unwrap();
            prop_assert_eq!(encoded.get("timeout_ms").is_some(), timeout_ms.is_some());
            prop_assert_eq!(serde_json::from_value::<CloseSubagentRequest>(encoded).unwrap(), request);
        }
    }

    #[test]
    fn session_status_wire_values_roundtrip_and_match_schema() {
        let cases = [
            (SessionStatus::Idle, "idle"),
            (SessionStatus::Running, "running"),
            (SessionStatus::Closed, "closed"),
        ];
        for (status, wire_value) in cases {
            let encoded = serde_json::to_value(status).expect("serialize status");
            assert_eq!(encoded, wire_value);
            assert_eq!(
                serde_json::from_value::<SessionStatus>(encoded).expect("deserialize status"),
                status,
            );
        }
        let schema = serde_json::to_value(schemars::schema_for!(SessionStatus))
            .expect("serialize status schema");
        let wire_values: Vec<_> = schema["oneOf"]
            .as_array()
            .expect("status variants")
            .iter()
            .map(|variant| variant["enum"][0].as_str().expect("status wire value"))
            .collect();
        assert_eq!(wire_values, ["idle", "running", "closed"]);
    }

    #[test]
    fn inbox_events_have_strict_wire_shapes_and_schema() {
        let message = UserMessage::text("keep the public API");
        let cases = [
            (
                "input_accepted",
                SessionEventPayload::InputAccepted {
                    message: message.clone(),
                },
                "message",
            ),
            (
                "input_rejected",
                SessionEventPayload::InputRejected {
                    message_id: message.id.clone(),
                    reason: "invalid input".to_owned(),
                },
                "message_id",
            ),
            (
                "input_delivered",
                SessionEventPayload::InputDelivered {
                    message_id: message.id.clone(),
                },
                "message_id",
            ),
            (
                "input_deferred",
                SessionEventPayload::InputDeferred {
                    message_id: message.id,
                    reason: InputDeferredReason::Interrupted,
                },
                "reason",
            ),
        ];
        let schema = serde_json::to_value(schemars::schema_for!(SessionEventPayload))
            .expect("serialize event schema");
        let variants = schema["oneOf"].as_array().expect("event variants");
        for (kind, payload, required_field) in cases {
            let mut encoded = serde_json::to_value(&payload).expect("serialize event");
            assert_eq!(encoded["kind"], kind);
            assert_eq!(
                serde_json::from_value::<SessionEventPayload>(encoded.clone()).unwrap(),
                payload
            );
            let variant = variants
                .iter()
                .find(|variant| variant["properties"]["kind"]["enum"][0] == kind)
                .expect("event kind is represented in schema");
            let properties = variant["properties"]
                .as_object()
                .expect("event schema fields");
            for key in encoded.as_object().expect("event fields").keys() {
                assert!(properties.contains_key(key), "{kind}: schema missing {key}");
            }
            encoded.as_object_mut().unwrap().remove(required_field);
            assert!(
                serde_json::from_value::<SessionEventPayload>(encoded).is_err(),
                "{kind}"
            );
        }
    }

    #[test]
    fn legacy_checkpoints_default_to_an_empty_inbox() {
        let mut checkpoint = serde_json::to_value(SessionState::default()).unwrap();
        let fields = checkpoint.as_object_mut().unwrap();
        fields.remove("pending_inputs");
        let restored: SessionState = serde_json::from_value(checkpoint).unwrap();
        assert!(restored.pending_inputs.is_empty());
    }

    proptest! {
        #[test]
        fn accepted_input_and_checkpoint_serialization_preserve_content(
            text in ".{0,128}",
            reason in ".{0,128}",
        ) {
            let message = UserMessage::text(text);
            for payload in [
                SessionEventPayload::InputAccepted { message: message.clone() },
                SessionEventPayload::InputRejected { message_id: message.id.clone(), reason: reason.clone() },
                SessionEventPayload::InputDelivered { message_id: message.id.clone() },
                SessionEventPayload::InputDeferred { message_id: message.id.clone(), reason: InputDeferredReason::Interrupted },
                SessionEventPayload::InputDeferred { message_id: message.id.clone(), reason: InputDeferredReason::ExecutionFailed { error: reason, retryable: false } },
                SessionEventPayload::InputDeferred { message_id: message.id.clone(), reason: InputDeferredReason::ExecutionStopped },
                SessionEventPayload::InputDeferred { message_id: message.id.clone(), reason: InputDeferredReason::Shutdown },
                SessionEventPayload::InputDeferred { message_id: message.id.clone(), reason: InputDeferredReason::Resumed },
            ] {
                let encoded = serde_json::to_vec(&payload).unwrap();
                let decoded: SessionEventPayload = serde_json::from_slice(&encoded).unwrap();
                prop_assert_eq!(decoded, payload);
            }
            let state = SessionState {
                pending_inputs: vec![message],
                ..SessionState::default()
            };
            let restored: SessionState = serde_json::from_slice(&serde_json::to_vec(&state).unwrap()).unwrap();
            prop_assert_eq!(restored, state);
        }
    }

    #[test]
    fn reasoning_effort_wire_values_roundtrip_and_match_schema() {
        let cases = [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "minimal"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "xhigh"),
            (ReasoningEffort::Max, "max"),
        ];

        for (effort, wire_value) in cases {
            let encoded = serde_json::to_value(effort).expect("serialize reasoning effort");
            assert_eq!(encoded, wire_value);

            let decoded: ReasoningEffort =
                serde_json::from_value(encoded).expect("deserialize reasoning effort");
            assert_eq!(decoded, effort);
        }

        let schema = schemars::schema_for!(ReasoningEffort);
        let schema = serde_json::to_value(schema).expect("serialize reasoning effort schema");
        let schema_values = schema["oneOf"]
            .as_array()
            .expect("reasoning effort schema variants")
            .iter()
            .map(|variant| {
                variant["enum"][0]
                    .as_str()
                    .expect("reasoning effort schema wire value")
            })
            .collect::<Vec<_>>();
        assert_eq!(
            schema_values,
            ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
        );
    }

    #[test]
    fn reasoning_effort_rejects_unknown_wire_values() {
        let error = serde_json::from_str::<ReasoningEffort>(r#""non""#)
            .expect_err("unknown reasoning effort should fail");

        assert!(error.to_string().contains("unknown variant `non`"));
    }

    /// The serde form is the OpenRouter `provider` object, so unset fields
    /// must disappear rather than serialize as `[]`/`null` — OpenRouter reads
    /// an explicit `allow_fallbacks: null` differently from an absent key.
    #[test]
    fn openrouter_routing_wire_form_matches_openrouter_provider_object() {
        let cases = [
            (OpenRouterRouting::default(), serde_json::json!({})),
            (
                OpenRouterRouting {
                    order: vec!["anthropic".to_owned(), "google-vertex".to_owned()],
                    allow_fallbacks: None,
                },
                serde_json::json!({"order": ["anthropic", "google-vertex"]}),
            ),
            (
                OpenRouterRouting {
                    order: vec!["anthropic".to_owned()],
                    allow_fallbacks: Some(false),
                },
                serde_json::json!({"order": ["anthropic"], "allow_fallbacks": false}),
            ),
            (
                OpenRouterRouting {
                    order: Vec::new(),
                    allow_fallbacks: Some(true),
                },
                serde_json::json!({"allow_fallbacks": true}),
            ),
        ];

        for (routing, wire_value) in cases {
            let encoded = serde_json::to_value(&routing).expect("serialize routing");
            assert_eq!(encoded, wire_value);

            let decoded: OpenRouterRouting =
                serde_json::from_value(encoded).expect("deserialize routing");
            assert_eq!(decoded, routing);
        }
    }

    #[test]
    fn openrouter_routing_rejects_unknown_fields() {
        let error = serde_json::from_str::<OpenRouterRouting>(r#"{"sort":"price"}"#)
            .expect_err("unknown routing field should fail");
        assert!(error.to_string().contains("unknown field `sort`"));
    }

    /// `normalized` is the single door for the routing invariant, so it must
    /// cover every rejected form as well as the trimming every caller relies
    /// on. `allow_fallbacks` alone is rejected because `true` is already
    /// OpenRouter's default and `false` would permit nothing.
    #[test]
    fn openrouter_routing_normalization_trims_and_rejects_unusable_forms() {
        type NormalizationCase = (
            Vec<&'static str>,
            Option<bool>,
            Result<Vec<&'static str>, InvalidOpenRouterRouting>,
        );
        let cases: [NormalizationCase; 7] = [
            (vec!["anthropic"], None, Ok(vec!["anthropic"])),
            (
                vec![" anthropic ", "google-vertex"],
                Some(false),
                Ok(vec!["anthropic", "google-vertex"]),
            ),
            (Vec::new(), None, Err(InvalidOpenRouterRouting::EmptyOrder)),
            (
                Vec::new(),
                Some(true),
                Err(InvalidOpenRouterRouting::EmptyOrder),
            ),
            (
                Vec::new(),
                Some(false),
                Err(InvalidOpenRouterRouting::EmptyOrder),
            ),
            (
                vec!["anthropic", "  "],
                None,
                Err(InvalidOpenRouterRouting::EmptySlug),
            ),
            (
                vec!["anthropic", " anthropic"],
                None,
                Err(InvalidOpenRouterRouting::DuplicateSlug(
                    "anthropic".to_owned(),
                )),
            ),
        ];

        for (order, allow_fallbacks, expected) in cases {
            let routing = OpenRouterRouting {
                order: order.iter().map(|slug| (*slug).to_owned()).collect(),
                allow_fallbacks,
            };
            let expected = expected.map(|order| OpenRouterRouting {
                order: order.iter().map(|slug| (*slug).to_owned()).collect(),
                allow_fallbacks,
            });

            assert_eq!(routing.normalized(), expected, "order: {order:?}");
        }
    }

    /// Normalizing an already-normal value must be a no-op, so repeated
    /// application at successive layers cannot drift.
    #[test]
    fn openrouter_routing_normalization_is_idempotent() {
        let once = OpenRouterRouting {
            order: vec![" anthropic ".to_owned(), "openai".to_owned()],
            allow_fallbacks: Some(false),
        }
        .normalized()
        .expect("first normalization");

        assert_eq!(once.normalized(), Ok(once.clone()));
    }

    #[test]
    fn message_roundtrip() {
        let message = Message::User(UserMessage::text("hello"));
        let encoded = serde_json::to_string(&message).expect("serialize message");
        let decoded: Message = serde_json::from_str(&encoded).expect("deserialize message");
        assert_eq!(decoded, message);
    }

    #[test]
    fn session_event_roundtrip() {
        let event = SessionEvent::new_committed(
            SessionId::new(),
            1,
            Delivery::Lossless,
            SessionEventPayload::TurnCompleted {
                turn_id: TurnId::new(),
                usage: Usage {
                    input_tokens: 10,
                    output_tokens: 5,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                },
            },
        );
        let encoded = serde_json::to_string(&event).expect("serialize event");
        let decoded: SessionEvent = serde_json::from_str(&encoded).expect("deserialize event");
        assert_eq!(decoded, event);
    }

    #[test]
    fn provider_error_serializes_retryable_for_legacy_consumers() {
        let error = ProviderError::with_kind("slow down", ProviderErrorKind::RateLimited)
            .with_backoff_hint(Some(Duration::from_secs(2)));

        let value = serde_json::to_value(&error).expect("serialize provider error");

        assert_eq!(value["message"], "slow down");
        assert_eq!(value["kind"], "rate_limited");
        assert_eq!(value["retryable"], true);
        assert!(value.get("backoff_hint").is_some());

        let decoded: ProviderError =
            serde_json::from_value(value).expect("deserialize provider error");
        assert_eq!(decoded, error);
    }

    #[test]
    fn provider_error_deserializes_legacy_retryable_field() {
        let cases = [
            (
                "retryable",
                serde_json::json!({"message": "try again", "retryable": true}),
                ProviderErrorKind::Transient,
            ),
            (
                "fatal",
                serde_json::json!({"message": "bad request", "retryable": false}),
                ProviderErrorKind::Fatal,
            ),
            (
                "missing_retryable",
                serde_json::json!({"message": "old fatal"}),
                ProviderErrorKind::Fatal,
            ),
            (
                "cancelled_sentinel",
                serde_json::json!({"message": ProviderError::CANCELLED_MESSAGE}),
                ProviderErrorKind::Cancelled,
            ),
        ];

        for (name, value, want_kind) in cases {
            let error: ProviderError =
                serde_json::from_value(value).expect("deserialize provider error");

            assert_eq!(error.kind, want_kind, "{name}");
            assert_eq!(error.retryable(), want_kind.retryable(), "{name}");
        }
    }

    #[test]
    fn provider_error_json_schema_matches_wire_format() {
        let schema = schemars::schema_for!(ProviderError);
        let value = serde_json::to_value(&schema).expect("schema json");
        let properties = value
            .get("properties")
            .and_then(serde_json::Value::as_object)
            .expect("schema properties");
        let required: Vec<&str> = value
            .get("required")
            .and_then(serde_json::Value::as_array)
            .expect("schema required")
            .iter()
            .filter_map(serde_json::Value::as_str)
            .collect();

        // Every serialized key is described, and vice versa.
        let serialized = serde_json::to_value(
            ProviderError::with_kind("boom", ProviderErrorKind::Transient)
                .with_backoff_hint(Some(Duration::from_secs(1))),
        )
        .expect("serialize provider error");
        for key in serialized.as_object().expect("object").keys() {
            assert!(properties.contains_key(key), "schema missing key '{key}'");
        }
        assert_eq!(properties.len(), 4, "schema keys: {properties:?}");
        // `required` serializes as a sorted set.
        assert_eq!(required, ["kind", "message", "retryable"]);
    }

    #[test]
    fn provider_error_kind_takes_precedence_over_legacy_retryable() {
        let error: ProviderError = serde_json::from_value(serde_json::json!({
            "message": "locally exhausted rate limit",
            "kind": "rate_limited",
            "retryable": false
        }))
        .expect("deserialize provider error");

        assert_eq!(error.kind, ProviderErrorKind::RateLimited);
        assert!(error.retryable());
    }

    #[test]
    fn pending_event_into_committed_preserves_fields() {
        let session_id = SessionId::from("session-42");
        let payload = SessionEventPayload::ContextCompacted {
            summary: "summary".to_owned(),
            effects: None,
        };
        let pending = PendingEvent::new(session_id.clone(), Delivery::Lossless, payload.clone());

        let committed = pending.clone().into_committed(7);

        assert_eq!(committed.session_id, session_id);
        assert_eq!(committed.sequence(), 7);
        assert_eq!(committed.delivery, Delivery::Lossless);
        assert_eq!(committed.payload, payload);

        // PendingEvent is still unsequenced; we reject post-hoc mutation of
        // committed events by keeping the sequence field crate-private.
        let encoded = serde_json::to_string(&pending).expect("serialize pending");
        assert!(!encoded.contains("sequence"));
    }

    #[test]
    fn legacy_context_compacted_event_without_effects_deserializes() {
        let payload: SessionEventPayload = serde_json::from_value(serde_json::json!({
            "kind": "context_compacted",
            "summary": "squashed"
        }))
        .expect("deserialize legacy context_compacted payload");

        assert_eq!(
            payload,
            SessionEventPayload::ContextCompacted {
                summary: "squashed".to_owned(),
                effects: None,
            }
        );

        // Effect-less events keep the legacy wire shape on the way out too.
        let encoded = serde_json::to_value(&payload).expect("serialize payload");
        assert!(encoded.get("effects").is_none());
    }

    #[test]
    fn turn_roundtrip_preserves_model_overrides() {
        let turn = Turn::user("hello")
            .with_default_model("default")
            .with_subagent_model("subagent");

        let encoded = serde_json::to_string(&turn).expect("serialize turn");
        let decoded: Turn = serde_json::from_str(&encoded).expect("deserialize turn");

        assert_eq!(decoded, turn);
    }

    #[test]
    fn turn_started_records_overrides_and_reads_older_logs() {
        let cases = [
            (
                "older log",
                serde_json::json!({"kind": "turn_started", "turn_id": "t"}),
                None,
            ),
            (
                "override",
                serde_json::json!({"kind": "turn_started", "turn_id": "t", "default_model": "fast"}),
                Some(ModelId::from("fast")),
            ),
        ];
        for (name, encoded, expected) in cases {
            let decoded: SessionEventPayload = serde_json::from_value(encoded.clone()).expect(name);
            assert_eq!(
                decoded,
                SessionEventPayload::TurnStarted {
                    turn_id: TurnId::from("t"),
                    default_model: expected,
                    subagent_model: None,
                },
                "{name}"
            );
            assert_eq!(
                serde_json::to_value(&decoded).expect(name),
                encoded,
                "{name}"
            );
        }
    }

    #[test]
    fn unknown_event_kinds_decode_as_unknown_and_known_kinds_stay_strict() {
        // (case, encoded payload, decoded kind or None for a decode error)
        let cases = [
            (
                "newer kind",
                serde_json::json!({"kind": "from_the_future", "field": 1}),
                Some(SessionEventPayload::Unknown),
            ),
            (
                "known kind",
                serde_json::json!({"kind": "session_started"}),
                Some(SessionEventPayload::SessionStarted),
            ),
            (
                "known kind, malformed body",
                serde_json::json!({"kind": "lagged"}),
                None,
            ),
        ];
        for (name, encoded, expected) in cases {
            let decoded = serde_json::from_value::<SessionEventPayload>(encoded).ok();
            assert_eq!(decoded, expected, "{name}");
        }
    }

    #[test]
    fn compacted_context_serializes_as_existing_prefix_array() {
        let context = CompactedContext::new(vec![
            serde_json::json!({"type": "reasoning", "encrypted_content": "summary"}),
        ]);

        let encoded = serde_json::to_string(&context).expect("serialize compacted context");
        assert!(encoded.starts_with('['));

        let decoded: CompactedContext =
            serde_json::from_str(&encoded).expect("deserialize compacted context");
        assert_eq!(decoded, context);

        let state: SessionState = serde_json::from_value(serde_json::json!({
            "messages": [],
            "compacted_prefix": [
                {"type": "reasoning", "encrypted_content": "summary"}
            ],
            // Checkpoints written before `file_view_cache` was removed.
            "file_view_cache": {},
            "appended_prompt_segments": [],
            "pending_tool_calls": {},
            "usage_so_far": {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0
            },
            "lineage": [],
            "fired_hook_ids": [],
            "pending_session_start_source": null,
            "pending_warning_messages": [],
            "messages_seen_by_provider": 0
        }))
        .expect("deserialize existing session state");
        assert_eq!(state.compacted_prefix.len(), 1);
    }

    #[test]
    fn user_message_with_media_roundtrips() {
        let message = Message::User(UserMessage {
            id: MessageId::new(),
            created_at: Utc::now(),
            parts: vec![
                UserPart::Text {
                    text: "hello".to_owned(),
                },
                UserPart::Image {
                    media_type: "image/png".to_owned(),
                    data: Bytes::from_static(b"png"),
                },
                UserPart::Document {
                    media_type: "application/pdf".to_owned(),
                    data: Bytes::from_static(b"pdf"),
                },
            ],
        });

        let encoded = serde_json::to_string(&message).expect("serialize message");
        let decoded: Message = serde_json::from_str(&encoded).expect("deserialize message");
        assert_eq!(decoded, message);
    }

    #[test]
    fn tool_result_wire_form_is_stable_and_rendered_round_trips() {
        let rendered = ToolResult::Rendered {
            value: serde_json::json!({ "stdout": "a \"b\"\n" }),
            model_text: "a \"b\"\n".to_owned(),
            elision: None,
        };
        let elided = ToolResult::Rendered {
            value: Value::Null,
            model_text: "head\n[marker]\ntail".to_owned(),
            elision: Some(ToolOutputElision {
                original_bytes: 9000,
                spill_path: None,
            }),
        };
        // The first three are what every log written before `rendered`
        // existed holds.
        for (result, wire) in [
            (ToolResult::Empty, r#"{"kind":"empty"}"#),
            (
                ToolResult::Text {
                    text: "hi".to_owned(),
                },
                r#"{"kind":"text","text":"hi"}"#,
            ),
            (
                ToolResult::Json {
                    value: serde_json::json!({ "a": 1 }),
                },
                r#"{"kind":"json","value":{"a":1}}"#,
            ),
            (
                rendered,
                r#"{"kind":"rendered","value":{"stdout":"a \"b\"\n"},"model_text":"a \"b\"\n"}"#,
            ),
            (
                elided,
                r#"{"kind":"rendered","value":null,"model_text":"head\n[marker]\ntail","elision":{"original_bytes":9000,"spill_path":null}}"#,
            ),
        ] {
            assert_eq!(serde_json::to_string(&result).expect("serialize"), wire);
            assert_eq!(
                serde_json::from_str::<ToolResult>(wire).expect("deserialize"),
                result
            );
        }
        assert!(serde_json::from_str::<ToolResult>(r#"{"kind":"rendered","value":1}"#).is_err());
    }

    #[test]
    fn tool_results_render_for_the_model_without_escaping_text() {
        let message = |content, error: Option<&str>| ToolResultMessage {
            id: MessageId::new(),
            call_id: ToolCallId::from("call_1"),
            content,
            error: error.map(ToolError::new),
            created_at: Utc::now(),
        };
        let text = || ToolResult::Text {
            text: "say \"hi\"\n".to_owned(),
        };
        let json = || ToolResult::Json {
            value: serde_json::json!({ "out": "a\nb" }),
        };
        let rendered = || ToolResult::Rendered {
            value: serde_json::json!({ "out": "a\nb" }),
            model_text: "a\nb".to_owned(),
            elision: None,
        };
        for (message, expected) in [
            (message(ToolResult::Empty, None), ""),
            (message(text(), None), "say \"hi\"\n"),
            (message(json(), None), r#"{"out":"a\nb"}"#),
            (message(rendered(), None), "a\nb"),
            (message(ToolResult::Empty, Some("boom")), "error: boom"),
            (message(text(), Some("boom")), "say \"hi\"\n\n\nerror: boom"),
            (
                message(json(), Some("boom")),
                r#"{"error":"boom","result":{"out":"a\nb"}}"#,
            ),
            (message(rendered(), Some("boom")), "a\nb\n\nerror: boom"),
        ] {
            assert_eq!(message.to_model_string(), expected);
        }
        assert_eq!(ToolResult::Empty.structured(), None);
        assert_eq!(text().structured(), None);
        assert_eq!(json().structured(), rendered().structured());
    }

    #[test]
    fn stream_event_with_signature_roundtrips() {
        let event = StreamEvent::ThinkingEnd {
            id: BlockId::new(),
            signature: Some("sig-123".to_owned()),
        };

        let encoded = serde_json::to_string(&event).expect("serialize event");
        let decoded: StreamEvent = serde_json::from_str(&encoded).expect("deserialize event");
        assert_eq!(decoded, event);
    }
}
