// pattern: Functional Core

use std::fmt;
use std::path::PathBuf;

use anyhow::Context;
use halter_protocol::{
    ApiKind, OpenRouterRouting, PanelIsolation, ProviderKind, ReasoningEffort,
    SubagentEventForwarding,
};
use indexmap::IndexMap;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

/// Built-in id for the required default model slot.
pub const DEFAULT_MODEL_ID: &str = "default";
/// Built-in id for the optional small-task model slot.
pub const SMALL_MODEL_ID: &str = "small";
/// Built-in id for the optional subagent model slot.
pub const SUBAGENT_MODEL_ID: &str = "subagent";
/// Default provider TCP/TLS connection timeout, in seconds.
pub const DEFAULT_PROVIDER_CONNECT_TIMEOUT_SECS: u64 = 10;
/// Default wall-clock timeout for opening a provider stream, in seconds.
pub const DEFAULT_PROVIDER_REQUEST_TIMEOUT_SECS: u64 = 60;
/// Default maximum idle gap between provider stream items, in seconds.
pub const DEFAULT_PROVIDER_STREAM_IDLE_TIMEOUT_SECS: u64 = 60;
/// Default wall-clock timeout for one whole unary compaction request, in
/// seconds. Longer than the request timeout because the provider writes the
/// entire summary before it responds.
pub const DEFAULT_PROVIDER_COMPACT_TIMEOUT_SECS: u64 = 300;
/// Default total provider request attempts, including the initial call.
pub const DEFAULT_PROVIDER_RETRY_MAX_ATTEMPTS: u32 = 5;
/// Default cumulative provider retry budget, in seconds.
pub const DEFAULT_PROVIDER_RETRY_DEADLINE_SECS: u64 = 60;
/// Default first provider retry backoff, in milliseconds.
pub const DEFAULT_PROVIDER_RETRY_BASE_BACKOFF_MS: u64 = 500;
/// Default cap for any provider retry delay, in seconds.
pub const DEFAULT_PROVIDER_RETRY_MAX_BACKOFF_SECS: u64 = 30;
/// Default provider retry jitter percentage.
pub const DEFAULT_PROVIDER_RETRY_JITTER_PCT: u32 = 25;

const fn default_provider_connect_timeout_secs() -> u64 {
    DEFAULT_PROVIDER_CONNECT_TIMEOUT_SECS
}

const fn default_provider_request_timeout_secs() -> u64 {
    DEFAULT_PROVIDER_REQUEST_TIMEOUT_SECS
}

const fn default_provider_stream_idle_timeout_secs() -> u64 {
    DEFAULT_PROVIDER_STREAM_IDLE_TIMEOUT_SECS
}

const fn default_provider_compact_timeout_secs() -> u64 {
    DEFAULT_PROVIDER_COMPACT_TIMEOUT_SECS
}

const fn default_provider_retry_max_attempts() -> u32 {
    DEFAULT_PROVIDER_RETRY_MAX_ATTEMPTS
}

const fn default_provider_retry_deadline_secs() -> u64 {
    DEFAULT_PROVIDER_RETRY_DEADLINE_SECS
}

const fn default_provider_retry_base_backoff_ms() -> u64 {
    DEFAULT_PROVIDER_RETRY_BASE_BACKOFF_MS
}

const fn default_provider_retry_max_backoff_secs() -> u64 {
    DEFAULT_PROVIDER_RETRY_MAX_BACKOFF_SECS
}

const fn default_provider_retry_jitter_pct() -> u32 {
    DEFAULT_PROVIDER_RETRY_JITTER_PCT
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq)]
#[serde(deny_unknown_fields)]
/// Top-level TOML configuration for a halter runtime.
pub struct HarnessConfig {
    pub version: u32,
    #[serde(default)]
    pub providers: ProvidersConfig,
    #[serde(default)]
    pub models: ModelsConfig,
    #[serde(default)]
    pub resources: ResourcesConfig,
    #[serde(default)]
    pub prompts: PromptsConfig,
    #[serde(default)]
    pub context: ContextConfig,
    #[serde(default)]
    pub tools: ToolsConfig,
    #[serde(default)]
    pub policy: PolicyConfig,
    #[serde(default)]
    pub sessions: SessionsConfig,
    #[serde(default)]
    pub runtime: RuntimeConfig,
    #[serde(default)]
    pub resilience: ResilienceConfig,
}

impl Default for HarnessConfig {
    fn default() -> Self {
        Self {
            version: 1,
            providers: ProvidersConfig::default(),
            models: ModelsConfig::default(),
            resources: ResourcesConfig::default(),
            prompts: PromptsConfig::default(),
            context: ContextConfig::default(),
            tools: ToolsConfig::default(),
            policy: PolicyConfig::default(),
            sessions: SessionsConfig::default(),
            runtime: RuntimeConfig::default(),
            resilience: ResilienceConfig::default(),
        }
    }
}

impl HarnessConfig {
    /// Validate cross-field requirements that serde cannot express.
    pub fn validate(&self) -> anyhow::Result<()> {
        self.validate_runtime()?;
        self.providers.validate()?;

        self.models.validate()?;

        // Threshold derivation needs the default model's window. A config
        // that sets neither is still a valid partial config here; it is
        // rejected when loaded or built, through `resolved_context`.
        let default_window = self.default_model()?.max_input_tokens;
        if self.context.compaction_threshold.is_some() || default_window.is_some() {
            self.context.resolve(default_window)?;
        }
        self.validate_provider_resilience()
    }

    /// Validate runtime settings for an externally supplied model registry.
    /// Provider and model slots are unused. Resolve context separately with
    /// [`ContextConfig::resolve`] and the registry's default model window.
    pub fn validate_runtime(&self) -> anyhow::Result<()> {
        if self.version != 1 {
            anyhow::bail!(
                "invalid configuration: unsupported version {}",
                self.version
            );
        }

        self.sessions.validate()?;
        if self.policy.max_read_bytes == 0 {
            anyhow::bail!("invalid configuration: max_read_bytes must be greater than zero");
        }
        // Zero is not "no limit" for either: the shell default became a 1s
        // timeout, and a zero ceiling rejects every model timeout.
        validate_positive_u64("policy.shell.timeout_secs", self.policy.shell.timeout_secs)?;
        validate_positive_u64(
            "policy.max_tool_timeout_secs",
            self.policy.max_tool_timeout_secs,
        )?;

        self.runtime.validate()?;
        self.resilience.validate("resilience")
    }

    fn validate_provider_resilience(&self) -> anyhow::Result<()> {
        // Provider overrides are partial, so cross-field constraints can only
        // be checked on the effective (merged) config each provider will use.
        for provider in [
            ConfiguredProvider::OpenAi,
            ConfiguredProvider::Anthropic,
            ConfiguredProvider::OpenRouter,
            ConfiguredProvider::Google,
        ] {
            if self
                .provider_config(provider)
                .is_some_and(|config| config.resilience.is_some())
            {
                self.resilience_for(provider)
                    .validate(&format!("providers.{provider}.resilience (effective)"))?;
            }
        }

        Ok(())
    }

    /// Required default model slot.
    pub fn default_slot(&self) -> anyhow::Result<&ModelSlot> {
        self.models
            .default
            .as_ref()
            .context("invalid configuration: [models.default] is required")
    }

    /// Optional subagent model slot override.
    #[must_use]
    pub fn subagent_slot(&self) -> Option<&ModelSlot> {
        self.models.subagent.as_ref()
    }

    /// Shared model-judge definition referenced by `"model_judge"` model slots.
    #[must_use]
    pub fn model_judge(&self) -> Option<&ModelJudgeConfig> {
        self.models.model_judge.as_ref()
    }

    /// Representative default leaf model (the inline model, or the
    /// model-judge default model when the default slot references
    /// `[models.model_judge]`).
    pub fn default_model(&self) -> anyhow::Result<&ModelConfig> {
        self.default_slot()?.primary(self.model_judge())
    }

    /// Context thresholds with the defaults derived from the default model
    /// applied. Fails when neither `context.compaction_threshold` nor
    /// `models.default.max_input_tokens` is set.
    pub fn resolved_context(&self) -> anyhow::Result<ResolvedContextConfig> {
        self.context.resolve(self.default_model()?.max_input_tokens)
    }

    /// Representative subagent leaf model, if a concrete subagent slot is configured.
    pub fn subagent_model(&self) -> Option<&ModelConfig> {
        self.subagent_slot()
            .and_then(|slot| slot.primary(self.model_judge()).ok())
    }

    /// Optional small-task model override.
    #[must_use]
    pub fn small_model(&self) -> Option<&ModelConfig> {
        self.models.small.as_ref()
    }

    /// Distinct provider families referenced across all model slots, expanding
    /// model-judge slots into their leaf models. Order is deterministic and
    /// deduplicated.
    #[must_use]
    pub fn referenced_providers(&self) -> Vec<ConfiguredProvider> {
        let mut providers = Vec::new();
        let mut push = |provider: ConfiguredProvider| {
            if !providers.contains(&provider) {
                providers.push(provider);
            }
        };
        for slot in [self.models.default.as_ref(), self.models.subagent.as_ref()]
            .into_iter()
            .flatten()
        {
            match slot {
                ModelSlot::Inline(model) => push(model.provider),
                ModelSlot::Reference(ModelSlotRef::ModelJudge) => {
                    if let Some(model_judge) = self.model_judge() {
                        for model in model_judge.models() {
                            push(model.provider);
                        }
                    }
                }
                ModelSlot::Reference(ModelSlotRef::AutoResolve) => {}
            }
        }
        if let Some(small) = self.small_model() {
            push(small.provider);
        }
        providers
    }

    /// Provider config for a known provider family.
    #[must_use]
    pub fn provider_config(&self, provider: ConfiguredProvider) -> Option<&ProviderConfig> {
        self.providers.get(provider)
    }

    /// Effective provider resilience config after applying provider-specific
    /// overrides to the global `[resilience]` block.
    #[must_use]
    pub fn resilience_for(&self, provider: ConfiguredProvider) -> ResilienceConfig {
        let base = self.resilience;
        self.provider_config(provider)
            .and_then(|config| config.resilience.as_ref())
            .map_or(base, |override_config| override_config.apply_to(base))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Default)]
#[serde(deny_unknown_fields)]
/// Provider-specific connection settings keyed by provider family.
pub struct ProvidersConfig {
    #[serde(default)]
    pub openai: Option<ProviderConfig>,
    #[serde(default)]
    pub anthropic: Option<ProviderConfig>,
    #[serde(default)]
    pub openrouter: Option<ProviderConfig>,
    #[serde(default)]
    pub google: Option<ProviderConfig>,
}

impl ProvidersConfig {
    fn validate(&self) -> anyhow::Result<()> {
        for (name, config) in [
            ("openai", self.openai.as_ref()),
            ("anthropic", self.anthropic.as_ref()),
            ("openrouter", self.openrouter.as_ref()),
            ("google", self.google.as_ref()),
        ] {
            if let Some(config) = config {
                validate_provider_config(name, config)?;
            }
        }

        Ok(())
    }

    #[must_use]
    /// Return the configured provider block for a provider family.
    pub fn get(&self, provider: ConfiguredProvider) -> Option<&ProviderConfig> {
        match provider {
            ConfiguredProvider::OpenAi => self.openai.as_ref(),
            ConfiguredProvider::Anthropic => self.anthropic.as_ref(),
            ConfiguredProvider::OpenRouter => self.openrouter.as_ref(),
            ConfiguredProvider::Google => self.google.as_ref(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Model slots used by the runtime.
pub struct ModelsConfig {
    #[serde(default)]
    pub default: Option<ModelSlot>,
    #[serde(default)]
    pub small: Option<ModelConfig>,
    #[serde(default)]
    pub subagent: Option<ModelSlot>,
    /// Shared definition referenced when a slot is set to `"model_judge"`.
    #[serde(default)]
    pub model_judge: Option<ModelJudgeConfig>,
}

impl ModelsConfig {
    fn validate(&self) -> anyhow::Result<()> {
        let default = self
            .default
            .as_ref()
            .context("invalid configuration: [models.default] is required")?;
        validate_model_slot("models.default", default, self.model_judge.as_ref())?;
        if let Some(subagent) = &self.subagent {
            validate_model_slot("models.subagent", subagent, self.model_judge.as_ref())?;
        }
        if let Some(small) = &self.small {
            validate_model_config("models.small", small)?;
        }
        if let Some(model_judge) = &self.model_judge {
            validate_model_judge_config("models.model_judge", model_judge)?;
        }
        Ok(())
    }
}

/// A model slot: either an inline model or a symbolic reference.
#[derive(Debug, Clone, Serialize, JsonSchema, PartialEq, Eq)]
#[serde(untagged)]
pub enum ModelSlot {
    /// Reference to the shared `[models.model_judge]` definition via the bare
    /// string `"model_judge"`.
    Reference(ModelSlotRef),
    /// Inline model configuration (the historical form).
    Inline(ModelConfig),
}

// Hand-written instead of `#[serde(untagged)]` so a typo'd key inside an
// inline model table surfaces `ModelConfig`'s own field-level error (for
// example "unknown field `modle`") instead of serde's opaque "data did not
// match any variant of untagged enum ModelSlot".
impl<'de> Deserialize<'de> for ModelSlot {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct ModelSlotVisitor;

        impl<'de> serde::de::Visitor<'de> for ModelSlotVisitor {
            type Value = ModelSlot;

            fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
                formatter.write_str(
                    "a model reference string (\"model_judge\" or \"auto_resolve\") or an inline model table",
                )
            }

            fn visit_str<E>(self, value: &str) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                match value {
                    "model_judge" => Ok(ModelSlot::Reference(ModelSlotRef::ModelJudge)),
                    "auto_resolve" => Ok(ModelSlot::Reference(ModelSlotRef::AutoResolve)),
                    other => Err(E::invalid_value(
                        serde::de::Unexpected::Str(other),
                        &"\"model_judge\" or \"auto_resolve\"",
                    )),
                }
            }

            fn visit_map<A>(self, map: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::MapAccess<'de>,
            {
                ModelConfig::deserialize(serde::de::value::MapAccessDeserializer::new(map))
                    .map(ModelSlot::Inline)
            }
        }

        deserializer.deserialize_any(ModelSlotVisitor)
    }
}

impl ModelSlot {
    /// Whether this slot resolves through `[models.model_judge]`.
    #[must_use]
    pub fn is_model_judge(&self) -> bool {
        matches!(self, Self::Reference(ModelSlotRef::ModelJudge))
    }

    /// Whether this slot resolves to the parent session's active model.
    #[must_use]
    pub fn is_auto_resolve(&self) -> bool {
        matches!(self, Self::Reference(ModelSlotRef::AutoResolve))
    }

    /// Representative leaf model for the slot: the inline model, or the
    /// model-judge default model when the slot references `[models.model_judge]`.
    pub fn primary<'a>(
        &'a self,
        model_judge: Option<&'a ModelJudgeConfig>,
    ) -> anyhow::Result<&'a ModelConfig> {
        match self {
            Self::Inline(model) => Ok(model),
            Self::Reference(ModelSlotRef::ModelJudge) => model_judge
                .map(|model_judge| &model_judge.default)
                .context(
                    "invalid configuration: a model slot is set to \"model_judge\" but [models.model_judge] is not defined",
                ),
            Self::Reference(ModelSlotRef::AutoResolve) => anyhow::bail!(
                "invalid configuration: \"auto_resolve\" does not have a standalone leaf model"
            ),
        }
    }
}

/// Symbolic references usable in a model slot.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum ModelSlotRef {
    /// Resolve the slot through the shared `[models.model_judge]` definition.
    ModelJudge,
    /// Resolve spawned subagents to the parent session's active model config.
    AutoResolve,
}

/// How a model-judge slot turns one decision into a panel-judged one.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum ModelJudgeMode {
    /// Each panelist answers with a single message (one inference, no tools),
    /// and the panel/synthesis/default cycle runs on every model call within a
    /// turn. Cheap, fast, step-by-step second opinions. The historical default.
    #[default]
    OneShot,
    /// Each panelist runs a complete agentic turn (inference + tool loop) on the
    /// user's message once per turn, and the synthesis model judges the
    /// *outcomes* of those turns before handing guidance to the default model,
    /// which owns the real, user-visible execution. See [`PanelIsolation`] for
    /// how panelist tool execution is sandboxed.
    FullTurn,
}

/// Model-judge definition: a default model, a synthesis model, and the panel of
/// models whose responses are judged.
#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct ModelJudgeConfig {
    /// Whether panelists answer in one shot or run full agentic turns.
    #[serde(default)]
    pub mode: ModelJudgeMode,
    /// Model that produces the final, user-visible response from the synthesis.
    pub default: ModelConfig,
    /// Model that ranks the panel responses and writes the synthesis message.
    pub synthesis: ModelConfig,
    /// Panel of models the user message is multiplexed to.
    #[serde(default)]
    pub panel: Vec<ModelConfig>,
    /// How FullTurn panelist sub-sessions are sandboxed. Ignored under
    /// [`ModelJudgeMode::OneShot`] (one-shot panelists never execute tools).
    #[serde(default)]
    pub panel_isolation: PanelIsolation,
}

impl ModelJudgeConfig {
    /// Iterate every leaf model referenced by this model-judge definition.
    pub fn models(&self) -> impl Iterator<Item = &ModelConfig> {
        std::iter::once(&self.default)
            .chain(std::iter::once(&self.synthesis))
            .chain(self.panel.iter())
    }
}

#[derive(
    Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, PartialOrd, Ord, Hash,
)]
/// Provider family accepted by user config.
pub enum ConfiguredProvider {
    #[serde(rename = "anthropic")]
    Anthropic,
    #[serde(rename = "openai")]
    OpenAi,
    #[serde(rename = "openrouter")]
    OpenRouter,
    #[serde(rename = "google")]
    Google,
}

impl ConfiguredProvider {
    /// TOML section spelling for this provider.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Anthropic => "anthropic",
            Self::OpenAi => "openai",
            Self::OpenRouter => "openrouter",
            Self::Google => "google",
        }
    }

    /// Protocol provider kind used after config resolution.
    #[must_use]
    pub const fn provider_kind(self) -> ProviderKind {
        match self {
            Self::Anthropic => ProviderKind::Anthropic,
            Self::OpenAi => ProviderKind::OpenAi,
            Self::OpenRouter => ProviderKind::OpenRouter,
            Self::Google => ProviderKind::Google,
        }
    }

    /// Default API kind used by this provider.
    #[must_use]
    pub const fn api_kind(self) -> ApiKind {
        match self {
            Self::Anthropic => ApiKind::AnthropicMessages,
            Self::OpenAi => ApiKind::OpenAiResponses,
            Self::OpenRouter => ApiKind::OpenAiResponses,
            Self::Google => ApiKind::GoogleGenerateContent,
        }
    }

    /// Environment variable used as a fallback API key source.
    #[must_use]
    pub const fn api_key_env_var(self) -> &'static str {
        match self {
            Self::Anthropic => "ANTHROPIC_API_KEY",
            Self::OpenAi => "OPENAI_API_KEY",
            Self::OpenRouter => "OPENROUTER_API_KEY",
            Self::Google => "GEMINI_API_KEY",
        }
    }

    /// Default upstream base URL.
    #[must_use]
    pub const fn default_base_url(self) -> &'static str {
        match self {
            Self::Anthropic => "https://api.anthropic.com",
            Self::OpenAi => "https://api.openai.com",
            Self::OpenRouter => "https://openrouter.ai/api",
            Self::Google => "https://generativelanguage.googleapis.com/v1beta",
        }
    }
}

impl fmt::Display for ConfiguredProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Provider resilience policy shared by all provider families unless a
/// provider-specific override is configured.
pub struct ResilienceConfig {
    #[serde(default)]
    pub timeouts: ResilienceTimeoutsConfig,
    #[serde(default)]
    pub request_retry: RequestRetryConfig,
}

impl ResilienceConfig {
    fn validate(&self, path: &str) -> anyhow::Result<()> {
        self.timeouts.validate(&format!("{path}.timeouts"))?;
        self.request_retry
            .validate(&format!("{path}.request_retry"))?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Provider timeout settings, expressed in seconds.
pub struct ResilienceTimeoutsConfig {
    #[serde(default = "default_provider_connect_timeout_secs")]
    pub connect_secs: u64,
    #[serde(default = "default_provider_request_timeout_secs")]
    pub request_secs: u64,
    #[serde(default = "default_provider_stream_idle_timeout_secs")]
    pub stream_idle_secs: u64,
    /// One whole unary compaction request, response body included.
    #[serde(default = "default_provider_compact_timeout_secs")]
    pub compact_secs: u64,
}

impl Default for ResilienceTimeoutsConfig {
    fn default() -> Self {
        Self {
            connect_secs: DEFAULT_PROVIDER_CONNECT_TIMEOUT_SECS,
            request_secs: DEFAULT_PROVIDER_REQUEST_TIMEOUT_SECS,
            stream_idle_secs: DEFAULT_PROVIDER_STREAM_IDLE_TIMEOUT_SECS,
            compact_secs: DEFAULT_PROVIDER_COMPACT_TIMEOUT_SECS,
        }
    }
}

impl ResilienceTimeoutsConfig {
    fn validate(&self, path: &str) -> anyhow::Result<()> {
        validate_positive_u64(&format!("{path}.connect_secs"), self.connect_secs)?;
        validate_positive_u64(&format!("{path}.request_secs"), self.request_secs)?;
        validate_positive_u64(&format!("{path}.stream_idle_secs"), self.stream_idle_secs)?;
        validate_positive_u64(&format!("{path}.compact_secs"), self.compact_secs)?;
        // The connect timer runs inside both request timers and starts with
        // them; an equal or longer connect timeout can never fire, so the user
        // gets the enclosing timer's error for a connect fault.
        for (name, enclosing) in [
            ("request_secs", self.request_secs),
            ("compact_secs", self.compact_secs),
        ] {
            if self.connect_secs >= enclosing {
                anyhow::bail!(
                    "invalid configuration: {path}.connect_secs ({}s) must be less than {path}.{name} ({enclosing}s), which encloses it",
                    self.connect_secs,
                );
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Provider request retry policy. `max_attempts` includes the initial
/// request; retries stop when either the attempt budget or the backoff budget
/// `deadline_secs` is spent. `deadline_secs` caps the total time slept
/// between attempts, not wall time: time inside an attempt (bounded by
/// `timeouts`) never counts, so no attempt timeout can exhaust it.
pub struct RequestRetryConfig {
    #[serde(default = "default_provider_retry_max_attempts")]
    pub max_attempts: u32,
    #[serde(default = "default_provider_retry_deadline_secs")]
    pub deadline_secs: u64,
    #[serde(default = "default_provider_retry_base_backoff_ms")]
    pub base_backoff_ms: u64,
    #[serde(default = "default_provider_retry_max_backoff_secs")]
    pub max_backoff_secs: u64,
    #[serde(default = "default_provider_retry_jitter_pct")]
    pub jitter_pct: u32,
}

impl Default for RequestRetryConfig {
    fn default() -> Self {
        Self {
            max_attempts: DEFAULT_PROVIDER_RETRY_MAX_ATTEMPTS,
            deadline_secs: DEFAULT_PROVIDER_RETRY_DEADLINE_SECS,
            base_backoff_ms: DEFAULT_PROVIDER_RETRY_BASE_BACKOFF_MS,
            max_backoff_secs: DEFAULT_PROVIDER_RETRY_MAX_BACKOFF_SECS,
            jitter_pct: DEFAULT_PROVIDER_RETRY_JITTER_PCT,
        }
    }
}

impl RequestRetryConfig {
    fn validate(&self, path: &str) -> anyhow::Result<()> {
        validate_positive_u32(&format!("{path}.max_attempts"), self.max_attempts)?;
        validate_positive_u64(&format!("{path}.deadline_secs"), self.deadline_secs)?;
        validate_positive_u64(&format!("{path}.base_backoff_ms"), self.base_backoff_ms)?;
        validate_positive_u64(&format!("{path}.max_backoff_secs"), self.max_backoff_secs)?;
        if self.jitter_pct > 100 {
            anyhow::bail!("invalid configuration: {path}.jitter_pct must be in 0..=100");
        }
        let max_backoff_ms = self.max_backoff_secs.saturating_mul(1_000);
        if self.base_backoff_ms > max_backoff_ms {
            anyhow::bail!(
                "invalid configuration: {path}.base_backoff_ms ({}ms) must not exceed {path}.max_backoff_secs ({}s)",
                self.base_backoff_ms,
                self.max_backoff_secs
            );
        }
        let deadline_ms = self.deadline_secs.saturating_mul(1_000);
        if self.max_attempts > 1 && self.base_backoff_ms > deadline_ms {
            anyhow::bail!(
                "invalid configuration: {path}.deadline_secs ({}s) must admit at least one base backoff of {path}.base_backoff_ms ({}ms)",
                self.deadline_secs,
                self.base_backoff_ms
            );
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Partial provider-level override for the global resilience policy.
pub struct ResilienceOverrideConfig {
    #[serde(default)]
    pub timeouts: Option<ResilienceTimeoutsOverrideConfig>,
    #[serde(default)]
    pub request_retry: Option<RequestRetryOverrideConfig>,
}

impl ResilienceOverrideConfig {
    /// Apply this partial override to a concrete base resilience config.
    #[must_use]
    pub fn apply_to(self, mut base: ResilienceConfig) -> ResilienceConfig {
        if let Some(timeouts) = self.timeouts {
            base.timeouts = timeouts.apply_to(base.timeouts);
        }
        if let Some(request_retry) = self.request_retry {
            base.request_retry = request_retry.apply_to(base.request_retry);
        }
        base
    }

    fn validate(&self, path: &str) -> anyhow::Result<()> {
        if let Some(timeouts) = self.timeouts {
            timeouts.validate(&format!("{path}.timeouts"))?;
        }
        if let Some(request_retry) = self.request_retry {
            request_retry.validate(&format!("{path}.request_retry"))?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Partial provider-level timeout override.
pub struct ResilienceTimeoutsOverrideConfig {
    #[serde(default)]
    pub connect_secs: Option<u64>,
    #[serde(default)]
    pub request_secs: Option<u64>,
    #[serde(default)]
    pub stream_idle_secs: Option<u64>,
    #[serde(default)]
    pub compact_secs: Option<u64>,
}

impl ResilienceTimeoutsOverrideConfig {
    #[must_use]
    pub fn apply_to(self, mut base: ResilienceTimeoutsConfig) -> ResilienceTimeoutsConfig {
        if let Some(value) = self.connect_secs {
            base.connect_secs = value;
        }
        if let Some(value) = self.request_secs {
            base.request_secs = value;
        }
        if let Some(value) = self.stream_idle_secs {
            base.stream_idle_secs = value;
        }
        if let Some(value) = self.compact_secs {
            base.compact_secs = value;
        }
        base
    }

    fn validate(&self, path: &str) -> anyhow::Result<()> {
        validate_optional_positive_u64(&format!("{path}.connect_secs"), self.connect_secs)?;
        validate_optional_positive_u64(&format!("{path}.request_secs"), self.request_secs)?;
        validate_optional_positive_u64(&format!("{path}.stream_idle_secs"), self.stream_idle_secs)?;
        validate_optional_positive_u64(&format!("{path}.compact_secs"), self.compact_secs)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Partial provider-level retry override.
pub struct RequestRetryOverrideConfig {
    #[serde(default)]
    pub max_attempts: Option<u32>,
    #[serde(default)]
    pub deadline_secs: Option<u64>,
    #[serde(default)]
    pub base_backoff_ms: Option<u64>,
    #[serde(default)]
    pub max_backoff_secs: Option<u64>,
    #[serde(default)]
    pub jitter_pct: Option<u32>,
}

impl RequestRetryOverrideConfig {
    #[must_use]
    pub fn apply_to(self, mut base: RequestRetryConfig) -> RequestRetryConfig {
        if let Some(value) = self.max_attempts {
            base.max_attempts = value;
        }
        if let Some(value) = self.deadline_secs {
            base.deadline_secs = value;
        }
        if let Some(value) = self.base_backoff_ms {
            base.base_backoff_ms = value;
        }
        if let Some(value) = self.max_backoff_secs {
            base.max_backoff_secs = value;
        }
        if let Some(value) = self.jitter_pct {
            base.jitter_pct = value;
        }
        base
    }

    fn validate(&self, path: &str) -> anyhow::Result<()> {
        validate_optional_positive_u32(&format!("{path}.max_attempts"), self.max_attempts)?;
        validate_optional_positive_u64(&format!("{path}.deadline_secs"), self.deadline_secs)?;
        validate_optional_positive_u64(&format!("{path}.base_backoff_ms"), self.base_backoff_ms)?;
        validate_optional_positive_u64(&format!("{path}.max_backoff_secs"), self.max_backoff_secs)?;
        if self.jitter_pct.is_some_and(|value| value > 100) {
            anyhow::bail!("invalid configuration: {path}.jitter_pct must be in 0..=100");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Default)]
#[serde(deny_unknown_fields)]
/// Runtime connection settings for one provider.
pub struct ProviderConfig {
    #[serde(default)]
    pub base_url: Option<String>,
    /// Provider API key. For OpenAI, this is mutually exclusive with `oauth`.
    #[serde(default)]
    pub api_key: Option<String>,
    /// OpenAI OAuth credentials. Only accepted for `[providers.openai]`.
    /// When present, the provider uses `access_token` as the bearer token and
    /// routes `/v1/responses`, every path below that prefix, and
    /// `/chat/completions` through ChatGPT's Codex backend with top-level
    /// `instructions` and `store: false`.
    #[serde(default)]
    pub oauth: Option<OpenAiOAuthConfig>,
    /// Optional HTTP headers applied to every request the provider emits.
    /// Names collide case-insensitively; configured entries override any
    /// default or hardcoded provider header (Authorization, x-api-key, etc.).
    #[serde(default, skip_serializing_if = "IndexMap::is_empty")]
    pub headers: IndexMap<String, String>,
    /// Optional override for the sampling temperature. When unset, no
    /// temperature is sent to the provider. Must be in `0.0..=2.0`.
    #[serde(default)]
    pub temperature: Option<f32>,
    /// Which upstream provider OpenRouter should route to. Only accepted for
    /// `[providers.openrouter]`. When unset, OpenRouter picks freely.
    #[serde(default)]
    pub routing: Option<OpenRouterRouting>,
    /// OpenAI and OpenRouter only: the `strict` value sent on every function
    /// tool. Defaults to `false`. `true` requires every tool schema to list
    /// all properties in `required` and set `additionalProperties = false`;
    /// halter sends schemas unchanged, so one that does not qualify fails
    /// the request.
    #[serde(default)]
    pub strict_tools: Option<bool>,
    /// OpenAI and OpenRouter only: request
    /// `include: ["reasoning.encrypted_content"]` for models with a
    /// reasoning effort, so replayed reasoning items carry the model's
    /// encrypted reasoning on stateless requests. Defaults to `true`.
    #[serde(default)]
    pub include_encrypted_reasoning: Option<bool>,
    /// Partial override for the global `[resilience]` provider policy.
    #[serde(default)]
    pub resilience: Option<ResilienceOverrideConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// OpenAI OAuth credential bundle supplied by the user.
pub struct OpenAiOAuthConfig {
    /// Public OAuth client id that issued the token bundle.
    pub client_id: String,
    /// Bearer token sent to OpenAI OAuth provider requests.
    pub access_token: String,
    /// ID token retained with the bundle for caller-managed refresh/exchange flows.
    pub id_token: String,
    /// Refresh token retained with the bundle for caller-managed refresh flows.
    pub refresh_token: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Model name plus provider and optional runtime limits.
pub struct ModelConfig {
    pub provider: ConfiguredProvider,
    pub model: String,
    #[serde(default)]
    pub max_input_tokens: Option<u32>,
    #[serde(default)]
    pub max_output_tokens: Option<u32>,
    #[serde(default)]
    pub reasoning: Option<ReasoningEffort>,
    #[serde(default = "default_tokens_per_minute")]
    #[schemars(range(min = 1))]
    pub tokens_per_minute: Option<u64>,
}

#[derive(Debug, Clone, PartialEq)]
/// Provider settings after defaults, env fallbacks, and validation are applied.
pub struct ResolvedProviderConfig {
    pub provider: ConfiguredProvider,
    pub base_url: String,
    pub auth: ResolvedProviderAuth,
    /// Ordered list of user-configured headers. The runtime applies these
    /// over provider defaults using case-insensitive name matching.
    pub headers: Vec<(String, String)>,
    /// Sampling temperature forwarded to every request this provider emits.
    /// When unset, request bodies omit temperature and defer to the provider.
    pub temperature: Option<f32>,
    /// OpenRouter upstream routing preference forwarded as the `provider`
    /// object of every request this provider emits. Always `None` for
    /// providers other than OpenRouter.
    pub routing: Option<OpenRouterRouting>,
    /// `strict` value for function tools on Responses providers; `false`
    /// unless configured.
    pub strict_tools: bool,
    /// Whether Responses providers request encrypted reasoning content;
    /// `true` unless configured.
    pub include_encrypted_reasoning: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
/// Provider credential selected after config/env resolution.
pub enum ResolvedProviderAuth {
    /// Provider API key resolved from config or environment.
    ApiKey(String),
    /// OpenAI OAuth credentials resolved from `[providers.openai].oauth`.
    OpenAiOAuth(OpenAiOAuthConfig),
}

/// Resolve provider runtime settings from config plus an environment lookup.
///
/// Configured API keys win over environment variables. Empty strings are
/// treated as missing so accidental whitespace does not mask a fallback. For
/// OpenAI, configured OAuth credentials also win over the environment and are
/// mutually exclusive with a configured API key.
pub fn resolve_provider_runtime_config<F>(
    provider: ConfiguredProvider,
    configured: Option<&ProviderConfig>,
    mut lookup_env: F,
) -> anyhow::Result<ResolvedProviderConfig>
where
    F: FnMut(&str) -> anyhow::Result<Option<String>>,
{
    let base_url = configured
        .and_then(|config| config.base_url.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(provider.default_base_url())
        .to_owned();

    let configured_api_key = configured
        .and_then(|config| config.api_key.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned);
    let configured_oauth = configured.and_then(|config| config.oauth.as_ref());
    if configured_oauth.is_some() && provider != ConfiguredProvider::OpenAi {
        anyhow::bail!(
            "invalid configuration: providers.{provider}.oauth is only supported for providers.openai"
        );
    }
    if configured_api_key.is_some() && configured_oauth.is_some() {
        anyhow::bail!(
            "invalid configuration: configure either providers.openai.api_key or providers.openai.oauth, not both"
        );
    }
    if let Some(oauth) = configured_oauth {
        validate_openai_oauth_config(&format!("providers.{provider}.oauth"), oauth)?;
    }
    let env_api_key = if configured_api_key.is_some() || configured_oauth.is_some() {
        None
    } else {
        lookup_env(provider.api_key_env_var())?.and_then(|value| {
            let trimmed = value.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_owned())
        })
    };
    let auth = match (configured_api_key, configured_oauth) {
        (Some(api_key), None) => ResolvedProviderAuth::ApiKey(api_key),
        (None, Some(oauth)) => ResolvedProviderAuth::OpenAiOAuth(trimmed_openai_oauth(oauth)),
        (None, None) => ResolvedProviderAuth::ApiKey(
            env_api_key.with_context(|| missing_provider_credentials_message(provider))?,
        ),
        (Some(_), Some(_)) => unreachable!("configured api_key and oauth checked above"),
    };

    let headers = configured
        .map(|config| {
            config
                .headers
                .iter()
                .map(|(name, value)| (name.clone(), value.clone()))
                .collect()
        })
        .unwrap_or_default();

    let temperature = configured.and_then(|config| config.temperature);

    let routing = configured
        .and_then(|config| config.routing.as_ref())
        .map(|routing| {
            if provider != ConfiguredProvider::OpenRouter {
                anyhow::bail!(
                    "invalid configuration: providers.{provider}.routing is only supported for providers.openrouter"
                );
            }
            normalized_openrouter_routing(&format!("providers.{provider}.routing"), routing)
        })
        .transpose()?;

    Ok(ResolvedProviderConfig {
        provider,
        base_url,
        auth,
        headers,
        temperature,
        routing,
        strict_tools: configured.and_then(|config| config.strict_tools) == Some(true),
        include_encrypted_reasoning: configured
            .and_then(|config| config.include_encrypted_reasoning)
            != Some(false),
    })
}

fn validate_provider_config(name: &str, provider: &ProviderConfig) -> anyhow::Result<()> {
    validate_optional_string(
        &format!("providers.{name}.base_url"),
        provider.base_url.as_deref(),
    )?;
    validate_optional_string(
        &format!("providers.{name}.api_key"),
        provider.api_key.as_deref(),
    )?;
    if provider.oauth.is_some() && name != ConfiguredProvider::OpenAi.as_str() {
        anyhow::bail!(
            "invalid configuration: providers.{name}.oauth is only supported for providers.openai"
        );
    }
    if provider
        .api_key
        .as_deref()
        .is_some_and(|value| !value.trim().is_empty())
        && provider.oauth.is_some()
    {
        anyhow::bail!(
            "invalid configuration: configure either providers.openai.api_key or providers.openai.oauth, not both"
        );
    }
    if let Some(oauth) = &provider.oauth {
        validate_openai_oauth_config(&format!("providers.{name}.oauth"), oauth)?;
    }
    for (header_name, header_value) in &provider.headers {
        validate_required_string(&format!("providers.{name}.headers.<key>"), header_name)?;
        if !header_name
            .bytes()
            .all(|b| b.is_ascii_graphic() && b != b':')
        {
            anyhow::bail!(
                "invalid configuration: providers.{name}.headers name '{header_name}' is not a valid HTTP header name"
            );
        }
        validate_optional_string(
            &format!("providers.{name}.headers.{header_name}"),
            Some(header_value),
        )?;
    }
    validate_optional_temperature(
        &format!("providers.{name}.temperature"),
        provider.temperature,
    )?;
    if let Some(routing) = &provider.routing {
        if name != ConfiguredProvider::OpenRouter.as_str() {
            anyhow::bail!(
                "invalid configuration: providers.{name}.routing is only supported for providers.openrouter"
            );
        }
        normalized_openrouter_routing(&format!("providers.{name}.routing"), routing)?;
    }
    if name == ConfiguredProvider::Anthropic.as_str() || name == ConfiguredProvider::Google.as_str()
    {
        for (key, set) in [
            ("strict_tools", provider.strict_tools.is_some()),
            (
                "include_encrypted_reasoning",
                provider.include_encrypted_reasoning.is_some(),
            ),
        ] {
            if set {
                anyhow::bail!(
                    "invalid configuration: providers.{name}.{key} is only supported for providers.openai and providers.openrouter"
                );
            }
        }
    }
    if let Some(resilience) = &provider.resilience {
        resilience.validate(&format!("providers.{name}.resilience"))?;
    }
    Ok(())
}

fn trimmed_openai_oauth(oauth: &OpenAiOAuthConfig) -> OpenAiOAuthConfig {
    OpenAiOAuthConfig {
        client_id: oauth.client_id.trim().to_owned(),
        access_token: oauth.access_token.trim().to_owned(),
        id_token: oauth.id_token.trim().to_owned(),
        refresh_token: oauth.refresh_token.trim().to_owned(),
    }
}

fn missing_provider_credentials_message(provider: ConfiguredProvider) -> String {
    if provider == ConfiguredProvider::OpenAi {
        return format!(
            "missing credentials for provider '{}': set [providers.{}].api_key, [providers.{}].oauth, or {}",
            provider,
            provider,
            provider,
            provider.api_key_env_var()
        );
    }

    format!(
        "missing api key for provider '{}': set [providers.{}].api_key or {}",
        provider,
        provider,
        provider.api_key_env_var()
    )
}

fn validate_openai_oauth_config(path: &str, oauth: &OpenAiOAuthConfig) -> anyhow::Result<()> {
    validate_required_string(&format!("{path}.client_id"), &oauth.client_id)?;
    validate_required_string(&format!("{path}.access_token"), &oauth.access_token)?;
    validate_required_string(&format!("{path}.id_token"), &oauth.id_token)?;
    validate_required_string(&format!("{path}.refresh_token"), &oauth.refresh_token)?;
    Ok(())
}

/// Apply the shared [`OpenRouterRouting`] invariant, naming the config key the
/// bad value came from.
fn normalized_openrouter_routing(
    path: &str,
    routing: &OpenRouterRouting,
) -> anyhow::Result<OpenRouterRouting> {
    routing
        .normalized()
        .map_err(|error| anyhow::anyhow!("invalid configuration: {path}: {error}"))
}

fn validate_optional_temperature(path: &str, value: Option<f32>) -> anyhow::Result<()> {
    let Some(temperature) = value else {
        return Ok(());
    };
    if !temperature.is_finite() || !(0.0..=2.0).contains(&temperature) {
        anyhow::bail!("invalid configuration: {path} must be a finite value in 0.0..=2.0");
    }
    Ok(())
}

fn validate_model_slot(
    path: &str,
    slot: &ModelSlot,
    model_judge: Option<&ModelJudgeConfig>,
) -> anyhow::Result<()> {
    match slot {
        ModelSlot::Inline(model) => validate_model_config(path, model),
        ModelSlot::Reference(ModelSlotRef::ModelJudge) => {
            if model_judge.is_none() {
                anyhow::bail!(
                    "invalid configuration: {path} is set to \"model_judge\" but [models.model_judge] is not defined"
                );
            }
            Ok(())
        }
        ModelSlot::Reference(ModelSlotRef::AutoResolve) => {
            if path != "models.subagent" {
                anyhow::bail!(
                    "invalid configuration: {path} is set to \"auto_resolve\" but \"auto_resolve\" is only valid for models.subagent"
                );
            }
            Ok(())
        }
    }
}

fn validate_model_judge_config(path: &str, model_judge: &ModelJudgeConfig) -> anyhow::Result<()> {
    validate_model_config(&format!("{path}.default"), &model_judge.default)?;
    validate_model_config(&format!("{path}.synthesis"), &model_judge.synthesis)?;
    if model_judge.panel.is_empty() {
        anyhow::bail!("invalid configuration: {path}.panel must not be empty");
    }
    for (index, panelist) in model_judge.panel.iter().enumerate() {
        validate_model_config(&format!("{path}.panel[{index}]"), panelist)?;
    }
    Ok(())
}

fn validate_model_config(path: &str, model: &ModelConfig) -> anyhow::Result<()> {
    validate_required_string(&format!("{path}.model"), &model.model)?;
    validate_optional_positive_u32(&format!("{path}.max_input_tokens"), model.max_input_tokens)?;
    validate_optional_positive_u32(
        &format!("{path}.max_output_tokens"),
        model.max_output_tokens,
    )?;
    validate_optional_positive_u64(
        &format!("{path}.tokens_per_minute"),
        model.tokens_per_minute,
    )?;
    Ok(())
}

fn validate_required_string(path: &str, value: &str) -> anyhow::Result<()> {
    if value.trim().is_empty() {
        anyhow::bail!("invalid configuration: {path} must not be empty");
    }
    Ok(())
}

fn validate_optional_string(path: &str, value: Option<&str>) -> anyhow::Result<()> {
    if let Some(value) = value {
        validate_required_string(path, value)?;
    }
    Ok(())
}

fn validate_optional_positive_u32(path: &str, value: Option<u32>) -> anyhow::Result<()> {
    if matches!(value, Some(0)) {
        anyhow::bail!("invalid configuration: {path} must be greater than zero");
    }
    Ok(())
}

fn validate_optional_positive_u64(path: &str, value: Option<u64>) -> anyhow::Result<()> {
    if matches!(value, Some(0)) {
        anyhow::bail!("invalid configuration: {path} must be greater than zero");
    }
    Ok(())
}

fn validate_positive_u32(path: &str, value: u32) -> anyhow::Result<()> {
    if value == 0 {
        anyhow::bail!("invalid configuration: {path} must be greater than zero");
    }
    Ok(())
}

fn validate_positive_u64(path: &str, value: u64) -> anyhow::Result<()> {
    if value == 0 {
        anyhow::bail!("invalid configuration: {path} must be greater than zero");
    }
    Ok(())
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Resource search roots.
pub struct ResourcesConfig {
    #[serde(default)]
    pub skills: SearchRoots,
    #[serde(default)]
    pub plugins: SearchRoots,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Ordered filesystem roots searched by a loader.
pub struct SearchRoots {
    #[serde(default)]
    pub roots: Vec<PathBuf>,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// Which built-in system prompt a session starts from when no explicit
/// `system_prompt` override is set.
pub enum SystemPromptPreset {
    /// The general-purpose agent prompt (the default).
    #[default]
    General,
    /// The batteries-included coding-agent prompt — a quick on-ramp for SDK
    /// users who want a working coding agent.
    Coding,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Prompt-related config.
pub struct PromptsConfig {
    /// Which built-in system prompt to start from. Ignored when
    /// `system_prompt` is set.
    #[serde(default)]
    pub preset: SystemPromptPreset,
    /// Full override of the session system prompt. Wins over `preset`. When
    /// unset, the built-in prompt named by `preset` is used.
    #[serde(default)]
    pub system_prompt: Option<String>,
    /// Additional static system-prompt text appended after the resolved base
    /// prompt. Whitespace-only values are ignored by the session builder.
    #[serde(default)]
    pub append_system_prompt: Option<String>,
}

/// Tokens kept free below the model's input window when
/// `context.compaction_threshold` derives from `models.default.max_input_tokens`.
pub const COMPACTION_HEADROOM_TOKENS: u64 = 20_000;

#[derive(Debug, Clone, Copy, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
/// Which compaction strategy the runtime installs (`context.compaction`).
pub enum CompactionStrategyKind {
    /// Ask the session's own model for a context checkpoint and start the
    /// next window from that summary alone. The default.
    #[default]
    ModelSummary,
    /// Delegate the rewrite to the provider's native compaction. The default
    /// model's provider must support it, or building the harness fails.
    ProviderDefault,
    /// Wipe context and recover through notes, todos, and session history.
    CleanWindow,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Context window thresholds and the compaction strategy. Both thresholds
/// are optional; unset values derive from the default model's
/// `max_input_tokens` (see [`ContextConfig::resolve`]).
pub struct ContextConfig {
    /// Compact once the session's effective token count reaches this many
    /// tokens. Defaults to
    /// `models.default.max_input_tokens` minus [`COMPACTION_HEADROOM_TOKENS`];
    /// when neither is set, loading the config or building the harness fails.
    #[serde(default)]
    pub compaction_threshold: Option<u64>,
    /// Hard cap on the effective token count, enforced before every provider
    /// request once compaction has had its chance. Defaults to
    /// `models.default.max_input_tokens`; no cap when that is unset.
    #[serde(default)]
    pub max_tokens: Option<u64>,
    /// Which strategy rewrites the context once the threshold is reached.
    #[serde(default)]
    pub compaction: CompactionStrategyKind,
    /// Durable CleanWindow notes root, independent of session working directories.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes_root: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Context settings after the defaults derived from the default model's
/// input window are applied.
pub struct ResolvedContextConfig {
    pub compaction_threshold: u64,
    pub max_tokens: Option<u64>,
    pub compaction: CompactionStrategyKind,
}

impl ContextConfig {
    /// Resolve the thresholds against the default model's input window and
    /// check that they are coherent. This is the single door for the context
    /// invariants: [`HarnessConfig::validate`] calls it whenever the
    /// threshold is derivable, and config loading and `HalterBuilder::build`
    /// always do.
    pub fn resolve(&self, max_input_tokens: Option<u32>) -> anyhow::Result<ResolvedContextConfig> {
        if let Some(root) = &self.notes_root {
            anyhow::ensure!(
                !root.as_os_str().is_empty(),
                "invalid configuration: context.notes_root must not be empty"
            );
        }
        let window = max_input_tokens.map(u64::from);
        let compaction_threshold = match (self.compaction_threshold, window) {
            (Some(threshold), _) => threshold,
            (None, Some(window)) => window
                .checked_sub(COMPACTION_HEADROOM_TOKENS)
                .filter(|threshold| *threshold > 0)
                .with_context(|| {
                    format!(
                        "invalid configuration: models.default.max_input_tokens ({window}) must exceed {COMPACTION_HEADROOM_TOKENS} to derive context.compaction_threshold; set context.compaction_threshold explicitly"
                    )
                })?,
            (None, None) => anyhow::bail!(
                "invalid configuration: context.compaction_threshold is unset and models.default.max_input_tokens is unset; set one of them so compaction has a threshold"
            ),
        };
        if compaction_threshold == 0 {
            anyhow::bail!(
                "invalid configuration: context.compaction_threshold must be greater than zero"
            );
        }
        let max_tokens = self.max_tokens.or(window);
        if let Some(max_tokens) = max_tokens
            && max_tokens < compaction_threshold
        {
            anyhow::bail!(
                "invalid configuration: context.max_tokens ({max_tokens}) must be at least context.compaction_threshold ({compaction_threshold})"
            );
        }

        Ok(ResolvedContextConfig {
            compaction_threshold,
            max_tokens,
            compaction: self.compaction,
        })
    }
}

const fn default_tokens_per_minute() -> Option<u64> {
    Some(500_000)
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Built-in tool selection and the bound on tool output.
pub struct ToolsConfig {
    #[serde(default)]
    pub enabled: Vec<String>,
    /// Largest tool result, in bytes of the text the model reads, that enters
    /// the context whole. A larger result keeps its head and tail around a
    /// marker line and its full text is written under `output_dir`. `0`
    /// disables the bound.
    #[serde(default = "default_max_output_bytes")]
    pub max_output_bytes: usize,
    /// Directory for the full text of elided results, written as
    /// `<output_dir>/<sanitized session id>/<message id>.txt`. Defaults to
    /// `halter-<user>/tool-output` under the system temporary directory,
    /// which the read tools can reach by default. A relative path is resolved
    /// against the process working directory when the runtime is built.
    #[serde(default)]
    pub output_dir: Option<PathBuf>,
}

impl Default for ToolsConfig {
    fn default() -> Self {
        Self {
            enabled: Vec::new(),
            max_output_bytes: default_max_output_bytes(),
            output_dir: None,
        }
    }
}

const fn default_max_output_bytes() -> usize {
    50 * 1024
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Policy settings applied by built-in tools.
pub struct PolicyConfig {
    #[serde(default = "default_write_roots")]
    pub allowed_write_roots: Vec<PathBuf>,
    /// Roots the read tools may resolve under. Empty (the default) keeps the
    /// built-in roots — the working directory and the temporary directory —
    /// and an explicit list replaces them. Either way the runtime also reads
    /// under every entry in `allowed_write_roots`.
    #[serde(default)]
    pub allowed_read_roots: Vec<PathBuf>,
    /// Globs denied to both read and write tools regardless of the configured
    /// roots. `None` keeps the built-in patterns (`**/.ssh/**`, `**/.aws/**`,
    /// `**/.secrets`, `/etc/shadow*`); an explicit list replaces them, and an
    /// empty list disables the check for deliberately unguarded deployments.
    #[serde(default)]
    pub sensitive_path_patterns: Option<Vec<String>>,
    #[serde(default = "default_max_read_bytes")]
    pub max_read_bytes: usize,
    #[serde(default = "default_max_subagent_depth")]
    pub max_subagent_depth: u32,
    #[serde(default = "default_max_concurrent_subagents")]
    pub max_concurrent_subagents: usize,
    /// Longest `timeout_ms` a model may pass to `shell`, `pty`, `wait_agent`
    /// or `close_agent`; larger values are rejected with the maximum named.
    #[serde(default = "default_max_tool_timeout_secs")]
    pub max_tool_timeout_secs: u64,
    #[serde(default)]
    pub shell: ShellPolicyConfig,
    #[serde(default)]
    pub network: NetworkPolicyConfig,
}

impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            allowed_write_roots: default_write_roots(),
            allowed_read_roots: Vec::new(),
            sensitive_path_patterns: None,
            max_read_bytes: default_max_read_bytes(),
            max_subagent_depth: default_max_subagent_depth(),
            max_concurrent_subagents: default_max_concurrent_subagents(),
            max_tool_timeout_secs: default_max_tool_timeout_secs(),
            shell: ShellPolicyConfig::default(),
            network: NetworkPolicyConfig::default(),
        }
    }
}

/// `.` and `<temp dir>/halter`; mirrors `halter_tools::default_write_root`,
/// which also creates the scratch root on first use.
fn default_write_roots() -> Vec<PathBuf> {
    vec![PathBuf::from("."), std::env::temp_dir().join("halter")]
}

const fn default_max_read_bytes() -> usize {
    1_048_576
}

const fn default_max_subagent_depth() -> u32 {
    3
}

const fn default_max_tool_timeout_secs() -> u64 {
    3_600
}

const fn default_max_concurrent_subagents() -> usize {
    8
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Shell tool policy.
pub struct ShellPolicyConfig {
    #[serde(default = "default_shell_enabled")]
    pub enabled: bool,
    /// Allow patterns every command the shell tools run must match:
    /// whitespace-separated globs over argv words, a trailing `*` matching any
    /// remaining words. `["*"]` allows anything; `[]` denies every command.
    #[serde(default = "default_shell_allow")]
    pub allow: Vec<String>,
    #[serde(default = "default_shell_timeout_secs")]
    pub timeout_secs: u64,
}

impl Default for ShellPolicyConfig {
    fn default() -> Self {
        Self {
            enabled: default_shell_enabled(),
            allow: default_shell_allow(),
            timeout_secs: default_shell_timeout_secs(),
        }
    }
}

const fn default_shell_enabled() -> bool {
    true
}

/// Mirrors `halter_tools::default_shell_allow` (this crate does not depend on
/// halter-tools).
fn default_shell_allow() -> Vec<String> {
    ["git *", "cargo *", "rg *", "ls *", "find *", "true", "cd *"]
        .map(str::to_owned)
        .to_vec()
}

const fn default_shell_timeout_secs() -> u64 {
    30
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq, Default)]
#[serde(deny_unknown_fields)]
/// Network tool policy.
pub struct NetworkPolicyConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub allowed_hosts: Vec<String>,
    /// Loopback sidecar allowlist. Accepts the legacy TOML key
    /// `allowed_loopback_services` as an alias (Phase 1 rename).
    #[serde(default, alias = "allowed_loopback_services")]
    pub allowed_loopback: Vec<LoopbackAllowConfig>,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// One loopback host/port exception.
pub struct LoopbackAllowConfig {
    pub host: String,
    #[serde(default)]
    pub port: Option<u16>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
/// Session persistence backend selected by config.
pub enum SessionBackend {
    #[default]
    Memory,
    #[cfg(feature = "sqlite")]
    Sqlite,
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Session persistence settings.
pub struct SessionsConfig {
    #[serde(default)]
    pub backend: SessionBackend,
    #[serde(default)]
    pub sqlite_path: Option<PathBuf>,
}

impl Default for SessionsConfig {
    fn default() -> Self {
        Self {
            backend: SessionBackend::Memory,
            sqlite_path: None,
        }
    }
}

impl SessionsConfig {
    fn validate(&self) -> anyhow::Result<()> {
        if let Some(path) = &self.sqlite_path
            && path.as_os_str().is_empty()
        {
            anyhow::bail!("invalid configuration: sessions.sqlite_path must not be empty");
        }

        #[cfg(feature = "sqlite")]
        if self.sqlite_path.is_some() && self.backend != SessionBackend::Sqlite {
            anyhow::bail!(
                "invalid configuration: sessions.sqlite_path requires sessions.backend = 'sqlite'"
            );
        }

        #[cfg(not(feature = "sqlite"))]
        if self.sqlite_path.is_some() {
            anyhow::bail!(
                "invalid configuration: sessions.sqlite_path requires the 'sqlite' cargo feature"
            );
        }

        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, JsonSchema, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
/// Runtime process and tracing settings.
pub struct RuntimeConfig {
    #[serde(default)]
    pub working_dir: Option<PathBuf>,
    /// Directory where full per-session traces are written as `<session_id>.txt`
    /// JSONL files. Each file begins with a header line describing the session
    /// blueprint and is followed by one JSON-encoded `SessionEvent` per line —
    /// enough to debug a run and to rebuild session state offline.
    #[serde(default)]
    pub traces_dir: Option<PathBuf>,
    #[serde(default)]
    pub subagent_event_forwarding: SubagentEventForwarding,
    #[serde(default = "default_subagent_event_forwarding_cap")]
    pub subagent_event_forwarding_cap: u64,
}

impl Default for RuntimeConfig {
    fn default() -> Self {
        Self {
            working_dir: None,
            traces_dir: None,
            subagent_event_forwarding: SubagentEventForwarding::Off,
            subagent_event_forwarding_cap: default_subagent_event_forwarding_cap(),
        }
    }
}

impl RuntimeConfig {
    fn validate(&self) -> anyhow::Result<()> {
        if let Some(path) = &self.traces_dir
            && path.as_os_str().is_empty()
        {
            anyhow::bail!("invalid configuration: runtime.traces_dir must not be empty");
        }
        Ok(())
    }
}

const fn default_subagent_event_forwarding_cap() -> u64 {
    100_000
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tools_config_bounds_output_by_default_and_parses_overrides() {
        let parse = |text: &str| toml::from_str::<ToolsConfig>(text);
        for (text, max_output_bytes, output_dir) in [
            ("", 51_200, None),
            ("enabled = [\"read\"]", 51_200, None),
            ("max_output_bytes = 0", 0, None),
            (
                "max_output_bytes = 8\noutput_dir = \"/var/out\"",
                8,
                Some(PathBuf::from("/var/out")),
            ),
        ] {
            let config = parse(text).expect("parse tools config");
            assert_eq!(config.max_output_bytes, max_output_bytes);
            assert_eq!(config.output_dir, output_dir);
        }
        assert_eq!(parse("").expect("parse"), ToolsConfig::default());
        assert!(parse("max_output_bytes = -1").is_err());
        assert!(parse("max_output = 1").is_err());
    }

    #[test]
    fn config_requires_models_default() {
        let error = HarnessConfig::default()
            .validate()
            .expect_err("validation should fail");

        assert!(
            error
                .to_string()
                .contains("invalid configuration: [models.default] is required")
        );
    }

    #[test]
    fn inline_model_slot_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"
"#,
        )
        .expect("parse config");

        assert!(matches!(parsed.models.default, Some(ModelSlot::Inline(_))));
        assert_eq!(
            parsed.default_model().expect("default model").model,
            "gpt-5"
        );
        parsed.validate().expect("config should validate");
    }

    #[test]
    fn reasoning_efforts_parse_from_toml() {
        let cases = [
            ("none", ReasoningEffort::None),
            ("minimal", ReasoningEffort::Minimal),
            ("low", ReasoningEffort::Low),
            ("medium", ReasoningEffort::Medium),
            ("high", ReasoningEffort::High),
            ("xhigh", ReasoningEffort::Xhigh),
            ("max", ReasoningEffort::Max),
        ];

        for (wire_value, expected) in cases {
            let model: ModelConfig = toml::from_str(&format!(
                r#"
provider = "openai"
model = "gpt-5"
reasoning = "{wire_value}"
"#
            ))
            .expect("parse model reasoning effort");

            assert_eq!(model.reasoning, Some(expected), "{wire_value}");
        }
    }

    #[test]
    fn reasoning_effort_rejects_unknown_toml_value() {
        let error = toml::from_str::<ModelConfig>(
            r#"
provider = "openai"
model = "gpt-5"
reasoning = "non"
"#,
        )
        .expect_err("unknown reasoning effort should fail");

        assert!(error.to_string().contains("unknown variant `non`"));
    }

    #[test]
    fn model_judge_model_slot_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
default = "model_judge"
subagent = "model_judge"

[models.model_judge.default]
provider = "anthropic"
model = "claude-default"

[models.model_judge.synthesis]
provider = "openai"
model = "synthesis-5"

[[models.model_judge.panel]]
provider = "openai"
model = "panel-a"

[[models.model_judge.panel]]
provider = "openrouter"
model = "panel-b"

[providers.openai]
api_key = "openai-key"

[providers.anthropic]
api_key = "anthropic-key"

[providers.openrouter]
api_key = "openrouter-key"
"#,
        )
        .expect("parse config");

        let default = parsed.default_slot().expect("default slot");
        assert!(default.is_model_judge());
        assert!(
            parsed
                .subagent_slot()
                .is_some_and(ModelSlot::is_model_judge)
        );

        let model_judge = parsed.model_judge().expect("model_judge config");
        assert_eq!(model_judge.default.model, "claude-default");
        assert_eq!(model_judge.synthesis.model, "synthesis-5");
        assert_eq!(model_judge.panel.len(), 2);
        // Omitted mode/panel_isolation fall back to the backward-compatible
        // OneShot + ReadOnly defaults.
        assert_eq!(model_judge.mode, ModelJudgeMode::OneShot);
        assert_eq!(model_judge.panel_isolation, PanelIsolation::ReadOnly);

        // Representative leaf model is the model-judge default model.
        assert_eq!(
            parsed.default_model().expect("default model").model,
            "claude-default"
        );
        // Every leaf family is surfaced for credential resolution.
        assert_eq!(
            parsed.referenced_providers(),
            vec![
                ConfiguredProvider::Anthropic,
                ConfiguredProvider::OpenAi,
                ConfiguredProvider::OpenRouter,
            ]
        );

        parsed.validate().expect("config should validate");
    }

    #[test]
    fn auto_resolve_subagent_slot_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
subagent = "auto_resolve"

[models.default]
provider = "openai"
model = "gpt-default"

[providers.openai]
api_key = "openai-key"
"#,
        )
        .expect("parse config");

        let subagent = parsed.subagent_slot().expect("subagent slot");
        assert!(subagent.is_auto_resolve());
        assert!(parsed.subagent_model().is_none());
        assert_eq!(
            parsed.referenced_providers(),
            vec![ConfiguredProvider::OpenAi]
        );

        parsed.validate().expect("config should validate");
    }

    #[test]
    fn auto_resolve_is_rejected_for_default_slot() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
default = "auto_resolve"
"#,
        )
        .expect("parse config");

        let error = parsed
            .validate()
            .expect_err("default auto_resolve should fail");

        assert!(error.to_string().contains("models.default"));
        assert!(error.to_string().contains("models.subagent"));
    }

    #[test]
    fn full_turn_model_judge_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
default = "model_judge"

[models.model_judge]
mode = "full_turn"
panel_isolation = "worktree"

[models.model_judge.default]
provider = "anthropic"
model = "claude-default"

[models.model_judge.synthesis]
provider = "openai"
model = "synthesis-5"

[[models.model_judge.panel]]
provider = "openai"
model = "panel-a"

[providers.openai]
api_key = "openai-key"

[providers.anthropic]
api_key = "anthropic-key"
"#,
        )
        .expect("parse config");

        let model_judge = parsed.model_judge().expect("model_judge config");
        assert_eq!(model_judge.mode, ModelJudgeMode::FullTurn);
        assert_eq!(model_judge.panel_isolation, PanelIsolation::Worktree);
        parsed.validate().expect("config should validate");
    }

    #[test]
    fn model_judge_reference_requires_model_judge_block() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
default = "model_judge"

[providers.openai]
api_key = "test-key"
"#,
        )
        .expect("parse config");

        let error = parsed
            .validate()
            .expect_err("missing model_judge block should fail");
        assert!(
            error.to_string().contains(
                "models.default is set to \"model_judge\" but [models.model_judge] is not defined"
            ),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn model_judge_requires_non_empty_panel() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models]
default = "model_judge"

[models.model_judge.default]
provider = "openai"
model = "gpt-5"

[models.model_judge.synthesis]
provider = "openai"
model = "synthesis-5"

[providers.openai]
api_key = "test-key"
"#,
        )
        .expect("parse config");

        let error = parsed.validate().expect_err("empty panel should fail");
        assert!(
            error
                .to_string()
                .contains("models.model_judge.panel must not be empty"),
            "unexpected error: {error}"
        );
    }

    #[test]
    fn model_config_validates_tokens_per_minute() {
        let cases = [
            ("unset", None, None),
            ("one", Some(1), None),
            ("default", Some(500_000), None),
            (
                "zero",
                Some(0),
                Some("models.default.tokens_per_minute must be greater than zero"),
            ),
        ];

        for (name, tokens_per_minute, want_error) in cases {
            let model = ModelConfig {
                provider: ConfiguredProvider::OpenAi,
                model: "gpt-5".to_owned(),
                max_input_tokens: None,
                max_output_tokens: None,
                reasoning: None,
                tokens_per_minute,
            };

            let result = validate_model_config("models.default", &model);

            match want_error {
                Some(want_error) => {
                    let error = result.expect_err("validation should fail");
                    assert!(
                        error.to_string().contains(want_error),
                        "{name}: unexpected error: {error}"
                    );
                }
                None => result.expect("validation should pass"),
            }
        }
    }

    #[test]
    fn resilience_config_defaults_match_provider_policy_defaults() {
        let config = ResilienceConfig::default();

        assert_eq!(
            config.timeouts.connect_secs,
            DEFAULT_PROVIDER_CONNECT_TIMEOUT_SECS
        );
        assert_eq!(
            config.timeouts.request_secs,
            DEFAULT_PROVIDER_REQUEST_TIMEOUT_SECS
        );
        assert_eq!(
            config.timeouts.stream_idle_secs,
            DEFAULT_PROVIDER_STREAM_IDLE_TIMEOUT_SECS
        );
        assert_eq!(
            config.request_retry.max_attempts,
            DEFAULT_PROVIDER_RETRY_MAX_ATTEMPTS
        );
        assert_eq!(
            config.request_retry.deadline_secs,
            DEFAULT_PROVIDER_RETRY_DEADLINE_SECS
        );
        assert_eq!(
            config.request_retry.base_backoff_ms,
            DEFAULT_PROVIDER_RETRY_BASE_BACKOFF_MS
        );
        assert_eq!(
            config.request_retry.max_backoff_secs,
            DEFAULT_PROVIDER_RETRY_MAX_BACKOFF_SECS
        );
        assert_eq!(
            config.request_retry.jitter_pct,
            DEFAULT_PROVIDER_RETRY_JITTER_PCT
        );
    }

    #[test]
    fn resilience_config_partial_toml_uses_defaults_for_omitted_fields() {
        let parsed: ResilienceConfig = toml::from_str(
            r#"
[timeouts]
connect_secs = 3

[request_retry]
max_attempts = 2
"#,
        )
        .expect("parse resilience config");

        assert_eq!(parsed.timeouts.connect_secs, 3);
        assert_eq!(
            parsed.timeouts.request_secs,
            DEFAULT_PROVIDER_REQUEST_TIMEOUT_SECS
        );
        assert_eq!(parsed.request_retry.max_attempts, 2);
        assert_eq!(
            parsed.request_retry.base_backoff_ms,
            DEFAULT_PROVIDER_RETRY_BASE_BACKOFF_MS
        );
    }

    #[test]
    fn request_retry_cross_field_validation() {
        let cases = [
            ("defaults valid", RequestRetryConfig::default(), None),
            (
                "base backoff above max backoff",
                RequestRetryConfig {
                    base_backoff_ms: 31_000,
                    max_backoff_secs: 30,
                    ..RequestRetryConfig::default()
                },
                Some("base_backoff_ms (31000ms) must not exceed"),
            ),
            (
                "deadline below one base backoff",
                RequestRetryConfig {
                    base_backoff_ms: 2_000,
                    deadline_secs: 1,
                    max_attempts: 3,
                    ..RequestRetryConfig::default()
                },
                Some("deadline_secs (1s) must admit at least one base backoff"),
            ),
            (
                "single attempt never backs off",
                RequestRetryConfig {
                    base_backoff_ms: 2_000,
                    deadline_secs: 1,
                    max_attempts: 1,
                    ..RequestRetryConfig::default()
                },
                None,
            ),
        ];

        for (name, config, want_error) in cases {
            let result = config.validate("resilience.request_retry");
            match want_error {
                Some(fragment) => {
                    let error = result.expect_err(name).to_string();
                    assert!(
                        error.contains(fragment),
                        "{name}: unexpected error: {error}"
                    );
                }
                None => result.unwrap_or_else(|error| panic!("{name}: {error}")),
            }
        }
    }

    #[test]
    fn effective_provider_resilience_cross_field_conflict_rejected() {
        // The override alone passes its positive-value checks; only the
        // merged (global + override) config exposes the cross-field conflict.
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"

[providers.openai.resilience.request_retry]
base_backoff_ms = 40000
"#,
        )
        .expect("parse config");

        let error = parsed.validate().expect_err("effective config must fail");
        let rendered = error.to_string();
        assert!(
            rendered.contains("providers.openai.resilience (effective)")
                && rendered.contains("must not exceed"),
            "unexpected error: {rendered}"
        );
    }

    /// `connect_secs` must be strictly inside `request_secs` and
    /// `compact_secs`, checked over the defaults, user-supplied globals, and
    /// the effective provider override. Mutations killed: deleting the check
    /// (every rejected row); `>=` to `>` (the "equal" rows); dropping the
    /// `compact_secs` pair ("compact equal"); validating only the global block
    /// (the override row, whose override alone is valid).
    #[test]
    fn connect_timeout_must_be_inside_request_timeout() {
        let cases = [
            ("defaults", "", None),
            (
                "user global valid",
                "[resilience.timeouts]\nconnect_secs = 5\nrequest_secs = 6\n",
                None,
            ),
            (
                "user global equal",
                "[resilience.timeouts]\nconnect_secs = 30\nrequest_secs = 30\n",
                Some(
                    "resilience.timeouts.connect_secs (30s) must be less than resilience.timeouts.request_secs (30s)",
                ),
            ),
            (
                "user global inverted",
                "[resilience.timeouts]\nconnect_secs = 90\n",
                Some(
                    "resilience.timeouts.connect_secs (90s) must be less than resilience.timeouts.request_secs (60s)",
                ),
            ),
            (
                "compact equal",
                "[resilience.timeouts]\nconnect_secs = 30\nrequest_secs = 31\ncompact_secs = 30\n",
                Some(
                    "resilience.timeouts.connect_secs (30s) must be less than resilience.timeouts.compact_secs (30s)",
                ),
            ),
            (
                "provider override inverts the effective config",
                "[providers.openai.resilience.timeouts]\nrequest_secs = 5\n",
                Some(
                    "providers.openai.resilience (effective).timeouts.connect_secs (10s) must be less than",
                ),
            ),
        ];
        for (name, extra, want_error) in cases {
            let toml = format!(
                "version = 1\n\n[models.default]\nprovider = \"openai\"\nmodel = \"gpt-5\"\n\n[providers.openai]\napi_key = \"test-key\"\n\n{extra}"
            );
            let parsed: HarnessConfig = toml::from_str(&toml).expect(name);
            match (parsed.validate(), want_error) {
                (Ok(()), None) => {}
                (Err(error), Some(fragment)) => {
                    let rendered = error.to_string();
                    assert!(rendered.contains(fragment), "{name}: {rendered}");
                }
                (Ok(()), Some(_)) => panic!("{name}: expected a validation error"),
                (Err(error), None) => panic!("{name}: {error:#}"),
            }
        }
    }

    #[test]
    fn model_slot_inline_typo_names_offending_field() {
        let error = toml::from_str::<HarnessConfig>(
            r#"
version = 1

[models.default]
provider = "openai"
modle = "gpt-5"
"#,
        )
        .expect_err("typo'd model field must fail");

        let rendered = error.to_string();
        assert!(
            rendered.contains("modle"),
            "error should name the typo'd key: {rendered}"
        );
    }

    #[test]
    fn model_slot_string_forms_parse_and_unknown_strings_are_rejected() {
        for (raw, want) in [
            ("model_judge", ModelSlotRef::ModelJudge),
            ("auto_resolve", ModelSlotRef::AutoResolve),
        ] {
            let parsed: ModelsConfig =
                toml::from_str(&format!("default = \"{raw}\"")).expect("parse reference slot");
            assert_eq!(parsed.default, Some(ModelSlot::Reference(want)), "{raw}");
        }

        let error = toml::from_str::<ModelsConfig>("default = \"banana\"")
            .expect_err("unknown reference string must fail");
        let rendered = error.to_string();
        assert!(
            rendered.contains("model_judge") && rendered.contains("auto_resolve"),
            "error should list the accepted reference strings: {rendered}"
        );
    }

    #[test]
    fn provider_resilience_override_inherits_global_resilience_values() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[resilience.timeouts]
request_secs = 120

[resilience.request_retry]
deadline_secs = 90
base_backoff_ms = 750

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"

[providers.openai.resilience.request_retry]
max_attempts = 2
"#,
        )
        .expect("parse config");

        parsed.validate().expect("config should validate");
        let effective = parsed.resilience_for(ConfiguredProvider::OpenAi);

        assert_eq!(effective.timeouts.request_secs, 120);
        assert_eq!(effective.request_retry.deadline_secs, 90);
        assert_eq!(effective.request_retry.base_backoff_ms, 750);
        assert_eq!(effective.request_retry.max_attempts, 2);
    }

    #[test]
    fn provider_resilience_override_can_apply_timeouts_and_retry_together() {
        let base = ResilienceConfig {
            timeouts: ResilienceTimeoutsConfig {
                connect_secs: 10,
                request_secs: 60,
                stream_idle_secs: 60,
                compact_secs: 300,
            },
            request_retry: RequestRetryConfig {
                max_attempts: 5,
                deadline_secs: 60,
                base_backoff_ms: 500,
                max_backoff_secs: 30,
                jitter_pct: 25,
            },
        };
        let override_config = ResilienceOverrideConfig {
            timeouts: Some(ResilienceTimeoutsOverrideConfig {
                request_secs: Some(120),
                ..ResilienceTimeoutsOverrideConfig::default()
            }),
            request_retry: Some(RequestRetryOverrideConfig {
                max_attempts: Some(2),
                jitter_pct: Some(0),
                ..RequestRetryOverrideConfig::default()
            }),
        };

        let effective = override_config.apply_to(base);

        assert_eq!(effective.timeouts.connect_secs, 10);
        assert_eq!(effective.timeouts.request_secs, 120);
        assert_eq!(effective.timeouts.stream_idle_secs, 60);
        assert_eq!(effective.request_retry.max_attempts, 2);
        assert_eq!(effective.request_retry.deadline_secs, 60);
        assert_eq!(effective.request_retry.jitter_pct, 0);
    }

    #[test]
    fn resilience_schema_keeps_defaulted_leaf_fields_optional() {
        let schema = schemars::schema_for!(ResilienceConfig);
        let value = serde_json::to_value(schema).expect("schema json");

        let definitions = value
            .get("definitions")
            .and_then(serde_json::Value::as_object)
            .expect("schema definitions");
        for type_name in ["ResilienceTimeoutsConfig", "RequestRetryConfig"] {
            let required = definitions
                .get(type_name)
                .and_then(|schema| schema.get("required"))
                .and_then(serde_json::Value::as_array)
                .cloned()
                .unwrap_or_default();

            assert!(
                required.is_empty(),
                "{type_name} should not require defaulted fields: {required:?}"
            );
        }
    }

    #[test]
    fn resilience_blocks_reject_unknown_fields() {
        let cases = [
            (
                "timeouts",
                r#"
[timeouts]
connect_secs = 3
unknown = 1
"#,
            ),
            (
                "request_retry",
                r#"
[request_retry]
max_attempts = 2
unknown = 1
"#,
            ),
        ];

        for (name, toml) in cases {
            let error = toml::from_str::<ResilienceConfig>(toml)
                .expect_err("unknown resilience field should fail");

            assert!(
                error.to_string().contains("unknown field"),
                "{name}: unexpected error: {error}"
            );
        }
    }

    #[test]
    fn resilience_config_rejects_zero_and_out_of_range_values() {
        let cases = [
            (
                "global timeout",
                r#"
version = 1

[resilience.timeouts]
request_secs = 0

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"
"#,
                "resilience.timeouts.request_secs must be greater than zero",
            ),
            (
                "global jitter",
                r#"
version = 1

[resilience.request_retry]
jitter_pct = 101

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"
"#,
                "resilience.request_retry.jitter_pct must be in 0..=100",
            ),
            (
                "provider override",
                r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"

[providers.openai.resilience.timeouts]
stream_idle_secs = 0
"#,
                "providers.openai.resilience.timeouts.stream_idle_secs must be greater than zero",
            ),
        ];

        for (name, toml, want) in cases {
            let parsed: HarnessConfig = toml::from_str(toml).expect("parse config");
            let error = parsed.validate().expect_err("validation should fail");
            assert!(
                error.to_string().contains(want),
                "{name}: unexpected error: {error}"
            );
        }
    }

    // Kills: dropping either `validate_positive_u64` call in `validate`.
    #[test]
    fn policy_timeouts_must_be_positive() {
        let config = |policy: &str| {
            format!(
                "version = 1\n\n{policy}\n\n[models.default]\nprovider = \"openai\"\nmodel = \"gpt-5\"\n\n[providers.openai]\napi_key = \"test-key\"\n"
            )
        };
        let cases = [
            (
                "shell zero",
                "[policy.shell]\ntimeout_secs = 0",
                Some("policy.shell.timeout_secs must be greater than zero"),
            ),
            (
                "ceiling zero",
                "[policy]\nmax_tool_timeout_secs = 0",
                Some("policy.max_tool_timeout_secs must be greater than zero"),
            ),
            ("shell one", "[policy.shell]\ntimeout_secs = 1", None),
            ("ceiling one", "[policy]\nmax_tool_timeout_secs = 1", None),
        ];

        for (name, policy, want) in cases {
            let parsed: HarnessConfig = toml::from_str(&config(policy)).expect("parse config");
            match (parsed.validate(), want) {
                (Ok(()), None) => {}
                (Err(error), Some(want)) => assert!(
                    error.to_string().contains(want),
                    "{name}: unexpected error: {error}"
                ),
                (outcome, want) => panic!("{name}: got {outcome:?}, wanted {want:?}"),
            }
        }
    }

    #[test]
    fn provider_resolution_uses_configured_api_key_before_env() {
        let resolved = resolve_provider_runtime_config(
            ConfiguredProvider::OpenAi,
            Some(&ProviderConfig {
                base_url: Some("https://proxy.example.com".to_owned()),
                api_key: Some("configured-key".to_owned()),
                ..ProviderConfig::default()
            }),
            |_| Ok(Some("env-key".to_owned())),
        )
        .expect("resolve provider");

        assert_eq!(resolved.base_url, "https://proxy.example.com");
        assert_eq!(
            resolved.auth,
            ResolvedProviderAuth::ApiKey("configured-key".to_owned())
        );
        assert_eq!(resolved.temperature, None);
    }

    #[test]
    fn provider_resolution_uses_configured_openai_oauth_before_env() {
        let resolved = resolve_provider_runtime_config(
            ConfiguredProvider::OpenAi,
            Some(&ProviderConfig {
                base_url: Some("https://proxy.example.com".to_owned()),
                oauth: Some(OpenAiOAuthConfig {
                    client_id: " client ".to_owned(),
                    access_token: " access-token ".to_owned(),
                    id_token: " id-token ".to_owned(),
                    refresh_token: " refresh-token ".to_owned(),
                }),
                ..ProviderConfig::default()
            }),
            |_| Ok(Some("env-key".to_owned())),
        )
        .expect("resolve provider");

        assert_eq!(resolved.base_url, "https://proxy.example.com");
        assert_eq!(
            resolved.auth,
            ResolvedProviderAuth::OpenAiOAuth(OpenAiOAuthConfig {
                client_id: "client".to_owned(),
                access_token: "access-token".to_owned(),
                id_token: "id-token".to_owned(),
                refresh_token: "refresh-token".to_owned(),
            })
        );
    }

    #[test]
    fn provider_resolution_rejects_openai_api_key_and_oauth() {
        let error = resolve_provider_runtime_config(
            ConfiguredProvider::OpenAi,
            Some(&ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                oauth: Some(openai_oauth_config()),
                ..ProviderConfig::default()
            }),
            |_| Ok(None),
        )
        .expect_err("conflicting credentials should fail");

        assert!(
            error
                .to_string()
                .contains("configure either providers.openai.api_key or providers.openai.oauth")
        );
    }

    #[test]
    fn provider_resolution_rejects_oauth_for_non_openai_provider() {
        let error = resolve_provider_runtime_config(
            ConfiguredProvider::OpenRouter,
            Some(&ProviderConfig {
                oauth: Some(openai_oauth_config()),
                ..ProviderConfig::default()
            }),
            |_| Ok(None),
        )
        .expect_err("unsupported oauth should fail");

        assert!(
            error
                .to_string()
                .contains("providers.openrouter.oauth is only supported for providers.openai")
        );
    }

    #[test]
    fn provider_resolution_rejects_empty_openai_oauth_field() {
        let error = resolve_provider_runtime_config(
            ConfiguredProvider::OpenAi,
            Some(&ProviderConfig {
                oauth: Some(OpenAiOAuthConfig {
                    access_token: " ".to_owned(),
                    ..openai_oauth_config()
                }),
                ..ProviderConfig::default()
            }),
            |_| Ok(Some("env-key".to_owned())),
        )
        .expect_err("empty OAuth access token should fail");

        assert!(
            error
                .to_string()
                .contains("providers.openai.oauth.access_token must not be empty")
        );
    }

    #[test]
    fn provider_resolution_applies_configured_temperature_override() {
        let resolved = resolve_provider_runtime_config(
            ConfiguredProvider::OpenRouter,
            Some(&ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                temperature: Some(0.2),
                ..ProviderConfig::default()
            }),
            |_| Ok(None),
        )
        .expect("resolve provider");

        assert_eq!(resolved.temperature, Some(0.2));
    }

    #[test]
    fn provider_resolution_leaves_temperature_unset_when_unconfigured() {
        let resolved = resolve_provider_runtime_config(ConfiguredProvider::Anthropic, None, |_| {
            Ok(Some("env-key".to_owned()))
        })
        .expect("resolve provider");

        assert_eq!(resolved.temperature, None);
    }

    #[test]
    fn provider_resolution_trims_openrouter_routing() {
        let resolved = resolve_provider_runtime_config(
            ConfiguredProvider::OpenRouter,
            Some(&ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                routing: Some(OpenRouterRouting {
                    order: vec![" anthropic ".to_owned(), "google-vertex".to_owned()],
                    allow_fallbacks: Some(false),
                }),
                ..ProviderConfig::default()
            }),
            |_| Ok(None),
        )
        .expect("resolve provider");

        assert_eq!(
            resolved.routing,
            Some(OpenRouterRouting {
                order: vec!["anthropic".to_owned(), "google-vertex".to_owned()],
                allow_fallbacks: Some(false),
            })
        );
    }

    #[test]
    fn provider_resolution_leaves_routing_unset_when_unconfigured() {
        let resolved = resolve_provider_runtime_config(
            ConfiguredProvider::OpenRouter,
            Some(&ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                ..ProviderConfig::default()
            }),
            |_| Ok(None),
        )
        .expect("resolve provider");

        assert_eq!(resolved.routing, None);
    }

    /// `strict_tools` resolves to the configured value and to `false` when
    /// unset; `include_encrypted_reasoning` to the configured value and to
    /// `true` when unset; for both Responses providers. Kills resolving
    /// either to a constant (the explicit rows) or flipping either default
    /// (the `None` rows).
    #[test]
    fn provider_resolution_resolves_responses_options() {
        let cases = [
            (ConfiguredProvider::OpenAi, None, None, (false, true)),
            (
                ConfiguredProvider::OpenAi,
                Some(true),
                Some(false),
                (true, false),
            ),
            (ConfiguredProvider::OpenRouter, None, None, (false, true)),
            (
                ConfiguredProvider::OpenRouter,
                Some(false),
                Some(true),
                (false, true),
            ),
            (
                ConfiguredProvider::OpenRouter,
                Some(true),
                Some(false),
                (true, false),
            ),
        ];

        for (provider, strict_tools, include_encrypted_reasoning, expected) in cases {
            let resolved = resolve_provider_runtime_config(
                provider,
                Some(&ProviderConfig {
                    api_key: Some("configured-key".to_owned()),
                    strict_tools,
                    include_encrypted_reasoning,
                    ..ProviderConfig::default()
                }),
                |_| Ok(None),
            )
            .expect("resolve provider");

            assert_eq!(
                (resolved.strict_tools, resolved.include_encrypted_reasoning),
                expected,
                "{provider} {strict_tools:?} {include_encrypted_reasoning:?}"
            );
        }
    }

    /// `strict_tools` and `include_encrypted_reasoning` are Responses
    /// request fields; on Anthropic they would be silently meaningless, so
    /// validation names the misplaced key. The OpenAI and OpenRouter rows
    /// must load. Kills deleting either check (the Anthropic rows) and
    /// applying them to every provider (the other rows).
    #[test]
    fn responses_options_validation_accepts_only_responses_providers() {
        let cases = [
            (
                "anthropic",
                "strict_tools",
                Some("providers.anthropic.strict_tools is only supported"),
            ),
            (
                "anthropic",
                "include_encrypted_reasoning",
                Some("providers.anthropic.include_encrypted_reasoning is only supported"),
            ),
            ("openai", "strict_tools", None),
            ("openai", "include_encrypted_reasoning", None),
            ("openrouter", "strict_tools", None),
            ("openrouter", "include_encrypted_reasoning", None),
        ];

        for (provider, key, want) in cases {
            let toml = format!(
                "version = 1\n\n[models.default]\nprovider = \"{provider}\"\nmodel = \"m\"\n\n[providers.{provider}]\napi_key = \"k\"\n{key} = true\n"
            );
            let parsed: HarnessConfig = toml::from_str(&toml).expect("parse config");
            match (parsed.validate(), want) {
                (Ok(()), None) => {}
                (Err(error), Some(want)) => {
                    assert!(error.to_string().contains(want), "{provider}: {error}");
                }
                (result, _) => panic!("{provider}: unexpected result {result:?}"),
            }
        }
    }

    /// Every rejected routing form, at both doors: `validate_provider_config`
    /// (whole-config load) and `resolve_provider_runtime_config` (the runtime
    /// path a library caller can reach without loading a file). The messages
    /// must name the offending config key, since the shared invariant itself
    /// knows nothing about `[providers.*]`.
    #[test]
    fn openrouter_routing_rejects_unusable_forms_at_both_doors() {
        let cases: [(ConfiguredProvider, OpenRouterRouting, &str); 5] = [
            (
                ConfiguredProvider::OpenAi,
                OpenRouterRouting {
                    order: vec!["anthropic".to_owned()],
                    allow_fallbacks: None,
                },
                "providers.openai.routing is only supported for providers.openrouter",
            ),
            (
                ConfiguredProvider::OpenRouter,
                OpenRouterRouting::default(),
                "providers.openrouter.routing: order must name at least one upstream provider",
            ),
            (
                ConfiguredProvider::OpenRouter,
                OpenRouterRouting {
                    order: vec!["anthropic".to_owned(), "  ".to_owned()],
                    allow_fallbacks: None,
                },
                "providers.openrouter.routing: order entries must not be empty",
            ),
            (
                ConfiguredProvider::OpenRouter,
                OpenRouterRouting {
                    order: vec!["anthropic".to_owned(), " anthropic".to_owned()],
                    allow_fallbacks: None,
                },
                "providers.openrouter.routing: order lists 'anthropic' more than once",
            ),
            (
                ConfiguredProvider::OpenRouter,
                OpenRouterRouting {
                    order: Vec::new(),
                    allow_fallbacks: Some(false),
                },
                "providers.openrouter.routing: order must name at least one upstream provider",
            ),
        ];

        for (provider, routing, expected) in cases {
            let config = ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                routing: Some(routing),
                ..ProviderConfig::default()
            };

            let validation_error = validate_provider_config(provider.as_str(), &config)
                .expect_err("validation should fail");
            assert!(
                validation_error.to_string().contains(expected),
                "validate_provider_config: expected '{expected}', got '{validation_error}'"
            );

            let resolution_error =
                resolve_provider_runtime_config(provider, Some(&config), |_| Ok(None))
                    .expect_err("resolution should fail");
            assert!(
                resolution_error.to_string().contains(expected),
                "resolve_provider_runtime_config: expected '{expected}', got '{resolution_error}'"
            );
        }
    }

    #[test]
    fn provider_config_rejects_out_of_range_temperature() {
        let error = validate_provider_config(
            "openrouter",
            &ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                temperature: Some(2.5),
                ..ProviderConfig::default()
            },
        )
        .expect_err("validation should fail");

        assert!(
            error
                .to_string()
                .contains("providers.openrouter.temperature must be a finite value in 0.0..=2.0")
        );
    }

    #[test]
    fn provider_config_rejects_nan_temperature() {
        let error = validate_provider_config(
            "openai",
            &ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                temperature: Some(f32::NAN),
                ..ProviderConfig::default()
            },
        )
        .expect_err("validation should fail");

        assert!(error.to_string().contains("temperature"));
    }

    #[test]
    fn provider_config_accepts_openai_oauth_without_api_key() {
        validate_provider_config(
            "openai",
            &ProviderConfig {
                oauth: Some(openai_oauth_config()),
                ..ProviderConfig::default()
            },
        )
        .expect("valid oauth config should pass");
    }

    #[test]
    fn provider_config_rejects_openai_api_key_and_oauth() {
        let error = validate_provider_config(
            "openai",
            &ProviderConfig {
                api_key: Some("configured-key".to_owned()),
                oauth: Some(openai_oauth_config()),
                ..ProviderConfig::default()
            },
        )
        .expect_err("conflicting credentials should fail");

        assert!(
            error
                .to_string()
                .contains("configure either providers.openai.api_key or providers.openai.oauth")
        );
    }

    #[test]
    fn provider_config_rejects_empty_openai_oauth_fields() {
        let cases = [
            (
                "client_id",
                OpenAiOAuthConfig {
                    client_id: " ".to_owned(),
                    ..openai_oauth_config()
                },
            ),
            (
                "access_token",
                OpenAiOAuthConfig {
                    access_token: " ".to_owned(),
                    ..openai_oauth_config()
                },
            ),
            (
                "id_token",
                OpenAiOAuthConfig {
                    id_token: " ".to_owned(),
                    ..openai_oauth_config()
                },
            ),
            (
                "refresh_token",
                OpenAiOAuthConfig {
                    refresh_token: " ".to_owned(),
                    ..openai_oauth_config()
                },
            ),
        ];

        for (field, oauth) in cases {
            let error = validate_provider_config(
                "openai",
                &ProviderConfig {
                    oauth: Some(oauth),
                    ..ProviderConfig::default()
                },
            )
            .expect_err("empty OAuth field should fail");

            assert!(
                error
                    .to_string()
                    .contains(&format!("providers.openai.oauth.{field} must not be empty")),
                "{field}: unexpected error: {error}"
            );
        }
    }

    #[test]
    fn provider_config_rejects_oauth_for_non_openai_provider() {
        let error = validate_provider_config(
            "anthropic",
            &ProviderConfig {
                oauth: Some(openai_oauth_config()),
                ..ProviderConfig::default()
            },
        )
        .expect_err("unsupported oauth should fail");

        assert!(
            error
                .to_string()
                .contains("providers.anthropic.oauth is only supported for providers.openai")
        );
    }

    #[test]
    fn provider_resolution_requires_api_key_or_oauth_for_openai() {
        let error = resolve_provider_runtime_config(ConfiguredProvider::OpenAi, None, |_| Ok(None))
            .expect_err("resolution should fail");

        assert!(error.to_string().contains("[providers.openai].oauth"));
    }

    #[test]
    fn provider_resolution_requires_api_key_for_selected_non_openai_provider() {
        let error =
            resolve_provider_runtime_config(ConfiguredProvider::OpenRouter, None, |_| Ok(None))
                .expect_err("resolution should fail");

        assert!(error.to_string().contains("OPENROUTER_API_KEY"));
    }

    #[test]
    fn openai_models_use_openai_responses_api_kind() {
        let model = ModelConfig {
            provider: ConfiguredProvider::OpenAi,
            model: "gpt-5".to_owned(),
            max_input_tokens: None,
            max_output_tokens: None,
            reasoning: Some(ReasoningEffort::Medium),
            tokens_per_minute: None,
        };

        assert_eq!(model.provider.api_kind(), ApiKind::OpenAiResponses);
    }

    #[test]
    fn openrouter_models_use_openai_responses_api_kind() {
        let model = ModelConfig {
            provider: ConfiguredProvider::OpenRouter,
            model: "openai/gpt-5".to_owned(),
            max_input_tokens: None,
            max_output_tokens: None,
            reasoning: Some(ReasoningEffort::Medium),
            tokens_per_minute: None,
        };

        assert_eq!(model.provider.api_kind(), ApiKind::OpenAiResponses);
    }

    #[test]
    fn google_provider_config_defaults_and_rejects_unsupported_provider_options() {
        let model = ModelConfig {
            provider: ConfiguredProvider::Google,
            model: "gemini-2.5-pro".to_owned(),
            max_input_tokens: None,
            max_output_tokens: None,
            reasoning: Some(ReasoningEffort::High),
            tokens_per_minute: None,
        };
        assert_eq!(model.provider.provider_kind(), ProviderKind::Google);
        assert_eq!(model.provider.api_kind(), ApiKind::GoogleGenerateContent);
        assert_eq!(model.provider.api_key_env_var(), "GEMINI_API_KEY");
        assert_eq!(
            model.provider.default_base_url(),
            "https://generativelanguage.googleapis.com/v1beta"
        );

        let err = resolve_provider_runtime_config(ConfiguredProvider::Google, None, |_| Ok(None))
            .expect_err("missing GEMINI_API_KEY should fail");
        assert!(err.to_string().contains("GEMINI_API_KEY"));

        for (label, toml_text) in [
            (
                "strict_tools",
                r#"
version = 1
[models.default]
provider = "google"
model = "gemini-2.5-pro"
[providers.google]
strict_tools = true
"#,
            ),
            (
                "include_encrypted_reasoning",
                r#"
version = 1
[models.default]
provider = "google"
model = "gemini-2.5-pro"
[providers.google]
include_encrypted_reasoning = false
"#,
            ),
            (
                "routing",
                r#"
version = 1
[models.default]
provider = "google"
model = "gemini-2.5-pro"
[providers.google.routing]
order = ["google-vertex"]
"#,
            ),
        ] {
            let parsed: HarnessConfig = toml::from_str(toml_text).expect("parse toml");
            assert!(
                parsed.validate().is_err(),
                "google config with {label} must fail validation"
            );
        }
    }

    #[test]
    fn sqlite_path_requires_supported_sqlite_backend() {
        let mut config = HarnessConfig::default();
        config.models.default = Some(ModelSlot::Inline(ModelConfig {
            provider: ConfiguredProvider::OpenAi,
            model: "gpt-5".to_owned(),
            max_input_tokens: None,
            max_output_tokens: None,
            reasoning: None,
            tokens_per_minute: None,
        }));
        config.providers.openai = Some(ProviderConfig {
            api_key: Some("test-key".to_owned()),
            ..ProviderConfig::default()
        });
        config.sessions.sqlite_path = Some(PathBuf::from("/tmp/halter.db"));

        let error = config.validate().expect_err("sqlite path should fail");

        #[cfg(feature = "sqlite")]
        assert!(
            error
                .to_string()
                .contains("sessions.sqlite_path requires sessions.backend = 'sqlite'")
        );

        #[cfg(not(feature = "sqlite"))]
        assert!(
            error
                .to_string()
                .contains("sessions.sqlite_path requires the 'sqlite' cargo feature")
        );
    }

    #[test]
    fn runtime_traces_dir_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"

[runtime]
traces_dir = "/tmp/halter/traces"
"#,
        )
        .expect("parse config");

        assert_eq!(
            parsed.runtime.traces_dir,
            Some(PathBuf::from("/tmp/halter/traces"))
        );
        parsed.validate().expect("config should validate");
    }

    #[test]
    fn runtime_subagent_event_forwarding_round_trips_through_toml() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"

[runtime]
subagent_event_forwarding = "all"
subagent_event_forwarding_cap = 42
"#,
        )
        .expect("parse config");

        assert_eq!(
            parsed.runtime.subagent_event_forwarding,
            SubagentEventForwarding::All
        );
        assert_eq!(parsed.runtime.subagent_event_forwarding_cap, 42);
        parsed.validate().expect("config should validate");
    }

    #[test]
    fn runtime_subagent_event_forwarding_defaults_to_off_with_cap() {
        let runtime = RuntimeConfig::default();

        assert_eq!(
            runtime.subagent_event_forwarding,
            SubagentEventForwarding::Off
        );
        assert_eq!(runtime.subagent_event_forwarding_cap, 100_000);
    }

    #[test]
    fn runtime_traces_dir_rejects_empty_path() {
        let mut config = HarnessConfig::default();
        config.models.default = Some(ModelSlot::Inline(ModelConfig {
            provider: ConfiguredProvider::OpenAi,
            model: "gpt-5".to_owned(),
            max_input_tokens: None,
            max_output_tokens: None,
            reasoning: None,
            tokens_per_minute: None,
        }));
        config.providers.openai = Some(ProviderConfig {
            api_key: Some("test-key".to_owned()),
            ..ProviderConfig::default()
        });
        config.runtime.traces_dir = Some(PathBuf::from(""));

        let error = config.validate().expect_err("empty traces_dir should fail");
        assert!(
            error
                .to_string()
                .contains("runtime.traces_dir must not be empty"),
            "unexpected error: {error}"
        );
    }

    // AC2.8: the legacy key `allowed_loopback_services` deserializes into the
    // new `allowed_loopback` field via a serde alias.
    #[test]
    fn review_hook_runtime_ac2_8_loopback_alias_migrates() {
        let toml = r#"
enabled = true
allowed_hosts = []

[[allowed_loopback_services]]
host = "localhost"
port = 9090
"#;
        let parsed: NetworkPolicyConfig = toml::from_str(toml).expect("parse alias");
        assert!(parsed.enabled);
        assert_eq!(parsed.allowed_loopback.len(), 1);
        assert_eq!(parsed.allowed_loopback[0].host, "localhost");
        assert_eq!(parsed.allowed_loopback[0].port, Some(9090));
    }

    #[test]
    fn context_resolve_derives_defaults_from_the_model_window() {
        let resolved = ContextConfig::default()
            .resolve(Some(200_000))
            .expect("resolves from the window");

        assert_eq!(
            resolved,
            ResolvedContextConfig {
                compaction_threshold: 200_000 - COMPACTION_HEADROOM_TOKENS,
                max_tokens: Some(200_000),
                compaction: CompactionStrategyKind::ModelSummary,
            }
        );
    }

    #[test]
    fn context_resolve_prefers_explicit_values() {
        let resolved = ContextConfig {
            compaction_threshold: Some(100_000),
            max_tokens: Some(150_000),
            compaction: CompactionStrategyKind::ProviderDefault,
            notes_root: None,
        }
        .resolve(Some(200_000))
        .expect("resolves");

        assert_eq!(
            resolved,
            ResolvedContextConfig {
                compaction_threshold: 100_000,
                max_tokens: Some(150_000),
                compaction: CompactionStrategyKind::ProviderDefault,
            }
        );
    }

    #[test]
    fn context_resolve_leaves_the_cap_unset_without_a_window() {
        let resolved = ContextConfig {
            compaction_threshold: Some(100_000),
            ..ContextConfig::default()
        }
        .resolve(None)
        .expect("an explicit threshold needs no window");

        assert_eq!(resolved.compaction_threshold, 100_000);
        assert_eq!(resolved.max_tokens, None);
    }

    #[test]
    fn context_resolve_rejects_incoherent_thresholds() {
        struct Case {
            name: &'static str,
            config: ContextConfig,
            window: Option<u32>,
            expected: &'static str,
        }

        let cases = [
            Case {
                name: "neither threshold nor window",
                config: ContextConfig::default(),
                window: None,
                expected: "context.compaction_threshold is unset and models.default.max_input_tokens is unset",
            },
            Case {
                name: "window equal to the headroom",
                config: ContextConfig::default(),
                window: Some(COMPACTION_HEADROOM_TOKENS as u32),
                expected: "must exceed 20000 to derive context.compaction_threshold",
            },
            Case {
                name: "window below the headroom",
                config: ContextConfig::default(),
                window: Some(1),
                expected: "must exceed 20000 to derive context.compaction_threshold",
            },
            Case {
                name: "zero threshold",
                config: ContextConfig {
                    compaction_threshold: Some(0),
                    ..ContextConfig::default()
                },
                window: Some(200_000),
                expected: "context.compaction_threshold must be greater than zero",
            },
            Case {
                name: "explicit cap below the threshold",
                config: ContextConfig {
                    compaction_threshold: Some(100_000),
                    max_tokens: Some(99_999),
                    ..ContextConfig::default()
                },
                window: None,
                expected: "context.max_tokens (99999) must be at least context.compaction_threshold (100000)",
            },
            Case {
                name: "derived cap below the explicit threshold",
                config: ContextConfig {
                    compaction_threshold: Some(150_000),
                    ..ContextConfig::default()
                },
                window: Some(100_000),
                expected: "context.max_tokens (100000) must be at least context.compaction_threshold (150000)",
            },
        ];

        for case in cases {
            let error = case.config.resolve(case.window).expect_err(case.name);
            assert!(
                error.to_string().contains(case.expected),
                "{}: expected {:?} in {error:#}",
                case.name,
                case.expected
            );
        }
    }

    #[test]
    fn harness_validate_defers_threshold_derivation_for_partial_configs() {
        let parsed: HarnessConfig = toml::from_str(
            r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"

[providers.openai]
api_key = "test-key"
"#,
        )
        .expect("parse config");

        parsed
            .validate()
            .expect("a config without a threshold source is a valid partial config");
        let error = parsed
            .resolved_context()
            .expect_err("but it cannot resolve a threshold");
        assert!(
            error
                .to_string()
                .contains("context.compaction_threshold is unset")
        );
    }

    #[test]
    fn harness_validate_checks_context_once_the_threshold_is_derivable() {
        let base = r#"
version = 1

[models.default]
provider = "openai"
model = "gpt-5"
max_input_tokens = 200000

[providers.openai]
api_key = "test-key"
"#;

        let reversed: HarnessConfig =
            toml::from_str(&format!("{base}\n[context]\nmax_tokens = 100000\n"))
                .expect("parse config");
        let error = reversed
            .validate()
            .expect_err("a cap below the derived threshold fails validation");
        assert!(
            error.to_string().contains(
                "context.max_tokens (100000) must be at least context.compaction_threshold (180000)"
            ),
            "got {error:#}"
        );

        let capped: HarnessConfig =
            toml::from_str(&format!("{base}\n[context]\nmax_tokens = 190000\n"))
                .expect("parse config");
        capped.validate().expect("config should validate");
        let resolved = capped.resolved_context().expect("resolves");
        assert_eq!(resolved.compaction_threshold, 180_000);
        assert_eq!(resolved.max_tokens, Some(190_000));
    }

    /// Layered loading serializes the built-in defaults as the base layer;
    /// unset thresholds must stay unset there or no file could ever derive
    /// them from the model window.
    #[test]
    fn context_defaults_serialize_without_pinning_thresholds() {
        let defaults =
            toml::Value::try_from(HarnessConfig::default()).expect("serialize built-in defaults");
        let context = defaults
            .get("context")
            .and_then(toml::Value::as_table)
            .expect("context table");

        assert!(context.get("compaction_threshold").is_none());
        assert!(context.get("max_tokens").is_none());
        assert_eq!(
            context.get("compaction").and_then(toml::Value::as_str),
            Some("model_summary")
        );
    }

    #[test]
    fn context_compaction_kind_parses_from_toml() {
        struct Case {
            name: &'static str,
            context: &'static str,
            expected: Result<CompactionStrategyKind, &'static str>,
        }
        let cases = [
            Case {
                name: "unset",
                context: "",
                expected: Ok(CompactionStrategyKind::ModelSummary),
            },
            Case {
                name: "model_summary",
                context: "[context]\ncompaction = \"model_summary\"\n",
                expected: Ok(CompactionStrategyKind::ModelSummary),
            },
            Case {
                name: "provider_default",
                context: "[context]\ncompaction = \"provider_default\"\n",
                expected: Ok(CompactionStrategyKind::ProviderDefault),
            },
            Case {
                name: "clean_window",
                context: "[context]\ncompaction = \"clean_window\"\n",
                expected: Ok(CompactionStrategyKind::CleanWindow),
            },
            Case {
                name: "unknown",
                context: "[context]\ncompaction = \"unknown\"\n",
                expected: Err("unknown variant `unknown`"),
            },
        ];

        for case in cases {
            let toml = format!(
                "version = 1\n\n[models.default]\nprovider = \"openai\"\nmodel = \"gpt-5\"\nmax_input_tokens = 200000\n\n{}",
                case.context
            );
            let parsed = toml::from_str::<HarnessConfig>(&toml);
            match case.expected {
                Ok(kind) => {
                    let config = parsed.expect(case.name);
                    assert_eq!(config.context.compaction, kind, "{}", case.name);
                    assert_eq!(
                        config.resolved_context().expect(case.name).compaction,
                        kind,
                        "{}",
                        case.name
                    );
                }
                Err(expected) => {
                    let error = parsed.expect_err(case.name).to_string();
                    assert!(error.contains(expected), "{}: {error}", case.name);
                }
            }
        }
    }

    fn openai_oauth_config() -> OpenAiOAuthConfig {
        OpenAiOAuthConfig {
            client_id: "client".to_owned(),
            access_token: "access-token".to_owned(),
            id_token: "id-token".to_owned(),
            refresh_token: "refresh-token".to_owned(),
        }
    }
}
