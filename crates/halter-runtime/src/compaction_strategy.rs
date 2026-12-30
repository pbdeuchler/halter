//! The compaction strategy seam. The runtime owns *when* — the session
//! token ledger, the two trigger points, and the consistent boundaries
//! compaction may run at — and a [`CompactionStrategy`] owns *what happens*.
// pattern: Imperative Shell

use std::collections::BTreeSet;
use std::sync::Arc;

use async_trait::async_trait;
use halter_protocol::{
    AssistantMessage, Message, ObservedState, PendingEvent, PromptSegment, ProviderCapabilities,
    ProviderRequest, ResolvedModel, ResourceSnapshot, SessionBlueprint, SessionEventPayload,
    SessionId, SessionState, ToolCall, ToolSpec, TurnId, Usage,
};
use halter_providers::Provider;
use halter_tools::Tool;
use tokio_util::sync::CancellationToken;

use crate::context::CompactionEffects;
use crate::session::SessionExecutor;

/// Why a compaction pass is running.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompactionTrigger<'a> {
    /// Runtime-owned CleanWindow rollover, voluntary or forced by the ledger.
    Rollover { requested: bool },
    /// The token ledger reached `context.compaction_threshold`. A failure
    /// degrades the turn to an uncompacted context with a warning event.
    Automatic,
    /// `SessionHandle::compact` was called. A failure propagates to the
    /// caller, who asked for compaction explicitly and needs to know it did
    /// not happen.
    Manual {
        /// Extra instructions the caller supplied for this pass.
        custom_instructions: Option<&'a str>,
    },
}

impl<'a> CompactionTrigger<'a> {
    /// Caller-supplied instructions, when this is a manual pass.
    #[must_use]
    pub fn custom_instructions(self) -> Option<&'a str> {
        match self {
            Self::Automatic | Self::Rollover { .. } => None,
            Self::Manual {
                custom_instructions,
            } => custom_instructions,
        }
    }
}

/// One exactly-once message a strategy wants delivered in the current
/// logical window. The runtime persists delivered ids per window, so a
/// stateless strategy can provide milestone reminders that fire once.
/// The message is appended to the transcript; a
/// [`Message::System`](halter_protocol::Message::System) is encoded in place
/// there, so a reminder does not invalidate the prompt cache.
#[derive(Debug, Clone)]
pub struct CompactionNotification {
    pub id: String,
    pub message: Message,
}

impl CompactionNotification {
    #[must_use]
    pub fn new(id: impl Into<String>, message: Message) -> Self {
        Self {
            id: id.into(),
            message,
        }
    }
}

/// Per-session facts supplied when the runtime reaches a consistent context
/// boundary. Notification ids are persisted by the runtime and scoped to
/// `window`, so a stateless strategy can provide exactly-once milestones.
pub struct CompactionBoundary<'a> {
    session_id: &'a SessionId,
    window: u64,
    previous_tokens: u64,
    current_tokens: u64,
    compaction_threshold: u64,
    delivered_notifications: &'a BTreeSet<String>,
}

impl<'a> CompactionBoundary<'a> {
    pub(crate) fn new(
        session_id: &'a SessionId,
        window: u64,
        previous_tokens: u64,
        current_tokens: u64,
        compaction_threshold: u64,
        delivered_notifications: &'a BTreeSet<String>,
    ) -> Self {
        Self {
            session_id,
            window,
            previous_tokens,
            current_tokens,
            compaction_threshold,
            delivered_notifications,
        }
    }

    #[must_use]
    pub fn session_id(&self) -> &SessionId {
        self.session_id
    }

    #[must_use]
    pub const fn window(&self) -> u64 {
        self.window
    }

    #[must_use]
    pub const fn previous_tokens(&self) -> u64 {
        self.previous_tokens
    }

    #[must_use]
    pub const fn current_tokens(&self) -> u64 {
        self.current_tokens
    }

    #[must_use]
    pub const fn compaction_threshold(&self) -> u64 {
        self.compaction_threshold
    }

    #[must_use]
    pub fn notification_was_delivered(&self, id: &str) -> bool {
        self.delivered_notifications.contains(id)
    }
}

/// The built-in checkpoint instructions, with a manual pass's custom
/// instructions appended. What [`ModelSummary`](crate::ModelSummary) asks
/// the session's model and what [`ProviderDefault`](crate::ProviderDefault)
/// hands the provider.
#[must_use]
pub fn compaction_instructions(custom_instructions: Option<&str>) -> String {
    let base = crate::prompt::default_compaction_prompt();
    match custom_instructions.filter(|instructions| !instructions.trim().is_empty()) {
        Some(custom_instructions) => format!("{base}\n\n{custom_instructions}"),
        None => base.to_owned(),
    }
}

/// Everything a strategy may read and do while compacting one session.
///
/// Reads see the live session: its state (including the token ledger), the
/// prompt segments and tool specs the next request would carry, the default
/// model and its provider. Actions run through the runtime's own machinery
/// so a strategy that talks to the model or executes tools gets the same
/// planning, prompt caching, hooks, policy, and event log as a turn:
///
/// - [`append`](Self::append) puts a message in the transcript and the log,
/// - [`infer`](Self::infer) runs one inference over the transcript,
/// - [`execute_tool_calls`](Self::execute_tool_calls) runs tool calls.
///
/// Every message appended this way is replaced when the returned
/// [`CompactionEffects`] apply; the event log keeps the whole exchange.
pub struct CompactionContext<'a> {
    session: &'a SessionExecutor,
    blueprint: &'a SessionBlueprint,
    snapshot: Arc<ResourceSnapshot>,
    state: &'a mut SessionState,
    events: &'a mut Vec<PendingEvent>,
    fired_hook_ids: &'a mut BTreeSet<String>,
    turn_id: &'a TurnId,
    observed: ObservedState,
    model: ResolvedModel,
    provider: Arc<dyn Provider>,
    trigger: CompactionTrigger<'a>,
    cancel: CancellationToken,
    usage: &'a mut Usage,
}

impl<'a> CompactionContext<'a> {
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn new(
        session: &'a SessionExecutor,
        blueprint: &'a SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        state: &'a mut SessionState,
        events: &'a mut Vec<PendingEvent>,
        fired_hook_ids: &'a mut BTreeSet<String>,
        turn_id: &'a TurnId,
        observed: ObservedState,
        model: ResolvedModel,
        provider: Arc<dyn Provider>,
        trigger: CompactionTrigger<'a>,
        cancel: CancellationToken,
        usage: &'a mut Usage,
    ) -> Self {
        Self {
            session,
            blueprint,
            snapshot,
            state,
            events,
            fired_hook_ids,
            turn_id,
            observed,
            model,
            provider,
            trigger,
            cancel,
            usage,
        }
    }

    /// The session's immutable blueprint.
    #[must_use]
    pub fn blueprint(&self) -> &SessionBlueprint {
        self.blueprint
    }

    /// Read view of the session, including its `token_ledger`.
    #[must_use]
    pub fn state(&self) -> &SessionState {
        self.state
    }

    /// The session's default model, which compaction runs against.
    #[must_use]
    pub fn model(&self) -> &ResolvedModel {
        &self.model
    }

    /// Provider serving [`model`](Self::model).
    #[must_use]
    pub fn provider(&self) -> &dyn Provider {
        self.provider.as_ref()
    }

    /// Why this pass is running.
    #[must_use]
    pub fn trigger(&self) -> CompactionTrigger<'a> {
        self.trigger
    }

    /// Cancelled when the surrounding turn is cancelled.
    #[must_use]
    pub fn cancel(&self) -> &CancellationToken {
        &self.cancel
    }

    /// Prompt segments the next request carries: seed, skills, hook context.
    #[must_use]
    pub fn prompt_segments(&self) -> Vec<PromptSegment> {
        crate::context::prompt_segments(self.blueprint, self.state, &self.snapshot)
    }

    /// Specs of every tool the turn offers: the registered tools, plus
    /// `skill` when the snapshot has skills.
    #[must_use]
    pub fn tool_specs(&self) -> Vec<ToolSpec> {
        crate::skills::tool_specs(self.session.services().tools.specs(), &self.snapshot)
    }

    /// The runtime's services: context settings, tool registry, tool state.
    pub(crate) fn services(&self) -> &crate::RuntimeServices {
        self.session.services()
    }

    /// Append a message to the transcript and log it.
    pub fn append(&mut self, message: Message) {
        self.state.append(message.clone());
        self.session
            .push_event(self.events, SessionEventPayload::MessageItem { message });
    }

    /// Append a message to the transcript without recording it. For a reply
    /// the log already holds in full ([`infer`](Self::infer) records every
    /// reply) when only part of it should reach the model next.
    pub fn append_unlogged(&mut self, message: Message) {
        self.state.append(message);
    }

    /// Record a message in the event log, as `MessageRecorded`, without
    /// changing the transcript.
    pub fn record(&mut self, message: Message) {
        self.session.push_event(
            self.events,
            SessionEventPayload::MessageRecorded { message },
        );
    }

    pub fn warn(&mut self, message: String) {
        self.session
            .push_event(self.events, SessionEventPayload::Warning { message });
    }

    /// Run one inference over the current transcript with the session's
    /// static prefix and tools, exactly as a turn would build it, so the
    /// request shares the turn's prompt cache. The reply is recorded in the
    /// event log and its usage accounted, but it is *not* appended: the
    /// strategy decides what, if anything, of it reaches the transcript.
    pub async fn infer(&mut self) -> anyhow::Result<AssistantMessage> {
        let prompt_segments = self.prompt_segments();
        let tool_specs = self.tool_specs();
        let request_tokens =
            halter_protocol::estimate_request_tokens(&prompt_segments, &tool_specs);
        if self
            .state
            .token_ledger
            .needs_request_preparation(request_tokens)
        {
            let compacted_prefix = &self.state.compacted_prefix;
            let messages = &self.state.messages;
            self.state
                .token_ledger
                .prepare_request(request_tokens, compacted_prefix, messages);
            self.session.push_event(
                self.events,
                SessionEventPayload::ContextProjectionUpdated { request_tokens },
            );
        }
        self.session
            .services()
            .context
            .check_cap(self.state.token_ledger.effective_tokens())?;
        let (plan, prompt) = self
            .session
            .plan_and_assemble(self.blueprint, &self.snapshot, self.state, &self.observed)
            .await?;
        let request = ProviderRequest {
            session_id: self.session.session_id().clone(),
            turn_id: self.turn_id.clone(),
            model: self.model.clone(),
            prompt,
            compacted_prefix: plan.compacted_prefix,
            messages: plan.messages,
            tools: plan.tool_specs,
            previous_response_id: plan.previous_response_id,
            new_messages_start: plan.new_messages_start,
        };
        let materialized = self
            .session
            .run_provider_request(
                &self.model,
                self.provider.as_ref(),
                request,
                self.cancel.child_token(),
                async || {
                    // Compaction commits its exchange as a unit, including on failure.
                    self.session
                        .invalidate_response_chain(self.state, self.events);
                    Ok(())
                },
            )
            .await?;
        self.state
            .usage_so_far
            .saturating_accumulate(&materialized.usage);
        self.usage.saturating_accumulate(&materialized.usage);
        for payload in materialized.events {
            self.session.push_event(self.events, payload);
        }
        self.record(Message::Assistant(materialized.message.clone()));
        Ok(materialized.message)
    }

    /// Execute tool calls through the turn's tool path: hooks, policy,
    /// pending-call accounting, events. Every result is appended to the
    /// transcript and recorded; the appended messages are returned.
    pub async fn execute_tool_calls(
        &mut self,
        calls: Vec<ToolCall>,
    ) -> anyhow::Result<Vec<Message>> {
        let before = self.state.messages.len();
        // Delegates to the turn's tool path, which opens one `tool_call`
        // span per call; no separate instrumentation is needed here.
        self.session
            .execute_tool_calls(
                self.blueprint,
                self.snapshot.clone(),
                self.cancel.child_token(),
                &self.blueprint.default_model,
                &self.blueprint.subagent_model,
                self.turn_id,
                self.fired_hook_ids,
                self.state,
                calls,
                self.events,
                None,
            )
            .await?;
        Ok(self.state.messages[before..].to_vec())
    }
}

#[async_trait]
/// Rewrites session context when the runtime decides it is time.
///
/// # Halter owns the trigger
///
/// The runtime alone decides when compaction runs. Every append updates the
/// session's [`TokenLedger`](halter_protocol::TokenLedger); at the next
/// consistent boundary — no assistant tool call still awaiting its result —
/// a ledger at or past `context.compaction_threshold` invokes
/// [`compact`](Self::compact). `WindowPolicy::CleanWindow` selects the runtime's
/// alternative rule: rollover strictly above 90%, or after `new_context`.
/// A strategy cannot move or veto its policy's trigger;
/// [`context_boundary`](Self::context_boundary) only lets it speak to the
/// model as the window fills. **Server-side or provider-automatic
/// compaction is never used.** A strategy must not enable a provider's own
/// auto-compaction: the ledger, the `previous_response_id` chain, and the
/// committed event log would silently diverge from what the provider holds.
/// Strategies are told *when*; they decide *what*.
///
/// A strategy is shared by every session of a harness, so it holds
/// configuration rather than per-session state; per-session facts and
/// actions go through [`CompactionContext`].
pub trait CompactionStrategy: Send + Sync {
    /// Select a runtime-owned trigger policy; strategies do not set thresholds.
    fn window_policy(&self) -> WindowPolicy {
        WindowPolicy::Compact
    }
    /// Tools the strategy needs on every session. `HalterBuilder::build`
    /// registers them after the built-ins and before `with_tool` entries, so
    /// an explicitly supplied tool of the same name wins. CleanWindow's
    /// recovery tools are reserved; override its typed backends instead.
    fn tools(&self) -> Vec<Arc<dyn Tool>> {
        Vec::new()
    }

    /// System-prompt segments appended to every new session's seed.
    fn prompt_segments(&self) -> Vec<PromptSegment> {
        Vec::new()
    }

    /// Messages to append at a consistent per-session boundary: reminders as
    /// the window fills toward the threshold. Ids are deduplicated and
    /// persisted by the runtime for the current logical window, so each
    /// milestone is delivered once per window. The runtime compacts on its
    /// own threshold regardless of what is returned here. Default: nothing.
    fn context_boundary(&self, boundary: CompactionBoundary<'_>) -> Vec<CompactionNotification> {
        let _ = boundary;
        Vec::new()
    }

    /// Whether a pass with `trigger` would rewrite anything in `state`, on a
    /// provider with `capabilities`. The runtime asks before any hook fires:
    /// `false` skips the pass outright — no `PreCompact`, no
    /// [`compact`](Self::compact) call, no `PostCompact`, no state change.
    /// Answer from state alone, without I/O; it runs at every due boundary.
    /// Default `true`, for a strategy that can only tell by doing the work;
    /// its [`compact`](Self::compact) then answers `Ok(None)`.
    fn needs_compaction(
        &self,
        state: &SessionState,
        capabilities: &ProviderCapabilities,
        trigger: CompactionTrigger<'_>,
    ) -> bool {
        let _ = (state, capabilities, trigger);
        true
    }

    /// Compact the session; called only after
    /// [`needs_compaction`](Self::needs_compaction) and `PreCompact`.
    /// `Ok(None)` means there was nothing to compact after all and the
    /// transcript is left as the strategy found it: `PostCompact` does not
    /// fire, nothing counts as a compaction, and an automatic pass backs off
    /// as after a failure. `Err` means
    /// compaction could not run, which the runtime degrades to a warning for
    /// [`CompactionTrigger::Automatic`] and propagates for
    /// [`CompactionTrigger::Manual`]. On `Err` and `Ok(None)` the runtime
    /// puts the transcript window back to what it was before the pass, so
    /// the model never sees a half-finished exchange; the exchange itself,
    /// its tool runs, and its usage stay in the event log and the session
    /// totals as they happened. An `Err` whose chain holds a
    /// [`ProviderCompactionRejected`](halter_protocol::ProviderCompactionRejected)
    /// is a response that was billed but not applied: the runtime logs its
    /// text and usage as a recorded assistant reply, so the usage counts.
    async fn compact(
        &self,
        ctx: CompactionContext<'_>,
    ) -> anyhow::Result<Option<CompactionEffects>>;
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum WindowPolicy {
    #[default]
    Compact,
    CleanWindow,
}

#[cfg(test)]
mod tests {
    use super::*;

    struct NoopStrategy;

    #[async_trait]
    impl CompactionStrategy for NoopStrategy {
        async fn compact(
            &self,
            _ctx: CompactionContext<'_>,
        ) -> anyhow::Result<Option<CompactionEffects>> {
            Ok(None)
        }
    }

    #[test]
    fn default_boundary_delivers_no_notifications() {
        let session_id = SessionId::from("boundary-test");
        let notifications = BTreeSet::new();
        let boundary = CompactionBoundary::new(&session_id, 0, 0, 5_000, 1_000, &notifications);
        assert!(NoopStrategy.context_boundary(boundary).is_empty());
    }

    /// A strategy that does not answer up front is always asked to run, so
    /// its own `compact` decides. Kills a default of `false`, which would
    /// silently disable every custom strategy.
    #[test]
    fn default_strategy_needs_compaction_on_every_trigger() {
        for trigger in [
            CompactionTrigger::Automatic,
            CompactionTrigger::Rollover { requested: false },
            CompactionTrigger::Manual {
                custom_instructions: None,
            },
        ] {
            assert!(
                NoopStrategy.needs_compaction(
                    &SessionState::default(),
                    &ProviderCapabilities::default(),
                    trigger
                ),
                "{trigger:?}"
            );
        }
    }

    #[test]
    fn trigger_exposes_custom_instructions_only_for_manual_passes() {
        assert_eq!(CompactionTrigger::Automatic.custom_instructions(), None);
        assert_eq!(
            CompactionTrigger::Manual {
                custom_instructions: Some("x")
            }
            .custom_instructions(),
            Some("x")
        );
    }

    #[test]
    fn compaction_instructions_append_custom_text() {
        let instructions = compaction_instructions(Some("Focus on decisions."));
        assert!(instructions.starts_with(crate::prompt::default_compaction_prompt()));
        assert!(instructions.ends_with("Focus on decisions."));
    }

    #[test]
    fn compaction_instructions_ignore_blank_custom_text() {
        assert_eq!(
            compaction_instructions(Some("   ")),
            crate::prompt::default_compaction_prompt()
        );
        assert_eq!(
            compaction_instructions(None),
            crate::prompt::default_compaction_prompt()
        );
    }
}
