// pattern: Imperative Shell

use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};

use anyhow::Context;
use arc_swap::ArcSwap;
use chrono::Utc;
use futures::FutureExt;
use futures::stream::{BoxStream, StreamExt};
use halter_hooks::{Hooks, RegisteredHooks};
use halter_protocol::{
    AgentId, AssembledPrompt, AssistantMessage, AssistantPart, BlockId, ContextPlan, Delivery,
    HookSessionStartSource, HookWarning, Message, MessageId, ModelId, ObservedState, PendingEvent,
    PendingToolCall, PromptSegment, ProviderCompactionRejected, ProviderError, ProviderErrorKind,
    ProviderRequest, Refusal, ReplayMeta, ResolvedModel, ResourceSnapshot, SessionBlueprint,
    SessionEvent, SessionEventPayload, SessionId, SessionState, StopReason, StreamEvent,
    SubagentEventForwarding, SubagentRecord, SubagentState, SubagentStatus, SystemMessage,
    ToolCall, ToolError, ToolExecutionOutcome, ToolResult, ToolResultMessage, Turn, TurnId, Usage,
};
use halter_providers::{ModelRegistry, Provider};

use halter_session::{SessionStore, StoredSession};
use halter_tools::{
    PathLockMap, SubagentControl, SubagentParentContext, TaskList, ToolEventSink, ToolPolicy,
    ToolRuntime, ToolRuntimeEvent, ToolSessionStore,
};
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::sync::CancellationToken;
use tracing::field::Empty;
use tracing::{Instrument, debug, error, info, info_span, warn};

use crate::model_selection::select_models;
use crate::session_lease::{OutOfTurn, SessionLease};
use crate::tool_output::{bound_error, bound_result, transcript_content};
use crate::turn_registry::TurnRegistry;
use crate::{
    CompactionBoundary, CompactionContext, CompactionStrategy, CompactionTrigger, ContextManager,
    ContextSettings, EventBus, ExecutedHookDispatch, HookInvocationContext, PromptAssembler,
    run_post_compact, run_post_tool_use, run_post_tool_use_failure, run_pre_compact,
    run_pre_tool_use, run_session_end, run_session_start, run_stop, run_user_prompt_submit,
};
#[cfg(test)]
use crate::{DefaultContextManager, ModelSummary, run_notification};

/// Stream of session events emitted by the runtime.
pub type SessionEventStream = BoxStream<'static, anyhow::Result<SessionEvent>>;

const PROVIDER_STREAM_OUTPUT_CAP_BYTES: usize = 4 * 1024 * 1024;
const PROVIDER_STREAM_EVENT_CAP: usize = 8_192;
const PROVIDER_STREAM_METADATA_EVENT_CAP: usize = 1_024;
const TOOL_RUNTIME_EVENT_CAP: usize = 4_096;
const TOOL_RUNTIME_EVENT_BYTES_CAP: usize = 1024 * 1024;
/// `PreCompact`/`PostCompact` matcher value for ledger-triggered passes;
/// manual passes carry the caller-supplied trigger.
const AUTOMATIC_COMPACTION_TRIGGER: &str = "auto";

/// What a turn carries from one context boundary to the next: the ledger
/// count the last boundary left, and where automatic compaction last ran
/// without rewriting (failed, or declined after doing work) so the next
/// attempt can back off.
#[derive(Debug, Clone, Copy)]
struct BoundaryLedger {
    tokens: u64,
    failed_compaction_at: Option<u64>,
}

/// Per-session entry in the runtime hook store: the [`Hooks`] instance
/// shared by every live handle for one session, plus a weak reference to
/// the single [`EvictionGuard`] those handles share. The weak reference is
/// what makes eviction session-scoped — the entry is removed only when the
/// guard it points at has no live owners left.
pub struct SessionHookEntry {
    pub(crate) hooks: Arc<Hooks>,
    pub(crate) guard: Weak<EvictionGuard>,
}

/// Shared dependencies used by session handles and spawned turn tasks.
#[derive(Clone)]
pub struct RuntimeServices {
    pub resources: Arc<ResourceHandle>,
    pub registered_hooks: Arc<RegisteredHooks>,
    pub session_hook_store: Arc<Mutex<HashMap<SessionId, SessionHookEntry>>>,
    pub models: Arc<ModelRegistry>,
    pub tools: Arc<ToolRuntime>,
    pub path_locks: Arc<PathLockMap>,
    pub tool_sessions: Arc<ToolSessionStore>,
    pub sessions: Arc<dyn SessionStore>,
    pub policy: Arc<dyn ToolPolicy>,
    pub prompt_assembler: Arc<dyn PromptAssembler>,
    pub context_manager: Arc<dyn ContextManager>,
    /// Thresholds that decide when the runtime compacts and where it caps
    /// the context.
    pub context: ContextSettings,
    /// What happens when it does.
    pub compaction: Arc<dyn CompactionStrategy>,
    pub event_bus: Arc<EventBus>,
    pub parent_streams: Arc<ParentStreamRegistry>,
    pub turn_registry: Arc<TurnRegistry>,
    /// Per-session write leases; see `session_lease`.
    pub session_leases: Arc<crate::SessionLeases>,
    pub subagent_event_forwarding: SubagentEventForwarding,
    pub subagent_event_forwarding_cap: u64,
    pub shell_timeout_secs: u64,
    /// Bound on the text one tool result puts in the context.
    pub tool_output: crate::ToolOutputSettings,
    /// Optional sink that mirrors every committed `SessionEvent` into a
    /// per-session JSONL trace file. Disabled (`None`) when
    /// `runtime.traces_dir` is not configured.
    pub trace_recorder: Option<Arc<crate::TraceRecorder>>,
}

#[derive(Debug, Clone)]
/// Atomically replaceable resource snapshot and hook registry.
pub struct ResourceHandle {
    current: Arc<ArcSwap<ResourceState>>,
}

#[derive(Clone, Debug)]
struct ResourceState {
    snapshot: ResourceSnapshot,
    hooks: Arc<Hooks>,
    hook_warnings: Arc<Vec<HookWarning>>,
}

impl ResourceHandle {
    /// Create a resource handle from an initial snapshot and hook registry.
    #[must_use]
    pub fn new(
        snapshot: ResourceSnapshot,
        hooks: Arc<Hooks>,
        hook_warnings: Vec<HookWarning>,
    ) -> Self {
        Self {
            current: Arc::new(ArcSwap::from_pointee(ResourceState {
                snapshot,
                hooks,
                hook_warnings: Arc::new(hook_warnings),
            })),
        }
    }

    /// Clone the current resource snapshot.
    #[must_use]
    pub fn snapshot(&self) -> Arc<ResourceSnapshot> {
        Arc::new(self.current.load().snapshot.clone())
    }

    /// Clone the current hook registry.
    #[must_use]
    pub fn hooks(&self) -> Arc<Hooks> {
        self.current.load().hooks.clone()
    }

    /// Clone current resource hook warnings.
    #[must_use]
    pub fn hook_warnings(&self) -> Arc<Vec<HookWarning>> {
        self.current.load().hook_warnings.clone()
    }

    /// Replace the live resource state atomically.
    pub fn replace(
        &self,
        snapshot: ResourceSnapshot,
        hooks: Arc<Hooks>,
        hook_warnings: Vec<HookWarning>,
    ) {
        info!(revision = %snapshot.revision, "replaced resource snapshot");
        self.current.store(Arc::new(ResourceState {
            snapshot,
            hooks,
            hook_warnings: Arc::new(hook_warnings),
        }));
    }
}

#[derive(Debug, Clone)]
/// Options used when creating a new session.
pub struct SessionInit {
    pub session_id: Option<SessionId>,
    pub parent_session_id: Option<SessionId>,
    pub working_dir: PathBuf,
    pub system_prompt_seed: Vec<PromptSegment>,
    pub max_turns: Option<u32>,
    pub default_model: Option<ModelId>,
    pub subagent_model: Option<ModelId>,
    pub subagent_event_forwarding: Option<SubagentEventForwarding>,
    pub subagent_depth: u32,
}

impl Default for SessionInit {
    fn default() -> Self {
        Self {
            session_id: None,
            parent_session_id: None,
            working_dir: std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
            system_prompt_seed: vec![crate::prompt::default_system_prompt_segment()],
            max_turns: None,
            default_model: None,
            subagent_model: None,
            subagent_event_forwarding: None,
            subagent_depth: 0,
        }
    }
}

impl SessionInit {
    /// Override the default model for the new session.
    #[must_use]
    pub fn with_default_model(mut self, model: impl Into<ModelId>) -> Self {
        self.default_model = Some(model.into());
        self
    }

    /// Override the subagent model for the new session.
    #[must_use]
    pub fn with_subagent_model(mut self, model: impl Into<ModelId>) -> Self {
        self.subagent_model = Some(model.into());
        self
    }

    /// Override subagent event forwarding for the new session.
    #[must_use]
    pub fn with_subagent_event_forwarding(mut self, mode: SubagentEventForwarding) -> Self {
        self.subagent_event_forwarding = Some(mode);
        self
    }

    /// Seed the session with the given system prompt, replacing the default.
    ///
    /// Pass a built-in prompt (e.g. [`crate::default_coding_agent_prompt`]) or
    /// any custom text:
    ///
    /// ```
    /// use halter_runtime::{SessionInit, default_coding_agent_prompt};
    ///
    /// let init = SessionInit::default().with_system_prompt(default_coding_agent_prompt());
    /// ```
    #[must_use]
    pub fn with_system_prompt(mut self, prompt: impl AsRef<str>) -> Self {
        self.system_prompt_seed = vec![crate::prompt::system_prompt_segment(prompt.as_ref())];
        self
    }

    /// Append static system-prompt instructions after the current base prompt.
    ///
    /// The appended text remains in the System prompt block, before skills, and
    /// is prefix-cacheable. Whitespace-only values are ignored.
    #[must_use]
    pub fn append_system_prompt(mut self, prompt: impl AsRef<str>) -> Self {
        let prompt = prompt.as_ref().trim();
        if !prompt.is_empty() {
            self.system_prompt_seed
                .push(crate::prompt::appended_system_prompt_segment(prompt));
        }
        self
    }
}

/// Drop-time hook eviction guard, scoped to a *session*, not a handle:
/// every live [`SessionExecutor`] for a session id shares the same guard
/// (clones share it via `Arc`, and separately-constructed handles find it
/// through the [`SessionHookEntry`] weak reference), so the session's hook
/// store entry is evicted only when the last handle for that session —
/// however it was constructed — is dropped. Pre-Phase-3 code put `Drop` on
/// `SessionExecutor` itself, which meant any short-lived clone would evict
/// the hooks for the still-live original handle; per-handle guards had the
/// same bug for the temporary parent handles built during subagent hook
/// dispatch.
///
/// The trace recorder is intentionally *not* closed here: gaps with zero
/// live handles are legitimate for a session that keeps tracing (between
/// subagent turns, before a `resume`), and the recorder has no re-open
/// path that preserves an existing trace file. It flushes per line and is
/// cleaned up when the runtime drops it.
pub(crate) struct EvictionGuard {
    services: Arc<RuntimeServices>,
    session_id: SessionId,
}

impl Drop for EvictionGuard {
    fn drop(&mut self) {
        evict_session_hooks(&self.services, &self.session_id);
    }
}

/// Cheaply-cloneable handle to a halter session. Cloning bumps the inner
/// `Arc`s; the session's hooks are only evicted from the runtime store
/// when every handle for the session — clones and independently
/// constructed handles alike — has been dropped.
#[derive(Clone)]
pub(crate) struct SessionExecutor {
    services: Arc<RuntimeServices>,
    session_id: SessionId,
    session_hooks: Arc<Hooks>,
    /// Held only for its `Drop` side-effect on the session's last handle —
    /// see `EvictionGuard`.
    #[allow(dead_code)]
    eviction: Arc<EvictionGuard>,
    inbox: Option<Arc<crate::session_driver::SessionInbox>>,
}

#[derive(Debug, Default)]
struct ToolEventBuffer {
    events: Vec<ToolRuntimeEvent>,
    bytes: usize,
    truncated: bool,
}

struct SessionToolEventSink {
    buffer: Arc<Mutex<ToolEventBuffer>>,
}

impl ToolEventSink for SessionToolEventSink {
    fn emit(&self, event: ToolRuntimeEvent) {
        let mut buffer = self
            .buffer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let event_bytes = tool_runtime_event_bytes(&event);
        let over_count = buffer.events.len() >= TOOL_RUNTIME_EVENT_CAP;
        let over_bytes = buffer.bytes.saturating_add(event_bytes) > TOOL_RUNTIME_EVENT_BYTES_CAP;
        if over_count || over_bytes {
            if !buffer.truncated {
                let tool_name = tool_runtime_event_tool_name(&event).to_owned();
                let chunk = format!(
                    "\n[tool output truncated after {} bytes]\n",
                    TOOL_RUNTIME_EVENT_BYTES_CAP
                );
                buffer.bytes = buffer.bytes.saturating_add(chunk.len());
                buffer
                    .events
                    .push(ToolRuntimeEvent::ToolOutput { tool_name, chunk });
                buffer.truncated = true;
            }
            return;
        }
        buffer.bytes = buffer.bytes.saturating_add(event_bytes);
        buffer.events.push(event);
    }
}

struct ToolEventDrain {
    buffer: Arc<Mutex<ToolEventBuffer>>,
}

impl ToolEventDrain {
    fn into_events(self) -> Vec<ToolRuntimeEvent> {
        let mut buffer = self
            .buffer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        std::mem::take(&mut buffer.events)
    }
}

/// Sink for the in-turn live event stream. Only receives events *after*
/// `commit_and_publish` has assigned sequences; preserves the commit-then-
/// publish invariant by forbidding sequence allocation outside the session
/// store.
#[derive(Clone)]
pub(crate) struct LiveTurnStream {
    tx: mpsc::UnboundedSender<anyhow::Result<SessionEvent>>,
    forwarded_event_cap: Option<u64>,
    forwarded_state: Arc<Mutex<ForwardedEventState>>,
}

#[derive(Debug, Default)]
struct ForwardedEventState {
    forwarded_events: u64,
    capped: bool,
}

impl LiveTurnStream {
    fn new(tx: mpsc::UnboundedSender<anyhow::Result<SessionEvent>>, cap: u64) -> Self {
        Self {
            tx,
            forwarded_event_cap: (cap > 0).then_some(cap),
            forwarded_state: Arc::new(Mutex::new(ForwardedEventState::default())),
        }
    }

    fn emit_committed(&self, event: SessionEvent) {
        let _ = self.tx.send(Ok(event));
    }

    fn emit_forwarded(&self, event: SessionEvent) {
        let should_send_lagged = {
            let mut state = self
                .forwarded_state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if state.capped {
                return;
            }
            if let Some(cap) = self.forwarded_event_cap
                && state.forwarded_events >= cap
            {
                state.capped = true;
                true
            } else {
                state.forwarded_events = state.forwarded_events.saturating_add(1);
                false
            }
        };

        if should_send_lagged {
            let _ = self.tx.send(Ok(crate::event_bus::lagged_event(1)));
            return;
        }

        let _ = self.tx.send(Ok(event));
    }

    fn emit_error(&self, error: anyhow::Error) {
        let _ = self.tx.send(Err(error));
    }
}

#[derive(Default)]
/// Tracks live parent turn streams so subagent events can be forwarded.
pub struct ParentStreamRegistry {
    active: Mutex<HashMap<SessionId, Vec<Weak<LiveTurnStream>>>>,
}

impl ParentStreamRegistry {
    fn register(
        self: &Arc<Self>,
        session_id: SessionId,
        stream: &Arc<LiveTurnStream>,
    ) -> ParentStreamRegistration {
        let weak = Arc::downgrade(stream);
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        active
            .entry(session_id.clone())
            .or_default()
            .push(weak.clone());
        ParentStreamRegistration {
            registry: self.clone(),
            session_id,
            stream: weak,
        }
    }

    fn forward_to_ancestors(&self, ancestors: &[SessionId], event: &SessionEvent) {
        if ancestors.is_empty() {
            return;
        }

        let streams = {
            let mut active = self
                .active
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut streams = Vec::new();
            let mut empty_keys = Vec::new();
            for ancestor in ancestors {
                if let Some(entries) = active.get_mut(ancestor) {
                    entries.retain(|entry| {
                        if let Some(stream) = entry.upgrade() {
                            streams.push(stream);
                            true
                        } else {
                            false
                        }
                    });
                    if entries.is_empty() {
                        empty_keys.push(ancestor.clone());
                    }
                }
            }
            for key in empty_keys {
                active.remove(&key);
            }
            streams
        };

        for stream in streams {
            stream.emit_forwarded(event.clone());
        }
    }

    fn deregister(&self, session_id: &SessionId, stream: &Weak<LiveTurnStream>) {
        let mut active = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(entries) = active.get_mut(session_id) {
            entries.retain(|entry| !Weak::ptr_eq(entry, stream) && entry.strong_count() > 0);
            if entries.is_empty() {
                active.remove(session_id);
            }
        }
    }
}

struct ParentStreamRegistration {
    registry: Arc<ParentStreamRegistry>,
    session_id: SessionId,
    stream: Weak<LiveTurnStream>,
}

impl Drop for ParentStreamRegistration {
    fn drop(&mut self) {
        self.registry.deregister(&self.session_id, &self.stream);
    }
}

fn track_fired_hook_ids(fired_hook_ids: &mut BTreeSet<String>, dispatch: &ExecutedHookDispatch) {
    for fired_hook_id in &dispatch.fired_hook_ids {
        fired_hook_ids.insert(fired_hook_id.clone());
    }
}

#[derive(Clone)]
/// Runtime handle used to create, resume, list, and shut down sessions.
pub struct SessionRuntime {
    services: Arc<RuntimeServices>,
    pub(crate) subagents: crate::subagents::RuntimeSubagentControl,
    drivers: Arc<crate::session_driver::SessionDrivers>,
}

impl SessionRuntime {
    /// Create a runtime from shared services.
    #[must_use]
    pub fn new(services: Arc<RuntimeServices>) -> Self {
        if services.compaction.window_policy() == crate::WindowPolicy::CleanWindow {
            for tool in services.compaction.tools() {
                services.tools.register(tool);
            }
        }
        let drivers = Arc::new(crate::session_driver::SessionDrivers::new(
            services.sessions.clone(),
        ));
        let mut routed_services = (*services).clone();
        routed_services.sessions = drivers.routed_store();
        let services = Arc::new(routed_services);
        let subagents = crate::subagents::RuntimeSubagentControl::new(services.clone());
        Self {
            services,
            subagents,
            drivers,
        }
    }

    /// Subagent control backed by this runtime.
    #[must_use]
    pub fn subagent_control(&self) -> Arc<dyn SubagentControl> {
        Arc::new(self.subagents.clone())
    }

    /// Create a live session with a durable inbox and a continuous event stream.
    pub async fn create_session(
        &self,
        mut init: SessionInit,
    ) -> Result<(crate::SessionHandle, SessionEventStream), crate::SessionError> {
        if self.services.turn_registry.is_shutting_down() {
            return Err(crate::SessionError::Closed);
        }
        let id = init.session_id.clone().unwrap_or_default();
        init.session_id = Some(id.clone());
        let _opening = self.drivers.reserve(&id)?;
        let executor = create_session_seeded(
            self.services.clone(),
            init,
            SessionState::default(),
            self.services.resources.snapshot(),
        )
        .await?;
        self.drivers
            .open(
                executor,
                self.services.clone(),
                self.subagents.clone(),
                0,
                None,
            )
            .await
    }

    /// Restore recorded history and pending input into a fresh, idle driver.
    pub async fn resume_session(
        &self,
        id: &SessionId,
    ) -> Result<(crate::SessionHandle, SessionEventStream), crate::SessionError> {
        if self.services.turn_registry.is_shutting_down() {
            return Err(crate::SessionError::Closed);
        }
        let _opening = self.drivers.reserve(id)?;
        // Bounded child executors belong to their parent even between
        // executions; opening a driver would introduce a second owner.
        if self.subagents.owns_session(id).await {
            return Err(crate::SessionError::AlreadyOpen(id.clone()));
        }
        let head = self
            .services
            .sessions
            .load_session(id)
            .await?
            .ok_or_else(|| crate::SessionError::NotFound(id.clone()))?
            .head_sequence;
        let (executor, history) = self
            .resume_with_history(id)
            .await?
            .ok_or_else(|| crate::SessionError::NotFound(id.clone()))?;
        self.drivers
            .open(
                executor,
                self.services.clone(),
                self.subagents.clone(),
                head,
                Some(history),
            )
            .await
    }

    /// Create and persist a new session.
    #[cfg(test)]
    pub(crate) async fn new_session(&self, init: SessionInit) -> anyhow::Result<SessionExecutor> {
        debug!(
            working_dir = %init.working_dir.display(),
            parent_session_id = ?init.parent_session_id,
            max_turns = ?init.max_turns,
            default_model = ?init.default_model,
            subagent_model = ?init.subagent_model,
            subagent_depth = init.subagent_depth,
            "creating session"
        );
        let executor = create_session_seeded(
            self.services.clone(),
            init,
            SessionState::default(),
            self.services.resources.snapshot(),
        )
        .await?;
        self.services
            .tool_sessions
            .open_session(executor.session_id());
        Ok(executor)
    }

    /// Resume an existing session and fire resume-time hooks.
    #[cfg(test)]
    pub(crate) async fn resume(
        &self,
        session_id: &SessionId,
    ) -> anyhow::Result<Option<SessionExecutor>> {
        let executor = self
            .resume_with_history(session_id)
            .await?
            .map(|(executor, _)| executor);
        if executor.is_some() {
            self.services.tool_sessions.open_session(session_id);
        }
        Ok(executor)
    }

    async fn resume_with_history(
        &self,
        session_id: &SessionId,
    ) -> anyhow::Result<Option<(SessionExecutor, Vec<SessionEvent>)>> {
        let session = SessionExecutor::new(self.services.clone(), session_id.clone())?;
        let history = session
            .leased(async {
                // Agents this process runs are not interrupted, whatever the
                // log says.
                let live = self.subagents.agent_ids().await;
                let Some((subagents, history)) = session.mark_resumed(&live).await? else {
                    return Ok(None);
                };
                self.subagents.restore(session_id, subagents).await;
                Ok(Some(history))
            })
            .await?;
        debug!(session_id = %session_id, found = history.is_some(), "resuming session");
        Ok(history.map(|history| (session, history)))
    }

    /// List persisted session blueprints.
    pub async fn list_sessions(&self) -> anyhow::Result<Vec<SessionBlueprint>> {
        let sessions = self.services.sessions.list_sessions().await?;
        debug!(session_count = sessions.len(), "listed sessions");
        Ok(sessions)
    }

    /// Replace resources used by future turns and resumed sessions.
    ///
    /// A change to the skills changes the skill index and tool list that
    /// open sessions send from their next turn, so each one rewrites its
    /// cached prompt prefix once.
    pub fn replace_resources(
        &self,
        snapshot: ResourceSnapshot,
        hooks: Arc<Hooks>,
        hook_warnings: Vec<HookWarning>,
    ) {
        self.services
            .resources
            .replace(snapshot, hooks, hook_warnings);
    }

    /// Stop accepting sessions, cancel execution and close session resources.
    /// `None` waits for graceful cleanup without a deadline. A duration bounds
    /// the wait and requests forced cleanup when it expires.
    ///
    /// Idempotent: calling shutdown after the registry is already in
    /// the shutting-down state still drains any newly raced-in turns.
    pub async fn shutdown(
        &self,
        timeout: impl Into<Option<std::time::Duration>>,
    ) -> crate::ShutdownReport {
        let timeout = timeout.into();
        let deadline =
            timeout.and_then(|duration| tokio::time::Instant::now().checked_add(duration));
        self.services.turn_registry.begin_shutdown();
        self.services.tool_sessions.request_stop_all().await;
        let (mut report, driver_timeout) = tokio::join!(
            self.services.turn_registry.shutdown_at(deadline),
            self.drivers.close_all(deadline),
        );
        report.timed_out |= driver_timeout;
        if report.timed_out {
            self.services.tool_sessions.force_stop_all().await;
        }
        info!(
            drained = report.turns_drained,
            aborted = report.turns_aborted,
            timed_out = report.timed_out,
            timeout_ms = ?timeout.map(|duration| duration.as_millis()),
            "runtime shutdown"
        );
        report
    }
}

impl SessionExecutor {
    pub(crate) fn with_inbox(mut self, inbox: Arc<crate::session_driver::SessionInbox>) -> Self {
        self.inbox = Some(inbox);
        self
    }
    pub(crate) fn new(
        services: Arc<RuntimeServices>,
        session_id: SessionId,
    ) -> anyhow::Result<Self> {
        let (session_hooks, eviction) = lookup_or_create_session_hooks(&services, &session_id)?;
        Ok(Self {
            services,
            session_id,
            session_hooks,
            eviction,
            inbox: None,
        })
    }

    /// Session id for this handle.
    #[must_use]
    pub(crate) fn session_id(&self) -> &SessionId {
        &self.session_id
    }

    pub(crate) fn services(&self) -> &Arc<RuntimeServices> {
        &self.services
    }

    pub(crate) fn session_hooks(&self) -> &Arc<Hooks> {
        &self.session_hooks
    }

    /// Submit a turn and return a stream of committed events for that turn.
    ///
    /// The turn is cancelled only by runtime shutdown; dropping the stream
    /// does not stop it. Use [`Self::submit_turn_with_cancel`] to cancel it.
    #[cfg(test)]
    pub(crate) async fn submit_turn(&self, turn: Turn) -> anyhow::Result<SessionEventStream> {
        self.submit_turn_with_cancel(turn, self.services.turn_registry.child_token())
            .await
    }

    /// Submit a turn that stops when `turn_cancel` fires.
    ///
    /// Cancellation reaches the wait for the session lease, provider
    /// requests, tools, hooks, subagent waits and compaction; the turn then
    /// commits `TurnFailed { cancelled: true }`. Runtime shutdown cancels the
    /// turn regardless of the caller's token.
    pub(crate) async fn submit_turn_with_cancel(
        &self,
        turn: Turn,
        turn_cancel: CancellationToken,
    ) -> anyhow::Result<SessionEventStream> {
        info!(
            session_id = %self.session_id,
            turn_id = %turn.id,
            user_part_count = turn.user_message.parts.len(),
            "submitting turn"
        );
        // Reject new turns once the runtime is shutting down so callers
        // get a structured error instead of a turn that gets aborted
        // mid-flight. Checked before the lease, whose wait shutdown
        // cancels; `register` catches a shutdown that starts after this.
        if self.services.turn_registry.is_shutting_down() {
            return Err(
                anyhow::Error::new(ProviderError::cancelled()).context(format!(
                    "failed to submit turn '{}': runtime is shutting down",
                    turn.id
                )),
            );
        }
        // Taken before the load so no out-of-turn write lands between the
        // head this turn reads and the `TurnStarted` it commits. A turn
        // submitted while another is in flight waits for it.
        let lease = self.acquire_lease_or_cancel(&turn_cancel).await?;
        let mut stored = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
            .with_context(|| {
                format!(
                    "failed to submit turn: unknown session '{}'",
                    self.session_id.0
                )
            })?;
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;

        let (tx, rx) = mpsc::unbounded_channel();
        let live = Arc::new(LiveTurnStream::new(
            tx,
            self.services.subagent_event_forwarding_cap,
        ));
        let parent_stream_registration = stored
            .blueprint
            .subagent_event_forwarding
            .is_enabled()
            .then(|| {
                self.services
                    .parent_streams
                    .register(self.session_id.clone(), &live)
            });
        let session = self.clone();

        let turn_id_for_register = turn.id.clone();
        let task_cancel = turn_cancel.clone();
        let task_cancel_status = turn_cancel.clone();
        // The body waits for registration so its deregister cannot run first
        // and leave a finished turn in the registry.
        let (registered_tx, registered_rx) = tokio::sync::oneshot::channel::<()>();
        // The `turn` span is a child of whatever span is current: none for
        // root sessions (the session driver task has no span, so their turns
        // are root spans), `subagent` for subagent turns, and the parent
        // `turn` for model-judge panel turns. It travels into the spawned
        // task through `.instrument`. Provider, model, token
        // usage, and outcome are recorded once known.
        let turn_span = info_span!(
            "turn",
            session_id = %self.session_id,
            turn_id = %turn.id,
            provider = Empty,
            model = Empty,
            model_id = Empty,
            provider_iterations = Empty,
            input_tokens = Empty,
            output_tokens = Empty,
            cache_read_input_tokens = Empty,
            cache_creation_input_tokens = Empty,
            outcome = Empty,
        );
        let task_span = turn_span.clone();
        // Moved into the task, so a task the registry aborts (even before its
        // first poll) still closes its span with `outcome = "aborted"`.
        let turn_outcome = crate::span_outcome::SpanOutcome::new(turn_span.clone());
        let handle = tokio::spawn(
            async move {
                if registered_rx.await.is_err() {
                    return;
                }
                // The registry's supervisor deregisters only after this actual
                // executor has settled, including dropping its session lease.
                let _parent_stream_registration = parent_stream_registration;
                let mut turn_outcome = turn_outcome;

                let blueprint = stored.blueprint.clone();
                // The lease guarantees no turn is running, so an open turn in the
                // checkpoint is one a crash or abort left behind.
                let mut start_events = close_interrupted_turn(&mut stored.state)
                    .into_iter()
                    .map(|payload| session.make_event(payload))
                    .collect::<Vec<_>>();
                start_events.push(session.make_event(SessionEventPayload::TurnStarted {
                    turn_id: turn.id.clone(),
                    default_model: turn.default_model.clone(),
                    subagent_model: turn.subagent_model.clone(),
                }));
                stored.state.open_turn = Some(turn.id.clone());
                let start_head = match session
                    .commit_and_publish(
                        &blueprint,
                        None,
                        Some(stored.head_sequence),
                        Some(stored.state.clone()),
                        start_events,
                        Some(live.as_ref()),
                    )
                    .await
                {
                    Ok(committed) => committed
                        .last()
                        .map_or(stored.head_sequence, SessionEvent::sequence),
                    Err(error) => {
                        error!(
                            session_id = %session.session_id,
                            turn_id = %turn.id,
                            error = %error,
                            "failed to commit turn start"
                        );
                        turn_outcome.record("failed");
                        live.emit_error(error);
                        return;
                    }
                };

                // A plugin panic must use the same failure finalization as an
                // ordinary error. Cancel its execution scope so any tool work
                // holding child tokens also stops, without marking it as a user
                // interruption.
                let execution_cancel = task_cancel.child_token();
                let execution = std::panic::AssertUnwindSafe(session.run_turn(
                    stored,
                    turn.clone(),
                    start_head,
                    execution_cancel.clone(),
                    live.as_ref(),
                    &task_span,
                ))
                .catch_unwind()
                .await
                .unwrap_or_else(|_| {
                    execution_cancel.cancel();
                    Err(anyhow::anyhow!("session execution panicked"))
                });
                let outcome = match execution {
                    Ok(turn_commit) => {
                        let mut state = turn_commit.state;
                        state.open_turn = None;
                        // A turn whose final commit fails is recorded as failed
                        // below rather than left open in the log.
                        session
                            .commit_and_publish(
                                &blueprint,
                                Some(turn_commit.snapshot),
                                Some(turn_commit.expected_head),
                                Some(state),
                                turn_commit.events,
                                Some(live.as_ref()),
                            )
                            .await
                            .map(|_| ())
                    }
                    Err(error) => Err(error),
                };
                if outcome.is_ok() {
                    turn_outcome.record("completed");
                }
                if let Err(error) = outcome {
                    let provider_error = error.downcast_ref::<ProviderError>();
                    let retryable = provider_error
                        .map(|provider_error| provider_error.retryable())
                        .unwrap_or(false);
                    let cancelled = task_cancel_status.is_cancelled()
                        || provider_error.is_some_and(ProviderError::is_cancelled);
                    let refusal = error.downcast_ref::<Refusal>().cloned();
                    turn_outcome.record(if cancelled { "cancelled" } else { "failed" });
                    error!(
                        session_id = %session.session_id,
                        turn_id = %turn.id,
                        error = %format_args!("{error:#}"),
                        retryable,
                        cancelled,
                        "turn failed"
                    );
                    let failure_events =
                        vec![session.make_event(SessionEventPayload::TurnFailed {
                            turn_id: turn.id.clone(),
                            error: format!("{error:#}"),
                            cancelled,
                            retryable,
                            refusal,
                        })];
                    if let Err(commit_error) = session
                        .commit_turn_failure(failure_events, Some(live.as_ref()))
                        .await
                    {
                        error!(
                            session_id = %session.session_id,
                            turn_id = %turn.id,
                            error = %commit_error,
                            "failed to commit failed turn"
                        );
                        live.emit_error(commit_error);
                    }
                }
                // Out-of-turn hook dispatches queued behind this turn are not
                // part of it, so a failure to commit them is logged rather than
                // surfaced on the turn stream.
                if let Err(error) = lease.release().await {
                    error!(
                        session_id = %session.session_id,
                        turn_id = %turn.id,
                        error = %error,
                        "failed to commit hook dispatches queued behind turn"
                    );
                }
            }
            .instrument(turn_span),
        );

        if let Err(register_error) =
            self.services
                .turn_registry
                .register(turn_id_for_register, turn_cancel, handle)
        {
            // The registry already cancelled the token and aborted the
            // task before returning the error. Surface the same shutdown
            // error to the caller as the upfront check would have.
            if matches!(
                register_error,
                crate::turn_registry::TurnRegistryError::ShuttingDown(_)
            ) {
                return Err(anyhow::Error::new(ProviderError::cancelled())
                    .context(format!("failed to register turn: {register_error}")));
            }
            anyhow::bail!("failed to register turn: {register_error}");
        }
        let _ = registered_tx.send(());

        Ok(UnboundedReceiverStream::new(rx).boxed())
    }

    /// Replay committed events for this session.
    #[cfg(test)]
    pub(crate) async fn replay(&self) -> anyhow::Result<Vec<SessionEvent>> {
        self.services.sessions.replay(&self.session_id).await
    }

    /// Shut down this session and run session-end hooks. `cancel` is the
    /// forced-cleanup signal: it ends a wait for a held session lease and
    /// cancels running SessionEnd hooks, which are recorded as cancelled while
    /// shutdown still commits. With a token that never fires, the hooks'
    /// own timeouts bound them.
    pub(crate) async fn shutdown(
        &self,
        reason: &str,
        cancel: CancellationToken,
    ) -> anyhow::Result<()> {
        // A free lease wins over an already-fired cancel, so a forced
        // shutdown still commits; only a wait on a held lease is cut short.
        let lease = tokio::select! {
            biased;
            lease = self.acquire_lease() => lease,
            () = cancel.cancelled() => return Err(ProviderError::cancelled().into()),
        };
        let outcome = self.run_shutdown(reason, cancel).await;
        lease.release().await?;
        outcome
    }

    /// Force an uncooperative executor down, then close its checkpoint under
    /// the session lease. Waiting for the actual task prevents late tool or
    /// provider commits from racing transcript repair.
    /// Commit attempts `force_interrupt_turn` makes before returning the last
    /// `SessionCommitConflict`.
    const FORCE_INTERRUPT_ATTEMPTS: u64 = 8;

    pub(crate) async fn force_interrupt_turn(&self, turn_id: &TurnId) -> anyhow::Result<()> {
        self.services.turn_registry.abort_and_wait(turn_id).await;
        if let Some(inbox) = &self.inbox {
            inbox.synchronize().await?;
        }
        self.services.sessions.synchronize(&self.session_id).await?;
        self.leased(async {
            let mut attempt = 0;
            loop {
                attempt += 1;
                let Some(stored) = self
                    .services
                    .sessions
                    .load_session(&self.session_id)
                    .await?
                else {
                    anyhow::bail!(
                        "failed to interrupt execution: unknown session '{}'",
                        self.session_id
                    );
                };
                if stored.state.open_turn.as_ref() != Some(turn_id) {
                    return Ok(());
                }
                let failure = self.make_event(SessionEventPayload::TurnFailed {
                    turn_id: turn_id.clone(),
                    error: "execution interrupted after cancellation deadline".to_owned(),
                    cancelled: true,
                    retryable: false,
                    refusal: None,
                });
                // A conflict means another writer moved the head; reload and
                // retry, but a bounded number of times so a store that keeps
                // conflicting cannot hold forced recovery (and the lease) open.
                match self.commit_turn_failure(vec![failure], None).await {
                    Err(error)
                        if attempt < Self::FORCE_INTERRUPT_ATTEMPTS
                            && error
                                .downcast_ref::<halter_session::SessionCommitConflict>()
                                .is_some() =>
                    {
                        tokio::time::sleep(std::time::Duration::from_millis(10 * attempt)).await;
                    }
                    outcome => return outcome,
                }
            }
        })
        .await
    }

    async fn run_shutdown(
        &self,
        reason: &str,
        hook_cancel: CancellationToken,
    ) -> anyhow::Result<()> {
        let mut stored = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
            .with_context(|| {
                format!(
                    "failed to shut down session: unknown session '{}'",
                    self.session_id.0
                )
            })?;
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;
        let expected_head = stored.head_sequence;
        let mut state = stored.state;
        let mut events = Vec::new();
        let turn_id = TurnId::new();
        // SessionEnd hooks run after runtime shutdown has cancelled every
        // runtime token, so they get the caller's forced-cleanup token
        // instead of a runtime one.
        let hook_ctx = HookInvocationContext {
            turn_id: &turn_id,
            model: &stored.blueprint.default_model,
            working_dir: &stored.blueprint.working_dir,
            cancel: &hook_cancel,
        };
        let fired_hook_ids = state
            .fired_hook_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let dispatch = run_session_end(self, &fired_hook_ids, hook_ctx, reason).await?;
        self.record_hook_dispatch(&mut events, &dispatch);
        if dispatch.merged.block_reason.is_some() || dispatch.merged.stop_reason.is_some() {
            warn!(session_id = %self.session_id, reason, "hooks.ignored_block");
        }
        for message in apply_hook_side_effects(&mut state, &dispatch) {
            self.push_event(&mut events, SessionEventPayload::MessageItem { message });
        }
        self.push_event(&mut events, SessionEventPayload::SessionShutdownComplete);
        let _ = self
            .commit_and_publish(
                &stored.blueprint,
                None,
                Some(expected_head),
                Some(state),
                events,
                None,
            )
            .await?;
        // Hook eviction is owned by the session-scoped `EvictionGuard` and
        // fires when the last handle drops; an eager evict here would race
        // other live handles for this session.
        Ok(())
    }

    /// Emit a notification event through notification hooks.
    #[cfg(test)]
    pub(crate) async fn notify(
        &self,
        notification_type: &str,
        message: &str,
    ) -> anyhow::Result<()> {
        let (stored, fired_hook_ids) =
            self.load_for_out_of_turn_hooks().await?.with_context(|| {
                format!(
                    "failed to emit notification: unknown session '{}'",
                    self.session_id.0
                )
            })?;
        let turn_id = TurnId::new();
        // Session-level entry point with no turn token: hooks stop at
        // runtime shutdown.
        let hook_cancel = self.services.turn_registry.child_token();
        let hook_ctx = HookInvocationContext {
            turn_id: &turn_id,
            model: &stored.blueprint.default_model,
            working_dir: &stored.blueprint.working_dir,
            cancel: &hook_cancel,
        };
        let dispatch =
            run_notification(self, &fired_hook_ids, hook_ctx, notification_type, message).await?;
        // A notification can arrive mid-turn; queue it behind the turn
        // rather than racing its commits.
        self.dispatch_out_of_turn(OutOfTurn::Hooks(dispatch)).await
    }

    /// Compact the session immediately using the configured provider.
    /// Runtime shutdown cancels it.
    #[cfg(test)]
    pub(crate) async fn compact(
        &self,
        trigger: &str,
        custom_instructions: Option<&str>,
    ) -> anyhow::Result<()> {
        self.compact_with_cancel(
            trigger,
            custom_instructions,
            self.services.turn_registry.child_token(),
        )
        .await
    }

    /// [`Self::compact`] that also stops when `cancel` fires, whether it is
    /// still waiting for the session lease or already running hooks and
    /// provider compaction.
    pub(crate) async fn compact_with_cancel(
        &self,
        trigger: &str,
        custom_instructions: Option<&str>,
        cancel: CancellationToken,
    ) -> anyhow::Result<()> {
        let lease = self.acquire_lease_or_cancel(&cancel).await?;
        let outcome = self.run_compact(trigger, custom_instructions, cancel).await;
        lease.release().await?;
        outcome
    }

    async fn run_compact(
        &self,
        trigger: &str,
        custom_instructions: Option<&str>,
        hook_cancel: CancellationToken,
    ) -> anyhow::Result<()> {
        let mut stored = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
            .with_context(|| {
                format!(
                    "failed to compact session: unknown session '{}'",
                    self.session_id.0
                )
            })?;
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;
        // The current resources, as a turn would use.
        let snapshot = self.services.resources.snapshot();
        let expected_head = stored.head_sequence;
        let mut state = stored.state;
        let mut events = Vec::new();
        let turn_id = TurnId::new();
        let hook_ctx = HookInvocationContext {
            turn_id: &turn_id,
            model: &stored.blueprint.default_model,
            working_dir: &stored.blueprint.working_dir,
            cancel: &hook_cancel,
        };
        let mut fired_hook_ids = state
            .fired_hook_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let strategy_trigger = CompactionTrigger::Manual {
            custom_instructions,
        };
        let compaction = if self.compaction_needed(&stored.blueprint, &state, strategy_trigger) {
            let pre_dispatch = run_pre_compact(
                self,
                &fired_hook_ids,
                hook_ctx,
                trigger,
                custom_instructions,
            )
            .await?;
            track_fired_hook_ids(&mut fired_hook_ids, &pre_dispatch);
            self.record_hook_dispatch(&mut events, &pre_dispatch);
            for message in apply_hook_side_effects(&mut state, &pre_dispatch) {
                self.push_event(&mut events, SessionEventPayload::MessageItem { message });
            }
            if pre_dispatch.merged.block_reason.is_some() {
                let _ = self
                    .commit_and_publish(
                        &stored.blueprint,
                        None,
                        Some(expected_head),
                        Some(state),
                        events,
                        None,
                    )
                    .await?;
                return Ok(());
            }
            match self
                .compact_via_strategy(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut state,
                    &mut events,
                    &mut fired_hook_ids,
                    &turn_id,
                    strategy_trigger,
                    hook_cancel.child_token(),
                    &mut Usage::default(),
                )
                .await
            {
                Ok(compaction) => compaction,
                Err(error) => {
                    // The pass's exchange and the restore that ended it are
                    // already in `events`; commit them so the log tells the
                    // truth, then surface the failure.
                    if !events.is_empty() {
                        let _ = self
                            .commit_and_publish(
                                &stored.blueprint,
                                Some(snapshot),
                                Some(expected_head),
                                Some(state),
                                events,
                                None,
                            )
                            .await?;
                    }
                    return Err(error);
                }
            }
        } else {
            None
        };
        match compaction {
            Some(effects) => {
                let (result, payload) =
                    effects.apply_for_policy(&mut state, self.services.compaction.window_policy());
                // Only a rewrite re-arms the compact-sourced SessionStart
                // hooks and reaches PostCompact: both claim it happened.
                state.pending_session_start_source = Some(HookSessionStartSource::Compact);
                self.push_event(&mut events, payload);
                let post_dispatch =
                    run_post_compact(self, &fired_hook_ids, hook_ctx, trigger, &result.summary)
                        .await?;
                self.record_hook_dispatch(&mut events, &post_dispatch);
                for message in apply_hook_side_effects(&mut state, &post_dispatch) {
                    self.push_event(&mut events, SessionEventPayload::MessageItem { message });
                }
            }
            // The caller's answer: a durable marker that changes no state.
            None => self.push_event(
                &mut events,
                SessionEventPayload::ContextCompacted {
                    summary: "No compaction needed.".to_owned(),
                    effects: None,
                },
            ),
        }

        let _ = self
            .commit_and_publish(
                &stored.blueprint,
                Some(snapshot),
                Some(expected_head),
                Some(state),
                events,
                None,
            )
            .await?;
        Ok(())
    }

    /// Run one turn, recording its token usage on `turn_span` whether the
    /// turn succeeds or fails.
    async fn run_turn(
        &self,
        stored: StoredSession,
        turn: Turn,
        start_head: u64,
        turn_cancel: CancellationToken,
        live: &LiveTurnStream,
        turn_span: &tracing::Span,
    ) -> anyhow::Result<TurnCommit> {
        let mut totals = TurnSpanTotals::new(turn_span.clone());
        self.run_turn_inner(
            stored,
            turn,
            start_head,
            turn_cancel,
            live,
            turn_span,
            &mut totals.usage,
            &mut totals.provider_iterations,
        )
        .await
        // `totals` drops here (or while unwinding a panic, or when the task
        // is aborted) and records the totals on the span exactly once.
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_turn_inner(
        &self,
        stored: StoredSession,
        turn: Turn,
        start_head: u64,
        turn_cancel: CancellationToken,
        live: &LiveTurnStream,
        turn_span: &tracing::Span,
        turn_usage: &mut Usage,
        provider_iterations: &mut u32,
    ) -> anyhow::Result<TurnCommit> {
        let snapshot = self.services.resources.snapshot();
        let mut expected_head = start_head;
        let mut state = stored.state;
        let mut events = Vec::new();
        let mut fired_hook_ids = state
            .fired_hook_ids
            .iter()
            .cloned()
            .collect::<BTreeSet<_>>();
        let hook_model = turn
            .default_model
            .clone()
            .unwrap_or_else(|| stored.blueprint.default_model.clone());
        let hook_ctx = HookInvocationContext {
            turn_id: &turn.id,
            model: &hook_model,
            working_dir: &stored.blueprint.working_dir,
            cancel: &turn_cancel,
        };

        for warning in std::mem::take(&mut state.pending_warning_messages) {
            self.push_event(
                &mut events,
                SessionEventPayload::Warning {
                    message: format_hook_warning(&warning),
                },
            );
        }

        if let Some(source) = state.pending_session_start_source.take() {
            let hook_dispatch = run_session_start(self, &fired_hook_ids, hook_ctx, source).await?;
            track_fired_hook_ids(&mut fired_hook_ids, &hook_dispatch);
            self.record_hook_dispatch(&mut events, &hook_dispatch);
            if hook_dispatch.merged.block_reason.is_some()
                || hook_dispatch.merged.stop_reason.is_some()
            {
                warn!(
                    session_id = %self.session_id,
                    turn_id = %turn.id,
                    "hooks.ignored_block"
                );
            }
            for message in apply_hook_side_effects(&mut state, &hook_dispatch) {
                self.push_event(&mut events, SessionEventPayload::MessageItem { message });
            }
        }

        let prompt_dispatch = run_user_prompt_submit(
            self,
            &fired_hook_ids,
            hook_ctx,
            &turn.user_message.plain_text(),
        )
        .await?;
        track_fired_hook_ids(&mut fired_hook_ids, &prompt_dispatch);
        self.record_hook_dispatch(&mut events, &prompt_dispatch);
        for message in apply_hook_side_effects(&mut state, &prompt_dispatch) {
            self.push_event(&mut events, SessionEventPayload::MessageItem { message });
        }

        if turn_cancel.is_cancelled() {
            return Err(ProviderError::cancelled().into());
        }

        if let Some(reason) = prompt_dispatch
            .merged
            .stop_reason
            .clone()
            .or_else(|| prompt_dispatch.merged.block_reason.clone())
        {
            let payload = SessionEventPayload::InputRejected {
                message_id: turn.user_message.id.clone(),
                reason: reason.clone(),
            };
            halter_protocol::fold::apply_event(&mut state, &payload);
            self.push_event(&mut events, payload);
            let blocked = Message::System(SystemMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                text: reason,
            });
            state.append(blocked.clone());
            self.push_event(
                &mut events,
                SessionEventPayload::MessageItem { message: blocked },
            );
            events.push(self.make_event(SessionEventPayload::TurnCompleted {
                turn_id: turn.id,
                usage: turn_usage.clone(),
            }));
            return Ok(TurnCommit {
                expected_head,
                snapshot,
                state,
                events,
            });
        }

        // Captured before the user message is appended: FullTurn model-judge
        // panels are seeded with the pre-turn context and then submit the user
        // message as their own turn, so this avoids a duplicated user message.
        let full_turn_pre_messages = state.messages.clone();
        // Effective ledger count at the last consistent boundary, so the
        // strategy's notifications see each crossing once. Prepared first so
        // a fresh session's request base does not read as a crossing.
        self.prepare_token_ledger(
            &stored.blueprint,
            snapshot.as_ref(),
            &mut state,
            &mut events,
        );
        let mut ledger_at_boundary = BoundaryLedger {
            tokens: state.token_ledger.effective_tokens(),
            failed_compaction_at: None,
        };

        // CleanWindow prepares the window before delivering fresh input so
        // rollover cannot erase it. Prefix compaction includes fresh input in
        // its token budget. Both internal and driven executions use this path.
        let clean_window =
            self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow;
        let mut primary_pending = clean_window;
        if !primary_pending {
            let user_message = Message::User(turn.user_message.clone());
            state.append(user_message.clone());
            self.push_event(
                &mut events,
                SessionEventPayload::MessageItem {
                    message: user_message,
                },
            );
        }
        self.flush_turn_progress(
            &stored.blueprint,
            snapshot.clone(),
            &mut expected_head,
            &mut state,
            &mut events,
            live,
        )
        .await?;

        // Probed once per turn: the git subprocess probe is comparatively
        // expensive and the branch/dirty facts are stable enough for the
        // provider iterations of a single turn.
        let git_probe = probe_git(stored.blueprint.working_dir.clone()).await;

        let mut skip_context_boundary = false;
        loop {
            // Trigger B lands here: every append since the last boundary
            // (user message, tool results, hook side effects) has updated the
            // ledger and no tool call is unresolved, so a due compaction runs
            // now. The cap is the backstop behind it, checked only once
            // compaction has had its chance and before the provider sees the
            // context.
            let boundary_result = if std::mem::take(&mut skip_context_boundary) {
                Ok(())
            } else {
                self.context_boundary(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut state,
                    &mut events,
                    &mut fired_hook_ids,
                    hook_ctx,
                    &mut ledger_at_boundary,
                    turn_usage,
                    &turn_cancel,
                )
                .await
            };
            self.flush_turn_progress(
                &stored.blueprint,
                snapshot.clone(),
                &mut expected_head,
                &mut state,
                &mut events,
                live,
            )
            .await?;
            boundary_result?;
            // Hooks report a cancelled dispatch as a summary, not an error,
            // so the loop checks the token itself before the next step.
            if turn_cancel.is_cancelled() {
                return Err(ProviderError::cancelled().into());
            }
            if std::mem::take(&mut primary_pending) {
                let user_message = Message::User(turn.user_message.clone());
                state.append(user_message.clone());
                self.push_event(
                    &mut events,
                    SessionEventPayload::MessageItem {
                        message: user_message,
                    },
                );
                self.flush_turn_progress(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut expected_head,
                    &mut state,
                    &mut events,
                    live,
                )
                .await?;
            }
            let delivered = self
                .deliver_pending_input(
                    &mut state,
                    &mut events,
                    &mut fired_hook_ids,
                    hook_ctx,
                    &turn_cancel,
                )
                .await?;
            // Compact policies include freshly delivered input in the budget.
            // Admission happens after the opening boundary, so give compaction
            // another chance before enforcing the cap or sending that input.
            // CleanWindow instead prepares its window before input delivery.
            if delivered && !clean_window {
                let boundary_result = self
                    .context_boundary(
                        &stored.blueprint,
                        snapshot.clone(),
                        &mut state,
                        &mut events,
                        &mut fired_hook_ids,
                        hook_ctx,
                        &mut ledger_at_boundary,
                        turn_usage,
                        &turn_cancel,
                    )
                    .await;
                self.flush_turn_progress(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut expected_head,
                    &mut state,
                    &mut events,
                    live,
                )
                .await?;
                boundary_result?;
            }
            self.prepare_token_ledger(
                &stored.blueprint,
                snapshot.as_ref(),
                &mut state,
                &mut events,
            );
            self.flush_turn_progress(
                &stored.blueprint,
                snapshot.clone(),
                &mut expected_head,
                &mut state,
                &mut events,
                live,
            )
            .await?;
            if turn_cancel.is_cancelled() {
                return Err(ProviderError::cancelled().into());
            }
            ensure_provider_iteration_allowed(stored.blueprint.max_turns, *provider_iterations)?;
            *provider_iterations = provider_iterations.saturating_add(1);
            self.services
                .context
                .check_cap(state.token_ledger.effective_tokens())?;

            let observed = observe_state(stored.blueprint.working_dir.clone(), git_probe.clone());
            let (plan, prompt) = self
                .plan_and_assemble(&stored.blueprint, snapshot.as_ref(), &state, &observed)
                .await?;

            let selected_models = select_models(
                &stored.blueprint.default_model,
                &stored.blueprint.subagent_model,
                turn.default_model.as_ref(),
                turn.subagent_model.as_ref(),
            );
            let model = self.services.models.model(&selected_models.default_model)?;
            // The model comes from the blueprint and turn overrides, which
            // are fixed for the turn, so record it once. Re-recording a span
            // field makes the compact formatter repeat it on every line.
            if *provider_iterations == 1 {
                turn_span.record("provider", tracing::field::display(&model.provider));
                turn_span.record("model", tracing::field::display(&model.model));
                turn_span.record("model_id", tracing::field::display(&model.id));
            }
            let subagent_model = self
                .services
                .models
                .model(&selected_models.subagent_model)?;
            let provider = self.services.models.provider(&model.provider)?;

            // FullTurn model-judge: on the opening inference of the turn, fan the
            // user message out to the panel as full sub-sessions, synthesize their
            // outcomes, and inject the result as advisory guidance for the default
            // model. The synthesis and the guidance are logged, not transcribed,
            // and first-step only — the default's own output carries the
            // influence forward through the rest of the turn.
            let mut request_messages = plan.messages.clone();
            if *provider_iterations == 1
                && let Some(judge) = self
                    .services
                    .models
                    .full_turn_judge(&selected_models.default_model)
            {
                let inputs = crate::model_judge::FullTurnInputs {
                    services: self.services.clone(),
                    blueprint: stored.blueprint.clone(),
                    snapshot: snapshot.clone(),
                    fork_messages: full_turn_pre_messages.clone(),
                    judge_messages: plan.messages.clone(),
                    prompt: prompt.clone(),
                    session_id: self.session_id.clone(),
                    turn_id: turn.id.clone(),
                    user_text: turn.user_message.plain_text(),
                };
                if let Some((synthesis, guidance)) = crate::model_judge::run_full_turn_deliberation(
                    inputs,
                    judge,
                    turn_cancel.child_token(),
                )
                .await
                {
                    if let Some(usage) = &synthesis.usage {
                        turn_usage.saturating_accumulate(usage);
                    }
                    let guidance = Message::User(guidance);
                    for message in [Message::Assistant(synthesis), guidance.clone()] {
                        let payload = SessionEventPayload::MessageRecorded { message };
                        halter_protocol::fold::apply_event(&mut state, &payload);
                        self.push_event(&mut events, payload);
                    }
                    request_messages.push(guidance);
                }
            }

            let request_only_tokens =
                halter_protocol::estimate_messages_tokens(&request_messages[plan.messages.len()..]);
            self.services.context.check_cap(
                state
                    .token_ledger
                    .effective_tokens()
                    .saturating_add(request_only_tokens),
            )?;

            let request = ProviderRequest {
                session_id: self.session_id.clone(),
                turn_id: turn.id.clone(),
                model: model.clone(),
                prompt,
                compacted_prefix: plan.compacted_prefix.clone(),
                messages: request_messages,
                tools: plan.tool_specs.clone(),
                previous_response_id: plan.previous_response_id.clone(),
                new_messages_start: plan.new_messages_start,
            };

            let materialized = self
                .run_provider_request(
                    &model,
                    provider.as_ref(),
                    request,
                    turn_cancel.child_token(),
                    async || {
                        // Retire the ID before sending anything else, even if the
                        // next request fails or the adapter stops during replay.
                        self.invalidate_response_chain(&mut state, &mut events);
                        self.flush_turn_progress(
                            &stored.blueprint,
                            snapshot.clone(),
                            &mut expected_head,
                            &mut state,
                            &mut events,
                            live,
                        )
                        .await
                    },
                )
                .await;
            let (materialized, interrupted) = match materialized {
                Ok(message) => (message, false),
                Err(error) => match error.downcast::<InterruptedAssistant>() {
                    Ok(interrupted) => (interrupted.partial, true),
                    Err(error) => return Err(error),
                },
            };
            state
                .usage_so_far
                .saturating_accumulate(&materialized.usage);
            turn_usage.saturating_accumulate(&materialized.usage);
            debug!(
                session_id = %self.session_id,
                turn_id = %turn.id,
                model_id = %model.id,
                subagent_model_id = %subagent_model.id,
                "selected models for provider iteration"
            );

            // A refused reply is logged but never enters the transcript: the
            // provider asks for its partial output to be discarded, and the
            // next request must not replay it.
            let refusal = match &materialized.message.stop_reason {
                Some(StopReason::Refusal(refusal)) => Some(refusal.clone()),
                _ => None,
            };
            let assistant_message = Message::Assistant(materialized.message.clone());
            let record_only =
                refusal.is_some() || (interrupted && materialized.message.parts.is_empty());
            if !record_only {
                state.append(assistant_message.clone());
            }

            // Track response ID for previous_response_id chaining. A refused
            // response must not be chained from either.
            if interrupted || refusal.is_some() {
                state.last_response_id = None;
                state.messages_seen_by_provider = 0;
            } else if let Some(ref resp_id) = materialized.response_id {
                state.last_response_id = Some(resp_id.clone());
                state.messages_seen_by_provider = state.messages.len();
            }

            for payload in materialized.events {
                self.push_event(&mut events, payload);
            }
            let payload = if record_only {
                SessionEventPayload::MessageRecorded {
                    message: assistant_message,
                }
            } else {
                SessionEventPayload::MessageItem {
                    message: assistant_message,
                }
            };
            self.push_event(&mut events, payload);

            if interrupted || refusal.is_some() {
                self.flush_turn_progress(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut expected_head,
                    &mut state,
                    &mut events,
                    live,
                )
                .await?;
                // The turn task turns a `Refusal` error into
                // `TurnFailed { refusal: Some(..) }`.
                return Err(match refusal {
                    Some(refusal) => refusal.into(),
                    None => ProviderError::cancelled().into(),
                });
            }

            let tool_calls = assistant_tool_calls(&materialized.message);
            if tool_calls.is_empty() {
                let window_before_boundary = state.context_window;
                // Trigger A: the response is in and no tool call is pending,
                // so the ledger's verdict can be acted on right away.
                let boundary_result = self
                    .context_boundary(
                        &stored.blueprint,
                        snapshot.clone(),
                        &mut state,
                        &mut events,
                        &mut fired_hook_ids,
                        hook_ctx,
                        &mut ledger_at_boundary,
                        turn_usage,
                        &turn_cancel,
                    )
                    .await;
                self.flush_turn_progress(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut expected_head,
                    &mut state,
                    &mut events,
                    live,
                )
                .await?;
                boundary_result?;
                if turn_cancel.is_cancelled() {
                    return Err(ProviderError::cancelled().into());
                }
                if self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow
                    && state.context_window != window_before_boundary
                {
                    continue;
                }

                let stop_dispatch = run_stop(
                    self,
                    &fired_hook_ids,
                    HookInvocationContext {
                        turn_id: &turn.id,
                        model: &model.id,
                        working_dir: &stored.blueprint.working_dir,
                        cancel: &turn_cancel,
                    },
                    Some(&materialized.message),
                    true,
                )
                .await?;
                track_fired_hook_ids(&mut fired_hook_ids, &stop_dispatch);
                self.record_hook_dispatch(&mut events, &stop_dispatch);
                for message in apply_hook_side_effects(&mut state, &stop_dispatch) {
                    self.push_event(&mut events, SessionEventPayload::MessageItem { message });
                }
                if let Some(reason) = stop_dispatch.merged.block_reason.clone() {
                    let continuation = Message::User(halter_protocol::UserMessage::harness(
                        if reason.trim().is_empty() {
                            "Continue."
                        } else {
                            &reason
                        },
                    ));
                    state.append(continuation.clone());
                    self.push_event(
                        &mut events,
                        SessionEventPayload::MessageItem {
                            message: continuation,
                        },
                    );
                    self.flush_turn_progress(
                        &stored.blueprint,
                        snapshot.clone(),
                        &mut expected_head,
                        &mut state,
                        &mut events,
                        live,
                    )
                    .await?;
                    continue;
                }

                if !stop_dispatch.merged.additional_context.is_empty()
                    || !stop_dispatch.merged.system_messages.is_empty()
                {
                    let window_before_boundary = state.context_window;
                    let boundary_result = self
                        .context_boundary(
                            &stored.blueprint,
                            snapshot.clone(),
                            &mut state,
                            &mut events,
                            &mut fired_hook_ids,
                            hook_ctx,
                            &mut ledger_at_boundary,
                            turn_usage,
                            &turn_cancel,
                        )
                        .await;
                    self.flush_turn_progress(
                        &stored.blueprint,
                        snapshot.clone(),
                        &mut expected_head,
                        &mut state,
                        &mut events,
                        live,
                    )
                    .await?;
                    boundary_result?;
                    if self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow
                        && state.context_window != window_before_boundary
                    {
                        continue;
                    }
                    self.services
                        .context
                        .check_cap(state.token_ledger.effective_tokens())?;
                }

                // Stop hooks and final compaction can take time. Input
                // accepted during those awaits extends this execution.
                let delivered = self
                    .deliver_pending_input(
                        &mut state,
                        &mut events,
                        &mut fired_hook_ids,
                        hook_ctx,
                        &turn_cancel,
                    )
                    .await?;
                self.prepare_token_ledger(
                    &stored.blueprint,
                    snapshot.as_ref(),
                    &mut state,
                    &mut events,
                );
                self.flush_turn_progress(
                    &stored.blueprint,
                    snapshot.clone(),
                    &mut expected_head,
                    &mut state,
                    &mut events,
                    live,
                )
                .await?;
                if turn_cancel.is_cancelled() {
                    return Err(ProviderError::cancelled().into());
                }
                if delivered {
                    skip_context_boundary = clean_window;
                    continue;
                }

                info!(
                    session_id = %self.session_id,
                    turn_id = %turn.id,
                    input_tokens = turn_usage.input_tokens,
                    output_tokens = turn_usage.output_tokens,
                    "turn completed without tool calls"
                );
                events.push(self.make_event(SessionEventPayload::TurnCompleted {
                    turn_id: turn.id,
                    usage: turn_usage.clone(),
                }));
                return Ok(TurnCommit {
                    expected_head,
                    snapshot,
                    state,
                    events,
                });
            }

            info!(
                session_id = %self.session_id,
                turn_id = %turn.id,
                tool_call_count = tool_calls.len(),
                "assistant requested tool calls"
            );

            self.execute_tool_calls(
                &stored.blueprint,
                snapshot.clone(),
                turn_cancel.child_token(),
                &selected_models.default_model,
                &selected_models.subagent_model,
                &turn.id,
                &mut fired_hook_ids,
                &mut state,
                tool_calls,
                &mut events,
                Some((&mut expected_head, live)),
            )
            .await?;
            self.flush_turn_progress(
                &stored.blueprint,
                snapshot.clone(),
                &mut expected_head,
                &mut state,
                &mut events,
                live,
            )
            .await?;
        }
    }

    /// Deliver durably accepted input only at boundaries where every tool
    /// call has its result and the context window has already been prepared.
    /// Hook-blocked input leaves the inbox through an explicit rejection.
    async fn deliver_pending_input(
        &self,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        fired_hook_ids: &mut BTreeSet<String>,
        hook_ctx: HookInvocationContext<'_>,
        cancel: &CancellationToken,
    ) -> anyhow::Result<bool> {
        let Some(driver) = &self.inbox else {
            return Ok(false);
        };
        if cancel.is_cancelled() {
            return Err(ProviderError::cancelled().into());
        }
        let mut delivered = false;
        for input in driver.pending().await? {
            if cancel.is_cancelled() {
                return Err(ProviderError::cancelled().into());
            }
            driver.attempt(input.id.clone()).await?;
            let dispatch =
                run_user_prompt_submit(self, fired_hook_ids, hook_ctx, &input.plain_text()).await?;
            track_fired_hook_ids(fired_hook_ids, &dispatch);
            self.record_hook_dispatch(events, &dispatch);
            if cancel.is_cancelled() {
                return Err(ProviderError::cancelled().into());
            }
            for message in apply_hook_side_effects(state, &dispatch) {
                self.push_event(events, SessionEventPayload::MessageItem { message });
            }
            let payload = match dispatch.merged.stop_reason.or(dispatch.merged.block_reason) {
                Some(reason) => SessionEventPayload::InputRejected {
                    message_id: input.id,
                    reason,
                },
                None => {
                    delivered = true;
                    SessionEventPayload::MessageItem {
                        message: Message::User(input),
                    }
                }
            };
            halter_protocol::fold::apply_event(state, &payload);
            self.push_event(events, payload);
        }
        Ok(delivered)
    }

    #[expect(clippy::too_many_arguments)]
    pub(crate) async fn execute_tool_calls(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        cancel: CancellationToken,
        effective_model: &ModelId,
        effective_subagent_model: &ModelId,
        turn_id: &halter_protocol::TurnId,
        fired_hook_ids: &mut BTreeSet<String>,
        state: &mut SessionState,
        tool_calls: Vec<ToolCall>,
        events: &mut Vec<PendingEvent>,
        // `Some` inside a turn: each batch is checkpointed before it runs and
        // after its results. Compaction passes `None` to stay atomic.
        mut checkpoint: Option<(&mut u64, &LiveTurnStream)>,
    ) -> anyhow::Result<()> {
        let mut follow_ups = Vec::new();

        let tools = self.services.tools.clone();
        for batch in batch_tool_calls_by_concurrency(
            |name| match name.0 == crate::SKILL_TOOL_NAME {
                true => Some(halter_protocol::ToolConcurrency::ReadOnly),
                false => tools.concurrency_for(&name.0),
            },
            tool_calls,
        ) {
            // Phase A: pre-hook + block check + context build (sequential per call,
            // because each mutates `state` and may change `call.arguments`).
            let mut prepared: Vec<PreparedToolCall> = Vec::with_capacity(batch.len());
            for mut call in batch {
                // One `tool_call` span per call covers its pre-hooks,
                // execution, and post-hooks. Arguments are never span fields.
                let span = info_span!(
                    "tool_call",
                    session_id = %self.session_id,
                    turn_id = %turn_id,
                    tool_name = %call.name,
                    tool_call_id = %call.id,
                    outcome = Empty,
                    is_error = Empty,
                );
                let mut outcome = crate::span_outcome::SpanOutcome::new(span.clone());
                let pre_dispatch = run_pre_tool_use(
                    self,
                    fired_hook_ids,
                    HookInvocationContext {
                        turn_id,
                        model: effective_model,
                        working_dir: &blueprint.working_dir,
                        cancel: &cancel,
                    },
                    &call,
                )
                .instrument(span.clone())
                .await
                .inspect_err(|_| outcome.record("error"))?;
                track_fired_hook_ids(fired_hook_ids, &pre_dispatch);
                self.record_hook_dispatch(events, &pre_dispatch);
                for message in apply_hook_side_effects(state, &pre_dispatch) {
                    self.push_event(events, SessionEventPayload::MessageItem { message });
                }
                if let Some(updated_input) = pre_dispatch.merged.updated_input.clone() {
                    call.arguments = updated_input;
                }
                // Info/debug events inside `tool_call` get the call's ids from
                // the span, which shares their target and is info level, so a
                // level filter that enables them enables it too. Repeating the
                // ids would print them twice.
                span.in_scope(|| {
                    info!("executing tool call");
                });
                self.push_event(
                    events,
                    SessionEventPayload::ToolExecutionStarted { call: call.clone() },
                );

                let rejection = match (pre_dispatch.merged.block_reason.clone(), &call.arguments) {
                    (Some(reason), _) => {
                        outcome.record("blocked");
                        span.in_scope(|| {
                            info!("tool call blocked by hook");
                            // Hook-authored text; kept below info.
                            debug!(reason = %reason, "tool call block reason");
                        });
                        Some(reason)
                    }
                    // Materialization keeps arguments that are not JSON as
                    // text; the tool never sees them.
                    (None, serde_json::Value::String(raw)) => {
                        serde_json::from_str::<serde_json::Value>(raw)
                            .err()
                            .map(|error| {
                                outcome.record("error");
                                span.in_scope(|| {
                                    info!(%error, "tool call arguments are not valid JSON");
                                });
                                format!(
                                    "invalid tool input: the arguments are not valid JSON ({error}), so the tool did not run; send the call again with its arguments as one JSON object. Received: {raw}"
                                )
                            })
                    }
                    (None, _) => None,
                };
                if let Some(reason) = rejection {
                    span.record("is_error", true);
                    let id = MessageId::new();
                    let output = &self.services.tool_output;
                    let error =
                        bound_error(output, &self.session_id, &id, ToolError::new(reason)).await;
                    let outcome = ToolExecutionOutcome {
                        call: call.clone(),
                        result: Err(error.clone()),
                    };
                    let message = Message::Tool(ToolResultMessage {
                        id,
                        call_id: call.id.clone(),
                        content: ToolResult::Empty,
                        error: Some(error),
                        created_at: Utc::now(),
                    });
                    state.append(message.clone());
                    self.push_event(
                        events,
                        SessionEventPayload::ToolExecutionCompleted { outcome },
                    );
                    self.push_event(events, SessionEventPayload::MessageItem { message });
                    continue;
                }

                let (emit, tool_event_drain) = self.spawn_tool_event_sink();
                let context = halter_tools::ToolContext {
                    session_id: self.session_id.clone(),
                    working_dir: blueprint.working_dir.clone(),
                    path_locks: self.services.path_locks.clone(),
                    tool_sessions: self.services.tool_sessions.clone(),
                    snapshot: snapshot.clone(),
                    cancel: cancel.child_token(),
                    emit,
                    policy: self.services.policy.clone(),
                    shell_timeout_secs: self.services.shell_timeout_secs,
                    subagent_parent: Some(Arc::new(SubagentParentContext {
                        blueprint: blueprint.clone(),
                        state: state.clone(),
                        snapshot: snapshot.clone(),
                        model: effective_model.clone(),
                        subagent_model: effective_subagent_model.clone(),
                    })),
                };
                state.pending_tool_calls.insert(
                    call.id.clone(),
                    PendingToolCall {
                        call: call.clone(),
                        submitted_at: Utc::now(),
                    },
                );

                prepared.push(PreparedToolCall {
                    call,
                    context,
                    tool_event_drain,
                    span,
                    outcome,
                });
            }

            // Durable before anything runs: a crash mid-batch leaves the
            // calls in `pending_tool_calls` for recovery to answer.
            if let Some((expected_head, live)) = &mut checkpoint {
                self.flush_turn_progress(
                    blueprint,
                    snapshot.clone(),
                    expected_head,
                    state,
                    events,
                    live,
                )
                .await?;
            }

            // Phase B: dispatch execution. For Exclusive or single-call batches this
            // is serial; for ReadOnly/ParallelSafe batches of >1, runs concurrently.
            // `skill` resolves against the snapshot rather than the registry;
            // its instructions travel as a follow-up user message.
            let tools = self.services.tools.clone();
            let executions: Vec<anyhow::Result<(ToolResult, Option<Message>)>> =
                futures::future::join_all(prepared.iter().map(|p| {
                    let tools = tools.clone();
                    let context = p.context.clone();
                    let args = p.call.arguments.clone();
                    let name = p.call.name.0.clone();
                    async move {
                        let run = async {
                            if name == crate::SKILL_TOOL_NAME {
                                return crate::skills::load_skill(&context.snapshot, &args)
                                    .map(|(result, message)| (result, Some(message)));
                            }
                            tools
                                .execute(&name, context, args)
                                .await
                                .map(|result| (result, None))
                        };
                        // A panicking tool fails its call, not the turn.
                        futures::FutureExt::catch_unwind(std::panic::AssertUnwindSafe(run))
                            .await
                            .unwrap_or_else(|panic| {
                                let message = panic
                                    .downcast_ref::<&str>()
                                    .copied()
                                    .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
                                    .unwrap_or("no message");
                                Err(anyhow::anyhow!(
                                    "tool '{name}' panicked: {message}; it may have partially completed"
                                ))
                            })
                    }
                    .instrument(p.span.clone())
                }))
                .await;
            // Record execution outcomes up front, so a post-hook error that
            // aborts Phase C cannot leave executed calls without one.
            for (prep, execution) in prepared.iter_mut().zip(&executions) {
                prep.span.record("is_error", execution.is_err());
                prep.outcome
                    .record(if execution.is_ok() { "ok" } else { "error" });
            }

            // Phase C: post-hook + state mutation (sequential, original order).
            for (prep, execution) in prepared.into_iter().zip(executions) {
                let PreparedToolCall {
                    call,
                    context,
                    tool_event_drain,
                    span,
                    outcome: _,
                } = prep;
                drop(context);
                for payload in tool_event_drain
                    .into_events()
                    .into_iter()
                    .filter_map(|event| tool_runtime_event_payload(&call.id, event))
                {
                    self.push_event(events, payload);
                }

                let (mut content, error) = match execution {
                    Ok((result, follow_up)) => {
                        follow_ups.extend(follow_up);
                        span.in_scope(|| {
                            debug!(
                                result_kind = tool_result_kind(&result),
                                "tool call completed"
                            );
                        });
                        (result, None)
                    }
                    Err(error) => {
                        span.in_scope(|| {
                            // Warn is enabled at the default filter, where the
                            // info-level span is not, so keep the ids here.
                            warn!(
                                session_id = %self.session_id,
                                tool_call_id = %call.id,
                                tool_name = %call.name,
                                error = %format_args!("{error:#}"),
                                "tool call failed"
                            );
                        });
                        // `{:#}` keeps the context chain, so a wrapped cause
                        // reaches the model too.
                        (
                            ToolResult::Empty,
                            Some(ToolError::new(format!("{error:#}"))),
                        )
                    }
                };
                if error.is_none() {
                    let post_dispatch = run_post_tool_use(
                        self,
                        fired_hook_ids,
                        HookInvocationContext {
                            turn_id,
                            model: effective_model,
                            working_dir: &blueprint.working_dir,
                            cancel: &cancel,
                        },
                        &call,
                        &content,
                    )
                    .instrument(span.clone())
                    .await?;
                    track_fired_hook_ids(fired_hook_ids, &post_dispatch);
                    self.record_hook_dispatch(events, &post_dispatch);
                    for message in apply_hook_side_effects(state, &post_dispatch) {
                        self.push_event(events, SessionEventPayload::MessageItem { message });
                    }
                    if let Some(updated_output) = post_dispatch.merged.updated_output {
                        content = tool_result_from_hook_value(updated_output);
                    }
                } else if let Some(tool_error) = error.as_ref() {
                    let post_dispatch = run_post_tool_use_failure(
                        self,
                        fired_hook_ids,
                        HookInvocationContext {
                            turn_id,
                            model: effective_model,
                            working_dir: &blueprint.working_dir,
                            cancel: &cancel,
                        },
                        &call,
                        tool_error,
                    )
                    .instrument(span.clone())
                    .await?;
                    track_fired_hook_ids(fired_hook_ids, &post_dispatch);
                    self.record_hook_dispatch(events, &post_dispatch);
                    for message in apply_hook_side_effects(state, &post_dispatch) {
                        self.push_event(events, SessionEventPayload::MessageItem { message });
                    }
                }
                // Every executed call's result is committed here, whatever
                // produced it: bounded once, so the log holds exactly what the
                // model saw. The completion event keeps the whole result; the
                // transcript keeps only its model text.
                let id = MessageId::new();
                let output = &self.services.tool_output;
                let (result, content, error) = match error {
                    None => {
                        let result = bound_result(output, &self.session_id, &id, content).await;
                        let content = transcript_content(&result);
                        (Ok(result), content, None)
                    }
                    Some(error) => {
                        let error = bound_error(output, &self.session_id, &id, error).await;
                        (Err(error.clone()), content, Some(error))
                    }
                };
                let outcome = ToolExecutionOutcome {
                    call: call.clone(),
                    result,
                };
                let message = Message::Tool(ToolResultMessage {
                    id,
                    call_id: call.id.clone(),
                    content,
                    error,
                    created_at: Utc::now(),
                });

                state.pending_tool_calls.shift_remove(&call.id);
                state.append(message.clone());
                self.push_event(
                    events,
                    SessionEventPayload::ToolExecutionCompleted { outcome },
                );
                self.push_event(events, SessionEventPayload::MessageItem { message });
            }
            if let Some((expected_head, live)) = &mut checkpoint {
                self.flush_turn_progress(
                    blueprint,
                    snapshot.clone(),
                    expected_head,
                    state,
                    events,
                    live,
                )
                .await?;
            }
        }

        // After every tool result: providers reject a user message between
        // an assistant's tool calls and their results.
        for message in follow_ups {
            state.append(message.clone());
            self.push_event(events, SessionEventPayload::MessageItem { message });
        }

        Ok(())
    }

    /// Plan the next provider request over `state`'s transcript and assemble
    /// its prompt. Shared by the turn loop and compaction strategies, so a
    /// strategy's inferences carry the same static prefix as the turn and
    /// hit the same prompt cache.
    pub(crate) async fn plan_and_assemble(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: &ResourceSnapshot,
        state: &SessionState,
        observed: &ObservedState,
    ) -> anyhow::Result<(ContextPlan, AssembledPrompt)> {
        let plan = self
            .services
            .context_manager
            .plan(
                blueprint,
                state,
                observed,
                snapshot,
                &crate::skills::tool_specs(self.services.tools.specs(), snapshot),
            )
            .await?;
        let prompt = self.services.prompt_assembler.assemble(&plan).await?;
        Ok((plan, prompt))
    }

    pub(crate) fn invalidate_response_chain(
        &self,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
    ) {
        state.last_response_id = None;
        state.messages_seen_by_provider = 0;
        self.push_event(
            events,
            SessionEventPayload::Warning {
                message: "Previous response unavailable. Retrying with local history.".to_owned(),
            },
        );
    }

    /// Stream one provider request and materialize the reply, with duplicate
    /// tool calls removed. Appends nothing.
    pub(crate) async fn run_provider_request(
        &self,
        model: &ResolvedModel,
        provider: &dyn Provider,
        request: ProviderRequest,
        cancel: CancellationToken,
        on_missing_response: impl AsyncFnOnce() -> anyhow::Result<()>,
    ) -> anyhow::Result<MaterializedAssistantMessage> {
        let turn_id = request.turn_id.clone();
        let infer = async |request| -> anyhow::Result<MaterializedAssistantMessage> {
            let provider_stream = tokio::select! {
                biased;
                () = cancel.cancelled() => return Err(ProviderError::cancelled().into()),
                result = provider.stream(request, cancel.child_token()) => result?,
            };
            materialize_assistant_message_with_cancel(provider_stream, model, &cancel).await
        };
        // Replay only this inference. The full request already includes completed
        // tool calls and their results, so no hooks or tools need to run again.
        let mut materialized = if request.previous_response_id.is_some() {
            match infer(request.clone()).await {
                Err(error)
                    if error
                        .downcast_ref::<ProviderError>()
                        .is_some_and(|e| e.kind == ProviderErrorKind::PreviousResponseNotFound) =>
                {
                    on_missing_response().await?;
                    infer(ProviderRequest {
                        previous_response_id: None,
                        new_messages_start: 0,
                        ..request
                    })
                    .await?
                }
                result => result?,
            }
        } else {
            infer(request).await?
        };
        debug!(
            session_id = %self.session_id,
            turn_id = %turn_id,
            model_id = %model.id,
            assistant_part_count = materialized.message.parts.len(),
            stop_reason = ?materialized.message.stop_reason,
            input_tokens = materialized.usage.input_tokens,
            output_tokens = materialized.usage.output_tokens,
            cache_creation_input_tokens = materialized.usage.cache_creation_input_tokens,
            cache_read_input_tokens = materialized.usage.cache_read_input_tokens,
            "materialized assistant message"
        );

        let (deduped_parts, duplicate_tool_calls) =
            dedupe_assistant_tool_call_parts(std::mem::take(&mut materialized.message.parts));
        materialized.message.parts = deduped_parts;
        if duplicate_tool_calls > 0 {
            warn!(
                session_id = %self.session_id,
                turn_id = %turn_id,
                duplicate_tool_call_count = duplicate_tool_calls,
                "deduped duplicate tool calls from provider output"
            );
        }
        Ok(materialized)
    }

    fn prepare_token_ledger(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: &ResourceSnapshot,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
    ) {
        let segments = crate::context::prompt_segments(blueprint, state, snapshot);
        let tools = crate::skills::tool_specs(self.services.tools.specs(), snapshot);
        let request_tokens = halter_protocol::estimate_request_tokens(&segments, &tools);
        if !state.token_ledger.needs_request_preparation(request_tokens) {
            return;
        }
        let compacted_prefix = &state.compacted_prefix;
        let messages = &state.messages;
        state
            .token_ledger
            .prepare_request(request_tokens, compacted_prefix, messages);
        self.push_event(
            events,
            SessionEventPayload::ContextProjectionUpdated { request_tokens },
        );
    }

    /// [`CompactionStrategy::needs_compaction`] against the default model's
    /// provider, asked before any hook fires. A model or provider that does
    /// not resolve answers with default capabilities, so the pass runs and
    /// [`Self::compact_via_strategy`] reports the resolution error.
    fn compaction_needed(
        &self,
        blueprint: &SessionBlueprint,
        state: &SessionState,
        trigger: CompactionTrigger<'_>,
    ) -> bool {
        let models = &self.services.models;
        let capabilities = models
            .model(&blueprint.default_model)
            .and_then(|model| models.provider(&model.provider))
            .map(|provider| provider.capabilities())
            .unwrap_or_default();
        self.services
            .compaction
            .needs_compaction(state, &capabilities, trigger)
    }

    /// Hand the session to the configured strategy for one compaction pass
    /// against the session's default model. The strategy may append to
    /// `state` and `events` on the way. When it returns `Err` or `Ok(None)`
    /// after appending, the transcript window goes back to what it was
    /// through a logged `ContextRestored` transition: the model never sees
    /// the half-finished exchange, while the log, the session totals, and
    /// `turn_usage` keep every message and token the pass produced.
    #[expect(clippy::too_many_arguments)]
    async fn compact_via_strategy(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        fired_hook_ids: &mut BTreeSet<String>,
        turn_id: &TurnId,
        trigger: CompactionTrigger<'_>,
        cancel: CancellationToken,
        turn_usage: &mut Usage,
    ) -> anyhow::Result<Option<crate::CompactionEffects>> {
        self.prepare_token_ledger(blueprint, &snapshot, state, events);
        let model = self.services.models.model(&blueprint.default_model)?;
        let provider = self.services.models.provider(&model.provider)?;
        // Compaction is rare enough that its own git probe is cheaper than
        // threading the turn's through every boundary.
        let observed = observe_state(
            blueprint.working_dir.clone(),
            probe_git(blueprint.working_dir.clone()).await,
        );
        let strategy = self.services.compaction.clone();
        let window_before = halter_protocol::RestoredContext {
            messages: state.messages.clone(),
            compacted_prefix: state.compacted_prefix.clone(),
            token_ledger: state.token_ledger,
        };
        let mut inference_usage = Usage::default();
        let result = strategy
            .compact(CompactionContext::new(
                self,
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
                &mut inference_usage,
            ))
            .await;
        turn_usage.saturating_accumulate(&inference_usage);
        // A rejected response was billed: log it as the reply it was, so
        // the fold counts its usage like any other. One that cost and said
        // nothing leaves the log alone.
        if let Some(rejected) = result
            .as_ref()
            .err()
            .and_then(|error| {
                error
                    .chain()
                    .find_map(|cause| cause.downcast_ref::<ProviderCompactionRejected>())
            })
            .filter(|rejected| rejected.usage != Usage::default() || !rejected.text.is_empty())
        {
            let payload = SessionEventPayload::MessageRecorded {
                message: Message::Assistant(AssistantMessage {
                    id: MessageId::new(),
                    created_at: Utc::now(),
                    parts: (!rejected.text.is_empty())
                        .then(|| AssistantPart::Text {
                            text: rejected.text.clone(),
                        })
                        .into_iter()
                        .collect(),
                    stop_reason: None,
                    usage: Some(rejected.usage.clone()),
                    replay_meta: Default::default(),
                }),
            };
            halter_protocol::fold::apply_event(state, &payload);
            self.push_event(events, payload);
            turn_usage.saturating_accumulate(&rejected.usage);
        }
        let reason = match &result {
            Ok(Some(_)) => return result,
            Ok(None) => "nothing to compact".to_owned(),
            Err(error) => format!("{error:#}"),
        };
        if state.messages != window_before.messages
            || state.compacted_prefix != window_before.compacted_prefix
        {
            let payload = SessionEventPayload::ContextRestored {
                reason,
                effects: Box::new(window_before),
            };
            halter_protocol::fold::apply_event(state, &payload);
            self.push_event(events, payload);
        }
        result
    }

    /// A consistent boundary in the turn loop: no assistant tool call is
    /// awaiting its result, so the ledger's verdict can be acted on. Delivers
    /// the strategy's exactly-once notifications, then compacts when the
    /// ledger is at or past the threshold.
    #[expect(clippy::too_many_arguments)]
    async fn context_boundary(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        fired_hook_ids: &mut BTreeSet<String>,
        hook_ctx: HookInvocationContext<'_>,
        ledger_at_last_boundary: &mut BoundaryLedger,
        turn_usage: &mut Usage,
        cancel: &CancellationToken,
    ) -> anyhow::Result<()> {
        self.prepare_token_ledger(blueprint, &snapshot, state, events);
        let window_before_boundary = state.context_window;
        let settings = self.services.context;
        let boundary = CompactionBoundary::new(
            &blueprint.session_id,
            state.context_window,
            ledger_at_last_boundary.tokens,
            state.token_ledger.effective_tokens(),
            settings.compaction_threshold,
            &state.compaction_notifications,
        );
        for notification in self.services.compaction.context_boundary(boundary) {
            if notification.id.trim().is_empty() {
                anyhow::bail!("failed to evaluate context boundary: notification id is empty");
            }
            if state.compaction_notifications.contains(&notification.id) {
                continue;
            }
            for payload in [
                SessionEventPayload::CompactionNotified {
                    id: notification.id,
                },
                SessionEventPayload::MessageItem {
                    message: notification.message,
                },
            ] {
                halter_protocol::fold::apply_event(state, &payload);
                self.push_event(events, payload);
            }
        }

        let clean_window =
            self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow;
        let requested =
            clean_window && crate::session_search::new_context_requested(&state.messages);
        let due = if clean_window {
            requested || settings.rollover_due(state.token_ledger.effective_tokens())
        } else {
            settings.compaction_due_after(
                state.token_ledger.effective_tokens(),
                ledger_at_last_boundary.failed_compaction_at,
            )
        };
        debug!(
            session_id = %blueprint.session_id,
            context_window = state.context_window,
            effective_tokens = state.token_ledger.effective_tokens(),
            authoritative_tokens = state.token_ledger.authoritative_tokens,
            inferred_tokens = state.token_ledger.inferred_tokens,
            request_tokens = state.token_ledger.request_tokens,
            compaction_threshold = settings.compaction_threshold,
            max_tokens = ?settings.max_tokens,
            message_count = state.messages.len(),
            clean_window,
            requested,
            due,
            "evaluated context boundary"
        );
        if due {
            let failed = self
                .run_automatic_compaction(
                    blueprint,
                    snapshot.clone(),
                    state,
                    events,
                    fired_hook_ids,
                    hook_ctx,
                    turn_usage,
                    cancel,
                )
                .await?;
            ledger_at_last_boundary.failed_compaction_at =
                failed.then(|| state.token_ledger.effective_tokens());
        }
        // A successful pass may run PostCompact hooks that append prompt-only
        // context. Refresh the request base before the caller enforces the
        // cap; otherwise those segments would reach the provider uncounted.
        self.prepare_token_ledger(blueprint, &snapshot, state, events);
        let tokens = state.token_ledger.effective_tokens();
        ledger_at_last_boundary.tokens = tokens;
        let rewrote = state.context_window != window_before_boundary;
        if clean_window && rewrote && settings.rollover_due(tokens) {
            anyhow::bail!(
                "clean window bootstrap exceeds its rollover threshold; increase context.compaction_threshold or reduce prompt and tool declarations"
            );
        }
        // A rewrite that leaves the context still due made no progress the
        // next boundary could improve on: back off as after a failure,
        // rather than paying for the same rewrite at every boundary.
        if rewrote && settings.compaction_due(tokens) {
            ledger_at_last_boundary.failed_compaction_at = Some(tokens);
            self.push_event(
                events,
                SessionEventPayload::Warning {
                    message: format!(
                        "automatic compaction left the context at {tokens} tokens, still at or over its threshold of {}; not compacting again until it grows by half the threshold",
                        settings.compaction_threshold
                    ),
                },
            );
        }
        Ok(())
    }

    /// One ledger-triggered compaction pass with `PreCompact`/`PostCompact`
    /// hooks around it. A strategy with nothing to rewrite skips the pass
    /// before either hook; `PostCompact` fires only once a rewrite has
    /// replaced the context. Automatic compaction is best-effort: a hook that
    /// blocks it or a strategy that cannot run degrades the turn to an
    /// uncompacted context with a warning event, because the alternative is
    /// that every turn past the threshold becomes unrecoverable. Hook
    /// dispatch failures propagate like everywhere else in the turn.
    ///
    /// Returns whether the strategy ran without rewriting — it failed, or
    /// declined after doing work — so the caller can back off instead of
    /// repeating the same pass, and its `PreCompact`, at the next boundary.
    #[expect(clippy::too_many_arguments)]
    async fn run_automatic_compaction(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        fired_hook_ids: &mut BTreeSet<String>,
        hook_ctx: HookInvocationContext<'_>,
        turn_usage: &mut Usage,
        cancel: &CancellationToken,
    ) -> anyhow::Result<bool> {
        let trigger =
            if self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow {
                CompactionTrigger::Rollover {
                    requested: crate::session_search::new_context_requested(&state.messages),
                }
            } else {
                CompactionTrigger::Automatic
            };
        if !self.compaction_needed(blueprint, state, trigger) {
            debug!(
                session_id = %self.session_id,
                effective_tokens = state.token_ledger.effective_tokens(),
                "automatic compaction was due but found nothing to compact"
            );
            return Ok(false);
        }
        let pre_dispatch = run_pre_compact(
            self,
            fired_hook_ids,
            hook_ctx,
            AUTOMATIC_COMPACTION_TRIGGER,
            None,
        )
        .await?;
        track_fired_hook_ids(fired_hook_ids, &pre_dispatch);
        self.record_hook_dispatch(events, &pre_dispatch);
        for message in apply_hook_side_effects(state, &pre_dispatch) {
            self.push_event(events, SessionEventPayload::MessageItem { message });
        }
        if let Some(reason) = pre_dispatch.merged.block_reason {
            if self.services.compaction.window_policy() == crate::WindowPolicy::CleanWindow {
                anyhow::bail!("clean window rollover blocked by a PreCompact hook: {reason}");
            }
            self.push_event(
                events,
                SessionEventPayload::Warning {
                    message: format!(
                        "automatic compaction blocked by a PreCompact hook; continuing with an uncompacted context: {reason}"
                    ),
                },
            );
            return Ok(false);
        }

        let summary = match self
            .compact_via_strategy(
                blueprint,
                snapshot,
                state,
                events,
                fired_hook_ids,
                hook_ctx.turn_id,
                trigger,
                cancel.child_token(),
                turn_usage,
            )
            .await
        {
            Ok(Some(effects)) => {
                turn_usage.saturating_accumulate(&effects.usage);
                let (result, payload) =
                    effects.apply_for_policy(state, self.services.compaction.window_policy());
                // As after a manual rewrite: the next turn starts with the
                // compact-sourced SessionStart hooks.
                state.pending_session_start_source = Some(HookSessionStartSource::Compact);
                info!(
                    session_id = %self.session_id,
                    compacted_messages = result.compacted_count,
                    remaining_messages = state.messages.len(),
                    compacted_prefix_items = state.compacted_prefix.len(),
                    effective_tokens = state.token_ledger.effective_tokens(),
                    compaction_threshold = self.services.context.compaction_threshold,
                    "automatic compaction rewrote session state"
                );
                self.push_event(events, payload);
                result.summary
            }
            Ok(None) => {
                debug!(
                    session_id = %self.session_id,
                    effective_tokens = state.token_ledger.effective_tokens(),
                    "automatic compaction ran but the strategy declined to rewrite"
                );
                return Ok(true);
            }
            Err(error) => {
                warn!(
                    session_id = %self.session_id,
                    error = format!("{error:#}"),
                    "automatic compaction failed; continuing uncompacted"
                );
                self.push_event(
                    events,
                    SessionEventPayload::Warning {
                        message: format!(
                            "automatic compaction did not run; continuing with an uncompacted context: {error:#}"
                        ),
                    },
                );
                return Ok(true);
            }
        };

        let post_dispatch = run_post_compact(
            self,
            fired_hook_ids,
            hook_ctx,
            AUTOMATIC_COMPACTION_TRIGGER,
            &summary,
        )
        .await?;
        track_fired_hook_ids(fired_hook_ids, &post_dispatch);
        self.record_hook_dispatch(events, &post_dispatch);
        for message in apply_hook_side_effects(state, &post_dispatch) {
            self.push_event(events, SessionEventPayload::MessageItem { message });
        }
        Ok(false)
    }

    /// Commit events and fan them out to the live stream, ancestor streams,
    /// event bus, and trace recorder. `blueprint` is the committing session's
    /// own blueprint, passed in so the hot path does no session-store reads:
    /// when subagent event forwarding is off (the default) the ancestor
    /// lookup short-circuits before any I/O.
    async fn commit_and_publish(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Option<Arc<ResourceSnapshot>>,
        expected_head_sequence: Option<u64>,
        state: Option<SessionState>,
        events: Vec<PendingEvent>,
        live: Option<&LiveTurnStream>,
    ) -> anyhow::Result<Vec<SessionEvent>> {
        debug!(
            session_id = %self.session_id,
            event_count = events.len(),
            replace_snapshot = snapshot.is_some(),
            expected_head_sequence = ?expected_head_sequence,
            replace_state = state.is_some(),
            "committing session events"
        );
        let committed = self
            .services
            .sessions
            .commit(
                &self.session_id,
                snapshot,
                expected_head_sequence,
                state,
                events,
            )
            .await?;
        let forwarding_ancestors =
            forwarding_ancestors_for_blueprint(&self.services, blueprint).await;
        // Single commit-then-publish point. Events fan out to both sinks, but
        // only *after* the store has assigned monotonic sequences; there is no
        // pre-commit emission path that could race with the real sequence or
        // deliver sentinel-sequenced events.
        for event in &committed {
            if let Some(live) = live {
                live.emit_committed(event.clone());
            }
            self.services
                .parent_streams
                .forward_to_ancestors(&forwarding_ancestors, event);
            self.services.event_bus.publish(event.clone());
            if let Some(recorder) = &self.services.trace_recorder {
                recorder.record(event);
            }
        }
        Ok(committed)
    }

    /// Commit the batched events plus a state checkpoint, then advance the
    /// caller's expected head to the last committed sequence. State-only
    /// changes intentionally do not flush on their own: every state mutation
    /// mid-turn is accompanied by events, and the final turn commit persists
    /// state unconditionally.
    async fn flush_turn_progress(
        &self,
        blueprint: &SessionBlueprint,
        snapshot: Arc<ResourceSnapshot>,
        expected_head: &mut u64,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        live: &LiveTurnStream,
    ) -> anyhow::Result<()> {
        // Queued behind this turn by its subagents. Taken here, not at
        // release, so a spawn's record commits with the tool result that
        // hands the model its agent id.
        let records = self
            .services
            .session_leases
            .take_subagent_records(&self.session_id)
            .await;
        for record in &records {
            self.record_subagent(state, events, record.clone());
        }
        if events.is_empty() {
            return Ok(());
        }

        let committed = match self
            .commit_and_publish(
                blueprint,
                Some(snapshot),
                Some(*expected_head),
                Some(state.clone()),
                events.clone(),
                Some(live),
            )
            .await
        {
            Ok(committed) => committed,
            Err(error) => {
                // The failed turn's state is discarded; hand the records back
                // so the lease's next commit or its release delivers them.
                self.services
                    .session_leases
                    .requeue_subagent_records(&self.session_id, records)
                    .await;
                return Err(error);
            }
        };
        events.clear();
        if let Some(last) = committed.last() {
            *expected_head = last.sequence();
        }
        Ok(())
    }

    pub(crate) async fn acquire_lease(&self) -> SessionLease {
        self.services.session_leases.acquire(&self.session_id).await;
        SessionLease::new(self.clone())
    }

    /// Wait for the session lease unless `cancel` fires first.
    async fn acquire_lease_or_cancel(
        &self,
        cancel: &CancellationToken,
    ) -> anyhow::Result<SessionLease> {
        tokio::select! {
            biased;
            () = cancel.cancelled() => Err(ProviderError::cancelled().into()),
            lease = self.acquire_lease() => Ok(lease),
        }
    }

    pub(crate) async fn release_lease(&self) -> anyhow::Result<()> {
        self.services
            .session_leases
            .release(&self.session_id, |queued| self.commit_out_of_turn(queued))
            .await
    }

    /// Run a session-level operation as this session's sole writer.
    async fn leased<T>(
        &self,
        operation: impl Future<Output = anyhow::Result<T>>,
    ) -> anyhow::Result<T> {
        let lease = self.acquire_lease().await;
        let outcome = operation.await;
        lease.release().await?;
        outcome
    }

    /// Hand a write that originated outside this session's writer to that
    /// writer, or commit it now when there is none.
    /// The stored session and the `once` hook ids already fired, for a hook
    /// dispatch outside the writer: the checkpoint's plus those queued
    /// behind the lease. The queue is read first, so a release that commits
    /// it in between shows up in the load.
    pub(crate) async fn load_for_out_of_turn_hooks(
        &self,
    ) -> anyhow::Result<Option<(StoredSession, BTreeSet<String>)>> {
        let queued = self
            .services
            .session_leases
            .queued_hook_ids(&self.session_id)
            .await;
        let Some(stored) = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
        else {
            return Ok(None);
        };
        let fired = stored
            .state
            .fired_hook_ids
            .iter()
            .cloned()
            .chain(queued)
            .collect();
        Ok(Some((stored, fired)))
    }

    pub(crate) async fn dispatch_out_of_turn(&self, dispatch: OutOfTurn) -> anyhow::Result<()> {
        self.services
            .session_leases
            .dispatch(&self.session_id, dispatch, |queued| {
                self.commit_out_of_turn(queued)
            })
            .await
    }

    async fn commit_out_of_turn(&self, writes: Vec<OutOfTurn>) -> anyhow::Result<()> {
        let Some(mut stored) = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
        else {
            return Ok(());
        };
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;
        let mut state = stored.state;
        let mut events = Vec::new();
        for write in writes {
            match write {
                OutOfTurn::Hooks(dispatch) => {
                    self.record_hook_dispatch(&mut events, &dispatch);
                    for message in apply_hook_side_effects(&mut state, &dispatch) {
                        self.push_event(&mut events, SessionEventPayload::MessageItem { message });
                    }
                }
                OutOfTurn::Subagent(record) => {
                    self.record_subagent(&mut state, &mut events, record)
                }
            }
        }
        // A dispatch where no hook ran changes nothing.
        if events.is_empty() {
            return Ok(());
        }
        self.commit_and_publish(
            &stored.blueprint,
            None,
            Some(stored.head_sequence),
            Some(state),
            events,
            None,
        )
        .await?;
        Ok(())
    }

    /// Persist the resume latch and append `SessionResumed`. Return restored
    /// subagents and the history already read for recovery, or `None` when the
    /// session does not exist.
    async fn mark_resumed(
        &self,
        live_subagents: &HashSet<AgentId>,
    ) -> anyhow::Result<Option<(Vec<SubagentRecord>, Vec<SessionEvent>)>> {
        let Some(mut stored) = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
        else {
            return Ok(None);
        };
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;
        if let Some(recorder) = &self.services.trace_recorder {
            recorder.open_session(
                &self.session_id,
                stored.blueprint.parent_session_id.as_ref(),
                &stored.blueprint,
            )?;
        }
        stored.state.pending_session_start_source = Some(HookSessionStartSource::Resume);
        // The task list lives in the tool store; the log holds every result
        // that changed it.
        let mut log = self.services.sessions.replay(&self.session_id).await?;
        let task_results = log.iter().filter_map(|event| match &event.payload {
            SessionEventPayload::ToolExecutionCompleted {
                outcome:
                    ToolExecutionOutcome {
                        call,
                        result: Ok(result),
                    },
            } if call.name.0 == crate::model_summary::TODO_TOOL_NAME => result.structured(),
            _ => None,
        });
        self.services
            .tool_sessions
            .restore_task_session(&self.session_id, TaskList::from_results(task_results));
        // Shell, background, pty and browser state cannot be persisted. Tell the model
        // it is gone when it was used since the last resume and this process
        // does not hold it.
        let used_process_state = log.iter().fold(false, |used, event| match &event.payload {
            SessionEventPayload::SessionResumed => false,
            SessionEventPayload::ToolExecutionStarted { call } => {
                used || PROCESS_STATE_TOOLS.contains(&call.name.0.as_str())
            }
            _ => used,
        });
        let notice = (used_process_state
            && !self
                .services
                .tool_sessions
                .has_process_state(&self.session_id))
        .then(|| SessionEventPayload::MessageItem {
            message: Message::System(SystemMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                text: PROCESS_STATE_RESET_NOTICE.into(),
            }),
        });
        let mut events = close_interrupted_turn(&mut stored.state);
        events.extend(close_interrupted_subagents(
            &mut stored.state,
            live_subagents,
        ));
        if let Some(payload) = notice {
            halter_protocol::fold::apply_event(&mut stored.state, &payload);
            events.push(payload);
        }
        let events = events
            .into_iter()
            .chain([SessionEventPayload::SessionResumed])
            .map(|payload| self.make_event(payload))
            .collect();
        let committed = self
            .commit_and_publish(
                &stored.blueprint,
                None,
                Some(stored.head_sequence),
                Some(stored.state.clone()),
                events,
                None,
            )
            .await?;
        log.extend(committed);
        Ok(Some((stored.state.subagents.into_values().collect(), log)))
    }

    async fn commit_turn_failure(
        &self,
        failure_events: Vec<PendingEvent>,
        live: Option<&LiveTurnStream>,
    ) -> anyhow::Result<()> {
        let mut stored = self
            .services
            .sessions
            .load_session(&self.session_id)
            .await?
            .with_context(|| {
                format!(
                    "failed to commit failed turn: unknown session '{}'",
                    self.session_id.0
                )
            })?;
        hydrate_stored_session(self.services.sessions.as_ref(), &mut stored).await?;
        stored.state.open_turn = None;
        // Tool calls already checkpointed by the failed turn need results
        // before the turn is closed.
        let events = answer_unresolved_tool_calls(&mut stored.state, interrupted_tool_call)
            .into_iter()
            .map(|payload| self.make_event(payload))
            .chain(failure_events)
            .collect();
        self.commit_and_publish(
            &stored.blueprint,
            None,
            Some(stored.head_sequence),
            Some(stored.state),
            events,
            live,
        )
        .await?;
        Ok(())
    }

    fn spawn_tool_event_sink(&self) -> (Arc<dyn ToolEventSink>, ToolEventDrain) {
        let buffer = Arc::new(Mutex::new(ToolEventBuffer::default()));
        (
            Arc::new(SessionToolEventSink {
                buffer: buffer.clone(),
            }) as Arc<dyn ToolEventSink>,
            ToolEventDrain { buffer },
        )
    }

    pub(crate) fn push_event(&self, events: &mut Vec<PendingEvent>, payload: SessionEventPayload) {
        events.push(self.make_event(payload));
    }

    fn record_subagent(
        &self,
        state: &mut SessionState,
        events: &mut Vec<PendingEvent>,
        record: SubagentRecord,
    ) {
        let payload = SessionEventPayload::SubagentUpdated { record };
        halter_protocol::fold::apply_event(state, &payload);
        self.push_event(events, payload);
    }

    fn record_hook_dispatch(
        &self,
        events: &mut Vec<PendingEvent>,
        dispatch: &ExecutedHookDispatch,
    ) {
        for run in &dispatch.preview_runs {
            self.push_event(
                events,
                SessionEventPayload::HookStarted { run: run.clone() },
            );
        }
        for run in &dispatch.completed_runs {
            self.push_event(
                events,
                SessionEventPayload::HookCompleted { run: run.clone() },
            );
        }
    }

    fn make_event(&self, payload: SessionEventPayload) -> PendingEvent {
        let pending = PendingEvent::new(self.session_id.clone(), Delivery::Lossless, payload);
        // Mirror every event into the trace as soon as it's generated so that
        // long-running turns (many tool-call iterations under a single
        // `commit_and_publish`) still produce live trace output. The
        // committed counterpart arrives later via `record`.
        if let Some(recorder) = &self.services.trace_recorder {
            recorder.record_pending(&pending);
        }
        pending
    }
}

fn tool_runtime_event_payload(
    call_id: &halter_protocol::ToolCallId,
    event: ToolRuntimeEvent,
) -> Option<SessionEventPayload> {
    match event {
        ToolRuntimeEvent::ToolOutput { tool_name, chunk } => {
            Some(SessionEventPayload::ToolOutput {
                call_id: call_id.clone(),
                tool_name: tool_name.into(),
                chunk,
            })
        }
        ToolRuntimeEvent::Started { .. } | ToolRuntimeEvent::Completed { .. } => None,
    }
}

fn tool_runtime_event_tool_name(event: &ToolRuntimeEvent) -> &str {
    match event {
        ToolRuntimeEvent::Started { tool_name }
        | ToolRuntimeEvent::Completed { tool_name }
        | ToolRuntimeEvent::ToolOutput { tool_name, .. } => tool_name,
    }
}

fn tool_runtime_event_bytes(event: &ToolRuntimeEvent) -> usize {
    match event {
        ToolRuntimeEvent::Started { tool_name } | ToolRuntimeEvent::Completed { tool_name } => {
            tool_name.len()
        }
        ToolRuntimeEvent::ToolOutput { tool_name, chunk } => tool_name.len() + chunk.len(),
    }
}

#[derive(Debug)]
struct TurnCommit {
    /// Event-log head the final commit expects; the last sequence this turn
    /// committed via `flush_turn_progress` (or the `TurnStarted` sequence
    /// when nothing has flushed yet).
    expected_head: u64,
    snapshot: Arc<ResourceSnapshot>,
    state: SessionState,
    events: Vec<PendingEvent>,
}

#[derive(Debug, Default)]
struct PendingThinkingBlock {
    text: String,
    signature: Option<String>,
}

#[derive(Debug)]
struct PendingToolCallBlock {
    tool_call_id: halter_protocol::ToolCallId,
    name: halter_protocol::ToolName,
    arguments: String,
}

#[derive(Debug)]
pub(crate) struct MaterializedAssistantMessage {
    pub(crate) message: AssistantMessage,
    pub(crate) usage: Usage,
    pub(crate) events: Vec<SessionEventPayload>,
    /// Provider's response ID for `previous_response_id` chaining.
    pub(crate) response_id: Option<String>,
}

#[derive(Debug)]
enum ProviderStreamCompletion {
    Receiving,
    Completed {
        stop_reason: StopReason,
        response_id: Option<String>,
    },
}

#[derive(Debug, thiserror::Error)]
#[error("provider request cancelled")]
struct InterruptedAssistant {
    partial: MaterializedAssistantMessage,
}

pub(crate) async fn materialize_assistant_message(
    provider_stream: BoxStream<'static, Result<StreamEvent, ProviderError>>,
    model: &halter_protocol::ResolvedModel,
) -> anyhow::Result<MaterializedAssistantMessage> {
    materialize_assistant_message_with_cancel(provider_stream, model, &CancellationToken::new())
        .await
}

async fn materialize_assistant_message_with_cancel(
    mut provider_stream: BoxStream<'static, Result<StreamEvent, ProviderError>>,
    model: &halter_protocol::ResolvedModel,
    cancel: &CancellationToken,
) -> anyhow::Result<MaterializedAssistantMessage> {
    debug!(provider = %model.provider, model = %model.model, "materializing provider stream");
    let mut message_id = MessageId::new();
    let mut usage = Usage::default();
    let mut parts = Vec::new();
    let mut text_buffer = String::new();
    let mut delta_events = Vec::new();
    let mut metadata_events = 0usize;
    let mut accumulated_output_bytes = 0usize;
    let mut thinking_block: Option<PendingThinkingBlock> = None;
    let mut tool_call_blocks: std::collections::BTreeMap<BlockId, PendingToolCallBlock> =
        std::collections::BTreeMap::new();
    let mut completion = ProviderStreamCompletion::Receiving;
    let mut interrupted = false;

    loop {
        let item = tokio::select! {
            biased;
            () = cancel.cancelled() => {
                interrupted = true;
                break;
            },
            item = provider_stream.next() => item,
        };
        let Some(item) = item else { break };
        match item {
            Ok(StreamEvent::MessageStart { id }) => {
                message_id = id;
            }
            Ok(StreamEvent::TextStart { .. }) => {}
            Ok(StreamEvent::TextDelta { delta, .. }) => {
                append_provider_stream_chunk(
                    "text",
                    &mut text_buffer,
                    &delta,
                    &mut accumulated_output_bytes,
                )?;
                // How finely a provider chunks its stream must not fail the
                // turn; the byte cap above is the only fatal bound. Past the
                // event budget, deltas coalesce into the preceding one, so
                // the events stay bounded, in order, and sum to the full text.
                let text_events = delta_events.len() - metadata_events;
                match delta_events.last_mut() {
                    Some(SessionEventPayload::DeltaItem { delta: last })
                        if text_events >= PROVIDER_STREAM_EVENT_CAP =>
                    {
                        last.text.push_str(&delta);
                    }
                    _ => delta_events.push(SessionEventPayload::DeltaItem {
                        delta: halter_protocol::DeltaItem { text: delta },
                    }),
                }
            }
            Ok(StreamEvent::TextEnd { .. }) => {
                flush_text_buffer(&mut parts, &mut text_buffer);
            }
            Ok(StreamEvent::ThinkingStart { .. }) => {
                thinking_block = Some(PendingThinkingBlock::default());
            }
            Ok(StreamEvent::ThinkingDelta { delta, .. }) => {
                let thinking = thinking_block.get_or_insert_with(PendingThinkingBlock::default);
                append_provider_stream_chunk(
                    "thinking",
                    &mut thinking.text,
                    &delta,
                    &mut accumulated_output_bytes,
                )?;
            }
            Ok(StreamEvent::ThinkingEnd { signature, .. }) => {
                if let Some(mut thinking) = thinking_block.take() {
                    thinking.signature = signature;
                    parts.push(AssistantPart::Thinking(halter_protocol::ThinkingBlock {
                        text: thinking.text,
                        signature: thinking.signature,
                    }));
                }
            }
            Ok(StreamEvent::ToolCallStart {
                id,
                tool_call_id,
                name,
            }) => {
                flush_text_buffer(&mut parts, &mut text_buffer);
                tool_call_blocks.insert(
                    id,
                    PendingToolCallBlock {
                        tool_call_id,
                        name,
                        arguments: String::new(),
                    },
                );
            }
            Ok(StreamEvent::ToolArgsDelta { id, delta }) => {
                let pending = tool_call_blocks.get_mut(&id).with_context(|| {
                    format!("failed to materialize tool call: missing block '{}'", id)
                })?;
                append_provider_stream_chunk(
                    "tool arguments",
                    &mut pending.arguments,
                    &delta,
                    &mut accumulated_output_bytes,
                )?;
            }
            Ok(StreamEvent::ToolCallEnd { id }) => {
                let pending = tool_call_blocks.remove(&id).with_context(|| {
                    format!("failed to materialize tool call: missing block '{}'", id)
                })?;
                parts.push(AssistantPart::ToolCall(ToolCall {
                    arguments: parse_tool_call_arguments(model, &pending),
                    id: pending.tool_call_id,
                    name: pending.name,
                }));
            }
            Ok(StreamEvent::UsageUpdate { usage: updated }) => {
                usage = updated;
            }
            Ok(StreamEvent::MessageEnd {
                stop_reason: ended_reason,
                response_id: resp_id,
                ..
            }) => {
                completion = ProviderStreamCompletion::Completed {
                    stop_reason: ended_reason,
                    response_id: resp_id,
                };
                break;
            }
            Ok(StreamEvent::ProviderWarning { message }) => {
                warn!(provider = %model.provider, message = %message, "provider emitted warning");
            }
            Ok(StreamEvent::ProviderMetadata { metadata }) => {
                // Non-essential annotation: drop rather than fail the turn once
                // its own budget is spent. Text deltas are counted separately.
                if metadata_events < PROVIDER_STREAM_METADATA_EVENT_CAP {
                    metadata_events += 1;
                    delta_events.push(SessionEventPayload::ProviderMetadata { metadata });
                }
            }
            Ok(StreamEvent::Error { error }) | Err(error) => {
                if error.is_cancelled() {
                    interrupted = true;
                    break;
                }
                error!(provider = %model.provider, error = %error.message, "provider stream failed");
                return Err(anyhow::Error::new(error));
            }
        }
    }

    let (stop_reason, captured_response_id) = match completion {
        ProviderStreamCompletion::Completed {
            stop_reason,
            response_id,
        } => (stop_reason, response_id),
        ProviderStreamCompletion::Receiving if interrupted => (StopReason::Interrupted, None),
        ProviderStreamCompletion::Receiving => {
            anyhow::bail!("failed to materialize provider message: stream ended before MessageEnd")
        }
    };
    flush_text_buffer(&mut parts, &mut text_buffer);
    if interrupted {
        // Unfinished reasoning may lack a provider replay signature, and
        // tool calls from an aborted response must never execute. Keep only
        // text that was actually received; it needs no synthetic tool results.
        parts.retain(|part| matches!(part, AssistantPart::Text { .. }));
        tool_call_blocks.clear();
    }
    // A refused message is incomplete output: none of its tool calls may run,
    // finished or not. Text and thinking stay for the record only; the turn
    // loop keeps the message out of the transcript.
    if matches!(stop_reason, StopReason::Refusal(_)) {
        parts.retain(|part| !matches!(part, AssistantPart::ToolCall(_)));
    }
    // A block still open when the stream ends is complete only if the
    // provider said the response finished (`EndTurn`/`ToolUse`): a codec can
    // close the response before every output item. After any other end
    // (`MaxTokens`, `Error`, or `Refusal`) its
    // arguments are a truncated prefix and running them would execute a
    // command the model never finished, so it is dropped. Auto-closed
    // arguments that fail to parse are answered with a tool error.
    let complete = matches!(stop_reason, StopReason::EndTurn | StopReason::ToolUse);
    for (block_id, pending) in std::mem::take(&mut tool_call_blocks) {
        warn!(
            provider = %model.provider,
            model = %model.model,
            tool_call_id = %pending.tool_call_id,
            block_id = %block_id,
            tool_name = %pending.name,
            stop_reason = ?stop_reason,
            auto_closed = complete,
            "stream ended without ToolCallEnd"
        );
        if complete {
            parts.push(AssistantPart::ToolCall(ToolCall {
                arguments: parse_tool_call_arguments(model, &pending),
                id: pending.tool_call_id,
                name: pending.name,
            }));
        }
    }
    debug!(
        provider = %model.provider,
        model = %model.model,
        message_id = %message_id,
        part_count = parts.len(),
        stop_reason = ?stop_reason,
        "finished materializing provider stream"
    );

    let materialized = MaterializedAssistantMessage {
        message: AssistantMessage {
            id: message_id,
            created_at: Utc::now(),
            parts,
            stop_reason: Some(stop_reason),
            usage: Some(usage.clone()),
            replay_meta: ReplayMeta {
                provider_name: Some(model.provider.clone()),
                model: Some(model.id.clone()),
                wire_model: Some(model.model.clone()),
            },
        },
        usage,
        events: delta_events,
        response_id: captured_response_id,
    };
    if interrupted {
        Err(InterruptedAssistant {
            partial: materialized,
        }
        .into())
    } else {
        Ok(materialized)
    }
}

fn flush_text_buffer(parts: &mut Vec<AssistantPart>, text_buffer: &mut String) {
    if text_buffer.is_empty() {
        return;
    }

    parts.push(AssistantPart::Text {
        text: std::mem::take(text_buffer),
    });
}

/// The arguments of a finished tool call block. Empty arguments read as `{}`.
/// Text that is not JSON is kept as a JSON string of what was received, which
/// the tool path answers with an error instead of running the tool.
fn parse_tool_call_arguments(
    model: &halter_protocol::ResolvedModel,
    pending: &PendingToolCallBlock,
) -> serde_json::Value {
    if pending.arguments.trim().is_empty() {
        return serde_json::json!({});
    }
    serde_json::from_str(&pending.arguments).unwrap_or_else(|error| {
        warn!(
            provider = %model.provider,
            model = %model.model,
            tool_call_id = %pending.tool_call_id,
            raw_arguments_len = pending.arguments.len(),
            %error,
            "tool call arguments are not valid JSON; the call will be answered with an error"
        );
        serde_json::Value::String(pending.arguments.clone())
    })
}

fn append_provider_stream_chunk(
    label: &str,
    target: &mut String,
    chunk: &str,
    accumulated_output_bytes: &mut usize,
) -> anyhow::Result<()> {
    let observed = accumulated_output_bytes.saturating_add(chunk.len());
    if observed > PROVIDER_STREAM_OUTPUT_CAP_BYTES {
        anyhow::bail!(
            "provider stream {label} exceeded output cap: {observed} bytes (cap {PROVIDER_STREAM_OUTPUT_CAP_BYTES})"
        );
    }
    target.push_str(chunk);
    *accumulated_output_bytes = observed;
    Ok(())
}

fn assistant_tool_calls(message: &AssistantMessage) -> Vec<ToolCall> {
    message
        .parts
        .iter()
        .filter_map(|part| match part {
            AssistantPart::ToolCall(call) => Some(call.clone()),
            AssistantPart::Text { .. } | AssistantPart::Thinking(_) => None,
        })
        .collect()
}

fn dedupe_assistant_tool_call_parts(parts: Vec<AssistantPart>) -> (Vec<AssistantPart>, usize) {
    let mut deduped = Vec::with_capacity(parts.len());
    let mut seen_tool_call_ids = BTreeSet::new();
    let mut duplicate_count = 0;

    for part in parts {
        match &part {
            AssistantPart::ToolCall(call) => {
                if !seen_tool_call_ids.insert(call.id.clone()) {
                    duplicate_count += 1;
                    continue;
                }
            }
            AssistantPart::Text { .. } | AssistantPart::Thinking(_) => {}
        }
        deduped.push(part);
    }

    (deduped, duplicate_count)
}

fn ensure_provider_iteration_allowed(
    max_turns: Option<u32>,
    completed_iterations: u32,
) -> anyhow::Result<()> {
    if let Some(max_turns) = max_turns
        && completed_iterations >= max_turns
    {
        anyhow::bail!(
            "failed to run turn: max_turns {max_turns} exhausted before provider iteration {}",
            completed_iterations.saturating_add(1)
        );
    }
    Ok(())
}

fn tool_result_kind(result: &ToolResult) -> &'static str {
    match result {
        ToolResult::Empty => "empty",
        ToolResult::Text { .. } => "text",
        ToolResult::Json { .. } => "json",
        ToolResult::Rendered { .. } => "rendered",
    }
}

/// Built-in tools whose state lives in the process and is lost on restart.
const PROCESS_STATE_TOOLS: [&str; 4] = ["shell", "pty", "browser", "background"];

const PROCESS_STATE_RESET_NOTICE: &str = "This session was reopened without its previous \
    process resources: the shell's working directory, environment and variables, managed \
    background commands, open pty sessions and browser pages are gone. Background commands \
    were not restarted. Re-establish any resources you still need.";

/// Close the turn a stopped process left open, returning the `TurnFailed`
/// that records it. Callers must hold the session's write lease, so no turn
/// is actually running.
fn close_interrupted_turn(state: &mut SessionState) -> Vec<SessionEventPayload> {
    let Some(turn_id) = state.open_turn.take() else {
        return Vec::new();
    };
    let mut payloads = answer_unresolved_tool_calls(state, interrupted_tool_call);
    payloads.push(SessionEventPayload::TurnFailed {
        turn_id,
        error: "turn interrupted before it completed".to_owned(),
        cancelled: true,
        retryable: false,
        refusal: None,
    });
    payloads
}

/// Cancel the subagents whose turns were running in a process that stopped
/// (any agent missing from `live`), returning the records that say so.
fn close_interrupted_subagents(
    state: &mut SessionState,
    live: &HashSet<AgentId>,
) -> Vec<SessionEventPayload> {
    let interrupted = state
        .subagents
        .iter()
        .filter(|(id, held)| {
            matches!(held.status.state, SubagentState::Running) && !live.contains(*id)
        })
        .map(|(_, held)| SubagentRecord {
            status: SubagentStatus {
                state: SubagentState::Cancelled,
                error: Some(INTERRUPTED_SUBAGENT.to_owned()),
                ..held.status.clone()
            },
            generation: held.generation,
        })
        .collect::<Vec<_>>();
    interrupted
        .into_iter()
        .map(|record| {
            let payload = SessionEventPayload::SubagentUpdated { record };
            halter_protocol::fold::apply_event(state, &payload);
            payload
        })
        .collect()
}

pub(crate) const INTERRUPTED_SUBAGENT: &str = "interrupted: the process stopped before this subagent's turn finished; use send_input to continue";

/// Why a tool call has no result after its turn stopped: `started` calls
/// were in `pending_tool_calls` and may have had side effects.
pub(crate) fn interrupted_tool_call(started: bool) -> &'static str {
    match started {
        true => "tool call interrupted while running; it may have partially completed",
        false => "tool call interrupted before it ran",
    }
}

/// Give every tool call of the last assistant message that has no result an
/// error result explaining its `fate` (given whether the call had started), so
/// the transcript stays valid for the provider and the model learns what
/// happened.
pub(crate) fn answer_unresolved_tool_calls(
    state: &mut SessionState,
    fate: fn(bool) -> &'static str,
) -> Vec<SessionEventPayload> {
    let Some(at) = state
        .messages
        .iter()
        .rposition(|message| matches!(message, Message::Assistant(_)))
    else {
        return Vec::new();
    };
    let Message::Assistant(assistant) = &state.messages[at] else {
        unreachable!("rposition matched an assistant message");
    };
    let answered: std::collections::HashSet<&halter_protocol::ToolCallId> = state.messages
        [at + 1..]
        .iter()
        .filter_map(|message| match message {
            Message::Tool(result) => Some(&result.call_id),
            _ => None,
        })
        .collect();
    let unresolved: Vec<ToolCall> = assistant_tool_calls(assistant)
        .into_iter()
        .filter(|call| !answered.contains(&call.id))
        .collect();
    let pending = std::mem::take(&mut state.pending_tool_calls);
    unresolved
        .into_iter()
        .flat_map(|call| {
            let error = ToolError::new(fate(pending.contains_key(&call.id)));
            let message = Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: call.id.clone(),
                content: ToolResult::Empty,
                error: Some(error.clone()),
                created_at: Utc::now(),
            });
            state.append(message.clone());
            [
                SessionEventPayload::ToolExecutionCompleted {
                    outcome: ToolExecutionOutcome {
                        call,
                        result: Err(error),
                    },
                },
                SessionEventPayload::MessageItem { message },
            ]
        })
        .collect()
}

pub(crate) fn apply_hook_side_effects(
    state: &mut SessionState,
    dispatch: &ExecutedHookDispatch,
) -> Vec<Message> {
    for fired_hook_id in &dispatch.fired_hook_ids {
        if !state
            .fired_hook_ids
            .iter()
            .any(|seen| seen == fired_hook_id)
        {
            state.fired_hook_ids.push(fired_hook_id.clone());
        }
    }

    // Additional context is a system message where the hook ran, like the
    // hook's own messages: editing the system prompt mid-window would
    // invalidate the provider's prompt cache. Context that lands before a
    // window's first other message is leading system content, which
    // providers still put in the system prompt.
    let mut messages = Vec::new();
    for text in dispatch
        .merged
        .additional_context
        .iter()
        .chain(&dispatch.merged.system_messages)
    {
        let message = Message::System(SystemMessage {
            id: MessageId::new(),
            created_at: Utc::now(),
            text: text.clone(),
        });
        state.append(message.clone());
        messages.push(message);
    }

    messages
}

fn tool_result_from_hook_value(value: serde_json::Value) -> ToolResult {
    match value {
        serde_json::Value::Null => ToolResult::Empty,
        serde_json::Value::String(text) => ToolResult::Text { text },
        other => ToolResult::Json { value: other },
    }
}

async fn forwarding_ancestors_for_blueprint(
    services: &Arc<RuntimeServices>,
    blueprint: &SessionBlueprint,
) -> Vec<SessionId> {
    if !blueprint.subagent_event_forwarding.is_enabled() {
        return Vec::new();
    }

    let mut ancestors = Vec::new();
    let mut seen = BTreeSet::new();
    let mut next = blueprint.parent_session_id.clone();
    while let Some(session_id) = next {
        if !seen.insert(session_id.clone()) {
            warn!(
                session_id = %blueprint.session_id,
                ancestor_session_id = %session_id,
                "stopped subagent event forwarding ancestor walk at cycle"
            );
            break;
        }

        ancestors.push(session_id.clone());
        next = match services.sessions.load_session(&session_id).await {
            Ok(Some(stored)) => stored.blueprint.parent_session_id,
            Ok(None) => {
                warn!(
                    session_id = %blueprint.session_id,
                    ancestor_session_id = %session_id,
                    "stopped subagent event forwarding ancestor walk at missing parent"
                );
                break;
            }
            Err(error) => {
                warn!(
                    session_id = %blueprint.session_id,
                    ancestor_session_id = %session_id,
                    error = %error,
                    "stopped subagent event forwarding ancestor walk after load failure"
                );
                break;
            }
        };
    }

    ancestors
}

/// Close the gap between a session's state checkpoint and its event-log head
/// by folding the tail of committed events onto the checkpoint
/// (`halter_protocol::fold`). The log is the source of truth; the checkpoint
/// is a cache of it, and every loader that acts on `state` goes through this.
pub(crate) async fn hydrate_stored_session(
    store: &dyn SessionStore,
    stored: &mut StoredSession,
) -> anyhow::Result<()> {
    if stored.head_sequence < stored.state_sequence {
        anyhow::bail!(
            "failed to hydrate session '{}': checkpoint sequence {} is ahead of event-log head {}",
            stored.blueprint.session_id.0,
            stored.state_sequence,
            stored.head_sequence
        );
    }
    if stored.head_sequence == stored.state_sequence {
        return Ok(());
    }
    // Events past the loaded head were committed after the load; the
    // writer's own commit conflicts on them.
    let tail = store
        .replay_after(&stored.blueprint.session_id, stored.state_sequence)
        .await?
        .into_iter()
        .take_while(|event| event.sequence() <= stored.head_sequence)
        .collect::<Vec<_>>();
    validate_replay_tail(stored, &tail)?;
    debug!(
        session_id = %stored.blueprint.session_id,
        state_sequence = stored.state_sequence,
        head_sequence = stored.head_sequence,
        tail_events = tail.len(),
        "hydrating session state from event log tail"
    );
    for event in &tail {
        halter_protocol::fold::apply_event(&mut stored.state, &event.payload);
    }
    stored.state_sequence = stored.head_sequence;
    Ok(())
}

/// Validate the storage boundary before replay can mutate a checkpoint. A
/// malformed backend response must fail closed: applying a partial tail and
/// then stamping it at the advertised head would permanently bless stale
/// state as current.
fn validate_replay_tail(stored: &StoredSession, tail: &[SessionEvent]) -> anyhow::Result<()> {
    let session_id = &stored.blueprint.session_id;
    let mut last_sequence = stored.state_sequence;

    for event in tail {
        if event.session_id != *session_id {
            anyhow::bail!(
                "failed to hydrate session '{}': replay tail contains event for session '{}'",
                session_id.0,
                event.session_id.0
            );
        }
        let expected_sequence = last_sequence.checked_add(1).with_context(|| {
            format!(
                "failed to hydrate session '{}': event sequence overflow after {}",
                session_id.0, last_sequence
            )
        })?;
        if event.sequence() != expected_sequence {
            anyhow::bail!(
                "failed to hydrate session '{}': expected replay sequence {}, found {}",
                session_id.0,
                expected_sequence,
                event.sequence()
            );
        }
        last_sequence = event.sequence();
    }

    if last_sequence != stored.head_sequence {
        anyhow::bail!(
            "failed to hydrate session '{}': replay tail ended at sequence {}, expected head {}",
            session_id.0,
            last_sequence,
            stored.head_sequence
        );
    }

    Ok(())
}

pub(crate) async fn create_session_seeded(
    services: Arc<RuntimeServices>,
    init: SessionInit,
    mut initial_state: SessionState,
    snapshot: Arc<ResourceSnapshot>,
) -> anyhow::Result<SessionExecutor> {
    if services.compaction.window_policy() == crate::WindowPolicy::CleanWindow {
        for tool in services.compaction.tools() {
            services.tools.register(tool);
        }
    }
    let default_registry_model = services.models.default_model()?;
    let subagent_registry_model = services.models.subagent_model()?;
    let selected_models = select_models(
        &default_registry_model.id,
        &subagent_registry_model.id,
        init.default_model.as_ref(),
        init.subagent_model.as_ref(),
    );
    services.models.model(&selected_models.default_model)?;
    services.models.model(&selected_models.subagent_model)?;
    let session_id = init.session_id.unwrap_or_default();
    let subagent_event_forwarding = init
        .subagent_event_forwarding
        .unwrap_or(services.subagent_event_forwarding);
    // The compaction strategy's session-init contribution: its segments sit
    // after the caller's seed so house rules and presets keep precedence.
    let mut system_prompt_seed = init.system_prompt_seed;
    system_prompt_seed.extend(services.compaction.prompt_segments());
    let blueprint = SessionBlueprint {
        session_id: session_id.clone(),
        parent_session_id: init.parent_session_id,
        default_model: selected_models.default_model,
        subagent_model: selected_models.subagent_model,
        subagent_event_forwarding,
        snapshot_revision: snapshot.revision.clone(),
        working_dir: init.working_dir,
        system_prompt_seed,
        max_turns: init.max_turns,
        subagent_depth: init.subagent_depth,
    };
    info!(
        session_id = %session_id,
        default_model = %blueprint.default_model,
        subagent_model = %blueprint.subagent_model,
        subagent_event_forwarding = ?blueprint.subagent_event_forwarding,
        working_dir = %blueprint.working_dir.display(),
        snapshot_revision = %blueprint.snapshot_revision,
        "created session blueprint"
    );

    if initial_state.pending_session_start_source.is_none() {
        initial_state.pending_session_start_source = Some(HookSessionStartSource::Startup);
    }
    if initial_state.pending_warning_messages.is_empty() {
        initial_state.pending_warning_messages =
            services.resources.hook_warnings().as_ref().clone();
    }

    services
        .sessions
        .create_session(StoredSession::new(
            blueprint.clone(),
            initial_state,
            snapshot,
        ))
        .await?;

    if let Some(recorder) = &services.trace_recorder {
        recorder.open_session(
            &session_id,
            blueprint.parent_session_id.as_ref(),
            &blueprint,
        )?;
    }

    let started = PendingEvent::new(
        session_id.clone(),
        Delivery::Lossless,
        SessionEventPayload::SessionStarted,
    );
    let committed = services
        .sessions
        .commit(&session_id, None, None, None, vec![started])
        .await?;
    let forwarding_ancestors = forwarding_ancestors_for_blueprint(&services, &blueprint).await;
    for event in committed {
        if let Some(recorder) = &services.trace_recorder {
            recorder.record(&event);
        }
        services
            .parent_streams
            .forward_to_ancestors(&forwarding_ancestors, &event);
        services.event_bus.publish(event);
    }

    SessionExecutor::new(services, session_id)
}

/// Look up the session's shared hooks and eviction guard, creating both when
/// the session has no live handles. Handles constructed while another handle
/// is alive share that handle's `Hooks` *and* its guard, so accumulated
/// per-session hook state survives any individual handle's drop and eviction
/// fires exactly once, on the session's last drop.
fn lookup_or_create_session_hooks(
    services: &Arc<RuntimeServices>,
    session_id: &SessionId,
) -> anyhow::Result<(Arc<Hooks>, Arc<EvictionGuard>)> {
    let hooks = Arc::new(services.registered_hooks.instantiate()?);
    match services.session_hook_store.lock() {
        Ok(mut store) => {
            if let Some(entry) = store.get(session_id)
                && let Some(guard) = entry.guard.upgrade()
            {
                return Ok((entry.hooks.clone(), guard));
            }
            // No live guard: either a fresh session or the previous guard is
            // mid-drop (its eviction skips entries owned by a newer guard).
            let guard = Arc::new(EvictionGuard {
                services: services.clone(),
                session_id: session_id.clone(),
            });
            store.insert(
                session_id.clone(),
                SessionHookEntry {
                    hooks: hooks.clone(),
                    guard: Arc::downgrade(&guard),
                },
            );
            Ok((hooks, guard))
        }
        Err(_) => {
            error!(
                session_id = %session_id,
                "session hook store lock poisoned; rebuilding uncached session hooks"
            );
            Ok((
                hooks,
                Arc::new(EvictionGuard {
                    services: services.clone(),
                    session_id: session_id.clone(),
                }),
            ))
        }
    }
}

fn evict_session_hooks(services: &Arc<RuntimeServices>, session_id: &SessionId) {
    match services.session_hook_store.lock() {
        Ok(mut store) => {
            // Remove the entry only when its guard has no live owners: a
            // dying guard racing a freshly constructed handle (which installs
            // a new guard) must not evict the new handle's entry.
            if store
                .get(session_id)
                .is_some_and(|entry| entry.guard.strong_count() == 0)
            {
                store.remove(session_id);
            }
        }
        Err(_) => {
            error!(
                session_id = %session_id,
                "session hook store lock poisoned; skipping session hook eviction"
            );
        }
    }
}

fn format_hook_warning(warning: &HookWarning) -> String {
    let mut prefix = String::new();
    if let Some(plugin_name) = warning.plugin_name.as_deref() {
        prefix.push_str(&format!("plugin '{plugin_name}' "));
    }
    prefix.push_str("hook warning");
    if !warning.category.trim().is_empty() {
        prefix.push_str(&format!(" [{}]", warning.category));
    }
    if let Some(source_path) = warning.source_path.as_ref() {
        prefix.push_str(&format!(" at {}", source_path.display()));
    }
    format!("{prefix}: {}", warning.message)
}

/// Build an [`ObservedState`] from a previously taken git probe. The probe is
/// passed in (rather than taken here) so `run_turn` can probe once per turn
/// and reuse the result across provider iterations.
fn observe_state(
    working_dir: PathBuf,
    (git_branch, git_dirty): (Option<String>, Option<bool>),
) -> ObservedState {
    ObservedState {
        cwd: working_dir,
        git_branch,
        git_dirty,
        now_utc: Utc::now(),
        env_facts: Default::default(),
    }
}

struct PreparedToolCall {
    call: ToolCall,
    context: halter_tools::ToolContext,
    tool_event_drain: ToolEventDrain,
    /// The call's `tool_call` span, carried from pre-hooks to post-hooks.
    span: tracing::Span,
    /// Records the span's `outcome` once; `aborted` if the call is dropped
    /// before running (e.g. the pre-batch checkpoint fails).
    outcome: crate::span_outcome::SpanOutcome,
}

/// Per-turn totals recorded on the `turn` span exactly once, when dropped:
/// after the turn returns or fails, while a panic unwinds, or when the turn
/// task is aborted. Token counts live only on `turn` so span-derived metrics
/// never double count; each field is recorded once because the compact
/// formatter repeats re-recorded fields.
struct TurnSpanTotals {
    span: tracing::Span,
    usage: Usage,
    provider_iterations: u32,
}

impl TurnSpanTotals {
    fn new(span: tracing::Span) -> Self {
        Self {
            span,
            usage: Usage::default(),
            provider_iterations: 0,
        }
    }
}

impl Drop for TurnSpanTotals {
    fn drop(&mut self) {
        let usage = &self.usage;
        self.span.record("input_tokens", usage.input_tokens);
        self.span.record("output_tokens", usage.output_tokens);
        self.span
            .record("cache_read_input_tokens", usage.cache_read_input_tokens);
        self.span.record(
            "cache_creation_input_tokens",
            usage.cache_creation_input_tokens,
        );
        self.span
            .record("provider_iterations", self.provider_iterations);
    }
}

/// Partition `tool_calls` into concurrency-compatible batches per the
/// `ToolConcurrency` protocol variant declared for each tool:
///
/// - `Exclusive` tools are emitted in batches of size 1.
/// - Runs of `ReadOnly` and `ParallelSafe` tools are grouped into one batch
///   and may execute concurrently.
///
/// Concurrency is resolved via a caller-supplied closure. Tools the resolver
/// cannot classify are treated as `Exclusive` (safe default). Within a batch,
/// original order is preserved so hook and event sequencing remain
/// deterministic.
fn batch_tool_calls_by_concurrency(
    mut resolve: impl FnMut(&halter_protocol::ToolName) -> Option<halter_protocol::ToolConcurrency>,
    tool_calls: Vec<ToolCall>,
) -> Vec<Vec<ToolCall>> {
    use halter_protocol::ToolConcurrency;

    let mut concurrency_of = |call: &ToolCall| -> ToolConcurrency {
        resolve(&call.name).unwrap_or(ToolConcurrency::Exclusive)
    };

    let mut batches: Vec<Vec<ToolCall>> = Vec::new();
    let mut current: Vec<ToolCall> = Vec::new();

    for call in tool_calls {
        let concurrency = concurrency_of(&call);
        if matches!(concurrency, ToolConcurrency::Exclusive) {
            if !current.is_empty() {
                batches.push(std::mem::take(&mut current));
            }
            batches.push(vec![call]);
        } else {
            current.push(call);
        }
    }
    if !current.is_empty() {
        batches.push(current);
    }
    batches
}

/// Probe the git branch and dirty flag for `working_dir` without blocking
/// the async executor: the synchronous `git` subprocess calls run on the
/// blocking thread pool.
async fn probe_git(working_dir: PathBuf) -> (Option<String>, Option<bool>) {
    tokio::task::spawn_blocking(move || probe_git_blocking(&working_dir))
        .await
        .unwrap_or((None, None))
}

/// Build a `git` invocation hardened against hostile repo configuration.
///
/// Threat: the harness runs in untrusted checkouts, and git executes
/// config-driven commands during otherwise read-only operations —
/// `core.fsmonitor` runs an arbitrary command during `git status`, and
/// `core.hooksPath` redirects hook lookup. The `-c` overrides neutralize
/// both (command-line config outranks every config file), and the scrubbed
/// environment (no `HOME`/`XDG_*`, `GIT_CONFIG_GLOBAL`/`GIT_CONFIG_SYSTEM`
/// pinned to the null device) keeps user- and system-level config from
/// reintroducing them.
fn hardened_git_command(working_dir: &std::path::Path, args: &[&str]) -> std::process::Command {
    #[cfg(windows)]
    const NULL_DEVICE: &str = "NUL";
    #[cfg(not(windows))]
    const NULL_DEVICE: &str = "/dev/null";

    let mut command = std::process::Command::new("git");
    command
        .args(["-c", "core.fsmonitor=", "-c", "core.hooksPath="])
        .args(args)
        .current_dir(working_dir)
        .env_clear()
        .env("PATH", std::env::var_os("PATH").unwrap_or_default())
        .env("GIT_CONFIG_GLOBAL", NULL_DEVICE)
        .env("GIT_CONFIG_SYSTEM", NULL_DEVICE)
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("GIT_OPTIONAL_LOCKS", "0");
    command
}

/// Synchronous core of [`probe_git`]; call it via the async wrapper (or
/// directly from tests).
///
/// Returns `(None, None)` when the directory is not a git working tree or
/// `git` is not available. A detached HEAD returns the abbreviated commit as
/// the branch name. `git_dirty` is `Some(false)` for a clean tree, `Some(true)`
/// when any tracked or untracked change is present.
fn probe_git_blocking(working_dir: &std::path::Path) -> (Option<String>, Option<bool>) {
    let branch_output =
        hardened_git_command(working_dir, &["rev-parse", "--abbrev-ref", "HEAD"]).output();
    let branch = match branch_output {
        Ok(out) if out.status.success() => {
            let name = String::from_utf8_lossy(&out.stdout).trim().to_owned();
            if name.is_empty() {
                return (None, None);
            }
            if name == "HEAD" {
                // detached HEAD — resolve to short commit
                hardened_git_command(working_dir, &["rev-parse", "--short", "HEAD"])
                    .output()
                    .ok()
                    .filter(|out| out.status.success())
                    .map(|out| String::from_utf8_lossy(&out.stdout).trim().to_owned())
                    .filter(|s| !s.is_empty())
            } else {
                Some(name)
            }
        }
        _ => return (None, None),
    };

    let dirty = hardened_git_command(working_dir, &["status", "--porcelain"])
        .output()
        .ok()
        .filter(|out| out.status.success())
        .map(|out| !out.stdout.is_empty());

    (branch, dirty)
}

#[cfg(test)]
impl Default for RuntimeServices {
    fn default() -> Self {
        let snapshot = ResourceSnapshot::empty();
        Self {
            resources: Arc::new(ResourceHandle::new(
                snapshot,
                Arc::new(Hooks::default()),
                Vec::new(),
            )),
            registered_hooks: Arc::new(RegisteredHooks::default()),
            session_hook_store: Arc::new(Mutex::new(HashMap::new())),
            models: Arc::new(ModelRegistry::new()),
            tools: Arc::new(ToolRuntime::new()),
            path_locks: Arc::new(PathLockMap::default()),
            tool_sessions: Arc::new(ToolSessionStore::default()),
            sessions: Arc::new(halter_session::InMemorySessionStore::default()),
            policy: Arc::new(halter_tools::DefaultToolPolicy::new(Default::default())),
            prompt_assembler: Arc::new(crate::DefaultPromptAssembler),
            context_manager: Arc::new(DefaultContextManager),
            context: ContextSettings::default(),
            compaction: Arc::new(ModelSummary),
            event_bus: Arc::new(EventBus::default()),
            parent_streams: Arc::new(ParentStreamRegistry::default()),
            turn_registry: Arc::new(TurnRegistry::new()),
            session_leases: Arc::new(crate::SessionLeases::default()),
            subagent_event_forwarding: SubagentEventForwarding::Off,
            subagent_event_forwarding_cap: 100_000,
            shell_timeout_secs: 30,
            tool_output: crate::ToolOutputSettings::default(),
            trace_recorder: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use futures::stream::{self, BoxStream};
    use futures::{StreamExt, TryStreamExt};
    use halter_hooks::{
        Hook, HookEventName, HookResponse, HooksFile, RegisteredHookPriority, RegisteredHooks,
    };
    use halter_protocol::{
        ApiKind, BlockId, CacheScope, HookHandlerType, HookRunStatus, HookSessionStartSource,
        Message, ModelId, ModelRole, PluginId, PromptSegmentKind, ProviderCapabilities,
        ProviderError, ProviderKind, ProviderName, ProviderRequest, ResolvedModel, StopReason,
        StreamEvent, ToolCallId, ToolCapabilities, ToolConcurrency, ToolName, ToolResult, ToolSpec,
        Turn, Volatility,
    };
    use halter_providers::{FakeProvider, Provider};
    use halter_tools::{
        DefaultToolPolicy, PolicySettings, Tool, ToolContext, register_builtin_tools,
        register_subagent_tools,
    };
    use serde_json::json;
    use tokio::sync::Notify;

    use super::*;
    use test_support::{
        configured_services, empty_hooks, install_compaction, install_context_settings,
        install_file_hooks, new_session, resolved_test_model,
    };

    mod managed_input_tests {
        use super::*;
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct GatedProvider {
            requests: Mutex<Vec<ProviderRequest>>,
            started: Arc<Notify>,
            release: Arc<Notify>,
            tool: bool,
        }

        #[async_trait]
        impl Provider for GatedProvider {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                let first = {
                    let mut requests = self.requests.lock().unwrap();
                    requests.push(request);
                    requests.len() == 1
                };
                if first && self.tool {
                    return Ok(tool_call_stream("managed_wait", json!({})));
                }
                if first {
                    self.started.notify_one();
                    tokio::select! {
                        _ = self.release.notified() => {},
                        _ = cancel.cancelled() => return Err(ProviderError::cancelled().into()),
                    }
                }
                Ok(text_stream(vec!["done"]))
            }
        }

        struct GatedTool {
            started: Arc<Notify>,
            release: Arc<Notify>,
        }

        #[async_trait]
        impl Tool for GatedTool {
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: "managed_wait".into(),
                    description: "Wait for a test signal".to_owned(),
                    input_schema: json!({"type":"object","properties":{}}),
                    concurrency: ToolConcurrency::Exclusive,
                    capabilities: ToolCapabilities {
                        cancellable: true,
                        long_running: true,
                        ..ToolCapabilities::default()
                    },
                    provider_aliases: Default::default(),
                }
            }

            async fn execute(
                &self,
                context: ToolContext,
                _input: serde_json::Value,
            ) -> anyhow::Result<ToolResult> {
                self.started.notify_one();
                tokio::select! {
                    _ = self.release.notified() => Ok(ToolResult::Empty),
                    _ = context.cancel.cancelled() => Err(ProviderError::cancelled().into()),
                }
            }
        }

        fn setup(
            root: &std::path::Path,
            tool: bool,
        ) -> (Arc<GatedProvider>, Arc<RuntimeServices>, Arc<AtomicUsize>) {
            let provider = Arc::new(GatedProvider {
                requests: Mutex::new(Vec::new()),
                started: Arc::new(Notify::new()),
                release: Arc::new(Notify::new()),
                tool,
            });
            let mut services = configured_services(provider.clone(), root);
            services.tools.register(Arc::new(GatedTool {
                started: provider.started.clone(),
                release: provider.release.clone(),
            }));
            let calls = Arc::new(AtomicUsize::new(0));
            let hook_calls = calls.clone();
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("managed-input"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::UserPromptSubmit, move |_input| {
                    let calls = hook_calls.clone();
                    async move {
                        calls.fetch_add(1, Ordering::SeqCst);
                        HookResponse::passthrough()
                    }
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            (provider, services, calls)
        }

        async fn idle(
            session: &crate::SessionHandle,
            events: &mut SessionEventStream,
        ) -> Vec<SessionEvent> {
            tokio::time::timeout(Duration::from_secs(5), async {
                let mut status = session.subscribe_status();
                let mut collected = Vec::new();
                loop {
                    let event = events.next().await.expect("live session stream").expect("event");
                    let terminal = event.session_id == *session.id() && matches!(event.payload,
                        SessionEventPayload::TurnCompleted { .. } | SessionEventPayload::TurnFailed { .. });
                    collected.push(event);
                    if terminal { break; }
                }
                while *status.borrow() == halter_protocol::SessionStatus::Running {
                    tokio::select! {
                        changed = status.changed() => { changed.expect("status remains available"); }
                        event = events.next() => {
                            if let Some(event) = event { collected.push(event.expect("event")); }
                        }
                    }
                }
                let head = session.replay().await.unwrap().last().map_or(0, SessionEvent::sequence);
                while collected.iter().filter(|event| event.session_id == *session.id()).map(SessionEvent::sequence).max().unwrap_or(0) < head {
                    collected.push(events.next().await.expect("committed event").expect("event"));
                }
                collected
            }).await.expect("execution stops foreground work")
        }

        #[tokio::test]
        async fn steering_extends_execution_after_provider_or_tool_completion() {
            for tool in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let (provider, services, calls) = setup(root.path(), tool);
                let runtime = SessionRuntime::new(services.clone());
                let (session, mut events) = runtime
                    .create_session(SessionInit {
                        working_dir: root.path().to_path_buf(),
                        ..SessionInit::default()
                    })
                    .await
                    .unwrap();
                let primary_id = session
                    .submit(Message::user("initial task"))
                    .await
                    .unwrap()
                    .message_id;
                tokio::time::timeout(Duration::from_secs(5), provider.started.notified())
                    .await
                    .unwrap();
                let correction_id = session
                    .submit(Message::user("keep the public API"))
                    .await
                    .unwrap()
                    .message_id;
                let accepted = session.replay().await.unwrap();
                assert!(accepted.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::InputAccepted { message } if message.id == correction_id
                )));
                assert!(!accepted.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::MessageItem { message: Message::User(message) } if message.id == correction_id
                )));
                provider.release.notify_one();
                let completed = idle(&session, &mut events).await;
                let terminal = completed
                    .iter()
                    .find(|event| {
                        matches!(event.payload, SessionEventPayload::TurnCompleted { .. })
                    })
                    .unwrap()
                    .sequence();
                let log = session.replay().await.unwrap();
                for input_id in [&primary_id, &correction_id] {
                    let settled = log
                        .iter()
                        .filter(|event| {
                            matches!(
                                &event.payload,
                                SessionEventPayload::InputDelivered { message_id }
                                    if message_id == input_id
                            )
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(settled.len(), 1, "each input records delivery once");
                    assert!(
                        settled[0].sequence() < terminal,
                        "delivery precedes terminal execution"
                    );
                    assert!(
                        completed
                            .iter()
                            .any(|event| event.sequence() == settled[0].sequence()),
                        "delivery is visible in the execution history"
                    );
                }
                assert!(
                    !completed.iter().any(|event| matches!(
                        event.payload,
                        SessionEventPayload::TurnFailed { .. }
                    ))
                );
                assert_eq!(calls.load(Ordering::SeqCst), 2, "each input is hooked once");
                let requests = provider.requests.lock().unwrap().clone();
                assert_eq!(requests.len(), 2);
                assert!(requests[0].messages.iter().any(
                    |message| matches!(message, Message::User(user) if user.id == primary_id)
                ));
                assert!(!requests[0].messages.iter().any(
                    |message| matches!(message, Message::User(user) if user.id == correction_id)
                ));
                let corrected_at = requests[1].messages.iter().position(|message| matches!(message, Message::User(user) if user.id == correction_id)).unwrap();
                if tool {
                    let result_at = requests[1]
                        .messages
                        .iter()
                        .position(|message| matches!(message, Message::Tool(_)))
                        .unwrap();
                    assert!(result_at < corrected_at, "tool result precedes steering");
                }
                drop(requests);
                session.shutdown(None).await.unwrap();
            }
        }

        #[tokio::test]
        async fn hook_blocked_primary_and_steering_input_are_rejected_without_delivery() {
            for primary in [true, false] {
                let root = tempfile::tempdir().unwrap();
                let (provider, mut services, _) = setup(root.path(), false);
                let mut hooks = RegisteredHooks::default();
                hooks.register(
                    PluginId::from("block-input"),
                    RegisteredHookPriority::AfterPlugins,
                    Hook::callback(HookEventName::UserPromptSubmit, |input| async move {
                        if input.string_field("prompt") == Some("blocked") {
                            HookResponse::block("rejected by hook")
                        } else {
                            HookResponse::passthrough()
                        }
                    }),
                );
                Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
                let runtime = SessionRuntime::new(services.clone());
                let (session, mut events) = runtime
                    .create_session(SessionInit {
                        working_dir: root.path().to_path_buf(),
                        ..SessionInit::default()
                    })
                    .await
                    .unwrap();
                let rejected_id = if primary {
                    session
                        .submit(Message::user("blocked"))
                        .await
                        .unwrap()
                        .message_id
                } else {
                    session.submit(Message::user("initial")).await.unwrap();
                    tokio::time::timeout(Duration::from_secs(5), provider.started.notified())
                        .await
                        .unwrap();
                    let id = session
                        .submit(Message::user("blocked"))
                        .await
                        .unwrap()
                        .message_id;
                    provider.release.notify_one();
                    id
                };
                let completed = idle(&session, &mut events).await;
                assert!(completed.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::InputRejected { message_id, reason }
                        if message_id == &rejected_id && reason == "rejected by hook"
                )));
                assert!(!completed.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::MessageItem { message: Message::User(message) }
                        if message.id == rejected_id
                )));
                let stored = services
                    .sessions
                    .load_session(session.id())
                    .await
                    .unwrap()
                    .unwrap();
                assert!(stored.state.pending_inputs.is_empty());
                assert_eq!(
                    provider.requests.lock().unwrap().len(),
                    usize::from(!primary)
                );
                session.shutdown(None).await.unwrap();
            }
        }

        #[tokio::test]
        async fn resumed_inbox_continues_past_a_rejected_primary_message() {
            let root = tempfile::tempdir().unwrap();
            let provider = Arc::new(RecordingFakeProvider::new(Some("done")));
            let mut services = configured_services(provider.clone(), root.path());
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("block-input"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::UserPromptSubmit, |input| async move {
                    if input.string_field("prompt") == Some("blocked") {
                        HookResponse::block("rejected by hook")
                    } else {
                        HookResponse::passthrough()
                    }
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services.clone());
            let legacy = new_session(&runtime, root.path()).await;
            let mut stored = services
                .sessions
                .load_session(legacy.session_id())
                .await
                .unwrap()
                .unwrap();
            let rejected = halter_protocol::UserMessage::text("blocked");
            let retained = halter_protocol::UserMessage::text("retained input");
            let accepted = [rejected.clone(), retained.clone()]
                .into_iter()
                .map(|message| {
                    let payload = SessionEventPayload::InputAccepted { message };
                    halter_protocol::fold::apply_event(&mut stored.state, &payload);
                    PendingEvent::new(legacy.session_id().clone(), Delivery::Lossless, payload)
                })
                .collect();
            services
                .sessions
                .commit(
                    legacy.session_id(),
                    None,
                    Some(stored.head_sequence),
                    Some(stored.state),
                    accepted,
                )
                .await
                .unwrap();
            let (session, mut events) = runtime.resume_session(legacy.session_id()).await.unwrap();
            let fresh_id = session
                .submit(Message::user("fresh input"))
                .await
                .unwrap()
                .message_id;
            let completed = idle(&session, &mut events).await;
            assert!(completed.iter().any(|event| matches!(
                &event.payload,
                SessionEventPayload::InputRejected { message_id, .. } if message_id == &rejected.id
            )));
            let requests = provider.requests.lock().unwrap().clone();
            assert_eq!(requests.len(), 1);
            let users = requests[0]
                .messages
                .iter()
                .filter_map(|message| match message {
                    Message::User(user) => Some(user.id.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(users, [retained.id, fresh_id]);
            let stored = services
                .sessions
                .load_session(session.id())
                .await
                .unwrap()
                .unwrap();
            assert!(stored.state.pending_inputs.is_empty());
            session.shutdown(None).await.unwrap();
        }

        #[tokio::test]
        async fn interruption_keeps_undelivered_input_and_closes_tool_calls_before_restart() {
            let root = tempfile::tempdir().unwrap();
            let (provider, services, calls) = setup(root.path(), true);
            let runtime = SessionRuntime::new(services.clone());
            let (session, mut events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();
            session.submit(Message::user("initial task")).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), provider.started.notified())
                .await
                .unwrap();
            let pending_id = session
                .submit(Message::user("use the smaller test suite"))
                .await
                .unwrap()
                .message_id;
            session.interrupt(None).await.unwrap();
            let cancelled = idle(&session, &mut events).await;
            assert!(cancelled.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::TurnFailed {
                    cancelled: true,
                    ..
                }
            )));
            let mut stored = services
                .sessions
                .load_session(session.id())
                .await
                .unwrap()
                .unwrap();
            hydrate_stored_session(services.sessions.as_ref(), &mut stored)
                .await
                .unwrap();
            assert_eq!(stored.state.pending_inputs.len(), 1);
            assert_eq!(stored.state.pending_inputs[0].id, pending_id);
            assert!(stored.state.pending_tool_calls.is_empty());
            assert_eq!(provider.requests.lock().unwrap().len(), 1);

            session.submit(Message::user("continue")).await.unwrap();
            let completed = idle(&session, &mut events).await;
            assert!(
                !completed
                    .iter()
                    .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
            );
            let requests = provider.requests.lock().unwrap().clone();
            assert_eq!(requests.len(), 2);
            let messages = &requests[1].messages;
            let result_at = messages
                .iter()
                .position(|message| matches!(message, Message::Tool(tool) if tool.error.is_some()))
                .unwrap();
            let input_at = messages
                .iter()
                .position(|message| matches!(message, Message::User(user) if user.id == pending_id))
                .unwrap();
            assert!(result_at < input_at);
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            drop(requests);
            session.shutdown(None).await.unwrap();
        }

        struct PartialProvider {
            stalled: Arc<Notify>,
            requests: Mutex<Vec<ProviderRequest>>,
        }

        struct IgnoringTool {
            started: tokio::sync::mpsc::UnboundedSender<CancellationToken>,
            release: Arc<Notify>,
            dropped: Arc<std::sync::atomic::AtomicBool>,
        }

        #[async_trait]
        impl Tool for IgnoringTool {
            fn spec(&self) -> ToolSpec {
                ToolSpec {
                    name: "managed_wait".into(),
                    description: "Ignore cancellation until released".to_owned(),
                    input_schema: json!({"type":"object","properties":{}}),
                    concurrency: ToolConcurrency::Exclusive,
                    capabilities: ToolCapabilities {
                        cancellable: true,
                        long_running: true,
                        ..ToolCapabilities::default()
                    },
                    provider_aliases: Default::default(),
                }
            }

            async fn execute(
                &self,
                context: ToolContext,
                _input: serde_json::Value,
            ) -> anyhow::Result<ToolResult> {
                struct Dropped(Arc<std::sync::atomic::AtomicBool>);
                impl Drop for Dropped {
                    fn drop(&mut self) {
                        self.0.store(true, Ordering::SeqCst);
                    }
                }
                let _dropped = Dropped(self.dropped.clone());
                self.started.send(context.cancel).unwrap();
                self.release.notified().await;
                Ok(ToolResult::Empty)
            }
        }

        #[tokio::test]
        async fn timed_cancellation_aborts_actual_uncooperative_tool_and_repairs_execution() {
            for close in [false, true] {
                let root = tempfile::tempdir().unwrap();
                let (provider, services, _) = setup(root.path(), true);
                let (started, mut tokens) = tokio::sync::mpsc::unbounded_channel();
                let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
                services.tools.register(Arc::new(IgnoringTool {
                    started,
                    release: Arc::new(Notify::new()),
                    dropped: dropped.clone(),
                }));
                let runtime = SessionRuntime::new(services.clone());
                let (session, mut events) = runtime
                    .create_session(SessionInit {
                        working_dir: root.path().to_owned(),
                        ..SessionInit::default()
                    })
                    .await
                    .unwrap();
                session.submit(Message::user("initial task")).await.unwrap();
                let token = tokio::time::timeout(Duration::from_secs(5), tokens.recv())
                    .await
                    .unwrap()
                    .unwrap();
                let result = if close {
                    session.shutdown(Some(Duration::from_millis(25))).await
                } else {
                    session.interrupt(Some(Duration::from_millis(25))).await
                };
                // Finding 3: forced recovery settles inside the caller's
                // grace, so the bounded call reports it instead of a
                // `TimedOut` raced against the driver's own deadline.
                // Mutation killed: `caller_deadline` returning `deadline`.
                assert!(result.is_ok(), "close={close}: {result:?}");
                tokio::time::timeout(Duration::from_secs(5), token.cancelled())
                    .await
                    .unwrap();
                if close {
                    tokio::time::timeout(Duration::from_secs(5), session.shutdown(None))
                        .await
                        .unwrap()
                        .unwrap();
                } else {
                    tokio::time::timeout(Duration::from_secs(5), session.interrupt(None))
                        .await
                        .unwrap()
                        .unwrap();
                    idle(&session, &mut events).await;
                }
                assert!(
                    dropped.load(Ordering::SeqCst),
                    "actual tool future was dropped"
                );
                let mut stored = services
                    .sessions
                    .load_session(session.id())
                    .await
                    .unwrap()
                    .unwrap();
                hydrate_stored_session(services.sessions.as_ref(), &mut stored)
                    .await
                    .unwrap();
                assert!(stored.state.open_turn.is_none());
                assert!(stored.state.pending_tool_calls.is_empty());
                let replay = session.replay().await.unwrap();
                assert_eq!(
                    replay
                        .iter()
                        .filter(|event| matches!(
                            event.payload,
                            SessionEventPayload::TurnFailed {
                                cancelled: true,
                                ..
                            }
                        ))
                        .count(),
                    1
                );
                if close {
                    assert_eq!(session.status(), halter_protocol::SessionStatus::Closed);
                } else {
                    session
                        .submit(Message::user("continue after interruption"))
                        .await
                        .unwrap();
                    idle(&session, &mut events).await;
                    let requests = provider.requests.lock().unwrap().clone();
                    assert_eq!(requests.len(), 2);
                    let call_ids = requests[1]
                        .messages
                        .iter()
                        .filter_map(|message| match message {
                            Message::Assistant(message) => Some(&message.parts),
                            _ => None,
                        })
                        .flatten()
                        .filter_map(|part| match part {
                            AssistantPart::ToolCall(call) => Some(call.id.clone()),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    assert!(
                        !call_ids.is_empty(),
                        "interrupted tool invocation stays in provider history"
                    );
                    for id in call_ids {
                        assert!(requests[1].messages.iter().any(|message| matches!(message, Message::Tool(result) if result.call_id == id && result.error.is_some())), "next provider request answers interrupted tool calls");
                    }
                    session.shutdown(None).await.unwrap();
                }
            }
        }

        #[tokio::test]
        async fn unlimited_shutdown_waits_for_uncooperative_tool_to_finish() {
            let root = tempfile::tempdir().unwrap();
            let (_, services, _) = setup(root.path(), true);
            let (started, mut tokens) = tokio::sync::mpsc::unbounded_channel();
            let release = Arc::new(Notify::new());
            let dropped = Arc::new(std::sync::atomic::AtomicBool::new(false));
            services.tools.register(Arc::new(IgnoringTool {
                started,
                release: release.clone(),
                dropped: dropped.clone(),
            }));
            let runtime = SessionRuntime::new(services.clone());
            let (session, _) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_owned(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();
            session.submit(Message::user("initial task")).await.unwrap();
            let token = tokio::time::timeout(Duration::from_secs(5), tokens.recv())
                .await
                .unwrap()
                .unwrap();
            let shutdown = tokio::spawn({
                let session = session.clone();
                async move { session.shutdown(None).await }
            });
            tokio::time::timeout(Duration::from_secs(5), token.cancelled())
                .await
                .unwrap();
            assert!(
                !shutdown.is_finished(),
                "unlimited graceful shutdown waits for the tool"
            );
            assert!(!dropped.load(Ordering::SeqCst));
            release.notify_one();
            tokio::time::timeout(Duration::from_secs(5), shutdown)
                .await
                .unwrap()
                .unwrap()
                .unwrap();
            assert!(dropped.load(Ordering::SeqCst));
        }

        #[async_trait]
        impl Provider for PartialProvider {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                _cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                let first = {
                    let mut requests = self.requests.lock().unwrap();
                    requests.push(request);
                    requests.len() == 1
                };
                if !first {
                    return Ok(text_stream(vec!["finished"]));
                }
                let block = BlockId::new();
                let events = vec![
                    Ok(StreamEvent::MessageStart {
                        id: MessageId::new(),
                    }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "partial answer".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallStart {
                        id: block.clone(),
                        tool_call_id: ToolCallId::new(),
                        name: "managed_wait".into(),
                    }),
                    Ok(StreamEvent::ToolArgsDelta {
                        id: block.clone(),
                        delta: "{}".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallEnd { id: block }),
                    Ok(StreamEvent::ThinkingStart { id: BlockId::new() }),
                    Ok(StreamEvent::ThinkingDelta {
                        id: BlockId::new(),
                        delta: "unfinished reasoning".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallStart {
                        id: BlockId::new(),
                        tool_call_id: ToolCallId::new(),
                        name: "managed_wait".into(),
                    }),
                ];
                let stalled = self.stalled.clone();
                Ok(stream::iter(events)
                    .chain(stream::once(async move {
                        stalled.notify_one();
                        futures::future::pending::<Result<StreamEvent, ProviderError>>().await
                    }))
                    .boxed())
            }
        }

        #[tokio::test]
        async fn interruption_of_uncooperative_stream_preserves_text_and_discards_unexecuted_calls()
        {
            let root = tempfile::tempdir().unwrap();
            let provider = Arc::new(PartialProvider {
                stalled: Arc::new(Notify::new()),
                requests: Mutex::new(Vec::new()),
            });
            let services = configured_services(provider.clone(), root.path());
            let runtime = SessionRuntime::new(services.clone());
            let legacy = new_session(&runtime, root.path()).await;
            let mut stored = services
                .sessions
                .load_session(legacy.session_id())
                .await
                .unwrap()
                .unwrap();
            stored.state.last_response_id = Some("old-response".to_owned());
            services
                .sessions
                .commit(
                    legacy.session_id(),
                    None,
                    Some(stored.head_sequence),
                    Some(stored.state),
                    vec![PendingEvent::new(
                        legacy.session_id().clone(),
                        Delivery::Lossless,
                        SessionEventPayload::Warning {
                            message: "seed response chain".to_owned(),
                        },
                    )],
                )
                .await
                .unwrap();
            let (session, mut events) = runtime.resume_session(legacy.session_id()).await.unwrap();
            session.submit(Message::user("initial task")).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), provider.stalled.notified())
                .await
                .unwrap();
            tokio::time::timeout(Duration::from_secs(5), session.interrupt(None))
                .await
                .unwrap()
                .unwrap();
            let cancelled = idle(&session, &mut events).await;
            assert!(cancelled.iter().any(|event| matches!(
                &event.payload,
                SessionEventPayload::DeltaItem { delta } if delta.text == "partial answer"
            )));
            let partial = cancelled
                .iter()
                .find_map(|event| match &event.payload {
                    SessionEventPayload::MessageItem {
                        message: Message::Assistant(message),
                    } if message.stop_reason == Some(StopReason::Interrupted) => Some(message),
                    _ => None,
                })
                .unwrap();
            assert_eq!(
                partial.parts,
                [AssistantPart::Text {
                    text: "partial answer".to_owned()
                }]
            );
            assert!(!cancelled.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::ToolExecutionStarted { .. }
            )));
            let stored = services
                .sessions
                .load_session(session.id())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(stored.state.last_response_id, None);
            assert_eq!(stored.state.messages_seen_by_provider, 0);
            assert!(stored.state.pending_tool_calls.is_empty());

            session.submit(Message::user("continue")).await.unwrap();
            idle(&session, &mut events).await;
            let requests = provider.requests.lock().unwrap().clone();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[1].previous_response_id, None);
            assert!(requests[1].messages.iter().any(|message| matches!(
                message,
                Message::Assistant(message) if message.stop_reason == Some(StopReason::Interrupted)
            )));
            drop(requests);
            session.shutdown(None).await.unwrap();
        }

        struct RefusingProvider {
            requests: Mutex<Vec<ProviderRequest>>,
        }

        #[async_trait]
        impl Provider for RefusingProvider {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                _cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                let first = {
                    let mut requests = self.requests.lock().unwrap();
                    requests.push(request);
                    requests.len() == 1
                };
                if !first {
                    return Ok(text_stream(vec!["finished"]));
                }
                // Refused mid-tool-call: one call finished, one still open.
                let done = BlockId::new();
                let open = BlockId::new();
                Ok(stream::iter(vec![
                    Ok(StreamEvent::MessageStart {
                        id: MessageId::new(),
                    }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "partial answer".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallStart {
                        id: done.clone(),
                        tool_call_id: ToolCallId::new(),
                        name: "managed_wait".into(),
                    }),
                    Ok(StreamEvent::ToolArgsDelta {
                        id: done.clone(),
                        delta: "{}".to_owned(),
                    }),
                    Ok(StreamEvent::ToolCallEnd { id: done }),
                    Ok(StreamEvent::ToolCallStart {
                        id: open.clone(),
                        tool_call_id: ToolCallId::new(),
                        name: "managed_wait".into(),
                    }),
                    Ok(StreamEvent::ToolArgsDelta {
                        id: open,
                        delta: "{}".to_owned(),
                    }),
                    Ok(StreamEvent::MessageEnd {
                        id: MessageId::new(),
                        stop_reason: StopReason::Refusal(Refusal {
                            category: Some("cyber".to_owned()),
                            explanation: Some("flagged by the cyber classifier".to_owned()),
                        }),
                        response_id: Some("resp_refused".to_owned()),
                    }),
                ])
                .boxed())
            }
        }

        /// A refusal mid-tool-call runs nothing, fails the turn with the
        /// refusal's details, keeps the refused reply out of the transcript,
        /// and leaves a transcript the next request can replay. Kills dropping
        /// `refusal` from `record_only` (the next request replays the reply),
        /// from the early return (the finished call runs), or from the
        /// response-chain reset (the next request chains `resp_refused`).
        #[tokio::test]
        async fn refusal_mid_tool_call_executes_nothing_and_fails_the_turn() {
            let root = tempfile::tempdir().unwrap();
            let provider = Arc::new(RefusingProvider {
                requests: Mutex::new(Vec::new()),
            });
            let started = Arc::new(Notify::new());
            let services = configured_services(provider.clone(), root.path());
            services.tools.register(Arc::new(GatedTool {
                started: started.clone(),
                release: Arc::new(Notify::new()),
            }));
            let runtime = SessionRuntime::new(services.clone());
            let (session, mut events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();

            session.submit(Message::user("initial task")).await.unwrap();
            let refused = idle(&session, &mut events).await;

            let expected = Refusal {
                category: Some("cyber".to_owned()),
                explanation: Some("flagged by the cyber classifier".to_owned()),
            };
            let failure = refused
                .iter()
                .find_map(|event| match &event.payload {
                    SessionEventPayload::TurnFailed {
                        error,
                        cancelled,
                        retryable,
                        refusal,
                        ..
                    } => Some((error.clone(), *cancelled, *retryable, refusal.clone())),
                    _ => None,
                })
                .expect("the refused turn fails");
            assert_eq!(
                failure,
                (
                    "provider refused the request (category: cyber): flagged by the cyber classifier"
                        .to_owned(),
                    false,
                    false,
                    Some(expected.clone()),
                )
            );
            assert!(!refused.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::ToolExecutionStarted { .. }
                    | SessionEventPayload::TurnCompleted { .. }
            )));
            assert!(!refused.iter().any(|event| matches!(
                &event.payload,
                SessionEventPayload::MessageItem {
                    message: Message::Assistant(_) | Message::Tool(_)
                }
            )));
            let recorded = refused
                .iter()
                .find_map(|event| match &event.payload {
                    SessionEventPayload::MessageRecorded {
                        message: Message::Assistant(message),
                    } => Some(message),
                    _ => None,
                })
                .expect("the refused reply is recorded");
            assert_eq!(
                recorded.stop_reason,
                Some(StopReason::Refusal(expected.clone()))
            );
            assert_eq!(
                recorded.parts,
                [AssistantPart::Text {
                    text: "partial answer".to_owned()
                }]
            );

            let stored = services
                .sessions
                .load_session(session.id())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(stored.state.last_response_id, None);
            assert_eq!(stored.state.messages_seen_by_provider, 0);
            assert!(stored.state.pending_tool_calls.is_empty());
            assert!(stored.state.open_turn.is_none());

            session.submit(Message::user("continue")).await.unwrap();
            let resumed = idle(&session, &mut events).await;
            assert!(
                resumed.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                ))
            );
            let requests = provider.requests.lock().unwrap().clone();
            assert_eq!(requests.len(), 2);
            assert_eq!(requests[1].previous_response_id, None);
            assert!(
                requests[1]
                    .messages
                    .iter()
                    .all(|message| matches!(message, Message::User(_) | Message::System(_))),
                "the refused reply must not be replayed: {:?}",
                requests[1].messages
            );
            drop(requests);
            assert!(
                tokio::time::timeout(Duration::from_millis(50), started.notified())
                    .await
                    .is_err(),
                "no tool call from the refused reply ran"
            );
            session.shutdown(None).await.unwrap();
        }

        struct CleanWipe;

        #[async_trait]
        impl CompactionStrategy for CleanWipe {
            fn window_policy(&self) -> crate::WindowPolicy {
                crate::WindowPolicy::CleanWindow
            }

            async fn compact(
                &self,
                ctx: CompactionContext<'_>,
            ) -> anyhow::Result<Option<crate::CompactionEffects>> {
                Ok(Some(crate::CompactionEffects {
                    messages: Vec::new(),
                    compacted_context: Default::default(),
                    result: halter_protocol::CompactionResult {
                        compacted_count: ctx.state().messages.len(),
                        summary: "wiped".to_owned(),
                    },
                    usage: Usage::default(),
                }))
            }
        }

        #[tokio::test]
        async fn failed_initial_rollover_keeps_input_idle_until_an_explicit_retry() {
            let root = tempfile::tempdir().unwrap();
            let (provider, mut services, _) = setup(root.path(), false);
            install_context_settings(
                &mut services,
                ContextSettings {
                    compaction_threshold: 0,
                    max_tokens: None,
                },
            );
            install_compaction(&mut services, Arc::new(CleanWipe));
            let attempts = Arc::new(AtomicUsize::new(0));
            let hook_attempts = attempts.clone();
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("block-rollover"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::PreCompact, move |_input| {
                    let attempts = hook_attempts.clone();
                    async move {
                        attempts.fetch_add(1, Ordering::SeqCst);
                        HookResponse::block("rollover unavailable")
                    }
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services.clone());
            let (session, mut events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();
            let message = Message::user("retain this task");
            let id = session.submit(message.clone()).await.unwrap().message_id;

            for expected_attempts in [1, 2] {
                if expected_attempts == 2 {
                    assert_eq!(
                        session.submit(message.clone()).await.unwrap().message_id,
                        id
                    );
                }
                let completed = idle(&session, &mut events).await;
                assert_eq!(
                    completed
                        .iter()
                        .filter(|event| matches!(
                            event.payload,
                            SessionEventPayload::TurnFailed { .. }
                        ))
                        .count(),
                    1,
                    "a failed execution does not retry accepted input by itself"
                );
                assert!(completed.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::TurnFailed { error, cancelled: false, .. }
                        if error.contains("rollover unavailable")
                )));
                let mut stored = services
                    .sessions
                    .load_session(session.id())
                    .await
                    .unwrap()
                    .unwrap();
                hydrate_stored_session(services.sessions.as_ref(), &mut stored)
                    .await
                    .unwrap();
                assert_eq!(stored.state.pending_inputs.len(), 1);
                assert_eq!(stored.state.pending_inputs[0].id, id);
                assert_eq!(session.status(), halter_protocol::SessionStatus::Idle);
                assert!(stored.state.open_turn.is_none());
                assert_eq!(attempts.load(Ordering::SeqCst), expected_attempts);
                assert!(provider.requests.lock().unwrap().is_empty());
            }
            session.shutdown(None).await.unwrap();
            assert_eq!(attempts.load(Ordering::SeqCst), 2);
        }

        #[tokio::test]
        async fn failing_steering_hook_quarantines_its_input_and_later_messages_continue() {
            let root = tempfile::tempdir().unwrap();
            let (provider, mut services, _) = setup(root.path(), false);
            let attempts = Arc::new(AtomicUsize::new(0));
            let hook_attempts = attempts.clone();
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("fail-one-input"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::UserPromptSubmit, move |input| {
                    let fail = input.string_field("prompt") == Some("bad correction");
                    let attempts = hook_attempts.clone();
                    async move {
                        if fail {
                            attempts.fetch_add(1, Ordering::SeqCst);
                            panic!("steering hook failure");
                        }
                        HookResponse::passthrough()
                    }
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services);
            let (session, mut events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().into(),
                    ..Default::default()
                })
                .await
                .unwrap();
            session.submit(Message::user("start task")).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), provider.started.notified())
                .await
                .unwrap();
            let bad_message = Message::user("bad correction");
            let bad = session.submit(bad_message.clone()).await.unwrap();
            provider.release.notify_one();
            let failed = idle(&session, &mut events).await;
            assert!(failed.iter().any(|event| matches!(&event.payload,
                SessionEventPayload::InputDeferred { message_id, reason: halter_protocol::InputDeferredReason::ExecutionFailed { .. } }
                    if message_id == &bad.message_id
            )));
            assert_eq!(attempts.load(Ordering::SeqCst), 1);
            let fresh = session
                .submit(Message::user("new correction"))
                .await
                .unwrap();
            let continued = idle(&session, &mut events).await;
            assert!(continued.iter().any(|event| matches!(&event.payload,
                SessionEventPayload::InputDelivered { message_id } if message_id == &fresh.message_id
            )));
            assert!(!continued.iter().any(|event| matches!(&event.payload,
                SessionEventPayload::InputDelivered { message_id } if message_id == &bad.message_id
            )));
            assert_eq!(
                attempts.load(Ordering::SeqCst),
                1,
                "new input must not retry the failed steering hook"
            );
            session.submit(bad_message).await.unwrap();
            idle(&session, &mut events).await;
            assert_eq!(
                attempts.load(Ordering::SeqCst),
                2,
                "same-ID retry explicitly runs its hook again"
            );
            assert!(session.discard(&bad.message_id).await.unwrap());
            session.shutdown(None).await.unwrap();
        }

        #[tokio::test]
        async fn repeated_shutdown_after_resource_cleanup_does_not_poison_reopen() {
            let root = tempfile::tempdir().unwrap();
            let (_, mut services, _) = setup(root.path(), false);
            let started = Arc::new(Notify::new());
            let release = Arc::new(tokio::sync::Semaphore::new(0));
            let calls = Arc::new(AtomicUsize::new(0));
            let mut hooks = RegisteredHooks::default();
            let hook_started = started.clone();
            let hook_release = release.clone();
            hooks.register(
                PluginId::from("pause-session-end"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::SessionEnd, move |_| {
                    let started = hook_started.clone();
                    let release = hook_release.clone();
                    let calls = calls.clone();
                    async move {
                        if calls.fetch_add(1, Ordering::SeqCst) == 0 {
                            started.notify_one();
                            release.acquire().await.unwrap().forget();
                        }
                        HookResponse::passthrough()
                    }
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services.clone());
            let (session, _) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().into(),
                    ..Default::default()
                })
                .await
                .unwrap();
            let _ = services.tool_sessions.background_session(session.id());
            let first_handle = session.clone();
            let first = tokio::spawn(async move { first_handle.shutdown(None).await });
            tokio::time::timeout(Duration::from_secs(5), started.notified())
                .await
                .unwrap();
            assert!(!services.tool_sessions.has_process_state(session.id()));
            // The forced deadline cancels the paused SessionEnd hook, so
            // cleanup settles inside the caller's grace.
            session.shutdown(Some(Duration::ZERO)).await.unwrap();
            let retry_handle = session.clone();
            let retry = tokio::spawn(async move { retry_handle.shutdown(None).await });
            assert!(matches!(
                session.compact("closed", None).await,
                Err(crate::SessionError::Closed)
            ));
            assert!(
                !services.tool_sessions.has_process_state(session.id()),
                "retry must not recreate closed slots"
            );
            release.add_permits(1);
            first.await.unwrap().unwrap();
            retry.await.unwrap().unwrap();
            assert_eq!(session.status(), halter_protocol::SessionStatus::Closed);
            let (reopened, _) = runtime.resume_session(session.id()).await.unwrap();
            assert_eq!(reopened.status(), halter_protocol::SessionStatus::Idle);
            assert!(!services.tool_sessions.has_process_state(reopened.id()));
            reopened.shutdown(None).await.unwrap();
        }

        #[tokio::test]
        async fn panicking_input_hook_finalizes_failure_and_waits_for_explicit_retry() {
            async fn panic_hook(attempts: Arc<AtomicUsize>) -> HookResponse {
                attempts.fetch_add(1, Ordering::SeqCst);
                panic!("input hook panic");
            }

            let root = tempfile::tempdir().unwrap();
            let (provider, mut services, _) = setup(root.path(), false);
            let attempts = Arc::new(AtomicUsize::new(0));
            let hook_attempts = attempts.clone();
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("panic-input"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::UserPromptSubmit, move |_input| {
                    panic_hook(hook_attempts.clone())
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services.clone());
            let (session, mut events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();
            let message = Message::user("retain this task");
            let id = session.submit(message.clone()).await.unwrap().message_id;
            for expected_attempts in [1, 2] {
                if expected_attempts == 2 {
                    assert_eq!(
                        session.submit(message.clone()).await.unwrap().message_id,
                        id
                    );
                }
                let completed = idle(&session, &mut events).await;
                let failures = completed
                    .iter()
                    .filter(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
                    .collect::<Vec<_>>();
                assert_eq!(failures.len(), 1);
                assert!(matches!(
                    &failures[0].payload,
                    SessionEventPayload::TurnFailed { error, cancelled: false, .. }
                        if error == "session execution panicked"
                ));
                let mut stored = services
                    .sessions
                    .load_session(session.id())
                    .await
                    .unwrap()
                    .unwrap();
                hydrate_stored_session(services.sessions.as_ref(), &mut stored)
                    .await
                    .unwrap();
                assert_eq!(stored.state.pending_inputs.len(), 1);
                assert_eq!(stored.state.pending_inputs[0].id, id);
                assert!(stored.state.open_turn.is_none());
                assert_eq!(attempts.load(Ordering::SeqCst), expected_attempts);
                assert!(provider.requests.lock().unwrap().is_empty());
            }
            session.shutdown(None).await.unwrap();
            assert_eq!(attempts.load(Ordering::SeqCst), 2);
        }

        #[tokio::test]
        async fn session_stream_preserves_subagent_forwarding_and_parent_replay_cursor() {
            for (forwarding, cap, prompt) in [
                (SubagentEventForwarding::Off, 100_000, "single"),
                (SubagentEventForwarding::All, 2, "many child events"),
                (SubagentEventForwarding::All, 100_000, "recursive"),
            ] {
                let root = tempfile::tempdir().unwrap();
                let services = test_support::configured_services_with_runtime(
                    Arc::new(SubagentFirehoseProvider),
                    root.path(),
                    forwarding,
                    cap,
                );
                let runtime = SessionRuntime::new(services.clone());
                install_subagent_tools(&runtime, &services);
                let (session, mut events) = runtime
                    .create_session(SessionInit {
                        working_dir: root.path().to_path_buf(),
                        ..SessionInit::default()
                    })
                    .await
                    .unwrap();
                session.submit(Message::user(prompt)).await.unwrap();
                let mut observed = idle(&session, &mut events).await;
                session.shutdown(None).await.unwrap();
                observed.extend(events.try_collect::<Vec<_>>().await.unwrap());

                assert!(matches!(
                    observed.last().unwrap().payload,
                    SessionEventPayload::SessionStatusChanged {
                        status: halter_protocol::SessionStatus::Closed
                    }
                ));
                assert_eq!(observed.last().unwrap().sequence(), 0);

                let forwarded = forwarded_events(&observed, session.id());
                match (forwarding, cap) {
                    (SubagentEventForwarding::Off, _) => assert!(forwarded.is_empty()),
                    (SubagentEventForwarding::All, 2) => {
                        assert_eq!(forwarded.len(), 2);
                        assert!(observed.iter().any(|event| matches!(
                            event.payload,
                            SessionEventPayload::Lagged { dropped_events: 1 }
                        )));
                    }
                    (SubagentEventForwarding::All, _) => {
                        assert!(
                            forwarded
                                .iter()
                                .any(|event| { event_has_delta_text(event, "grandchild done") })
                        );
                    }
                }
                let parent_sequences = observed
                    .iter()
                    .filter(|event| &event.session_id == session.id() && event.sequence() != 0)
                    .map(SessionEvent::sequence)
                    .collect::<Vec<_>>();
                let log_sequences = session
                    .replay()
                    .await
                    .unwrap()
                    .iter()
                    .map(SessionEvent::sequence)
                    .collect::<Vec<_>>();
                assert_eq!(parent_sequences, log_sequences);
            }
        }

        struct ForwardingOverflowProvider;

        #[async_trait]
        impl Provider for ForwardingOverflowProvider {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                if request.model.id.0 == "subagent" {
                    return Ok(text_stream(vec!["child "; 256]));
                }
                SubagentFirehoseProvider.stream(request, cancel).await
            }
        }

        #[tokio::test]
        async fn lagged_child_forwarding_reports_loss_and_keeps_parent_events_lossless() {
            let root = tempfile::tempdir().unwrap();
            let services = test_support::configured_services_with_runtime(
                Arc::new(ForwardingOverflowProvider),
                root.path(),
                SubagentEventForwarding::All,
                100_000,
            );
            let runtime = SessionRuntime::new(services.clone());
            install_subagent_tools(&runtime, &services);
            let (session, events) = runtime
                .create_session(SessionInit {
                    working_dir: root.path().to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .unwrap();
            session.submit(Message::user("single")).await.unwrap();
            // Hold the public stream until the child has filled its bounded
            // forwarding channel and the parent has finished execution.
            tokio::time::timeout(Duration::from_secs(5), async {
                loop {
                    let mut stored = services
                        .sessions
                        .load_session(session.id())
                        .await
                        .unwrap()
                        .unwrap();
                    hydrate_stored_session(services.sessions.as_ref(), &mut stored)
                        .await
                        .unwrap();
                    if session.status() == halter_protocol::SessionStatus::Idle
                        && stored.state.open_turn.is_none()
                        && stored.state.pending_inputs.is_empty()
                    {
                        break;
                    }
                    tokio::task::yield_now().await;
                }
            })
            .await
            .expect("parent finishes while event consumption is delayed");
            session.shutdown(None).await.unwrap();
            let observed = events.try_collect::<Vec<_>>().await.unwrap();
            assert!(matches!(
                observed.last().unwrap().payload,
                SessionEventPayload::SessionStatusChanged {
                    status: halter_protocol::SessionStatus::Closed
                }
            ));
            assert_eq!(observed.last().unwrap().sequence(), 0);
            assert_eq!(forwarded_events(&observed, session.id()).len(), 128);
            assert!(observed.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::Lagged { dropped_events } if dropped_events > 0
            )));
            let parent_sequences = observed
                .iter()
                .filter(|event| &event.session_id == session.id() && event.sequence() != 0)
                .map(SessionEvent::sequence)
                .collect::<Vec<_>>();
            let log_sequences = session
                .replay()
                .await
                .unwrap()
                .iter()
                .map(SessionEvent::sequence)
                .collect::<Vec<_>>();
            assert_eq!(parent_sequences, log_sequences);
        }

        #[tokio::test]
        async fn clean_window_delivers_primary_and_correction_before_inference_can_wipe_them() {
            let root = tempfile::tempdir().unwrap();
            let (provider, mut services, calls) = setup(root.path(), false);
            let settings = ContextSettings {
                compaction_threshold: default_request_base_tokens(&services) + 1_000,
                max_tokens: None,
            };
            install_context_settings(&mut services, settings);
            install_compaction(&mut services, Arc::new(CleanWipe));
            let runtime = SessionRuntime::new(services.clone());
            let legacy = new_session(&runtime, root.path()).await;
            let mut stored = services
                .sessions
                .load_session(legacy.session_id())
                .await
                .unwrap()
                .unwrap();
            let old = Message::user("old context ".repeat(1_000));
            stored.state.append(old.clone());
            services
                .sessions
                .commit(
                    legacy.session_id(),
                    None,
                    Some(stored.head_sequence),
                    Some(stored.state),
                    vec![PendingEvent::new(
                        legacy.session_id().clone(),
                        Delivery::Lossless,
                        SessionEventPayload::MessageItem { message: old },
                    )],
                )
                .await
                .unwrap();
            let (session, mut events) = runtime.resume_session(legacy.session_id()).await.unwrap();
            let primary_id = session
                .submit(Message::user("primary ".repeat(1_000)))
                .await
                .unwrap()
                .message_id;
            tokio::time::timeout(Duration::from_secs(5), provider.started.notified())
                .await
                .unwrap();
            let correction_id = session
                .submit(Message::user("correction ".repeat(1_000)))
                .await
                .unwrap()
                .message_id;
            provider.release.notify_one();
            let completed = idle(&session, &mut events).await;
            assert!(
                !completed
                    .iter()
                    .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
            );
            assert!(completed.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::ContextWindowRolledOver { .. }
            )));
            let requests = provider.requests.lock().unwrap().clone();
            assert_eq!(requests.len(), 2);
            assert!(
                requests[0]
                    .messages
                    .iter()
                    .any(|message| matches!(message, Message::User(user) if user.id == primary_id))
            );
            assert!(
                requests[1].messages.iter().any(
                    |message| matches!(message, Message::User(user) if user.id == correction_id)
                )
            );
            assert_eq!(calls.load(Ordering::SeqCst), 2);
            drop(requests);
            session.shutdown(None).await.unwrap();
        }
    }

    #[test]
    fn session_init_default_uses_embedded_system_prompt_seed() {
        let init = SessionInit::default();

        assert_eq!(init.system_prompt_seed.len(), 1);
        assert_eq!(
            init.system_prompt_seed[0].text,
            crate::prompt::default_system_prompt()
        );
    }

    #[test]
    fn session_init_append_system_prompt_pushes_system_segment_after_base() {
        let init = SessionInit::default().append_system_prompt("  house rules  ");

        assert_eq!(init.system_prompt_seed.len(), 2);
        assert_eq!(
            init.system_prompt_seed[0].text,
            crate::prompt::default_system_prompt()
        );
        assert_eq!(init.system_prompt_seed[1].text, "house rules");
        assert_eq!(init.system_prompt_seed[1].kind, PromptSegmentKind::System);
        assert_eq!(init.system_prompt_seed[1].volatility, Volatility::Static);
        assert_eq!(
            init.system_prompt_seed[1].cache_scope,
            CacheScope::PrefixCacheable
        );
    }

    #[test]
    fn session_init_append_system_prompt_ignores_whitespace() {
        let init = SessionInit::default().append_system_prompt(" \n\t ");

        assert_eq!(init.system_prompt_seed.len(), 1);
        assert_eq!(
            init.system_prompt_seed[0].text,
            crate::prompt::default_system_prompt()
        );
    }

    /// Regression: dropping a short-lived `SessionExecutor` constructed for an
    /// already-live session must not close that session's trace writer.
    /// Previously, `EvictionGuard::drop` invoked `recorder.close_session(...)`,
    /// which removed the writer entry. Subagent hook dispatch builds
    /// temporary parent handles via `SessionExecutor::new`; when those
    /// temporaries dropped, the parent's trace was silently torn down and
    /// every subsequent event for that root session id was dropped on the
    /// floor.
    #[test]
    fn dropping_temporary_session_handle_does_not_close_trace_writer() {
        use halter_protocol::{
            Delivery, ModelId, PendingEvent, Revision, SessionBlueprint, SessionEventPayload,
            SessionId, SubagentEventForwarding,
        };

        let temp = tempfile::tempdir().expect("tempdir");
        let recorder =
            Arc::new(crate::TraceRecorder::open(temp.path().to_path_buf()).expect("recorder"));
        let services = RuntimeServices {
            tool_output: crate::ToolOutputSettings::default(),
            trace_recorder: Some(recorder.clone()),
            ..RuntimeServices::default()
        };
        let services = Arc::new(services);

        let session_id = SessionId::from("regression-trace");
        let blueprint = SessionBlueprint {
            session_id: session_id.clone(),
            parent_session_id: None,
            default_model: ModelId::from("default"),
            subagent_model: ModelId::from("subagent"),
            subagent_event_forwarding: SubagentEventForwarding::Off,
            snapshot_revision: Revision::from("rev-1".to_owned()),
            working_dir: temp.path().to_path_buf(),
            system_prompt_seed: Vec::new(),
            max_turns: None,
            subagent_depth: 0,
        };
        recorder
            .open_session(&session_id, None, &blueprint)
            .expect("open session");

        // Construct two independent `SessionExecutor` handles for the same
        // session id — the same shape produced by subagent hook dispatch
        // (parent gets a primary handle, the start-hook code path then
        // builds a temporary handle for the same parent session id).
        let primary =
            SessionExecutor::new(services.clone(), session_id.clone()).expect("primary handle");
        {
            let _temporary = SessionExecutor::new(services.clone(), session_id.clone())
                .expect("temporary handle");
        } // drop the temporary here

        // Recording must still land in the trace file: the primary handle
        // is still alive, and the recorder must not have been closed by
        // the temporary's drop.
        let pending = PendingEvent::new(
            session_id.clone(),
            Delivery::Lossless,
            SessionEventPayload::Warning {
                message: "post-drop".to_owned(),
            },
        );
        recorder.record(&pending.into_committed(1));
        // Also keep the primary live until after the recording write.
        drop(primary);

        let path = temp.path().join(format!("{}.txt", session_id.0));
        let contents = std::fs::read_to_string(&path).expect("trace contents");
        assert!(
            contents.contains("post-drop"),
            "trace did not capture post-drop event:\n{contents}"
        );
    }

    fn terminal_event(stop_reason: StopReason) -> Result<StreamEvent, ProviderError> {
        Ok(StreamEvent::MessageEnd {
            id: MessageId::new(),
            stop_reason,
            response_id: None,
        })
    }

    #[tokio::test]
    async fn materialize_requires_message_end() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let cases = [
            ("empty stream", Vec::new()),
            (
                "message started",
                vec![Ok(StreamEvent::MessageStart {
                    id: MessageId::new(),
                })],
            ),
            (
                "partial text",
                vec![Ok(StreamEvent::TextDelta {
                    id: BlockId::new(),
                    delta: "partial".to_owned(),
                })],
            ),
        ];

        for (name, events) in cases {
            let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
                stream::iter(events).boxed();
            let error = super::materialize_assistant_message(stream, &model)
                .await
                .expect_err(name);
            assert_eq!(
                error.to_string(),
                "failed to materialize provider message: stream ended before MessageEnd",
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn materialize_uses_message_end_as_the_terminal_state() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let message_id = MessageId::new();
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::TextDelta {
                id: BlockId::new(),
                delta: "complete".to_owned(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::MaxTokens,
                response_id: Some("response-1".to_owned()),
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("terminal message");

        assert_eq!(
            materialized.message.stop_reason,
            Some(StopReason::MaxTokens)
        );
        assert_eq!(materialized.response_id.as_deref(), Some("response-1"));
        assert_eq!(
            materialized.message.parts,
            [AssistantPart::Text {
                text: "complete".to_owned()
            }]
        );
    }

    /// Regression: a provider stream that ends without `ToolCallEnd` for an
    /// in-flight tool call must not abort the whole turn. We synthesize a
    /// `ToolCall` part using the accumulated arguments (or `{}` when those
    /// arguments are not valid JSON) and let the tool runtime surface any
    /// resulting tool-side error to the model. Previously this branch
    /// `bail!`ed with "unterminated tool call block", which terminated the
    /// session even though one truncated stream is recoverable.
    #[tokio::test]
    async fn materialize_handles_unterminated_tool_call_block() {
        let model = ResolvedModel {
            role: ModelRole::default(),
            id: ModelId::from("default"),
            provider: ProviderName::from("fake"),
            provider_kind: ProviderKind::Fake,
            api_kind: ApiKind::Fake,
            model: "halter/fake".to_owned(),
            max_input_tokens: Some(32_000),
            max_output_tokens: Some(4_096),
            reasoning: None,
            tokens_per_minute: None,
        };
        let message_id = halter_protocol::MessageId::new();
        let block_id = BlockId::new();
        let tool_call_id = ToolCallId::from("call-truncated");
        // Stream emits ToolCallStart + a partial argument delta, then
        // MessageEnd, then EOF — no ToolCallEnd.
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::ToolCallStart {
                id: block_id.clone(),
                tool_call_id: tool_call_id.clone(),
                name: ToolName::from("write"),
            }),
            Ok(StreamEvent::ToolArgsDelta {
                id: block_id.clone(),
                delta: r#"{"path":"x.txt","content":"hi"}"#.to_owned(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id.clone(),
                stop_reason: StopReason::ToolUse,
                response_id: None,
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("materialize must recover from unterminated tool call");
        let tool_calls: Vec<_> = materialized
            .message
            .parts
            .iter()
            .filter_map(|part| match part {
                AssistantPart::ToolCall(call) => Some(call.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_calls.len(), 1, "one synthetic tool call expected");
        assert_eq!(tool_calls[0].id, tool_call_id);
        assert_eq!(tool_calls[0].name.0, "write");
        assert_eq!(
            tool_calls[0].arguments,
            serde_json::json!({"path": "x.txt", "content": "hi"})
        );
        // Codecs gate reasoning replay on the wire model, not the alias.
        // Kills dropping or swapping the `wire_model` assignment.
        assert_eq!(
            materialized.message.replay_meta,
            ReplayMeta {
                provider_name: Some(ProviderName::from("fake")),
                model: Some(ModelId::from("default")),
                wire_model: Some("halter/fake".to_owned()),
            }
        );
    }

    /// Same recovery path but the accumulated arguments are not valid JSON
    /// (truncated mid-string). The synthetic tool call keeps the text, so the
    /// tool path can answer it with an error rather than the whole turn
    /// aborting.
    #[tokio::test]
    async fn materialize_handles_unterminated_tool_call_with_invalid_json() {
        let model = ResolvedModel {
            role: ModelRole::default(),
            id: ModelId::from("default"),
            provider: ProviderName::from("fake"),
            provider_kind: ProviderKind::Fake,
            api_kind: ApiKind::Fake,
            model: "halter/fake".to_owned(),
            max_input_tokens: Some(32_000),
            max_output_tokens: Some(4_096),
            reasoning: None,
            tokens_per_minute: None,
        };
        let message_id = halter_protocol::MessageId::new();
        let block_id = BlockId::new();
        let tool_call_id = ToolCallId::from("call-bad-json");
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::ToolCallStart {
                id: block_id.clone(),
                tool_call_id: tool_call_id.clone(),
                name: ToolName::from("write"),
            }),
            Ok(StreamEvent::ToolArgsDelta {
                id: block_id.clone(),
                // Truncated mid-string: serde_json::from_str will fail.
                delta: r#"{"path":"x.txt","content":"hel"#.to_owned(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id.clone(),
                stop_reason: StopReason::ToolUse,
                response_id: None,
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("materialize must recover even with unparsable arguments");
        let tool_calls: Vec<_> = materialized
            .message
            .parts
            .iter()
            .filter_map(|part| match part {
                AssistantPart::ToolCall(call) => Some(call.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, tool_call_id);
        assert_eq!(
            tool_calls[0].arguments,
            serde_json::Value::String(r#"{"path":"x.txt","content":"hel"#.to_owned())
        );
    }

    #[tokio::test]
    async fn materialize_handles_completed_tool_call_with_invalid_json() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let message_id = halter_protocol::MessageId::new();
        let block_id = BlockId::new();
        let tool_call_id = ToolCallId::from("call-bad-json-completed");
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::ToolCallStart {
                id: block_id.clone(),
                tool_call_id: tool_call_id.clone(),
                name: ToolName::from("write"),
            }),
            Ok(StreamEvent::ToolArgsDelta {
                id: block_id.clone(),
                delta: r#"{"path":"x.txt","content":"hel"#.to_owned(),
            }),
            Ok(StreamEvent::ToolCallEnd {
                id: block_id.clone(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::ToolUse,
                response_id: None,
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("materialize must recover completed calls with unparsable arguments");
        let tool_calls: Vec<_> = materialized
            .message
            .parts
            .iter()
            .filter_map(|part| match part {
                AssistantPart::ToolCall(call) => Some(call.clone()),
                _ => None,
            })
            .collect();

        assert_eq!(tool_calls.len(), 1);
        assert_eq!(tool_calls[0].id, tool_call_id);
        assert_eq!(tool_calls[0].name.0, "write");
        assert_eq!(
            tool_calls[0].arguments,
            serde_json::Value::String(r#"{"path":"x.txt","content":"hel"#.to_owned())
        );
    }

    /// Which tool calls survive each way a stream can end. A block left open
    /// is auto-closed only when the provider said the response finished; a
    /// refusal discards even finished calls. Kills widening `complete` to
    /// any stop reason (the truncated rows gain a call), narrowing it (the
    /// finished rows lose theirs), and dropping the refusal `retain` (the
    /// refusal row keeps its finished call).
    #[tokio::test]
    async fn materialize_keeps_tool_calls_only_from_finished_responses() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let refusal = Refusal {
            category: Some("cyber".to_owned()),
            explanation: None,
        };
        // (case, provider stop reason, ids of the tool calls that survive)
        let cases: [(&str, StopReason, &[&str]); 6] = [
            ("end turn", StopReason::EndTurn, &["done", "open"]),
            ("tool use", StopReason::ToolUse, &["done", "open"]),
            ("max tokens", StopReason::MaxTokens, &["done"]),
            ("error", StopReason::Error, &["done"]),
            ("paused", StopReason::Interrupted, &["done"]),
            ("refusal", StopReason::Refusal(refusal.clone()), &[]),
        ];
        for (case, stop_reason, survivors) in cases {
            let done = BlockId::new();
            let open = BlockId::new();
            let mut events = vec![
                Ok(StreamEvent::MessageStart {
                    id: halter_protocol::MessageId::new(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: done.clone(),
                    tool_call_id: ToolCallId::from("done"),
                    name: ToolName::from("bash"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: done.clone(),
                    delta: r#"{"command":"ls"}"#.to_owned(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: done }),
                Ok(StreamEvent::ToolCallStart {
                    id: open.clone(),
                    tool_call_id: ToolCallId::from("open"),
                    name: ToolName::from("bash"),
                }),
                // A prefix that happens to be valid JSON: truncation, not a
                // parse failure, is what must keep it from running.
                Ok(StreamEvent::ToolArgsDelta {
                    id: open,
                    delta: r#"{"command":"rm -rf build"}"#.to_owned(),
                }),
            ];
            events.push(Ok(StreamEvent::MessageEnd {
                id: halter_protocol::MessageId::new(),
                stop_reason: stop_reason.clone(),
                response_id: None,
            }));
            let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
                stream::iter(events).boxed();

            let materialized = super::materialize_assistant_message(stream, &model)
                .await
                .unwrap_or_else(|error| panic!("{case}: {error:#}"));
            let ids: Vec<&str> = materialized
                .message
                .parts
                .iter()
                .filter_map(|part| match part {
                    AssistantPart::ToolCall(call) => Some(call.id.0.as_str()),
                    _ => None,
                })
                .collect();
            assert_eq!(ids, survivors, "{case}");
            assert_eq!(
                materialized.message.stop_reason,
                Some(stop_reason),
                "{case}"
            );
        }
    }

    /// A refusal keeps its partial text and thinking for the record; only the
    /// tool calls go.
    #[tokio::test]
    async fn materialize_keeps_refused_text_for_the_record() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let refusal = StopReason::Refusal(Refusal {
            category: None,
            explanation: Some("declined".to_owned()),
        });
        let text = BlockId::new();
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::TextDelta {
                id: text.clone(),
                delta: "Sure, here".to_owned(),
            }),
            Ok(StreamEvent::TextEnd { id: text }),
            Ok(StreamEvent::MessageEnd {
                id: halter_protocol::MessageId::new(),
                stop_reason: refusal.clone(),
                response_id: Some("resp_refused".to_owned()),
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("a refusal materializes; the turn loop decides what it means");
        assert_eq!(
            materialized.message.parts,
            vec![AssistantPart::Text {
                text: "Sure, here".to_owned()
            }]
        );
        assert_eq!(materialized.message.stop_reason, Some(refusal));
    }

    /// Provider metadata is a passthrough: it reaches the consumer event
    /// stream verbatim without contributing to the assistant message.
    #[tokio::test]
    async fn materialize_forwards_provider_metadata_to_consumer_events() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let message_id = MessageId::new();
        let block_id = BlockId::new();
        let metadata = r#"{"openai_chatgpt_moderation_metadata":{"prompt":{}}}"#;
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> = stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::ProviderMetadata {
                metadata: metadata.to_owned(),
            }),
            Ok(StreamEvent::TextStart {
                id: block_id.clone(),
            }),
            Ok(StreamEvent::TextDelta {
                id: block_id,
                delta: "hi".to_owned(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::EndTurn,
                response_id: None,
            }),
        ])
        .boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("materialize succeeds");
        assert!(
            materialized.events.iter().any(|event| matches!(
                event,
                SessionEventPayload::ProviderMetadata { metadata: forwarded } if forwarded == metadata
            )),
            "metadata must reach the consumer event stream: {:?}",
            materialized.events
        );
        assert_eq!(
            materialized.message.parts,
            vec![AssistantPart::Text {
                text: "hi".to_owned()
            }],
            "metadata must not leak into the assistant message"
        );
    }

    /// Metadata is non-essential, so a flood of it degrades to dropped events
    /// rather than aborting the turn the way oversized model output does.
    #[tokio::test]
    async fn materialize_drops_provider_metadata_beyond_the_event_cap() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let mut events = (0..PROVIDER_STREAM_METADATA_EVENT_CAP + 10)
            .map(|index| {
                Ok(StreamEvent::ProviderMetadata {
                    metadata: format!(r#"{{"seq":{index}}}"#),
                })
            })
            .collect::<Vec<_>>();
        events.push(terminal_event(StopReason::EndTurn));
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
            stream::iter(events).boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("metadata flood must not fail the turn");
        assert_eq!(
            materialized.events.len(),
            PROVIDER_STREAM_METADATA_EVENT_CAP
        );
    }

    fn delta_item_text(events: &[SessionEventPayload]) -> String {
        events
            .iter()
            .filter_map(|event| match event {
                SessionEventPayload::DeltaItem { delta } => Some(delta.text.as_str()),
                _ => None,
            })
            .collect()
    }

    /// The number of chunks a provider splits its reply into is not a limit:
    /// deltas past the event budget coalesce instead of failing the turn.
    #[tokio::test]
    async fn materialize_coalesces_text_deltas_beyond_the_event_cap() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let block_id = BlockId::new();
        let deltas: Vec<String> = (0..20_000).map(|index| format!("w{index} ")).collect();
        let expected = deltas.concat();
        let mut events = deltas
            .into_iter()
            .map(|delta| {
                Ok(StreamEvent::TextDelta {
                    id: block_id.clone(),
                    delta,
                })
            })
            .collect::<Vec<_>>();
        events.push(terminal_event(StopReason::EndTurn));
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
            stream::iter(events).boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("delta count must not fail the turn");
        assert_eq!(
            materialized.message.parts,
            vec![AssistantPart::Text {
                text: expected.clone()
            }]
        );
        assert_eq!(delta_item_text(&materialized.events), expected);
        assert_eq!(materialized.events.len(), PROVIDER_STREAM_EVENT_CAP);
    }

    /// Text and metadata have separate budgets: neither starves the other,
    /// and interleaving them cannot grow the events without bound.
    #[tokio::test]
    async fn materialize_keeps_text_whole_through_a_metadata_flood() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let block_id = BlockId::new();
        let deltas: Vec<String> = (0..20_000).map(|index| format!("w{index} ")).collect();
        let expected = deltas.concat();
        let mut events = deltas
            .into_iter()
            .enumerate()
            .flat_map(|(index, delta)| {
                [
                    Ok(StreamEvent::ProviderMetadata {
                        metadata: format!(r#"{{"seq":{index}}}"#),
                    }),
                    Ok(StreamEvent::TextDelta {
                        id: block_id.clone(),
                        delta,
                    }),
                ]
            })
            .collect::<Vec<_>>();
        events.push(terminal_event(StopReason::EndTurn));
        let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
            stream::iter(events).boxed();

        let materialized = super::materialize_assistant_message(stream, &model)
            .await
            .expect("metadata flood with long text must not fail the turn");
        assert_eq!(
            materialized.message.parts,
            vec![AssistantPart::Text {
                text: expected.clone()
            }]
        );
        assert_eq!(delta_item_text(&materialized.events), expected);
        let metadata_events = materialized
            .events
            .iter()
            .filter(|event| matches!(event, SessionEventPayload::ProviderMetadata { .. }))
            .count();
        assert_eq!(metadata_events, PROVIDER_STREAM_METADATA_EVENT_CAP);
        assert_eq!(
            materialized.events.len(),
            PROVIDER_STREAM_EVENT_CAP + PROVIDER_STREAM_METADATA_EVENT_CAP
        );
    }

    /// The byte cap is the one fatal bound on model output, however the
    /// provider chunks it: one oversized delta or many small ones.
    #[tokio::test]
    async fn materialize_rejects_oversized_provider_text() {
        let model = resolved_test_model("default", "fake", "halter/fake");
        let chunk = "x".repeat(64);
        let cases = [
            (
                "one delta",
                vec!["x".repeat(PROVIDER_STREAM_OUTPUT_CAP_BYTES + 1)],
            ),
            (
                "many deltas",
                vec![chunk.clone(); PROVIDER_STREAM_OUTPUT_CAP_BYTES / chunk.len() + 1],
            ),
        ];
        for (name, deltas) in cases {
            let block_id = BlockId::new();
            let events = deltas.into_iter().map(|delta| {
                Ok(StreamEvent::TextDelta {
                    id: block_id.clone(),
                    delta,
                })
            });
            let stream: BoxStream<'static, Result<StreamEvent, ProviderError>> =
                stream::iter(events.collect::<Vec<_>>()).boxed();

            let error = super::materialize_assistant_message(stream, &model)
                .await
                .expect_err("oversized provider text should fail");
            assert!(
                error.to_string().contains("exceeded output cap"),
                "{name}: {error}"
            );
        }
    }

    #[test]
    fn batch_tool_calls_isolates_exclusive_tools() {
        use halter_protocol::ToolCallId;

        let mut declared: HashMap<String, ToolConcurrency> = HashMap::new();
        for (name, concurrency) in [
            ("read_a", ToolConcurrency::ReadOnly),
            ("read_b", ToolConcurrency::ReadOnly),
            ("exclusive", ToolConcurrency::Exclusive),
            ("parallel", ToolConcurrency::ParallelSafe),
        ] {
            declared.insert(name.into(), concurrency);
        }

        let mk = |tool: &str, id: &str| ToolCall {
            id: ToolCallId::from(id),
            name: ToolName::from(tool),
            arguments: serde_json::Value::Null,
        };
        let batches = super::batch_tool_calls_by_concurrency(
            |name| declared.get(&name.0).copied(),
            vec![
                mk("read_a", "1"),
                mk("read_b", "2"),
                mk("exclusive", "3"),
                mk("parallel", "4"),
                mk("read_a", "5"),
            ],
        );
        assert_eq!(batches.len(), 3, "three batches: [r,r], [excl], [p,r]");
        assert_eq!(batches[0].len(), 2);
        assert_eq!(batches[1].len(), 1);
        assert_eq!(batches[1][0].name.0, "exclusive");
        assert_eq!(batches[2].len(), 2);
    }

    #[test]
    fn batch_tool_calls_treats_unknown_tools_as_exclusive() {
        use halter_protocol::ToolCallId;

        let mk = |name: &str, id: &str| ToolCall {
            id: ToolCallId::from(id),
            name: ToolName::from(name),
            arguments: serde_json::Value::Null,
        };
        let batches = super::batch_tool_calls_by_concurrency(
            |_| None,
            vec![mk("mystery_a", "1"), mk("mystery_b", "2")],
        );
        assert_eq!(batches.len(), 2, "unknown tools must be exclusive");
    }

    #[test]
    fn probe_git_returns_none_outside_working_tree() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let (branch, dirty) = super::probe_git_blocking(tmp.path());
        assert_eq!(branch, None);
        assert_eq!(dirty, None);
    }

    fn init_test_repo(root: &std::path::Path) -> impl Fn(&[&str]) + '_ {
        let git = move |args: &[&str]| {
            let status = std::process::Command::new("git")
                .args(args)
                .current_dir(root)
                .output()
                .expect("git command");
            assert!(status.status.success(), "git {:?} failed", args);
        };
        git(&["init", "--initial-branch=trunk"]);
        git(&["config", "user.email", "test@example.com"]);
        git(&["config", "user.name", "Test User"]);
        std::fs::write(root.join("seed.txt"), b"initial").expect("write seed");
        git(&["add", "seed.txt"]);
        git(&["commit", "-m", "seed"]);
        git
    }

    #[test]
    fn probe_git_reports_branch_and_dirty_flag() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        let _git = init_test_repo(root);

        let (branch, dirty) = super::probe_git_blocking(root);
        assert_eq!(branch.as_deref(), Some("trunk"));
        assert_eq!(dirty, Some(false));

        std::fs::write(root.join("dirty.txt"), b"unstaged").expect("write dirty");
        let (branch, dirty) = super::probe_git_blocking(root);
        assert_eq!(branch.as_deref(), Some("trunk"));
        assert_eq!(dirty, Some(true));
    }

    /// The async wrapper must agree with the blocking core (it only moves the
    /// subprocess work off the executor).
    #[tokio::test]
    async fn probe_git_async_wrapper_matches_blocking_probe() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        let _git = init_test_repo(root);

        assert_eq!(
            super::probe_git(root.to_path_buf()).await,
            super::probe_git_blocking(root)
        );
        let outside = tempfile::tempdir().expect("tempdir");
        assert_eq!(
            super::probe_git(outside.path().to_path_buf()).await,
            (None, None)
        );
    }

    /// Hostile repo config must not execute commands during the probe:
    /// `core.fsmonitor` runs an arbitrary command on `git status` unless
    /// neutralized (see `hardened_git_command`).
    #[test]
    fn probe_git_neutralizes_command_executing_repo_config() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let root = tmp.path();
        let git = init_test_repo(root);
        let marker = root.join("fsmonitor-ran");
        git(&[
            "config",
            "core.fsmonitor",
            &format!("touch {}", marker.display()),
        ]);

        let (branch, dirty) = super::probe_git_blocking(root);

        assert_eq!(branch.as_deref(), Some("trunk"), "probe must still work");
        assert!(dirty.is_some(), "probe must still report dirtiness");
        assert!(
            !marker.exists(),
            "repo-config fsmonitor command was executed by the probe"
        );
    }

    /// A checkpoint that lags the event-log head must come out of
    /// `hydrate_stored_session` with the tail folded in; an up-to-date
    /// checkpoint must pass through untouched.
    #[tokio::test]
    async fn hydrate_folds_event_log_tail_onto_checkpoint() {
        use halter_protocol::{Delivery, Message, PendingEvent, UserMessage};

        let store = halter_session::InMemorySessionStore::default();
        let session_id = SessionId::from("hydrates");
        let snapshot = Arc::new(ResourceSnapshot::empty());
        let blueprint = SessionBlueprint {
            session_id: session_id.clone(),
            parent_session_id: None,
            default_model: ModelId::from("default"),
            subagent_model: ModelId::from("subagent"),
            subagent_event_forwarding: halter_protocol::SubagentEventForwarding::Off,
            snapshot_revision: snapshot.revision.clone(),
            working_dir: std::path::PathBuf::from("."),
            system_prompt_seed: Vec::new(),
            max_turns: None,
            subagent_depth: 0,
        };
        store
            .create_session(halter_session::StoredSession::new(
                blueprint,
                SessionState::default(),
                snapshot,
            ))
            .await
            .expect("create session");

        // Event-only commit: the head advances past the state checkpoint.
        store
            .commit(
                &session_id,
                None,
                Some(0),
                None,
                vec![PendingEvent::new(
                    session_id.clone(),
                    Delivery::Lossless,
                    SessionEventPayload::MessageItem {
                        message: Message::User(UserMessage::text("tail message")),
                    },
                )],
            )
            .await
            .expect("commit event without state");

        let mut stored = store
            .load_session(&session_id)
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(stored.state_sequence, 0);
        assert_eq!(stored.head_sequence, 1);
        assert!(stored.state.messages.is_empty());

        super::hydrate_stored_session(&store, &mut stored)
            .await
            .expect("hydrate");
        assert_eq!(stored.state.messages.len(), 1);
        assert_eq!(stored.state_sequence, 1);

        // Already-hydrated state is a no-op.
        let before = stored.state.clone();
        super::hydrate_stored_session(&store, &mut stored)
            .await
            .expect("hydrate again");
        assert_eq!(stored.state, before);

        // A commit landing between the load and the tail read is not part of
        // what was loaded; the writer's own commit will conflict on it.
        let mut stale = store
            .load_session(&session_id)
            .await
            .expect("load")
            .expect("exists");
        store
            .commit(
                &session_id,
                None,
                Some(1),
                None,
                vec![PendingEvent::new(
                    session_id.clone(),
                    Delivery::Lossless,
                    SessionEventPayload::MessageItem {
                        message: Message::User(UserMessage::text("concurrent")),
                    },
                )],
            )
            .await
            .expect("concurrent commit");
        super::hydrate_stored_session(&store, &mut stale)
            .await
            .expect("hydrate as of the loaded head");
        assert_eq!(stale.state.messages.len(), 1);
        assert_eq!(stale.state_sequence, 1);
    }

    #[test]
    fn replay_tail_validation_accepts_only_complete_gap_free_session_history() {
        use halter_protocol::{Delivery, PendingEvent};

        fn stored_session(state_sequence: u64, head_sequence: u64) -> StoredSession {
            let session_id = SessionId::from("validated-session");
            let snapshot = Arc::new(ResourceSnapshot::empty());
            let mut stored = StoredSession::new(
                SessionBlueprint {
                    session_id,
                    parent_session_id: None,
                    default_model: ModelId::from("default"),
                    subagent_model: ModelId::from("subagent"),
                    subagent_event_forwarding: halter_protocol::SubagentEventForwarding::Off,
                    snapshot_revision: snapshot.revision.clone(),
                    working_dir: std::path::PathBuf::from("."),
                    system_prompt_seed: Vec::new(),
                    max_turns: None,
                    subagent_depth: 0,
                },
                SessionState::default(),
                snapshot,
            );
            stored.state_sequence = state_sequence;
            stored.head_sequence = head_sequence;
            stored
        }

        fn event(session_id: &str, sequence: u64) -> SessionEvent {
            PendingEvent::new(
                SessionId::from(session_id),
                Delivery::Lossless,
                SessionEventPayload::Warning {
                    message: format!("event-{sequence}"),
                },
            )
            .into_committed(sequence)
        }

        struct Case {
            name: &'static str,
            state_sequence: u64,
            head_sequence: u64,
            tail: Vec<SessionEvent>,
            expected_error: Option<&'static str>,
        }

        let cases = [
            Case {
                name: "complete tail",
                state_sequence: 1,
                head_sequence: 3,
                tail: vec![event("validated-session", 2), event("validated-session", 3)],
                expected_error: None,
            },
            Case {
                name: "empty incomplete tail",
                state_sequence: 1,
                head_sequence: 2,
                tail: Vec::new(),
                expected_error: Some("ended at sequence 1, expected head 2"),
            },
            Case {
                name: "gap",
                state_sequence: 1,
                head_sequence: 3,
                tail: vec![event("validated-session", 3)],
                expected_error: Some("expected replay sequence 2, found 3"),
            },
            Case {
                name: "duplicate or out of order",
                state_sequence: 1,
                head_sequence: 2,
                tail: vec![event("validated-session", 1)],
                expected_error: Some("expected replay sequence 2, found 1"),
            },
            Case {
                name: "past advertised head",
                state_sequence: 1,
                head_sequence: 2,
                tail: vec![event("validated-session", 2), event("validated-session", 3)],
                expected_error: Some("ended at sequence 3, expected head 2"),
            },
            Case {
                name: "foreign session",
                state_sequence: 1,
                head_sequence: 2,
                tail: vec![event("other-session", 2)],
                expected_error: Some("event for session 'other-session'"),
            },
            Case {
                name: "sequence overflow",
                state_sequence: u64::MAX,
                head_sequence: u64::MAX,
                tail: vec![event("validated-session", u64::MAX)],
                expected_error: Some("event sequence overflow after 18446744073709551615"),
            },
        ];

        for case in cases {
            let stored = stored_session(case.state_sequence, case.head_sequence);
            let result = super::validate_replay_tail(&stored, &case.tail);
            match case.expected_error {
                None => assert!(result.is_ok(), "{}: {result:?}", case.name),
                Some(expected) => {
                    let error = result.expect_err(case.name);
                    assert!(
                        error.to_string().contains(expected),
                        "{}: expected {expected:?}, got {error:#}",
                        case.name
                    );
                }
            }
        }
    }

    #[tokio::test]
    async fn hydrate_rejects_checkpoint_ahead_of_log_head() {
        let store = halter_session::InMemorySessionStore::default();
        let mut stored = {
            let session_id = SessionId::from("checkpoint-ahead");
            let snapshot = Arc::new(ResourceSnapshot::empty());
            StoredSession::new(
                SessionBlueprint {
                    session_id,
                    parent_session_id: None,
                    default_model: ModelId::from("default"),
                    subagent_model: ModelId::from("subagent"),
                    subagent_event_forwarding: halter_protocol::SubagentEventForwarding::Off,
                    snapshot_revision: snapshot.revision.clone(),
                    working_dir: std::path::PathBuf::from("."),
                    system_prompt_seed: Vec::new(),
                    max_turns: None,
                    subagent_depth: 0,
                },
                SessionState::default(),
                snapshot,
            )
        };
        stored.state_sequence = 2;
        stored.head_sequence = 1;

        let error = super::hydrate_stored_session(&store, &mut stored)
            .await
            .expect_err("checkpoint ahead of the log must fail");

        assert!(
            error
                .to_string()
                .contains("checkpoint sequence 2 is ahead of event-log head 1"),
            "unexpected error: {error:#}"
        );
        assert_eq!(stored.state_sequence, 2, "failed hydration must not mutate");
    }

    /// Resume must append a `SessionResumed` event alongside the latch
    /// checkpoint so the mutation is visible to head-sequence concurrency
    /// control and to log consumers.
    #[tokio::test]
    async fn resume_appends_session_resumed_event_with_checkpoint() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        let session_id = session.session_id().clone();

        runtime
            .resume(&session_id)
            .await
            .expect("resume")
            .expect("session exists");

        let replayed = services.sessions.replay(&session_id).await.expect("replay");
        assert!(
            matches!(
                replayed.last().map(|event| &event.payload),
                Some(SessionEventPayload::SessionResumed)
            ),
            "last event must be SessionResumed: {replayed:?}"
        );

        let stored = services
            .sessions
            .load_session(&session_id)
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(
            stored.state.pending_session_start_source,
            Some(halter_protocol::HookSessionStartSource::Resume)
        );
        assert_eq!(stored.state_sequence, stored.head_sequence);

        let missing = runtime
            .resume(&SessionId::from("no-such-session"))
            .await
            .expect("resume missing session");
        assert!(missing.is_none());
    }

    /// The log/checkpoint invariant end-to-end: after real turns through the
    /// runtime, folding the committed event log over a default state must
    /// agree with the persisted checkpoint on every fold-covered field.
    #[tokio::test]
    async fn turn_commits_keep_fold_and_checkpoint_in_agreement() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        for prompt in ["hello", "and again"] {
            session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
        }

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        let replayed = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let folded = halter_protocol::fold::fold_events(SessionState::default(), &replayed);

        assert!(
            !stored.state.messages.is_empty(),
            "turns must have produced messages"
        );
        assert!(
            halter_protocol::fold::covered_state_matches(&folded, &stored.state),
            "folded log diverged from checkpoint\nfolded: {folded:?}\ncheckpoint: {:?}",
            stored.state
        );
        assert_eq!(stored.state_sequence, stored.head_sequence);
    }

    mod test_support {
        use std::path::Path;
        use std::sync::Arc;

        use halter_hooks::{HookRegistrySource, Hooks, HooksFile};
        use halter_protocol::{
            ApiKind, ModelId, ModelRole, PluginId, ProviderKind, ProviderName, ResolvedModel,
            ResourceSnapshot, SubagentEventForwarding,
        };
        use halter_providers::Provider;
        use halter_tools::{DefaultToolPolicy, PolicySettings};

        use super::{
            CompactionStrategy, ContextSettings, ModelRegistry, RuntimeServices, SessionExecutor,
            SessionInit, SessionRuntime,
        };

        pub(super) fn configured_services(
            provider: Arc<dyn Provider>,
            working_dir: &Path,
        ) -> Arc<RuntimeServices> {
            configured_services_with_runtime(
                provider,
                working_dir,
                SubagentEventForwarding::Off,
                100_000,
            )
        }

        pub(super) fn configured_services_with_runtime(
            provider: Arc<dyn Provider>,
            working_dir: &Path,
            subagent_event_forwarding: SubagentEventForwarding,
            subagent_event_forwarding_cap: u64,
        ) -> Arc<RuntimeServices> {
            configured_services_with_runtime_and_trace(
                provider,
                working_dir,
                subagent_event_forwarding,
                subagent_event_forwarding_cap,
                None,
            )
        }

        pub(super) fn configured_services_with_runtime_and_trace(
            provider: Arc<dyn Provider>,
            working_dir: &Path,
            subagent_event_forwarding: SubagentEventForwarding,
            subagent_event_forwarding_cap: u64,
            trace_recorder: Option<Arc<crate::TraceRecorder>>,
        ) -> Arc<RuntimeServices> {
            let mut services = RuntimeServices::default();
            let mut models = ModelRegistry::new();
            models.set_default_model(ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("default"),
                provider: ProviderName::from("fake"),
                provider_kind: ProviderKind::Fake,
                api_kind: ApiKind::Fake,
                model: "halter/fake".to_owned(),
                max_input_tokens: Some(32_000),
                max_output_tokens: Some(4_096),
                reasoning: None,
                tokens_per_minute: None,
            });
            models.set_subagent_model(ResolvedModel {
                role: ModelRole::subagent(),
                id: ModelId::from("subagent"),
                provider: ProviderName::from("fake"),
                provider_kind: ProviderKind::Fake,
                api_kind: ApiKind::Fake,
                model: "halter/fake".to_owned(),
                max_input_tokens: Some(32_000),
                max_output_tokens: Some(4_096),
                reasoning: None,
                tokens_per_minute: None,
            });
            models.set_small_model(ResolvedModel {
                role: ModelRole::small(),
                id: ModelId::from("small"),
                provider: ProviderName::from("fake"),
                provider_kind: ProviderKind::Fake,
                api_kind: ApiKind::Fake,
                model: "halter/fake-small".to_owned(),
                max_input_tokens: Some(32_000),
                max_output_tokens: Some(4_096),
                reasoning: None,
                tokens_per_minute: None,
            });
            models.register_provider(ProviderName::from("fake"), provider);
            services.models = Arc::new(models);
            services.policy = Arc::new(DefaultToolPolicy::new(PolicySettings {
                allowed_write_roots: vec![working_dir.to_path_buf()],
                allowed_shell_commands: vec!["sleep *".to_owned()],
                ..PolicySettings::default()
            }));
            services.subagent_event_forwarding = subagent_event_forwarding;
            services.subagent_event_forwarding_cap = subagent_event_forwarding_cap;
            services.trace_recorder = trace_recorder;
            Arc::new(services)
        }

        /// Install trigger settings on unique services.
        pub(super) fn install_context_settings(
            services: &mut Arc<RuntimeServices>,
            settings: ContextSettings,
        ) {
            Arc::get_mut(services).expect("unique services").context = settings;
        }

        /// Install a compaction strategy on unique services.
        pub(super) fn install_compaction(
            services: &mut Arc<RuntimeServices>,
            strategy: Arc<dyn CompactionStrategy>,
        ) {
            Arc::get_mut(services).expect("unique services").compaction = strategy;
        }

        pub(super) async fn new_session(
            runtime: &SessionRuntime,
            working_dir: &Path,
        ) -> SessionExecutor {
            runtime
                .new_session(SessionInit {
                    working_dir: working_dir.to_path_buf(),
                    ..SessionInit::default()
                })
                .await
                .expect("session")
        }

        pub(super) fn install_file_hooks(
            services: &Arc<RuntimeServices>,
            working_dir: &Path,
            hooks_file: HooksFile,
        ) {
            services.resources.replace(
                ResourceSnapshot::empty(),
                Arc::new(Hooks::from_sources(vec![HookRegistrySource {
                    plugin_id: PluginId::from("test-plugin"),
                    plugin_root: working_dir.to_path_buf(),
                    source_path: working_dir.join("hooks/hooks.json"),
                    allowed_http_hosts: Vec::new(),
                    allowed_env_vars: Vec::new(),
                    file: hooks_file,
                }])),
                Vec::new(),
            );
        }

        pub(super) fn empty_hooks() -> Arc<Hooks> {
            Arc::new(Hooks::default())
        }

        pub(super) fn resolved_test_model(id: &str, provider: &str, model: &str) -> ResolvedModel {
            ResolvedModel {
                role: if id == "subagent" {
                    ModelRole::subagent()
                } else {
                    ModelRole::default()
                },
                id: ModelId::from(id),
                provider: ProviderName::from(provider),
                provider_kind: ProviderKind::Fake,
                api_kind: ApiKind::Fake,
                model: model.to_owned(),
                max_input_tokens: Some(32_000),
                max_output_tokens: Some(4_096),
                reasoning: None,
                tokens_per_minute: None,
            }
        }
    }

    #[tokio::test]
    async fn fake_provider_turn_produces_canonical_events() {
        let mut services = RuntimeServices::default();
        let mut models = ModelRegistry::new();
        models.set_default_model(ResolvedModel {
            role: ModelRole::default(),
            id: ModelId::from("default"),
            provider: ProviderName::from("fake"),
            provider_kind: ProviderKind::Fake,
            api_kind: ApiKind::Fake,
            model: "halter/fake".to_owned(),
            max_input_tokens: Some(32_000),
            max_output_tokens: Some(4_096),
            reasoning: None,
            tokens_per_minute: None,
        });
        models.set_subagent_model(ResolvedModel {
            role: ModelRole::subagent(),
            id: ModelId::from("subagent"),
            provider: ProviderName::from("fake"),
            provider_kind: ProviderKind::Fake,
            api_kind: ApiKind::Fake,
            model: "halter/fake".to_owned(),
            max_input_tokens: Some(32_000),
            max_output_tokens: Some(4_096),
            reasoning: None,
            tokens_per_minute: None,
        });
        models.register_provider(
            ProviderName::from("fake"),
            Arc::new(FakeProvider::default()),
        );
        services.models = Arc::new(models);

        let runtime = SessionRuntime::new(Arc::new(services));
        let session = runtime
            .new_session(SessionInit::default())
            .await
            .expect("session");
        let events = session
            .submit_turn(Turn::user("hello runtime"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
    }

    #[tokio::test]
    async fn submit_turn_executes_tool_calls_until_completion() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(temp.path().join("note.txt").exists());
        assert!(events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::ToolExecutionStarted { .. }
        )));
        assert!(events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::ToolExecutionCompleted { .. }
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Assistant(assistant),
            } if assistant.parts.iter().any(|part| matches!(
                part,
                AssistantPart::Text { text } if text.contains("tool completed")
            ))
        )));
    }

    #[tokio::test]
    async fn submit_turn_dedupes_duplicate_tool_call_ids() {
        let temp = tempfile::tempdir().expect("tempdir");
        let executions = Arc::new(Mutex::new(0usize));
        let services = configured_services(Arc::new(DuplicateToolCallProvider), temp.path());
        services
            .tools
            .register(Arc::new(CountingTool::new(executions.clone())));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("dedupe tool calls"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert_eq!(*executions.lock().expect("executions"), 1);
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Assistant(assistant),
            } if assistant.parts.iter().filter(|part| matches!(part, AssistantPart::ToolCall(_))).count() == 1
        )));
    }

    #[tokio::test]
    async fn pre_tool_use_hook_can_block_tool_execution() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let (hooks_file, warnings) = HooksFile::from_json_bytes(
            br#"{
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "write",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "echo blocked by hook >&2; exit 2"
                                }
                            ]
                        }
                    ]
                }
            }"#,
        )
        .expect("parse hooks");
        assert!(warnings.is_empty());
        install_file_hooks(&services, temp.path(), hooks_file);

        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(!temp.path().join("note.txt").exists());
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::HookStarted { .. }))
        );
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::HookCompleted { run } if run.status == HookRunStatus::Blocked
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Tool(tool),
            } if tool
                .error
                .as_ref()
                .is_some_and(|error| error.message.contains("blocked by hook"))
        )));

        // C4 / AC2.6: a turn that the pre-tool hook blocks must not leak the
        // (uninvoked) call into the persisted `pending_tool_calls` map.
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session present");
        assert!(
            stored.state.pending_tool_calls.is_empty(),
            "blocked-tool path left pending_tool_calls populated: {} entries",
            stored.state.pending_tool_calls.len()
        );
    }

    #[tokio::test]
    async fn ac2_1_dropping_a_clone_does_not_evict_hooks_from_the_original_handle() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        let session_id = session.session_id().clone();

        // Setup: the SessionExecutor's hooks are registered in the runtime store.
        {
            let store = services
                .session_hook_store
                .lock()
                .expect("session hook store lock");
            assert!(
                store.contains_key(&session_id),
                "session hooks should be registered after new_session"
            );
        }

        // Before Phase 3, `SessionExecutor: Clone + Drop` evicted the hook entry
        // every time any clone was dropped (even an internal clone moved into
        // the spawned turn loop). The pinned PR re-introduces the footgun if
        // this assertion ever flips back to "absent".
        let cloned = session.clone();
        drop(cloned);

        {
            let store = services
                .session_hook_store
                .lock()
                .expect("session hook store lock");
            assert!(
                store.contains_key(&session_id),
                "dropping a clone evicted hooks; the original handle must keep them alive"
            );
        }

        drop(session);

        {
            let store = services
                .session_hook_store
                .lock()
                .expect("session hook store lock");
            assert!(
                !store.contains_key(&session_id),
                "session hooks should be evicted once the last handle is dropped"
            );
        }
    }

    /// Regression (H1): subagent hook dispatch constructs *independent*
    /// handles (not clones) for the still-live parent session and drops them
    /// after each dispatch. Eviction must be session-scoped: dropping such a
    /// handle must preserve the store entry — and the accumulated hook state
    /// it carries — while any other handle for the session is alive; only
    /// the last drop evicts.
    #[tokio::test]
    async fn dropping_separately_constructed_handle_preserves_session_hook_state() {
        let services = Arc::new(RuntimeServices::default());
        let session_id = halter_protocol::SessionId::from("shared-hooks");

        let primary =
            SessionExecutor::new(services.clone(), session_id.clone()).expect("primary handle");

        {
            let temporary = SessionExecutor::new(services.clone(), session_id.clone())
                .expect("temporary handle");
            // Independent handles share one hooks instance (the state carrier).
            assert!(Arc::ptr_eq(
                temporary.session_hooks(),
                primary.session_hooks()
            ));
        } // temporary dropped here

        {
            let store = services
                .session_hook_store
                .lock()
                .expect("session hook store lock");
            let entry = store.get(&session_id).expect("session hook entry present");
            // Entry survived the temporary's drop, and it is still the
            // primary handle's instance — accumulated hook state preserved.
            assert!(
                Arc::ptr_eq(&entry.hooks, primary.session_hooks()),
                "temporary handle drop replaced or evicted the live session's hooks"
            );
        }

        drop(primary);

        let store = services
            .session_hook_store
            .lock()
            .expect("session hook store lock");
        assert!(
            !store.contains_key(&session_id),
            "last handle drop must evict the session hook entry"
        );
    }

    /// Regression (H7): `commit_and_publish` used to call `load_session` on
    /// every commit just to discover forwarding ancestors, deserializing the
    /// full transcript multiple times per turn. With forwarding off (the
    /// default) the commit path must do no session-store reads at all.
    #[tokio::test]
    async fn commit_hot_path_does_not_reload_session_when_forwarding_off() {
        struct CountingStore {
            inner: halter_session::InMemorySessionStore,
            loads: Arc<Mutex<usize>>,
        }

        #[async_trait]
        impl halter_session::SessionStore for CountingStore {
            async fn create_session(
                &self,
                session: halter_session::StoredSession,
            ) -> anyhow::Result<()> {
                self.inner.create_session(session).await
            }

            async fn load_session(
                &self,
                session_id: &halter_protocol::SessionId,
            ) -> anyhow::Result<Option<halter_session::StoredSession>> {
                *self.loads.lock().expect("loads") += 1;
                self.inner.load_session(session_id).await
            }

            async fn commit(
                &self,
                session_id: &halter_protocol::SessionId,
                snapshot: Option<Arc<ResourceSnapshot>>,
                expected_head_sequence: Option<u64>,
                state: Option<halter_protocol::SessionState>,
                events: Vec<halter_protocol::PendingEvent>,
            ) -> anyhow::Result<Vec<SessionEvent>> {
                self.inner
                    .commit(session_id, snapshot, expected_head_sequence, state, events)
                    .await
            }

            async fn replay(
                &self,
                session_id: &halter_protocol::SessionId,
            ) -> anyhow::Result<Vec<SessionEvent>> {
                self.inner.replay(session_id).await
            }

            async fn list_sessions(&self) -> anyhow::Result<Vec<SessionBlueprint>> {
                self.inner.list_sessions().await
            }
        }

        let temp = tempfile::tempdir().expect("tempdir");
        let loads = Arc::new(Mutex::new(0usize));
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        Arc::get_mut(&mut services)
            .expect("unique services")
            .sessions = Arc::new(CountingStore {
            inner: halter_session::InMemorySessionStore::default(),
            loads: loads.clone(),
        });

        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        assert_eq!(
            *loads.lock().expect("loads"),
            0,
            "session creation must not load the session"
        );

        let events = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. })),
            "turn should complete"
        );

        // The turn performs several commits (turn start, user-message flush,
        // final commit); only `submit_turn`'s single upfront read may load.
        assert_eq!(
            *loads.lock().expect("loads"),
            1,
            "commit hot path reloaded the session"
        );
    }

    #[tokio::test]
    async fn sdk_callback_hook_can_block_tool_execution() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);

        let mut registered = RegisteredHooks::default();
        registered.register(
            PluginId::from("internal"),
            RegisteredHookPriority::AfterPlugins,
            Hook::callback(HookEventName::PreToolUse, |input| async move {
                if input.tool_name() == Some("write") {
                    HookResponse::block("blocked by callback hook")
                } else {
                    HookResponse::passthrough()
                }
            }),
        );
        Arc::get_mut(&mut services)
            .expect("unique services")
            .registered_hooks = Arc::new(registered);

        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(!temp.path().join("note.txt").exists());
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::HookCompleted { run }
                if run.status == HookRunStatus::Blocked
                    && run.handler_type == HookHandlerType::Callback
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Tool(tool),
            } if tool
                .error
                .as_ref()
                .is_some_and(|error| error.message.contains("blocked by callback hook"))
        )));
    }

    #[tokio::test]
    async fn prompt_hook_uses_small_model_and_blocks_turn() {
        let temp = tempfile::tempdir().expect("tempdir");
        let requests = Arc::new(Mutex::new(Vec::<ProviderRequest>::new()));
        let mut services = RuntimeServices::default();
        let mut models = ModelRegistry::new();
        models.set_default_model(resolved_test_model("default", "fake", "default/model"));
        models.set_small_model(ResolvedModel {
            role: ModelRole::small(),
            id: ModelId::from("small"),
            provider: ProviderName::from("fake"),
            provider_kind: ProviderKind::Fake,
            api_kind: ApiKind::Fake,
            model: "small/model".to_owned(),
            max_input_tokens: Some(32_000),
            max_output_tokens: Some(4_096),
            reasoning: None,
            tokens_per_minute: None,
        });
        models.set_subagent_model(resolved_test_model("subagent", "fake", "subagent/model"));
        models.register_provider(
            ProviderName::from("fake"),
            Arc::new(JsonHookProvider::new(requests.clone())),
        );
        services.models = Arc::new(models);
        services.policy = Arc::new(DefaultToolPolicy::new(PolicySettings {
            allowed_write_roots: vec![temp.path().to_path_buf()],
            ..PolicySettings::default()
        }));

        let (hooks_file, warnings) = HooksFile::from_json_bytes(
            br#"{
                "hooks": {
                    "UserPromptSubmit": [
                        {
                            "hooks": [
                                {
                                    "type": "prompt",
                                    "prompt": "HOOK_PROMPT $ARGUMENTS"
                                }
                            ]
                        }
                    ]
                }
            }"#,
        )
        .expect("parse hooks");
        assert!(warnings.is_empty());
        let services = Arc::new(services);
        install_file_hooks(&services, temp.path(), hooks_file);

        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("blocked prompt"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let requests = requests.lock().expect("requests");
        assert_eq!(requests.len(), 1);
        assert_eq!(requests[0].model.id, ModelId::from("small"));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::HookCompleted { run } if run.status == HookRunStatus::Blocked
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::System(system),
            } if system.text.contains("blocked by prompt hook")
        )));
    }

    #[tokio::test]
    async fn sdk_function_hooks_keep_state_per_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let mut registered = RegisteredHooks::default();
        registered.register(
            PluginId::from("internal"),
            RegisteredHookPriority::AfterPlugins,
            Hook::function(HookEventName::UserPromptSubmit, || {
                let seen = Arc::new(Mutex::new(0usize));
                move |_input| {
                    let seen = seen.clone();
                    async move {
                        let mut seen = seen.lock().expect("seen");
                        *seen += 1;
                        HookResponse::passthrough()
                            .with_system_message(format!("function count {}", *seen))
                    }
                }
            }),
        );
        Arc::get_mut(&mut services)
            .expect("unique services")
            .registered_hooks = Arc::new(registered);

        let runtime = SessionRuntime::new(services.clone());
        let session_a = new_session(&runtime, temp.path()).await;
        let session_b = new_session(&runtime, temp.path()).await;

        let events_a1 = session_a
            .submit_turn(Turn::user("first"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        let events_a2 = session_a
            .submit_turn(Turn::user("second"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        let events_b1 = session_b
            .submit_turn(Turn::user("third"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events_a1.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::HookCompleted { run }
                if run.handler_type == HookHandlerType::Function
        )));
        assert!(events_a1.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::System(system),
            } if system.text.contains("function count 1")
        )));
        assert!(events_a2.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::System(system),
            } if system.text.contains("function count 2")
        )));
        assert!(events_b1.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::System(system),
            } if system.text.contains("function count 1")
        )));
    }

    #[tokio::test]
    async fn hook_warnings_emit_warning_events_on_next_turn() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        services.resources.replace(
            ResourceSnapshot::empty(),
            empty_hooks(),
            vec![halter_protocol::HookWarning {
                category: "test".to_owned(),
                message: "hook warning".to_owned(),
                ..halter_protocol::HookWarning::default()
            }],
        );
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::Warning { message } if message.contains("hook warning")
        )));
    }

    #[tokio::test]
    async fn hook_events_delivered_after_turn_commits() {
        // Post-H6 single commit-then-publish: HookStarted/HookCompleted
        // arrive at turn commit, not intra-turn. This test only asserts they
        // are present in the post-commit stream.
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = RuntimeServices::default();
        let mut hooks = RegisteredHooks::default();
        hooks.register(
            PluginId::from("test-plugin"),
            RegisteredHookPriority::AfterPlugins,
            Hook::callback(HookEventName::UserPromptSubmit, move |_input| async move {
                HookResponse::passthrough()
            }),
        );
        services.registered_hooks = Arc::new(hooks);
        let mut models = ModelRegistry::new();
        models.set_default_model(resolved_test_model("default", "fake", "default/model"));
        models.set_subagent_model(resolved_test_model("subagent", "fake", "subagent/model"));
        models.register_provider(
            ProviderName::from("fake"),
            Arc::new(FakeProvider::default()),
        );
        services.models = Arc::new(models);
        services.policy = Arc::new(DefaultToolPolicy::new(PolicySettings {
            allowed_write_roots: vec![temp.path().to_path_buf()],
            ..PolicySettings::default()
        }));

        let runtime = SessionRuntime::new(Arc::new(services));
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::HookStarted { .. }))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::HookCompleted { .. }))
        );
    }

    #[tokio::test]
    async fn notify_runs_notification_hooks() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let (hooks_file, warnings) = HooksFile::from_json_bytes(
            br#"{
                "hooks": {
                    "Notification": [
                        {
                            "matcher": "policy",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "printf '{\"systemMessage\":\"notification seen\"}'"
                                }
                            ]
                        }
                    ]
                }
            }"#,
        )
        .expect("parse hooks");
        assert!(warnings.is_empty());
        install_file_hooks(&services, temp.path(), hooks_file);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        session
            .notify("policy", "denied")
            .await
            .expect("notify succeeds");

        let replay = session.replay().await.expect("replay");
        assert!(replay.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::HookCompleted { run } if run.event_name == "Notification"
        )));
    }

    #[tokio::test]
    async fn compact_summarizes_older_messages_and_sets_session_start_latch() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let mut stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        stored.state.messages = (0..12)
            .map(|index| Message::User(halter_protocol::UserMessage::text(format!("msg {index}"))))
            .collect();
        let _ = services
            .sessions
            .commit(
                session.session_id(),
                None,
                None,
                Some(stored.state),
                Vec::new(),
            )
            .await
            .expect("commit state");

        session
            .compact("manual", Some("Focus on decisions"))
            .await
            .expect("compact succeeds");

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load compacted session")
            .expect("session exists");
        // The default strategy asks the model for a checkpoint; the fake
        // provider echoes the request, custom instructions included.
        assert!(stored.state.compacted_prefix.is_empty());
        assert_eq!(stored.state.messages.len(), 1);
        assert!(matches!(
            &stored.state.messages[0],
            Message::User(user) if user.plain_text().starts_with(crate::CHECKPOINT_PREFIX)
                && user.plain_text().contains("Focus on decisions")
        ));
        assert_eq!(
            stored.state.pending_session_start_source,
            Some(HookSessionStartSource::Compact)
        );

        let replay = session.replay().await.expect("replay");
        assert!(
            replay
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::ContextCompacted { .. }))
        );
    }

    /// Trigger A: the prompt alone is one token under the threshold and the
    /// reply crosses it, so the one compaction comes after the response.
    /// Before the no-progress guard this test leaned on the first boundary
    /// being due too and compacting twice.
    #[tokio::test]
    async fn submit_turn_compacts_immediately_after_response_when_threshold_is_reached() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let prompt = "x".repeat(150);
        let prompt_tokens = halter_protocol::estimate_message_tokens(&Message::User(
            halter_protocol::UserMessage::text(prompt.clone()),
        ));
        let compaction_threshold = default_request_base_tokens(&services) + prompt_tokens + 1;
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold,
                max_tokens: None,
            },
        );
        let runtime = SessionRuntime::new(services.clone());

        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user(prompt))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        let position = |pick: fn(&SessionEventPayload) -> bool| {
            events.iter().position(|event| pick(&event.payload))
        };
        let reply = position(|payload| {
            matches!(
                payload,
                SessionEventPayload::MessageItem {
                    message: Message::Assistant(_)
                }
            )
        });
        let compacted = position(|payload| {
            matches!(
                payload,
                SessionEventPayload::ContextCompacted {
                    effects: Some(_),
                    ..
                }
            )
        });
        assert!(
            reply.is_some() && compacted > reply,
            "{reply:?} {compacted:?}"
        );

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(stored.state.compacted_prefix.is_empty());
        assert_eq!(stored.state.messages.len(), 1);
        assert!(matches!(
            &stored.state.messages[0],
            Message::User(user) if user.plain_text().starts_with(crate::CHECKPOINT_PREFIX)
        ));
    }

    /// Trigger B: the tool result pushes the ledger past the threshold, and
    /// the compaction runs at the next boundary — after the whole tool batch
    /// has landed and before the following provider call — so the tool call
    /// is never separated from its result.
    #[tokio::test]
    async fn tool_results_past_the_threshold_compact_at_the_next_boundary() {
        const USER_PROMPT: &str = "write a note";

        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(
            Arc::new(CompactingToolLoopProvider::new(
                halter_protocol::ProviderCompactionStrategy::Dedicated,
            )),
            temp.path(),
        );
        register_builtin_tools(&services.tools, &[]);
        // Keep the threshold just above this feature set's prompt/tool base:
        // the user prompt and provider anchor stay below it, while the tool
        // result pushes the ledger across it.
        let user_tokens = halter_protocol::estimate_message_tokens(&Message::User(
            halter_protocol::UserMessage::text(USER_PROMPT),
        ));
        let compaction_threshold = default_request_base_tokens(&services)
            .saturating_add(user_tokens)
            .saturating_add(1);
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold,
                max_tokens: None,
            },
        );
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));

        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user(USER_PROMPT))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let position = |predicate: &dyn Fn(&SessionEventPayload) -> bool| {
            events
                .iter()
                .position(|event| predicate(&event.payload))
                .expect("event present")
        };
        let tool_completed = position(&|payload| {
            matches!(payload, SessionEventPayload::ToolExecutionCompleted { .. })
        });
        let compacted =
            position(&|payload| matches!(payload, SessionEventPayload::ContextCompacted { .. }));
        let final_reply = position(&|payload| {
            matches!(
                payload,
                SessionEventPayload::MessageItem { message: Message::Assistant(assistant) }
                    if assistant.parts.iter().any(|part| matches!(
                        part,
                        AssistantPart::Text { text } if text.contains("tool completed")
                    ))
            )
        });
        assert!(
            tool_completed < compacted && compacted < final_reply,
            "expected tool result ({tool_completed}) < compaction ({compacted}) < final reply ({final_reply})"
        );

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(!stored.state.compacted_prefix.is_empty());
        assert!(stored.state.pending_tool_calls.is_empty());
        // Every tool result in the preserved window still has its call.
        for message in &stored.state.messages {
            if let Message::Tool(tool) = message {
                assert!(stored.state.messages.iter().any(|candidate| matches!(
                    candidate,
                    Message::Assistant(assistant) if assistant.parts.iter().any(|part| matches!(
                        part,
                        AssistantPart::ToolCall(call) if call.id == tool.call_id
                    ))
                )));
            }
        }
    }

    /// `PostCompact` claims a rewrite replaced the context, so it fires only
    /// after one; a strategy that knows up front it has nothing to do skips
    /// both hooks. Kills dropping the `compaction_needed` early return
    /// ("declines up front" sees `PreCompact`), firing `PostCompact` on
    /// `Ok(None)` again or not backing off after it ("declines after
    /// running" sees `PostCompact`, or a second `PreCompact` at the turn's
    /// next boundary), ignoring the
    /// block reason ("blocked" compacts), and skipping `PostCompact` after a
    /// rewrite ("rewrites" misses it). Like a manual rewrite, an automatic
    /// one re-arms the compact-sourced `SessionStart` hooks for the next
    /// turn: dropping that latch in `run_automatic_compaction` leaves
    /// "rewrites" without its second `SessionStart`, and setting it before
    /// the rewrite gives one to every other case.
    #[tokio::test]
    async fn automatic_compaction_fires_post_compact_only_after_a_rewrite() {
        // (case, strategy, PreCompact blocks, compaction hooks that fire, compacted)
        type Case = (
            &'static str,
            Arc<dyn CompactionStrategy>,
            bool,
            &'static [&'static str],
            bool,
        );
        let cases: [Case; 4] = [
            (
                "rewrites",
                Arc::new(WipingCompaction),
                false,
                &["PreCompact", "PostCompact"],
                true,
            ),
            (
                "declines up front",
                Arc::new(NoopCompaction),
                false,
                &[],
                false,
            ),
            (
                "declines after running",
                Arc::new(AbandonedCompaction),
                false,
                &["PreCompact"],
                false,
            ),
            // A block is policy, not a failed pass: it is asked again at the
            // turn's next due boundary rather than backed off.
            (
                "blocked by PreCompact",
                Arc::new(WipingCompaction),
                true,
                &["PreCompact", "PreCompact"],
                false,
            ),
        ];
        for (case, strategy, blocks, fired, compacted) in cases {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            install_context_settings(&mut services, tiny_context_settings(None));
            install_compaction(&mut services, strategy);
            let mut registered = RegisteredHooks::default();
            for event in [HookEventName::PreCompact, HookEventName::PostCompact] {
                registered.register(
                    PluginId::from("internal"),
                    RegisteredHookPriority::AfterPlugins,
                    Hook::callback(event, move |_input| async move {
                        if blocks && event == HookEventName::PreCompact {
                            HookResponse::block("not while the notes are open")
                        } else {
                            HookResponse::passthrough()
                        }
                    }),
                );
            }
            let sources = Arc::new(Mutex::new(Vec::new()));
            let seen = sources.clone();
            registered.register(
                PluginId::from("internal"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::SessionStart, move |input| {
                    seen.lock().expect("sources").push(input.matcher_value);
                    async move { HookResponse::passthrough() }
                }),
            );
            Arc::get_mut(&mut services)
                .expect("unique services")
                .registered_hooks = Arc::new(registered);
            let session = new_session(&SessionRuntime::new(services), temp.path()).await;

            let events = session
                .submit_turn(Turn::user("x".repeat(150)))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");

            let hooks = events
                .iter()
                .filter_map(|event| match &event.payload {
                    SessionEventPayload::HookCompleted { run }
                        if run.event_name.ends_with("Compact") =>
                    {
                        Some(run.event_name.as_str())
                    }
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(hooks, fired, "{case}");
            assert_eq!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::ContextCompacted { .. }
                )),
                compacted,
                "{case}"
            );
            assert_eq!(
                events.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::Warning { message }
                        if message.contains("blocked by a PreCompact hook")
                            && message.contains("not while the notes are open")
                )),
                blocks,
                "{case}"
            );
            assert!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                )),
                "{case}"
            );
            session
                .submit_turn(Turn::user("next"))
                .await
                .expect("submit second turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect second turn");
            // The second turn's own latch would fire at a third.
            let expected: &[&str] = if compacted {
                &["startup", "compact"]
            } else {
                &["startup"]
            };
            let sources = sources.lock().expect("sources").clone();
            assert_eq!(
                sources,
                expected
                    .iter()
                    .map(|s| Some((*s).to_owned()))
                    .collect::<Vec<_>>(),
                "{case}"
            );
        }
    }

    /// A rewrite that leaves the context still due backs off like a failed
    /// pass, with a warning, instead of paying for the same rewrite at every
    /// boundary of the turn; one that gets under the threshold does neither.
    /// Observed at the boundary: the number of rewrites in the turn. Kills
    /// dropping the no-progress guard in `context_boundary`, or only its
    /// `failed_compaction_at` assignment (either way "stands still" rewrites
    /// at all three boundaries), and warning on every rewrite ("gets
    /// under" warns).
    #[tokio::test]
    async fn automatic_rewrite_still_over_the_threshold_backs_off() {
        /// Rewrites the window into itself: a pass that frees nothing.
        struct StandstillCompaction;

        #[async_trait]
        impl crate::CompactionStrategy for StandstillCompaction {
            async fn compact(
                &self,
                ctx: crate::CompactionContext<'_>,
            ) -> anyhow::Result<Option<crate::CompactionEffects>> {
                Ok(Some(crate::CompactionEffects {
                    messages: ctx.state().messages.clone(),
                    compacted_context: halter_protocol::CompactedContext::default(),
                    result: halter_protocol::CompactionResult {
                        compacted_count: 0,
                        summary: "kept everything".to_owned(),
                    },
                    usage: Usage::default(),
                }))
            }
        }

        /// The tool loop without usage reports, so the ledger keeps its own
        /// estimate of the window instead of the scripted token counts.
        struct UnmeteredToolLoop;

        #[async_trait]
        impl Provider for UnmeteredToolLoop {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                let inner = ToolLoopProvider.stream(request, cancel).await?;
                Ok(inner
                    .filter(|event| {
                        std::future::ready(!matches!(event, Ok(StreamEvent::UsageUpdate { .. })))
                    })
                    .boxed())
            }
        }

        // A 2,000-character prompt puts the first boundary over a threshold
        // 100 tokens above the bare request; only a rewrite that drops it
        // gets back under.
        // (case, strategy, rewrites, warns)
        let cases: [(&str, Arc<dyn CompactionStrategy>, usize, bool); 2] = [
            ("stands still", Arc::new(StandstillCompaction), 1, true),
            ("gets under", Arc::new(WipingCompaction), 1, false),
        ];
        for (case, strategy, rewrites, warns) in cases {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut services = configured_services(Arc::new(UnmeteredToolLoop), temp.path());
            register_builtin_tools(&services.tools, &[]);
            let compaction_threshold = default_request_base_tokens(&services).saturating_add(100);
            install_context_settings(
                &mut services,
                ContextSettings {
                    compaction_threshold,
                    max_tokens: None,
                },
            );
            install_compaction(&mut services, strategy);
            let session = new_session(&SessionRuntime::new(services), temp.path()).await;

            let events = session
                .submit_turn(Turn::user("x".repeat(2_000)))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");

            let rewrote = events
                .iter()
                .filter(|event| {
                    matches!(
                        event.payload,
                        SessionEventPayload::ContextCompacted {
                            effects: Some(_),
                            ..
                        }
                    )
                })
                .count();
            assert_eq!(rewrote, rewrites, "{case}");
            assert_eq!(
                events.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::Warning { message }
                        if message.contains("still at or over its threshold")
                )),
                warns,
                "{case}"
            );
            assert!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                )),
                "{case}"
            );
        }
    }

    /// Automatic compaction is best-effort: a strategy that cannot run must
    /// not take the turn down with it.
    #[tokio::test]
    async fn automatic_compaction_failure_degrades_to_a_warning() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services =
            configured_services(Arc::new(FailingCompactionProvider::default()), temp.path());
        install_context_settings(&mut services, tiny_context_settings(None));
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(150)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::Warning { message }
                if message.contains("automatic compaction did not run")
                    && message.contains("compaction endpoint exploded")
        )));
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(stored.state.compacted_prefix.is_empty());
        assert_eq!(stored.state.messages.len(), 2);
    }

    /// A refused compaction is not resent at the very next boundary: the
    /// eval transcripts show seven byte-identical refused requests in one
    /// turn. Turn one first crosses the threshold after its reply and fails
    /// there; turn two starts fresh, retries before its request, and backs
    /// off after its small reply. Kills dropping the `failed_at` clause from
    /// `compaction_due_after` (`[1, 3]`) and a backoff that outlives its
    /// turn (`[1, 1]`).
    #[tokio::test]
    async fn automatic_compaction_backs_off_after_a_failure() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(FailingCompactionProvider::default());
        let mut services = configured_services(provider.clone(), temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        install_context_settings(&mut services, tiny_context_settings(None));
        let session = new_session(&SessionRuntime::new(services), temp.path()).await;

        let mut calls = Vec::new();
        for prompt in ["x".repeat(150), "next".to_owned()] {
            let events = session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
            assert!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                ))
            );
            calls.push(provider.compactions());
        }

        assert_eq!(calls, vec![1, 2], "cumulative compaction calls per turn");
    }

    /// Inline compaction that could only re-summarize the existing prefix is
    /// a no-op on the ledger's trigger. This is the eval transcripts' shape:
    /// a turn opens with a compaction, its first tool result leaves the
    /// ledger over, and the old guard sent a "Compacted 0 older messages"
    /// pass that rewrote the summary and broke the prompt cache. Turn one's
    /// lone exchange has nothing to shed; turn two compacts turn one away
    /// before its request, then must not compact again after its tool
    /// result. Kills restoring the old guard
    /// (`eligible.is_empty() && compacted_prefix.is_empty()`), which makes a
    /// second call.
    #[tokio::test]
    async fn provider_default_inline_skips_prefix_only_automatic_rewrites() {
        const USER_PROMPT: &str = "write a note";

        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CompactingToolLoopProvider::new(
            halter_protocol::ProviderCompactionStrategy::Inline,
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        register_builtin_tools(&services.tools, &[]);
        // Every boundary is due: the threshold is the bare prompt's count.
        let user_tokens = halter_protocol::estimate_message_tokens(&Message::User(
            halter_protocol::UserMessage::text(USER_PROMPT),
        ));
        let compaction_threshold =
            default_request_base_tokens(&services).saturating_add(user_tokens);
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold,
                max_tokens: None,
            },
        );
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let mut calls = Vec::new();
        for _ in 0..2 {
            session
                .submit_turn(Turn::user(USER_PROMPT))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
            calls.push(provider.compactions());
        }

        assert_eq!(calls, vec![0, 1], "cumulative compaction calls per turn");
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(!stored.state.compacted_prefix.is_empty());
        assert!(matches!(
            stored.state.messages.first(),
            Some(Message::User(user)) if user.plain_text() == USER_PROMPT
        ));
    }

    /// A manual pass still runs when only the prefix could be rewritten: the
    /// caller asked for it. The second turn's request-time compaction leaves
    /// a lone exchange, so the manual pass sheds nothing. Kills dropping the
    /// `Manual` exception from the no-op guard.
    #[tokio::test]
    async fn provider_default_inline_runs_a_prefix_only_manual_rewrite() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(NativeCompactionProvider::new(
            halter_protocol::ProviderCompactionStrategy::Inline,
            vec![serde_json::json!({"type": "compaction", "text": "SUMMARY"})],
            Usage::default(),
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services), temp.path()).await;

        for prompt in ["x".repeat(6_000), "y".repeat(6_000)] {
            session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
        }
        assert_eq!(provider.compactions(), 1, "automatic passes");

        session.compact("manual", None).await.expect("compact");
        assert_eq!(provider.compactions(), 2, "manual pass");
        let replay = session.replay().await.expect("replay");
        assert!(replay.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::ContextCompacted { summary, .. }
                if summary.starts_with("Compacted 0 older messages")
        )));
    }

    /// Manual compaction keeps propagating: the caller asked for it
    /// explicitly and a silent no-op would be a lie.
    #[tokio::test]
    async fn manual_compact_propagates_strategy_failure() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services =
            configured_services(Arc::new(FailingCompactionProvider::default()), temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let error = session
            .compact("manual", None)
            .await
            .expect_err("manual compaction must surface strategy failures");

        assert!(error.to_string().contains("compaction endpoint exploded"));
        let replay = session.replay().await.expect("replay");
        assert!(
            !replay
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::ContextCompacted { .. }))
        );
    }

    #[tokio::test]
    async fn context_cap_fails_the_turn_before_the_provider_call() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CountingProvider::default());
        let mut services = configured_services(provider.clone(), temp.path());
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold: 10_000,
                max_tokens: Some(100),
            },
        );
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(1_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("exceeds context.max_tokens (100)")
        )));
        assert_eq!(
            provider.calls(),
            0,
            "the provider must never see an over-cap context"
        );

        // The same message fits under a roomier cap.
        let mut services = configured_services(provider.clone(), temp.path());
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold: 10_000,
                max_tokens: Some(10_000),
            },
        );

        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        let events = session
            .submit_turn(Turn::user("x".repeat(1_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
        assert_eq!(provider.calls(), 1);
    }

    /// The cap is the backstop, not the mechanism: it is checked only after
    /// compaction has had its chance to bring the context back under.
    #[tokio::test]
    async fn context_cap_is_checked_after_the_compaction_attempt() {
        let temp = tempfile::tempdir().expect("tempdir");
        let settings = ContextSettings {
            compaction_threshold: 1_600,
            max_tokens: Some(1_550),
        };
        let oversized = || Turn::user("x".repeat(600));

        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        install_context_settings(&mut services, settings);
        Arc::get_mut(&mut services)
            .expect("unique services")
            .compaction = Arc::new(NoopCompaction);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;
        let events = session
            .submit_turn(oversized())
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(
            events.iter().any(|event| matches!(
                &event.payload,
                SessionEventPayload::TurnFailed { error, .. }
                    if error.contains("exceeds context.max_tokens (1550)")
            )),
            "a strategy that compacts nothing leaves the cap to fail the turn"
        );

        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        install_context_settings(&mut services, settings);
        Arc::get_mut(&mut services)
            .expect("unique services")
            .compaction = Arc::new(WipingCompaction);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;
        let events = session
            .submit_turn(oversized())
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::ContextCompacted { .. }))
        );
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. })),
            "compaction brought the context under the cap"
        );
    }

    #[tokio::test]
    async fn hook_additional_context_participates_in_the_ledger_and_cap() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CountingProvider::default());
        let mut services = configured_services(provider.clone(), temp.path());
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold: 3_000,
                max_tokens: Some(3_000),
            },
        );
        install_compaction(&mut services, Arc::new(NoopCompaction));
        let mut hooks = RegisteredHooks::default();
        hooks.register(
            PluginId::from("ledger-hook"),
            RegisteredHookPriority::AfterPlugins,
            Hook::callback(HookEventName::UserPromptSubmit, |_input| async move {
                HookResponse::passthrough().with_additional_context("x".repeat(6_000))
            }),
        );
        Arc::get_mut(&mut services)
            .expect("unique services")
            .registered_hooks = Arc::new(hooks);
        let session = new_session(&SessionRuntime::new(services), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("exceeds context.max_tokens (3000)")
        )));
        assert_eq!(provider.calls(), 0);
    }

    #[tokio::test]
    async fn post_compact_hook_context_is_counted_before_the_provider_cap_check() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CountingProvider::default());
        let mut services = configured_services(provider.clone(), temp.path());
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold: 1,
                max_tokens: Some(2_000),
            },
        );
        install_compaction(&mut services, Arc::new(WipingCompaction));
        let mut hooks = RegisteredHooks::default();
        hooks.register(
            PluginId::from("post-compact-ledger-hook"),
            RegisteredHookPriority::AfterPlugins,
            Hook::callback(HookEventName::PostCompact, |_input| async move {
                HookResponse::passthrough().with_additional_context("x".repeat(10_000))
            }),
        );
        Arc::get_mut(&mut services)
            .expect("unique services")
            .registered_hooks = Arc::new(hooks);
        let session = new_session(&SessionRuntime::new(services), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("exceeds context.max_tokens (2000)")
        )));
        assert_eq!(provider.calls(), 0);
    }

    #[tokio::test]
    async fn strategy_seed_segments_and_boundary_notifications_reach_the_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        install_context_settings(
            &mut services,
            ContextSettings {
                compaction_threshold: 10_000,
                max_tokens: None,
            },
        );
        Arc::get_mut(&mut services)
            .expect("unique services")
            .compaction = Arc::new(ReminderCompaction);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        // Under half the threshold: no reminder.
        let quiet = session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(!quiet.iter().any(is_reminder));

        // Crossing half the threshold in one append: exactly one reminder.
        let crossing = session
            .submit_turn(Turn::user("x".repeat(20_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert_eq!(
            crossing.iter().filter(|event| is_reminder(event)).count(),
            1
        );
        let repeated = session
            .submit_turn(Turn::user("still working"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert_eq!(
            repeated.iter().filter(|event| is_reminder(event)).count(),
            0,
            "a persisted notification id must suppress repeats in one window"
        );

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(
            stored
                .blueprint
                .system_prompt_seed
                .last()
                .is_some_and(|segment| segment.text.contains("Compaction reminders apply."))
        );
        assert!(stored.state.messages.iter().any(|message| matches!(
            message,
            Message::System(system) if system.text == "Context is half full."
        )));
        assert!(stored.state.compaction_notifications.contains("half-full"));

        let replayed = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let folded = halter_protocol::fold::fold_events(SessionState::default(), &replayed);
        assert_eq!(
            folded.compaction_notifications, stored.state.compaction_notifications,
            "the log alone rebuilds the delivered notifications"
        );
    }

    /// Milestones are the strategy's; the compaction that follows is the
    /// runtime's threshold, and it opens a new window in which milestones
    /// can fire again.
    #[tokio::test]
    async fn milestone_notifications_precede_the_runtime_compaction() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        install_compaction(&mut services, Arc::new(MilestoneCompaction));
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let compacted_at = events
            .iter()
            .position(|event| matches!(event.payload, SessionEventPayload::ContextCompacted { .. }))
            .expect("rollover event");
        let reminders = events[..compacted_at]
            .iter()
            .filter(|event| {
                matches!(
                    &event.payload,
                    SessionEventPayload::MessageItem { message: Message::System(system) }
                        if system.text.starts_with("milestone:")
                )
            })
            .count();
        assert_eq!(reminders, 2);
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(stored.state.context_window, 1);
        // The new window starts at the request base alone: past 50% of the
        // threshold again, short of 75%.
        assert!(stored.state.compaction_notifications.contains("50-percent"));
        assert!(!stored.state.compaction_notifications.contains("75-percent"));

        let replayed = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let folded = halter_protocol::fold::fold_events(SessionState::default(), &replayed);
        assert_eq!(
            folded.compaction_notifications, stored.state.compaction_notifications,
            "the log alone rebuilds the delivered notifications"
        );
    }

    #[tokio::test]
    async fn turn_commits_keep_fold_and_checkpoint_in_agreement_across_compaction() {
        let strategies: [(&str, Arc<dyn crate::CompactionStrategy>); 2] = [
            ("compacts", Arc::new(WipingCompaction)),
            (
                "talks to the model, then gives up",
                Arc::new(AbandonedCompaction),
            ),
        ];
        for (name, strategy) in strategies {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            install_context_settings(&mut services, tiny_context_settings(None));
            Arc::get_mut(&mut services)
                .expect("unique services")
                .compaction = strategy;
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;

            for prompt in ["x".repeat(150), "y".repeat(150)] {
                session
                    .submit_turn(Turn::user(prompt))
                    .await
                    .expect("submit turn")
                    .try_collect::<Vec<_>>()
                    .await
                    .expect("collect events");
            }

            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("exists");
            let replayed = services
                .sessions
                .replay(session.session_id())
                .await
                .expect("replay");
            assert!(
                replayed.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::ContextCompacted { .. }
                        | SessionEventPayload::MessageRecorded { .. }
                )),
                "{name}: a compaction pass ran"
            );
            let folded = halter_protocol::fold::fold_events(SessionState::default(), &replayed);
            assert!(
                halter_protocol::fold::covered_state_matches(&folded, &stored.state),
                "{name}: folded log diverged from checkpoint\nfolded: {folded:?}\ncheckpoint: {:?}",
                stored.state
            );
            assert_eq!(folded.token_ledger, stored.state.token_ledger, "{name}");
        }
    }

    /// Settings under which the fake provider's first reply crosses the
    /// threshold: the static request base supplies most of the projection,
    /// then a 150-character prompt and the echoed reply carry it across.
    fn tiny_context_settings(max_tokens: Option<u64>) -> ContextSettings {
        ContextSettings {
            compaction_threshold: 1_550,
            max_tokens,
        }
    }

    /// Static prompt/tool tokens carried by a default test session before any
    /// transcript messages have been appended.
    fn default_request_base_tokens(services: &RuntimeServices) -> u64 {
        halter_protocol::estimate_request_tokens(
            &SessionInit::default().system_prompt_seed,
            &services.tools.specs(),
        )
    }

    /// Settings under which a 6,000-character prompt crosses the threshold at
    /// the first boundary, before the scripted provider's terse replies, and
    /// the resulting checkpoint stays under it. Deriving the threshold from
    /// the installed tool specs keeps that invariant stable across features.
    fn model_summary_settings(services: &RuntimeServices) -> ContextSettings {
        ContextSettings {
            compaction_threshold: default_request_base_tokens(services).saturating_add(1_000),
            max_tokens: None,
        }
    }

    fn is_reminder(event: &SessionEvent) -> bool {
        matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::System(system),
            } if system.text == "Context is half full."
        )
    }

    /// Strategy that never compacts and says so up front, so the cap
    /// decides and no compaction hook fires.
    struct NoopCompaction;

    #[async_trait]
    impl crate::CompactionStrategy for NoopCompaction {
        fn needs_compaction(
            &self,
            _state: &SessionState,
            _capabilities: &ProviderCapabilities,
            _trigger: CompactionTrigger<'_>,
        ) -> bool {
            false
        }

        async fn compact(
            &self,
            _ctx: crate::CompactionContext<'_>,
        ) -> anyhow::Result<Option<crate::CompactionEffects>> {
            Ok(None)
        }
    }

    /// Strategy that replaces the whole transcript with one tiny item.
    struct WipingCompaction;

    #[async_trait]
    impl crate::CompactionStrategy for WipingCompaction {
        async fn compact(
            &self,
            ctx: crate::CompactionContext<'_>,
        ) -> anyhow::Result<Option<crate::CompactionEffects>> {
            Ok(Some(crate::CompactionEffects {
                messages: Vec::new(),
                compacted_context: halter_protocol::CompactedContext::from(vec![
                    serde_json::json!({"type": "reasoning", "encrypted_content": "gist"}),
                ]),
                result: halter_protocol::CompactionResult {
                    compacted_count: ctx.state().messages.len(),

                    summary: "wiped".to_owned(),
                },
                usage: Usage::default(),
            }))
        }
    }

    /// Strategy that logs a request, asks the model, and then declines to
    /// compact, leaving the transcript as it was.
    struct AbandonedCompaction;

    #[async_trait]
    impl crate::CompactionStrategy for AbandonedCompaction {
        async fn compact(
            &self,
            mut ctx: crate::CompactionContext<'_>,
        ) -> anyhow::Result<Option<crate::CompactionEffects>> {
            ctx.record(Message::User(halter_protocol::UserMessage::text(
                "summarize",
            )));
            ctx.infer().await?;
            Ok(None)
        }
    }

    /// Strategy exercising the session-init and notification surfaces.
    struct ReminderCompaction;

    #[async_trait]
    impl crate::CompactionStrategy for ReminderCompaction {
        fn prompt_segments(&self) -> Vec<PromptSegment> {
            vec![crate::appended_system_prompt_segment(
                "Compaction reminders apply.",
            )]
        }

        fn context_boundary(
            &self,
            boundary: crate::CompactionBoundary<'_>,
        ) -> Vec<crate::CompactionNotification> {
            let half = boundary.compaction_threshold() / 2;
            if boundary.current_tokens() >= half
                && !boundary.notification_was_delivered("half-full")
            {
                vec![crate::CompactionNotification::new(
                    "half-full",
                    Message::System(SystemMessage {
                        id: MessageId::new(),
                        created_at: Utc::now(),
                        text: "Context is half full.".to_owned(),
                    }),
                )]
            } else {
                Vec::new()
            }
        }

        async fn compact(
            &self,
            _ctx: crate::CompactionContext<'_>,
        ) -> anyhow::Result<Option<crate::CompactionEffects>> {
            Ok(None)
        }
    }

    /// Milestone reminders at 50% and 75% of the threshold; the runtime's own
    /// threshold does the compacting, which wipes the window.
    struct MilestoneCompaction;

    #[async_trait]
    impl crate::CompactionStrategy for MilestoneCompaction {
        fn context_boundary(
            &self,
            boundary: crate::CompactionBoundary<'_>,
        ) -> Vec<crate::CompactionNotification> {
            let milestone = |id: &str, text: &str| {
                crate::CompactionNotification::new(
                    id,
                    Message::System(SystemMessage {
                        id: MessageId::new(),
                        created_at: Utc::now(),
                        text: text.to_owned(),
                    }),
                )
            };
            let mut notifications = Vec::new();
            if boundary.current_tokens().saturating_mul(2) >= boundary.compaction_threshold()
                && !boundary.notification_was_delivered("50-percent")
            {
                notifications.push(milestone("50-percent", "milestone:50"));
            }
            if boundary.current_tokens().saturating_mul(4)
                >= boundary.compaction_threshold().saturating_mul(3)
                && !boundary.notification_was_delivered("75-percent")
            {
                notifications.push(milestone("75-percent", "milestone:75"));
            }
            notifications
        }

        async fn compact(
            &self,
            ctx: crate::CompactionContext<'_>,
        ) -> anyhow::Result<Option<crate::CompactionEffects>> {
            assert_eq!(ctx.trigger(), CompactionTrigger::Automatic);
            Ok(Some(crate::CompactionEffects {
                messages: Vec::new(),
                compacted_context: halter_protocol::CompactedContext::default(),
                result: halter_protocol::CompactionResult {
                    compacted_count: ctx.state().messages.len(),
                    summary: "rolled over".to_owned(),
                },
                usage: Usage::default(),
            }))
        }
    }

    /// Fake provider whose compaction endpoint always fails, counting calls.
    #[derive(Default)]
    struct FailingCompactionProvider {
        compactions: Mutex<usize>,
    }

    impl FailingCompactionProvider {
        fn compactions(&self) -> usize {
            *self.compactions.lock().expect("compactions")
        }
    }

    #[async_trait]
    impl Provider for FailingCompactionProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            FakeProvider::default().capabilities()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            FakeProvider::default().stream(request, cancel).await
        }

        async fn compact(
            &self,
            _request: halter_protocol::ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<halter_protocol::ProviderCompactionResponse> {
            *self.compactions.lock().expect("compactions") += 1;
            anyhow::bail!("compaction endpoint exploded")
        }
    }

    /// The tool-loop provider with compaction support, so a mid-turn
    /// boundary can actually compact.
    struct CompactingToolLoopProvider {
        strategy: halter_protocol::ProviderCompactionStrategy,
        compactions: Mutex<usize>,
    }

    impl CompactingToolLoopProvider {
        fn new(strategy: halter_protocol::ProviderCompactionStrategy) -> Self {
            Self {
                strategy,
                compactions: Mutex::new(0),
            }
        }

        fn compactions(&self) -> usize {
            *self.compactions.lock().expect("compactions")
        }
    }

    #[async_trait]
    impl Provider for CompactingToolLoopProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities {
                supports_compaction: true,
                compaction_strategy: Some(self.strategy),
                ..ProviderCapabilities::default()
            }
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            ToolLoopProvider.stream(request, cancel).await
        }

        async fn compact(
            &self,
            _request: halter_protocol::ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<halter_protocol::ProviderCompactionResponse> {
            *self.compactions.lock().expect("compactions") += 1;
            Ok(halter_protocol::ProviderCompactionResponse {
                output: vec![serde_json::json!({"type": "reasoning", "encrypted_content": "gist"})],
                usage: Usage::default(),
            })
        }
    }

    /// Native-compaction provider with configurable strategy, output, and
    /// usage. It records ordinary inference requests so ordering can be
    /// asserted at the provider boundary.
    struct NativeCompactionProvider {
        strategy: halter_protocol::ProviderCompactionStrategy,
        output: Vec<serde_json::Value>,
        compaction_usage: Usage,
        requests: Mutex<Vec<ProviderRequest>>,
        compactions: Mutex<usize>,
    }

    impl NativeCompactionProvider {
        fn new(
            strategy: halter_protocol::ProviderCompactionStrategy,
            output: Vec<serde_json::Value>,
            compaction_usage: Usage,
        ) -> Self {
            Self {
                strategy,
                output,
                compaction_usage,
                requests: Mutex::new(Vec::new()),
                compactions: Mutex::new(0),
            }
        }

        fn requests(&self) -> Vec<ProviderRequest> {
            self.requests.lock().expect("requests").clone()
        }

        fn compactions(&self) -> usize {
            *self.compactions.lock().expect("compactions")
        }
    }

    #[async_trait]
    impl Provider for NativeCompactionProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities {
                supports_compaction: true,
                compaction_strategy: Some(self.strategy),
                ..ProviderCapabilities::default()
            }
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.requests.lock().expect("requests").push(request);
            Ok(text_stream(vec!["ok"]))
        }

        async fn compact(
            &self,
            _request: halter_protocol::ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<halter_protocol::ProviderCompactionResponse> {
            *self.compactions.lock().expect("compactions") += 1;
            Ok(halter_protocol::ProviderCompactionResponse {
                output: self.output.clone(),
                usage: self.compaction_usage.clone(),
            })
        }
    }

    /// Fake provider that counts how many times it was asked to stream.
    #[derive(Default)]
    struct CountingProvider {
        calls: Mutex<usize>,
    }

    impl CountingProvider {
        fn calls(&self) -> usize {
            *self.calls.lock().expect("calls")
        }
    }

    #[async_trait]
    impl Provider for CountingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            FakeProvider::default().capabilities()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            *self.calls.lock().expect("calls") += 1;
            FakeProvider::default().stream(request, cancel).await
        }

        async fn compact(
            &self,
            request: halter_protocol::ProviderCompactionRequest,
            cancel: CancellationToken,
        ) -> anyhow::Result<halter_protocol::ProviderCompactionResponse> {
            FakeProvider::default().compact(request, cancel).await
        }
    }

    #[tokio::test]
    async fn provider_default_compacts_after_the_response_when_threshold_is_reached() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        install_context_settings(&mut services, tiny_context_settings(None));
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        session
            .submit_turn(Turn::user("x".repeat(150)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        // The fake provider is a dedicated-endpoint compactor: everything
        // before the latest assistant block became provider-native items.
        assert!(!stored.state.compacted_prefix.is_empty());
        assert_eq!(stored.state.messages.len(), 1);
        assert!(matches!(stored.state.messages[0], Message::Assistant(_)));
    }

    #[tokio::test]
    async fn provider_default_rejects_a_provider_without_native_compaction() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(
            Arc::new(CheckpointScriptProvider::new(
                NudgeReply::TextOnly,
                "SUMMARY",
            )),
            temp.path(),
        );
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;
        session
            .submit_turn(Turn::user("hello"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let error = session
            .compact("manual", None)
            .await
            .expect_err("a provider without native compaction cannot serve provider_default");

        assert!(
            error
                .to_string()
                .contains("provider 'fake' does not support compaction"),
            "got {error:#}"
        );
    }

    #[tokio::test]
    async fn provider_default_rejects_empty_output_without_mutating_the_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(NativeCompactionProvider::new(
            halter_protocol::ProviderCompactionStrategy::Dedicated,
            Vec::new(),
            Usage::default(),
        ));
        let mut services = configured_services(provider, temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;
        session
            .submit_turn(Turn::user("keep me"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        let before = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        let replay_before = session.replay().await.expect("replay before");

        let error = session
            .compact("manual", None)
            .await
            .expect_err("empty provider output must fail");

        assert!(error.to_string().contains("returned no compacted context"));
        let after = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(after.state, before.state);
        assert_eq!(session.replay().await.expect("replay after"), replay_before);
    }

    #[tokio::test]
    async fn provider_default_preserves_chronology_in_the_next_request() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(NativeCompactionProvider::new(
            halter_protocol::ProviderCompactionStrategy::Inline,
            vec![serde_json::json!({"type": "compaction", "text": "SUMMARY"})],
            Usage::default(),
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let session = new_session(&SessionRuntime::new(services), temp.path()).await;

        for prompt in ["first", "latest"] {
            session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
        }
        session.compact("manual", None).await.expect("compact");
        session
            .submit_turn(Turn::user("after compaction"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let request = provider.requests().last().cloned().expect("final request");
        assert_eq!(
            request.compacted_prefix,
            vec![serde_json::json!({"type": "compaction", "text": "SUMMARY"})]
        );
        let visible = request
            .messages
            .iter()
            .map(|message| match message {
                Message::User(user) => format!("user:{}", user.plain_text()),
                Message::Assistant(_) => "assistant:ok".to_owned(),
                Message::System(_) => "system".to_owned(),
                Message::Tool(_) => "tool".to_owned(),
            })
            .collect::<Vec<_>>();
        assert_eq!(
            visible,
            vec!["user:latest", "assistant:ok", "user:after compaction"]
        );
    }

    #[tokio::test]
    async fn provider_compaction_usage_reaches_session_and_turn_totals() {
        let temp = tempfile::tempdir().expect("tempdir");
        let compaction_usage = Usage {
            input_tokens: 40,
            output_tokens: 2,
            cache_creation_input_tokens: 3,
            cache_read_input_tokens: 4,
        };
        let provider = Arc::new(NativeCompactionProvider::new(
            halter_protocol::ProviderCompactionStrategy::Dedicated,
            vec![serde_json::json!({"type": "reasoning", "encrypted_content": "summary"})],
            compaction_usage.clone(),
        ));
        let mut services = configured_services(provider, temp.path());
        install_compaction(&mut services, Arc::new(crate::ProviderDefault));
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let expected = Usage {
            input_tokens: 41,
            output_tokens: 3,
            cache_creation_input_tokens: 3,
            cache_read_input_tokens: 4,
        };
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnCompleted { usage, .. } if usage == &expected
        )));
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(stored.state.usage_so_far, expected);
        let folded = halter_protocol::fold::fold_events(
            SessionState::default(),
            &session.replay().await.expect("replay"),
        );
        assert!(halter_protocol::fold::covered_state_matches(
            &folded,
            &stored.state
        ));
    }

    /// A compaction response the provider billed but the strategy could not
    /// apply still counts, automatic or manual: the log records it as an
    /// assistant reply carrying its usage, and the session totals and the
    /// turn's `TurnCompleted` include it. Kills dropping the rejection arm in
    /// `compact_via_strategy` (usage and the reply vanish), dropping its
    /// `turn_usage` accumulate (the automatic `TurnCompleted` is short), and
    /// reverting `ProviderDefault`'s empty-output error to an untyped bail.
    #[tokio::test]
    async fn rejected_compaction_usage_reaches_session_and_turn_totals() {
        let billed = Usage {
            input_tokens: 40,
            output_tokens: 2,
            cache_creation_input_tokens: 3,
            cache_read_input_tokens: 4,
        };
        let one_reply = Usage {
            input_tokens: 1,
            output_tokens: 1,
            ..Usage::default()
        };
        let mut total = billed.clone();
        total.saturating_accumulate(&one_reply);
        // (case, manual)
        for (case, manual) in [("automatic", false), ("manual", true)] {
            let temp = tempfile::tempdir().expect("tempdir");
            let provider = Arc::new(NativeCompactionProvider::new(
                halter_protocol::ProviderCompactionStrategy::Dedicated,
                Vec::new(),
                billed.clone(),
            ));
            let mut services = configured_services(provider.clone(), temp.path());
            install_compaction(&mut services, Arc::new(crate::ProviderDefault));
            let context_settings = model_summary_settings(&services);
            install_context_settings(&mut services, context_settings);
            let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;
            // Only the automatic case crosses the threshold.
            let prompt = if manual {
                "hi".to_owned()
            } else {
                "x".repeat(6_000)
            };

            let events = session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
            if manual {
                let error = session
                    .compact("manual", None)
                    .await
                    .expect_err("a rejected manual pass fails");
                assert!(
                    error.to_string().contains("returned no compacted context"),
                    "{case}: {error:#}"
                );
            }

            assert_eq!(provider.compactions(), 1, "{case}");
            let turn_usage = if manual { &one_reply } else { &total };
            assert!(
                events.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::TurnCompleted { usage, .. } if usage == turn_usage
                )),
                "{case}"
            );
            let replay = session.replay().await.expect("replay");
            assert!(
                replay.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::MessageRecorded {
                        message: Message::Assistant(AssistantMessage { usage: Some(usage), .. }),
                    } if usage == &billed
                )),
                "{case}"
            );
            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("exists");
            assert_eq!(stored.state.usage_so_far, total, "{case}");
            // The rejected reply is logged, never shown to the model.
            assert_eq!(stored.state.messages.len(), 2, "{case}");
            let folded = halter_protocol::fold::fold_events(SessionState::default(), &replay);
            assert!(
                halter_protocol::fold::covered_state_matches(&folded, &stored.state),
                "{case}"
            );
        }
    }

    /// A manual pass on an empty session succeeds whatever the strategy
    /// does, and leaves a durable answer in the log; only a rewrite fires
    /// `PostCompact` and re-arms the compact-sourced `SessionStart` hooks.
    /// Kills dropping the `compaction_needed` check in `run_compact` (the
    /// built-ins see `PreCompact`), firing `PostCompact` or re-arming on
    /// `None` again ("declines after running"), and dropping the marker.
    #[tokio::test]
    async fn manual_compact_fires_post_compact_and_rearms_only_after_a_rewrite() {
        // (case, strategy, compaction hooks that fire, rewrote)
        type Case = (
            &'static str,
            Arc<dyn CompactionStrategy>,
            &'static [&'static str],
            bool,
        );
        let cases: [Case; 4] = [
            ("model_summary", Arc::new(crate::ModelSummary), &[], false),
            (
                "provider_default",
                Arc::new(crate::ProviderDefault),
                &[],
                false,
            ),
            (
                "declines after running",
                Arc::new(AbandonedCompaction),
                &["PreCompact"],
                false,
            ),
            (
                "rewrites",
                Arc::new(WipingCompaction),
                &["PreCompact", "PostCompact"],
                true,
            ),
        ];
        for (name, strategy, fired, rewrote) in cases {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            install_compaction(&mut services, strategy);
            let mut registered = RegisteredHooks::default();
            for event in [HookEventName::PreCompact, HookEventName::PostCompact] {
                registered.register(
                    PluginId::from("internal"),
                    RegisteredHookPriority::AfterPlugins,
                    Hook::callback(event, |_input| async move { HookResponse::passthrough() }),
                );
            }
            Arc::get_mut(&mut services)
                .expect("unique services")
                .registered_hooks = Arc::new(registered);
            let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

            session.compact("manual", None).await.expect(name);

            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load session")
                .expect("session exists");
            assert!(stored.state.messages.is_empty(), "{name}");
            assert_eq!(
                stored.state.pending_session_start_source == Some(HookSessionStartSource::Compact),
                rewrote,
                "{name}"
            );
            let replay = session.replay().await.expect("replay");
            let hooks = replay
                .iter()
                .filter_map(|event| match &event.payload {
                    SessionEventPayload::HookCompleted { run } => Some(run.event_name.as_str()),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(hooks, fired, "{name}");
            assert_eq!(
                replay.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::ContextCompacted { summary, effects: None }
                        if summary == "No compaction needed."
                )),
                !rewrote,
                "{name}"
            );
        }
    }

    /// The whole model-summary flow with the todo tool registered: the
    /// nudge's `task` call runs, its other call and text never reach the
    /// checkpoint request, and the next window is one user-role checkpoint
    /// carrying the reminder.
    #[tokio::test]
    async fn model_summary_persists_todos_and_checkpoints_the_window() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CheckpointScriptProvider::new(
            NudgeReply::TaskAndForeignCalls,
            "SUMMARY: finish the report next",
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(stored.state.compacted_prefix.is_empty());
        assert!(stored.state.pending_tool_calls.is_empty());
        // The prompt crossed the threshold at the first boundary, so the
        // window is the checkpoint plus the turn's own reply.
        assert_eq!(stored.state.messages.len(), 2);
        assert!(matches!(stored.state.messages[1], Message::Assistant(_)));
        let Message::User(checkpoint) = &stored.state.messages[0] else {
            panic!("the new window must start with a user message");
        };
        let [
            halter_protocol::UserPart::Text { text },
            halter_protocol::UserPart::Text { text: first },
        ] = &checkpoint.parts[..]
        else {
            panic!(
                "a summary part, then the one request: {:?}",
                checkpoint.parts
            );
        };
        // The 6,000-byte prompt is carried clipped, and only once: the latest
        // request is the first.
        assert!(first.starts_with(crate::FIRST_REQUEST_LABEL), "{first}");
        assert!(first.len() <= crate::FIRST_REQUEST_LABEL.len() + crate::CARRIED_REQUEST_MAX_BYTES);
        assert!(first.ends_with("x\n[clipped]"), "{first}");
        assert!(text.starts_with(crate::CHECKPOINT_PREFIX), "{text}");
        assert!(text.contains("SUMMARY: finish the report next"), "{text}");
        assert!(text.ends_with(crate::TODO_REMINDER), "{text}");

        // The task call ran; the foreign write call was dropped silently.
        let tasks = services
            .tool_sessions
            .task_session(session.session_id())
            .lock()
            .list();
        assert_eq!(tasks.len(), 1);
        assert_eq!(tasks[0].subject, "finish the report");
        assert!(!temp.path().join("note.txt").exists());
        let completed: Vec<String> = events
            .iter()
            .filter_map(|event| match &event.payload {
                SessionEventPayload::ToolExecutionCompleted { outcome } => {
                    Some(outcome.call.name.0.clone())
                }
                _ => None,
            })
            .collect();
        assert_eq!(completed, vec!["task".to_owned()]);

        // The full nudge reply is in the log even though only its task call
        // reached the transcript...
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageRecorded { message: Message::Assistant(assistant) }
                if assistant.parts.iter().any(|part| matches!(
                    part,
                    AssistantPart::ToolCall(call) if call.name.0 == "write"
                ))
        )));
        // ...and the checkpoint request the provider saw carried the nudge,
        // the task call alone, and its result — nothing dangling.
        let requests = provider.requests();
        let checkpoint_request = requests
            .iter()
            .find(|request| {
                latest_user_text(&request.messages).starts_with(crate::default_compaction_prompt())
            })
            .expect("checkpoint request");
        assert!(checkpoint_request.previous_response_id.is_none());
        let nudge_index = checkpoint_request
            .messages
            .iter()
            .position(|message| {
                matches!(message, Message::User(user) if user.plain_text() == crate::TODO_NUDGE)
            })
            .expect("nudge in transcript");
        let Message::Assistant(kept) = &checkpoint_request.messages[nudge_index + 1] else {
            panic!("the kept nudge reply follows the nudge");
        };
        assert_eq!(kept.parts.len(), 1);
        assert!(matches!(
            &kept.parts[0],
            AssistantPart::ToolCall(call) if call.name.0 == "task"
        ));
        assert!(matches!(
            &checkpoint_request.messages[nudge_index + 2],
            Message::Tool(result) if result.error.is_none()
        ));

        // Log-first: replaying the log lands on the same window.
        let replayed = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let folded = halter_protocol::fold::fold_events(SessionState::default(), &replayed);
        assert!(halter_protocol::fold::covered_state_matches(
            &folded,
            &stored.state
        ));
    }

    #[tokio::test]
    async fn model_summary_skips_the_nudge_without_the_task_tool() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CheckpointScriptProvider::new(
            NudgeReply::TaskAndForeignCalls,
            "SUMMARY",
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(
            !provider
                .requests()
                .iter()
                .any(|request| latest_user_text(&request.messages) == crate::TODO_NUDGE),
            "no todo tool, no nudge"
        );
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnCompleted { usage, .. }
                if usage.input_tokens == 2 && usage.output_tokens == 2
        )));
        assert_eq!(
            stored.state.usage_so_far,
            Usage {
                input_tokens: 2,
                output_tokens: 2,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
            }
        );
        assert!(matches!(
            &stored.state.messages[..],
            [Message::User(user), Message::Assistant(_)]
                if matches!(
                    user.parts.first(),
                    Some(halter_protocol::UserPart::Text { text }) if *text == format!("{}SUMMARY", crate::CHECKPOINT_PREFIX)
                )
        ));
    }

    #[tokio::test]
    async fn model_summary_omits_the_reminder_when_no_task_calls_ran() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CheckpointScriptProvider::new(
            NudgeReply::TextOnly,
            "SUMMARY",
        ));
        let mut services = configured_services(provider.clone(), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(
            provider
                .requests()
                .iter()
                .any(|request| latest_user_text(&request.messages) == crate::TODO_NUDGE),
            "the todo tool is registered, so the nudge is sent"
        );
        assert!(!events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::ToolExecutionStarted { .. }
        )));
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(matches!(
            &stored.state.messages[..],
            [Message::User(user), Message::Assistant(_)]
                if matches!(
                    user.parts.first(),
                    Some(halter_protocol::UserPart::Text { text }) if *text == format!("{}SUMMARY", crate::CHECKPOINT_PREFIX)
                )
        ));
    }

    /// Each checkpoint carries the user's first request byte for byte, and
    /// the latest one when it differs, across repeated compactions. Kills
    /// computing the carry after the pass appends its own requests (the
    /// compaction instructions become the "latest request"), and building
    /// the first request afresh instead of copying it from the previous
    /// checkpoint (the second checkpoint has no "x" request left to find).
    #[tokio::test]
    async fn model_summary_carries_the_first_and_latest_requests_across_compactions() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CheckpointScriptProvider::new(
            NudgeReply::TextOnly,
            "SUMMARY",
        ));
        let mut services = configured_services(provider, temp.path());
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let mut checkpoints = Vec::new();
        for prompt in ["x".repeat(6_000), "y".repeat(6_000)] {
            session
                .submit_turn(Turn::user(prompt))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");
            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("exists");
            let Some(Message::User(checkpoint)) = stored.state.messages.first() else {
                panic!("the window opens with the checkpoint");
            };
            checkpoints.push(
                checkpoint
                    .parts
                    .iter()
                    .map(|part| match part {
                        halter_protocol::UserPart::Text { text } => text.to_string(),
                        _ => unreachable!(),
                    })
                    .collect::<Vec<_>>(),
            );
        }

        let carried = |label: &str, byte: char| {
            let body = format!("{}\n[clipped]", byte.to_string().repeat(4_000 - 10));
            format!("{label}{body}")
        };
        let first = carried(crate::FIRST_REQUEST_LABEL, 'x');
        assert_eq!(
            checkpoints,
            vec![
                vec![
                    format!("{}SUMMARY", crate::CHECKPOINT_PREFIX),
                    first.clone()
                ],
                vec![
                    format!("{}SUMMARY", crate::CHECKPOINT_PREFIX),
                    first,
                    carried(crate::LATEST_REQUEST_LABEL, 'y'),
                ],
            ]
        );
    }

    /// An empty checkpoint is a failed compaction: automatic passes degrade
    /// to a warning, manual passes propagate.
    #[tokio::test]
    async fn model_summary_without_a_summary_degrades_automatically_and_propagates_manually() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(CheckpointScriptProvider::new(NudgeReply::TextOnly, ""));
        let mut services = configured_services(provider.clone(), temp.path());
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::Warning { message }
                if message.contains("automatic compaction did not run")
                    && message.contains("returned no checkpoint summary")
        )));
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
        // The checkpoint request the pass sent stays in the log, and the
        // restore that ended the pass follows it.
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem { message: Message::User(user) }
                if user.plain_text().starts_with(crate::default_compaction_prompt())
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::ContextRestored { reason, .. }
                if reason.contains("returned no checkpoint summary")
        )));
        let before_manual = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert!(matches!(
            &before_manual.state.messages[..],
            [Message::User(user), Message::Assistant(_)] if user.plain_text() == "x".repeat(6_000)
        ));
        let folded = halter_protocol::fold::fold_events(
            SessionState::default(),
            &session.replay().await.expect("replay"),
        );
        assert!(halter_protocol::fold::covered_state_matches(
            &folded,
            &before_manual.state
        ));
        let replay_before_manual = session.replay().await.expect("replay before manual");

        let error = session
            .compact("manual", None)
            .await
            .expect_err("manual compaction surfaces the empty summary");
        assert!(error.to_string().contains("returned no checkpoint summary"));
        let after_manual = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert_eq!(after_manual.state.messages, before_manual.state.messages);
        assert_eq!(
            after_manual.state.compacted_prefix,
            before_manual.state.compacted_prefix
        );
        assert_eq!(
            after_manual.state.token_ledger,
            before_manual.state.token_ledger
        );
        // The manual pass is in the log too: its request, its reply, and the
        // restore, committed even though the call returned an error.
        let replay_after_manual = session.replay().await.expect("replay after manual");
        assert!(replay_after_manual.len() > replay_before_manual.len());
        assert!(
            replay_after_manual[replay_before_manual.len()..]
                .iter()
                .any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::ContextRestored { reason, .. }
                        if reason.contains("returned no checkpoint summary")
                ))
        );
        let folded =
            halter_protocol::fold::fold_events(SessionState::default(), &replay_after_manual);
        assert!(halter_protocol::fold::covered_state_matches(
            &folded,
            &after_manual.state
        ));
    }

    /// A pass that fails after the nudge ran leaves everything it did in the
    /// log — the nudge, the reply, the todo it persisted — and restores the
    /// window through a logged transition, so replay and the checkpoint
    /// still agree and the model never sees the half-finished exchange.
    #[tokio::test]
    async fn model_summary_provider_failure_restores_the_window_and_keeps_the_log() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FailingCheckpointProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let context_settings = model_summary_settings(&services);
        install_context_settings(&mut services, context_settings);
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("x".repeat(6_000)))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::Warning { message }
                if message.contains("checkpoint inference failed")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::ContextCompacted { .. }))
        );
        // Everything the pass did is in the log...
        assert!(events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::ToolExecutionCompleted { .. }
        )));
        for expected in [
            crate::TODO_NUDGE.to_owned(),
            crate::default_compaction_prompt().to_owned(),
        ] {
            assert!(
                events.iter().any(|event| matches!(
                    &event.payload,
                    SessionEventPayload::MessageItem { message: Message::User(user) }
                        if user.plain_text().starts_with(&expected)
                )),
                "the log keeps the pass's request starting {:?}",
                &expected[..40]
            );
        }
        // ...and the restore is the transition that took the window back.
        let restored = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::ContextRestored { reason, effects } => Some((reason, effects)),
                _ => None,
            })
            .expect("restore event");
        assert!(restored.0.contains("checkpoint inference failed"));
        assert!(matches!(
            &restored.1.messages[..],
            [Message::User(user)] if user.plain_text() == "x".repeat(6_000)
        ));
        // The todo the nudge persisted is a real side effect and stays.
        assert_eq!(
            services
                .tool_sessions
                .task_session(session.session_id())
                .lock()
                .list()
                .len(),
            1
        );

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("exists");
        assert!(matches!(
            &stored.state.messages[..],
            [Message::User(user), Message::Assistant(_)] if user.plain_text() == "x".repeat(6_000)
        ));
        assert!(stored.state.pending_tool_calls.is_empty());
        let folded = halter_protocol::fold::fold_events(
            SessionState::default(),
            &session.replay().await.expect("replay"),
        );
        assert!(halter_protocol::fold::covered_state_matches(
            &folded,
            &stored.state
        ));
    }

    /// What the scripted provider answers the todo nudge with.
    mod clean_window_tests {
        use super::*;
        use crate::{CleanWindow, SessionSearchBackend, SessionSearchRequest, StoreSearch};
        use halter_tools::{FsNotes, NotesBackend, NotesRequest};
        use serde_json::json;

        struct Script {
            replies: Mutex<std::collections::VecDeque<Vec<(&'static str, serde_json::Value)>>>,
            requests: Mutex<Vec<ProviderRequest>>,
        }
        impl Script {
            fn new(replies: Vec<Vec<(&'static str, serde_json::Value)>>) -> Self {
                Self {
                    replies: Mutex::new(replies.into()),
                    requests: Mutex::new(Vec::new()),
                }
            }
        }
        #[async_trait]
        impl Provider for Script {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }
            async fn stream(
                &self,
                request: ProviderRequest,
                _cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                self.requests.lock().unwrap().push(request);
                let reply = self
                    .replies
                    .lock()
                    .unwrap()
                    .pop_front()
                    .expect("unexpected provider request");
                if reply.is_empty() {
                    return Ok(text_stream(vec!["done"]));
                }
                if reply[0].0 == "error" {
                    anyhow::bail!("checkpoint service unavailable");
                }
                let id = MessageId::new();
                let mut events = vec![Ok(StreamEvent::MessageStart { id: id.clone() })];
                for (name, arguments) in reply {
                    let block = BlockId::new();
                    if name == "text" {
                        events.extend([
                            Ok(StreamEvent::TextStart { id: block.clone() }),
                            Ok(StreamEvent::TextDelta {
                                id: block.clone(),
                                delta: arguments.as_str().unwrap().to_owned(),
                            }),
                            Ok(StreamEvent::TextEnd { id: block }),
                        ]);
                        continue;
                    }
                    events.extend([
                        Ok(StreamEvent::ToolCallStart {
                            id: block.clone(),
                            tool_call_id: ToolCallId::new(),
                            name: name.into(),
                        }),
                        Ok(StreamEvent::ToolArgsDelta {
                            id: block.clone(),
                            delta: arguments.to_string(),
                        }),
                        Ok(StreamEvent::ToolCallEnd { id: block }),
                    ]);
                }
                events.push(Ok(StreamEvent::MessageEnd {
                    id,
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }));
                Ok(stream::iter(events).boxed())
            }
        }

        fn clean_services(
            provider: Arc<dyn Provider>,
            root: &std::path::Path,
        ) -> Arc<RuntimeServices> {
            let mut services = configured_services(provider, root);
            services.tools.register(Arc::new(halter_tools::TaskTool));
            let strategy = CleanWindow::new(
                FsNotes::new(root.join("notes")).unwrap(),
                StoreSearch::new(services.sessions.clone()),
            );
            for tool in strategy.tools() {
                services.tools.register(tool);
            }
            let mut segments = SessionInit::default().system_prompt_seed;
            segments.extend(strategy.prompt_segments());
            let base = halter_protocol::estimate_request_tokens(&segments, &services.tools.specs());
            install_compaction(&mut services, Arc::new(strategy));
            install_context_settings(
                &mut services,
                ContextSettings {
                    compaction_threshold: base + 4_000,
                    max_tokens: Some(base + 20_000),
                },
            );
            services
        }

        async fn seed_previous_window(session: &SessionExecutor, text: String) {
            let stored = session
                .services
                .sessions
                .load_session(session.session_id())
                .await
                .unwrap()
                .unwrap();
            session
                .services
                .sessions
                .commit(
                    session.session_id(),
                    None,
                    Some(stored.head_sequence),
                    None,
                    vec![session.make_event(SessionEventPayload::MessageItem {
                        message: Message::user(text),
                    })],
                )
                .await
                .unwrap();
        }

        #[tokio::test]
        async fn forced_rollover_preserves_notes_tasks_and_searchable_history() {
            let notes = || {
                vec![
                    (
                        "notes",
                        json!({"action":"write_file","path":"checkpoint","content":"finish the report"}),
                    ),
                    ("write", json!({"path":"must-not-exist","content":"bad"})),
                ]
            };
            // A wrong-typed required field, which `notes` rejects even with lenient input.
            let rejected = || {
                (
                    "notes",
                    json!({"action":"write_file","path":"checkpoint","content":7}),
                )
            };
            let new_context = || vec![("new_context", json!({}))];
            let saved = "notes were saved during the checkpoint exchange, which ended because";
            let unsaved = "nothing was saved during the checkpoint exchange, which ended because";
            let cases = [
                (
                    "cooperates",
                    vec![notes(), new_context()],
                    format!("{saved} new_context was called"),
                ),
                (
                    "notes_only",
                    vec![notes(), vec![]],
                    format!("{saved} a reply made no tool call"),
                ),
                (
                    "neither",
                    vec![vec![]],
                    format!("{unsaved} a reply made no tool call"),
                ),
                (
                    "provider_error",
                    vec![vec![("error", json!({}))]],
                    format!("{unsaved} the model request failed"),
                ),
                (
                    "rejected_then_retried",
                    vec![
                        vec![rejected(), ("new_context", json!({}))],
                        notes(),
                        new_context(),
                    ],
                    format!("{saved} new_context was called"),
                ),
                (
                    "budget_exhausted",
                    vec![vec![rejected()]; 4],
                    format!("{unsaved} its reply budget ran out"),
                ),
                (
                    "searches_first",
                    vec![
                        vec![(
                            "session_search",
                            json!({"action":"list_items","role":"user"}),
                        )],
                        notes(),
                        new_context(),
                    ],
                    format!("{saved} new_context was called"),
                ),
            ];
            for (mode, mut replies, ended) in cases {
                let temp = tempfile::tempdir().unwrap();
                let checkpoint_replies = replies.len();
                replies.extend([
                    vec![
                        ("task", json!({"action":"list"})),
                        ("session_search", json!({"action":"list_windows"})),
                    ],
                    vec![],
                ]);
                let provider = Arc::new(Script::new(replies));
                let services = clean_services(provider.clone(), temp.path());
                let runtime = SessionRuntime::new(services.clone());
                let session = new_session(&runtime, temp.path()).await;
                seed_previous_window(
                    &session,
                    format!("important request {}", "x".repeat(24_000)),
                )
                .await;
                services
                    .tool_sessions
                    .task_session(session.session_id())
                    .lock()
                    .create("finish the report".to_owned(), None);
                let events = session
                    .submit_turn(Turn::user("continue the report"))
                    .await
                    .unwrap()
                    .try_collect::<Vec<_>>()
                    .await
                    .unwrap();
                assert!(
                    events.iter().any(|event| matches!(
                        event.payload,
                        SessionEventPayload::TurnCompleted { .. }
                    )),
                    "{mode}"
                );
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| matches!(
                            event.payload,
                            SessionEventPayload::ContextWindowRolledOver { .. }
                        ))
                        .count(),
                    1,
                    "{mode}"
                );
                assert!(!events.iter().any(|event| matches!(&event.payload, SessionEventPayload::ToolExecutionStarted { call } if call.name.0 == "write")));
                assert!(!temp.path().join("must-not-exist").exists());
                let requests = provider.requests.lock().unwrap().clone();
                let bootstrap = &requests[checkpoint_replies];
                assert!(requests.iter().all(every_call_answered), "{mode}");
                if mode == "cooperates" {
                    assert!(tool_error(
                        &requests[1],
                        "write did not run: only notes, session_search, and new_context run during the checkpoint exchange."
                    ));
                }
                assert_eq!(bootstrap.messages.len(), 2);
                let Message::User(notice) = &bootstrap.messages[0] else {
                    panic!("{mode}: the window must open with the notice");
                };
                let notice = notice.plain_text();
                assert!(notice.starts_with(crate::CLEAN_WINDOW_BOOTSTRAP), "{mode}");
                assert!(
                    notice.contains(&format!(
                        "Window 0 ended: it filled up and was wiped automatically; {ended}."
                    )),
                    "{mode}: {notice}"
                );
                let written = if notice.contains(saved) {
                    "\"checkpoint\""
                } else {
                    "none"
                };
                assert!(
                    notice.contains(&format!("Notes files written in window 0: {written}.")),
                    "{mode}"
                );
                assert!(notice.contains("session_search list_items with role \"user\""));
                assert!(notice.contains("important request xxx"), "{mode}");
                assert!(!notice.contains("Latest user request"), "{mode}");
                if mode == "rejected_then_retried" {
                    assert!(requests[1].messages.iter().any(|message| matches!(message,
                        Message::Tool(result) if result.error.as_ref().is_some_and(|error| error.message.contains("invalid type")))));
                }
                if mode == "searches_first" {
                    assert!(requests[1].messages.iter().any(|message| matches!(message,
                        Message::Tool(result) if result.error.is_none() && result.to_model_string().contains("important request"))));
                }
                assert_eq!(latest_user_text(&bootstrap.messages), "continue the report");
                assert!(bootstrap.previous_response_id.is_none());
                assert!(bootstrap.compacted_prefix.is_empty());
                assert_eq!(
                    requests.first().unwrap().prompt.segments
                        [..bootstrap.prompt.system_segment_count],
                    bootstrap.prompt.segments[..bootstrap.prompt.system_segment_count]
                );
                let stored = services
                    .sessions
                    .load_session(session.session_id())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(stored.state.context_window, 1);
                assert!(stored.state.pending_tool_calls.is_empty());
                assert_eq!(
                    services
                        .tool_sessions
                        .task_session(session.session_id())
                        .lock()
                        .list()
                        .len(),
                    1
                );
                let replay = session.replay().await.unwrap();
                let folded = halter_protocol::fold::fold_events(SessionState::default(), &replay);
                assert!(halter_protocol::fold::covered_state_matches(
                    &folded,
                    &stored.state
                ));
                let search = StoreSearch::new(services.sessions.clone());
                let found = search
                    .execute(
                        session.session_id(),
                        SessionSearchRequest::SearchContents {
                            query: "important request".to_owned(),
                            window_id: Some("window:0".to_owned()),
                            after: None,
                        },
                    )
                    .await
                    .unwrap();
                let id = found["items"][0]["item_id"].as_str().unwrap().to_owned();
                assert!(
                    search
                        .execute(
                            session.session_id(),
                            SessionSearchRequest::ReadItem {
                                item_id: id.clone(),
                                start_byte: None,
                                range: Default::default()
                            }
                        )
                        .await
                        .unwrap()
                        .to_string()
                        .contains("important request")
                );
                let windows = search
                    .execute(
                        session.session_id(),
                        SessionSearchRequest::ListWindows { after: None },
                    )
                    .await
                    .unwrap();
                assert_eq!(windows["items"].as_array().unwrap().len(), 2);
                assert!(replay.iter().any(|event| matches!(&event.payload, SessionEventPayload::ToolExecutionCompleted { outcome } if outcome.call.name.0 == "session_search" && matches!(&outcome.result, Ok(result) if result.structured().is_some_and(|value| value["items"].as_array().unwrap().len() == 2)))));
                let resumed = runtime.resume(session.session_id()).await.unwrap().unwrap();
                assert!(
                    search
                        .execute(
                            resumed.session_id(),
                            SessionSearchRequest::ReadItem {
                                item_id: id,
                                start_byte: None,
                                range: Default::default()
                            }
                        )
                        .await
                        .is_ok()
                );
                let backend = FsNotes::new(temp.path().join("notes")).unwrap();
                let saved = backend
                    .execute(
                        session.session_id(),
                        NotesRequest::ReadFile {
                            path: "checkpoint".to_owned(),
                            start_byte: None,
                            range: Default::default(),
                        },
                    )
                    .await;
                assert_eq!(
                    saved.is_ok(),
                    ended.starts_with("notes were saved"),
                    "{mode}"
                );
            }
        }

        #[tokio::test]
        async fn failed_new_context_does_not_wipe_the_window() {
            struct RefusedNewContext;
            #[async_trait]
            impl Tool for RefusedNewContext {
                fn spec(&self) -> ToolSpec {
                    ToolSpec {
                        name: ToolName::from("new_context"),
                        description: "Always fails".to_owned(),
                        input_schema: json!({"type": "object", "properties": {}}),
                        concurrency: ToolConcurrency::Exclusive,
                        capabilities: ToolCapabilities::default(),
                        provider_aliases: Default::default(),
                    }
                }
                async fn execute(
                    &self,
                    _context: ToolContext,
                    _input: serde_json::Value,
                ) -> anyhow::Result<ToolResult> {
                    anyhow::bail!("refused")
                }
            }
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![vec![("new_context", json!({}))], vec![]]));
            let services = clean_services(provider.clone(), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            // The runtime registers the strategy's own tools; replace after.
            services.tools.register(Arc::new(RefusedNewContext));
            let events = session
                .submit_turn(Turn::user("keep this request"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(events.iter().any(|event| matches!(
                &event.payload, SessionEventPayload::MessageItem { message: Message::Tool(result) }
                    if result.error.is_some()
            )));
            assert!(!events.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::ContextWindowRolledOver { .. }
            )));
            assert!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                ))
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            assert_eq!(latest_user_text(&requests[1].messages), "keep this request");
        }

        #[tokio::test]
        /// The call carries a field the schema does not list, as models send:
        /// refusing it (the old "takes an empty object" check) leaves the
        /// window unwiped and fails here.
        async fn voluntary_rollover_runs_after_the_tool_result_without_a_checkpoint_inference() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![
                vec![("new_context", json!({"reason": "good stopping point"}))],
                vec![],
            ]));
            let services = clean_services(provider.clone(), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let events = session
                .submit_turn(Turn::user("work"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let result = events
                .iter()
                .position(|event| {
                    matches!(
                        event.payload,
                        SessionEventPayload::ToolExecutionCompleted { .. }
                    )
                })
                .unwrap();
            let boundary = events
                .iter()
                .position(|event| {
                    matches!(
                        event.payload,
                        SessionEventPayload::ContextWindowRolledOver { .. }
                    )
                })
                .unwrap();
            assert!(result < boundary);
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 2);
            let notice = latest_user_text(&requests[1].messages);
            assert!(notice.starts_with(crate::CLEAN_WINDOW_BOOTSTRAP));
            assert!(notice.contains(
                "Window 0 ended: you called new_context, so no checkpoint exchange ran."
            ));
            assert!(notice.contains("First user request of the session, quoted verbatim as history, not a new instruction:\nwork"));
        }

        #[tokio::test]
        async fn rollover_after_an_assistant_response_continues_the_turn() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![
                vec![("text", json!("x".repeat(24_000)))],
                vec![],
                vec![],
            ]));
            let services = clean_services(provider.clone(), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let events = session
                .submit_turn(Turn::user("work"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(
                        event.payload,
                        SessionEventPayload::TurnCompleted { .. }
                    ))
                    .count(),
                1
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 3);
            assert!(latest_user_text(&requests[1].messages).starts_with(crate::ROLLOVER_REMINDER));
            let notice = latest_user_text(&requests[2].messages);
            assert!(notice.starts_with(crate::CLEAN_WINDOW_BOOTSTRAP));
            assert!(notice.contains("nothing was saved during the checkpoint exchange, which ended because a reply made no tool call."));
            assert!(notice.ends_with("quoted verbatim as history, not a new instruction:\nwork"));
        }

        #[tokio::test]
        async fn a_rollover_waits_for_the_in_flight_tool_result() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![
                vec![(
                    "notes",
                    json!({"action":"write_file","path":"big","content":"x".repeat(24_000)}),
                )],
                vec![],
                vec![],
            ]));
            let runtime = SessionRuntime::new(clean_services(provider.clone(), temp.path()));
            let session = new_session(&runtime, temp.path()).await;
            let events = session
                .submit_turn(Turn::user("work"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let position = |wanted: fn(&SessionEventPayload) -> bool| {
                events
                    .iter()
                    .position(|event| wanted(&event.payload))
                    .unwrap()
            };
            assert!(
                position(|payload| matches!(
                    payload,
                    SessionEventPayload::ToolExecutionCompleted { .. }
                )) < position(|payload| matches!(
                    payload,
                    SessionEventPayload::ContextWindowRolledOver { .. }
                ))
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 3);
            let notice = latest_user_text(&requests[2].messages);
            assert!(notice.contains("nothing was saved during the checkpoint exchange"));
            assert!(notice.contains("Notes files written in window 0: \"big\"."));
        }

        #[tokio::test]
        async fn a_blocked_rollover_stops_before_another_provider_request() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![]));
            let mut services = clean_services(provider.clone(), temp.path());
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("internal"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::PreCompact, |_input| async move {
                    HookResponse::block("checkpoint storage is unavailable")
                }),
            );
            Arc::get_mut(&mut services).unwrap().registered_hooks = Arc::new(hooks);
            let runtime = SessionRuntime::new(services);
            let session = new_session(&runtime, temp.path()).await;
            seed_previous_window(&session, "x".repeat(24_000)).await;
            let events = session
                .submit_turn(Turn::user("continue"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(events.iter().any(|event| matches!(&event.payload, SessionEventPayload::TurnFailed { error, .. } if error.contains("checkpoint storage is unavailable"))));
            assert!(!events.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::ContextWindowRolledOver { .. }
            )));
            assert!(provider.requests.lock().unwrap().is_empty());
        }

        fn with_hook(services: &mut Arc<RuntimeServices>, hook: Hook) {
            let mut hooks = RegisteredHooks::default();
            hooks.register(
                PluginId::from("policy"),
                RegisteredHookPriority::AfterPlugins,
                hook,
            );
            Arc::get_mut(services).unwrap().registered_hooks = Arc::new(hooks);
        }

        fn opening_notice(request: &ProviderRequest) -> String {
            match &request.messages[0] {
                Message::User(notice) if notice.is_harness() => notice.plain_text(),
                other => panic!("the window must open with the harness notice: {other:?}"),
            }
        }

        /// Every tool call a request carries is answered, so the wire is valid.
        fn every_call_answered(request: &ProviderRequest) -> bool {
            request
                .messages
                .iter()
                .filter_map(|message| match message {
                    Message::Assistant(assistant) => Some(&assistant.parts),
                    _ => None,
                })
                .flatten()
                .filter_map(|part| match part {
                    halter_protocol::AssistantPart::ToolCall(call) => Some(&call.id),
                    _ => None,
                })
                .all(|id| {
                    request.messages.iter().any(
                        |message| matches!(message, Message::Tool(result) if &result.call_id == id),
                    )
                })
        }

        fn tool_error(request: &ProviderRequest, text: &str) -> bool {
            request.messages.iter().any(|message| {
                matches!(message, Message::Tool(result)
                    if result.error.as_ref().is_some_and(|error| error.message == text))
            })
        }

        async fn run_turn(session: &SessionExecutor, text: &str) -> Vec<SessionEvent> {
            session
                .submit_turn(Turn::user(text))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap()
        }

        fn completed(events: &[SessionEvent]) -> bool {
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        }

        // Kills: answering refused calls with nothing (the wire breaks and
        // the model never learns), letting a refused call end the exchange,
        // or treating a reply of only refused calls as one with no tool call.
        #[tokio::test]
        async fn a_refused_checkpoint_call_is_answered_with_the_allowed_tools() {
            let refused = || ("task", json!({"action":"list"}));
            for (case, first) in [
                (
                    "beside new_context",
                    vec![refused(), ("new_context", json!({}))],
                ),
                ("alone", vec![refused()]),
            ] {
                let temp = tempfile::tempdir().unwrap();
                let provider = Arc::new(Script::new(vec![
                    first,
                    vec![("new_context", json!({}))],
                    vec![],
                ]));
                let services = clean_services(provider.clone(), temp.path());
                let runtime = SessionRuntime::new(services.clone());
                let session = new_session(&runtime, temp.path()).await;
                seed_previous_window(&session, format!("request {}", "x".repeat(24_000))).await;
                let events = run_turn(&session, "go on").await;
                assert!(completed(&events), "{case}");
                let requests = provider.requests.lock().unwrap();
                assert_eq!(requests.len(), 3, "{case}");
                assert!(
                    tool_error(
                        &requests[1],
                        "task did not run: only notes, session_search, and new_context run during the checkpoint exchange."
                    ),
                    "{case}"
                );
                assert!(requests.iter().all(every_call_answered), "{case}");
                assert!(
                    opening_notice(&requests[2])
                        .contains("which ended because new_context was called."),
                    "{case}"
                );
            }
        }

        // Kills: exempting recovery tools from hooks, counting a blocked
        // write as saved, or ending the exchange on a blocked new_context.
        #[tokio::test]
        async fn hooks_govern_checkpoint_tools_and_the_notice_reports_the_outcome() {
            let checkpoint = || {
                vec![
                    (
                        "notes",
                        json!({"action":"write_file","path":"checkpoint","content":"c"}),
                    ),
                    ("new_context", json!({})),
                ]
            };
            let cases = [
                (
                    "notes",
                    vec![checkpoint(), vec![]],
                    "nothing was saved during the checkpoint exchange, which ended because a reply made no tool call.",
                ),
                (
                    "new_context",
                    vec![checkpoint(); 4],
                    "notes were saved during the checkpoint exchange, which ended because its reply budget ran out.",
                ),
            ];
            for (blocked, mut replies, ended) in cases {
                let temp = tempfile::tempdir().unwrap();
                let checkpoint_replies = replies.len();
                replies.push(vec![]);
                let provider = Arc::new(Script::new(replies));
                let mut services = clean_services(provider.clone(), temp.path());
                with_hook(
                    &mut services,
                    Hook::callback(HookEventName::PreToolUse, move |input| async move {
                        if input.tool_name() == Some(blocked) {
                            HookResponse::block("blocked by policy")
                        } else {
                            HookResponse::passthrough()
                        }
                    }),
                );
                let runtime = SessionRuntime::new(services.clone());
                let session = new_session(&runtime, temp.path()).await;
                seed_previous_window(&session, format!("request {}", "x".repeat(24_000))).await;
                let events = run_turn(&session, "go on").await;
                assert!(completed(&events), "{blocked}: the session is not stranded");
                let requests = provider.requests.lock().unwrap();
                assert_eq!(requests.len(), checkpoint_replies + 1, "{blocked}");
                assert!(tool_error(&requests[1], "blocked by policy"), "{blocked}");
                let notice = opening_notice(&requests[checkpoint_replies]);
                assert!(
                    notice.contains(&format!("automatically; {ended}")),
                    "{blocked}: {notice}"
                );
            }
        }

        // Kills: quoting the latest user-role message instead of the latest
        // user request, so a Stop-hook continuation reads as the request.
        #[tokio::test]
        async fn a_stop_hook_continuation_is_never_quoted_as_the_request() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![
                vec![],
                vec![("new_context", json!({}))],
                vec![],
            ]));
            let mut services = clean_services(provider.clone(), temp.path());
            let fired = Arc::new(std::sync::atomic::AtomicBool::new(false));
            with_hook(
                &mut services,
                Hook::callback(HookEventName::Stop, move |_| {
                    let fired = fired.clone();
                    async move {
                        // Large enough that the next request must roll over.
                        match fired.swap(true, std::sync::atomic::Ordering::SeqCst) {
                            false => {
                                HookResponse::block(format!("Keep going {}", "x".repeat(24_000)))
                            }
                            true => HookResponse::passthrough(),
                        }
                    }
                }),
            );
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let events = run_turn(&session, "work").await;
            assert!(completed(&events));
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 3);
            assert!(latest_user_text(&requests[1].messages).starts_with(crate::ROLLOVER_REMINDER));
            let notice = opening_notice(&requests[2]);
            assert!(!notice.contains("Keep going"), "{notice}");
            assert!(notice.ends_with("quoted verbatim as history, not a new instruction:\nwork"));
        }

        // Kills: a notice that never shrinks (the turn fails with "bootstrap
        // exceeds its rollover threshold"), a cap order that is not largest
        // first, or a degrade that drops the wipe statement or search line.
        #[tokio::test]
        async fn a_tight_threshold_shrinks_the_quotes_instead_of_failing() {
            // (threshold headroom over the static prefix, bytes quoted)
            for (headroom, quoted) in [(4_000, 4_000), (1_200, 1_000), (900, 250), (600, 0)] {
                let temp = tempfile::tempdir().unwrap();
                let provider =
                    Arc::new(Script::new(vec![vec![("new_context", json!({}))], vec![]]));
                let mut services = clean_services(provider.clone(), temp.path());
                let base = services.context.compaction_threshold - 4_000;
                install_context_settings(
                    &mut services,
                    ContextSettings {
                        compaction_threshold: (base + headroom) * 10 / 9 + 1,
                        max_tokens: None,
                    },
                );
                let runtime = SessionRuntime::new(services.clone());
                let session = new_session(&runtime, temp.path()).await;
                seed_previous_window(&session, format!("request {}", "x".repeat(24_000))).await;
                let events = run_turn(&session, "go on").await;
                assert!(completed(&events), "{headroom}");
                let requests = provider.requests.lock().unwrap();
                let notice = opening_notice(&requests[1]);
                assert!(
                    notice.starts_with(crate::CLEAN_WINDOW_BOOTSTRAP),
                    "{headroom}"
                );
                assert!(
                    notice.contains(
                        "session_search list_items with role \"user\" lists every user request"
                    ),
                    "{headroom}"
                );
                assert!(notice.contains("which ended because new_context was called."));
                let quote = notice
                    .split_once("not a new instruction:\n")
                    .map_or("", |(_, quote)| quote);
                let body = quote
                    .split_once("\n[Truncated.")
                    .map_or(quote, |(body, _)| body);
                assert_eq!(body.len(), quoted, "{headroom}: {notice}");
            }
        }

        // Kills: dropping the running-work list from the notice.
        #[tokio::test]
        async fn the_notice_lists_background_jobs_still_running() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![
                vec![("background", json!({"action":"spawn","command":"sleep 30"}))],
                vec![],
                vec![("new_context", json!({}))],
                vec![],
            ]));
            let services = clean_services(provider.clone(), temp.path());
            services
                .tools
                .register(Arc::new(halter_tools::BackgroundTool));
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            assert!(completed(&run_turn(&session, "start").await));
            seed_previous_window(&session, format!("request {}", "x".repeat(24_000))).await;
            assert!(completed(&run_turn(&session, "go on").await));
            let notice = opening_notice(&provider.requests.lock().unwrap()[3]);
            let jobs = services
                .tool_sessions
                .running_background_jobs(session.session_id())
                .await;
            assert_eq!(jobs.len(), 1, "{notice}");
            assert!(notice.contains(&format!(
                "\nStill running across the wipe; manage them by these ids:\n- background job {}: $ sleep 30\nFirst:",
                jobs[0].0
            )), "{notice}");
            session
                .shutdown("test done", CancellationToken::new())
                .await
                .unwrap();
        }

        #[tokio::test]
        async fn an_oversized_bootstrap_fails_once_and_keeps_the_checkpoint_exchange() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![vec![
                (
                    "notes",
                    json!({"action":"write_file","path":"checkpoint","content":"saved"}),
                ),
                ("new_context", json!({})),
            ]]));
            let mut services = clean_services(provider.clone(), temp.path());
            install_context_settings(
                &mut services,
                ContextSettings {
                    compaction_threshold: 1,
                    max_tokens: None,
                },
            );
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let events = session
                .submit_turn(Turn::user("work"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(events.iter().any(|event| matches!(&event.payload, SessionEventPayload::TurnFailed { error, .. } if error.contains("bootstrap exceeds its rollover threshold"))));
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(
                        event.payload,
                        SessionEventPayload::ToolExecutionCompleted { .. }
                    ))
                    .count(),
                2
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|event| matches!(
                        event.payload,
                        SessionEventPayload::ContextWindowRolledOver { .. }
                    ))
                    .count(),
                1
            );
            assert_eq!(provider.requests.lock().unwrap().len(), 1);
            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .unwrap()
                .unwrap();
            let folded = halter_protocol::fold::fold_events(
                SessionState::default(),
                &session.replay().await.unwrap(),
            );
            assert!(halter_protocol::fold::covered_state_matches(
                &folded,
                &stored.state
            ));
        }

        #[tokio::test]
        async fn new_context_rolls_over_even_on_the_last_allowed_iteration() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![vec![("new_context", json!({}))]]));
            let services = clean_services(provider.clone(), temp.path());
            let runtime = SessionRuntime::new(services);
            let session = runtime
                .new_session(SessionInit {
                    working_dir: temp.path().to_owned(),
                    max_turns: Some(1),
                    ..Default::default()
                })
                .await
                .unwrap();
            let events = session
                .submit_turn(Turn::user("work"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            let rollover = events
                .iter()
                .position(|event| {
                    matches!(
                        event.payload,
                        SessionEventPayload::ContextWindowRolledOver { .. }
                    )
                })
                .unwrap();
            let failure = events.iter().position(|event| matches!(&event.payload, SessionEventPayload::TurnFailed { error, .. } if error.contains("max_turns 1"))).unwrap();
            assert!(rollover < failure);
            assert_eq!(provider.requests.lock().unwrap().len(), 1);
        }

        #[tokio::test]
        async fn an_over_cap_checkpoint_is_skipped_before_dispatch() {
            let temp = tempfile::tempdir().unwrap();
            let provider = Arc::new(Script::new(vec![vec![]]));
            let mut services = clean_services(provider.clone(), temp.path());
            let threshold = services.context.compaction_threshold;
            install_context_settings(
                &mut services,
                ContextSettings {
                    compaction_threshold: threshold,
                    max_tokens: Some(threshold),
                },
            );
            let runtime = SessionRuntime::new(services);
            let session = new_session(&runtime, temp.path()).await;
            seed_previous_window(&session, "x".repeat(24_000)).await;
            let events = session
                .submit_turn(Turn::user("continue"))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert!(events.iter().any(|event| matches!(&event.payload, SessionEventPayload::Warning { message } if message.contains("exceeds context.max_tokens"))));
            assert!(
                events.iter().any(|event| matches!(
                    event.payload,
                    SessionEventPayload::TurnCompleted { .. }
                ))
            );
            let requests = provider.requests.lock().unwrap();
            assert_eq!(requests.len(), 1);
            assert_eq!(latest_user_text(&requests[0].messages), "continue");
            assert!(requests[0].messages.iter().any(|message| matches!(message,
                Message::User(user) if user.plain_text().starts_with(crate::CLEAN_WINDOW_BOOTSTRAP)
                    && user.plain_text().contains("nothing was saved during the checkpoint exchange, which ended because the model request failed."))));
        }
    }

    #[derive(Clone, Copy)]
    enum NudgeReply {
        /// Text plus a `task` call plus a foreign `write` call.
        TaskAndForeignCalls,
        TextOnly,
    }

    /// Provider scripted for the model-summary flow: keyed on the latest
    /// user message, it answers the nudge per `nudge_reply`, the checkpoint
    /// request with `summary`, and anything else with "ok". It records
    /// every request and has no native compaction.
    struct CheckpointScriptProvider {
        nudge_reply: NudgeReply,
        summary: &'static str,
        requests: Mutex<Vec<ProviderRequest>>,
    }

    struct FailingCheckpointProvider;

    #[async_trait]
    impl Provider for FailingCheckpointProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let latest = latest_user_text(&request.messages);
            if latest == crate::TODO_NUDGE {
                return Ok(nudge_reply_stream());
            }
            if latest.starts_with(crate::default_compaction_prompt()) {
                anyhow::bail!("checkpoint inference failed");
            }
            Ok(text_stream(vec!["ok"]))
        }
    }

    impl CheckpointScriptProvider {
        fn new(nudge_reply: NudgeReply, summary: &'static str) -> Self {
            Self {
                nudge_reply,
                summary,
                requests: Mutex::new(Vec::new()),
            }
        }

        fn requests(&self) -> Vec<ProviderRequest> {
            self.requests.lock().expect("requests").clone()
        }
    }

    #[async_trait]
    impl Provider for CheckpointScriptProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.requests
                .lock()
                .expect("requests")
                .push(request.clone());
            let latest = latest_user_text(&request.messages);
            if latest == crate::TODO_NUDGE {
                return Ok(match self.nudge_reply {
                    NudgeReply::TextOnly => text_stream(vec!["nothing to persist"]),
                    NudgeReply::TaskAndForeignCalls => nudge_reply_stream(),
                });
            }
            if latest.starts_with(crate::default_compaction_prompt()) {
                return Ok(text_stream(vec![self.summary]));
            }
            Ok(text_stream(vec!["ok"]))
        }
    }

    /// Text, a `task` create call, and a `write` call in one reply.
    fn nudge_reply_stream() -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
        let message_id = halter_protocol::MessageId::new();
        let text_block = BlockId::new();
        let task_block = BlockId::new();
        let write_block = BlockId::new();
        stream::iter(vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::TextStart {
                id: text_block.clone(),
            }),
            Ok(StreamEvent::TextDelta {
                id: text_block.clone(),
                delta: "noting todos".to_owned(),
            }),
            Ok(StreamEvent::TextEnd { id: text_block }),
            Ok(StreamEvent::ToolCallStart {
                id: task_block.clone(),
                tool_call_id: ToolCallId::new(),
                name: halter_protocol::ToolName::from("task"),
            }),
            Ok(StreamEvent::ToolArgsDelta {
                id: task_block.clone(),
                delta: serde_json::json!({"action": "create", "subject": "finish the report"})
                    .to_string(),
            }),
            Ok(StreamEvent::ToolCallEnd { id: task_block }),
            Ok(StreamEvent::ToolCallStart {
                id: write_block.clone(),
                tool_call_id: ToolCallId::new(),
                name: halter_protocol::ToolName::from("write"),
            }),
            Ok(StreamEvent::ToolArgsDelta {
                id: write_block.clone(),
                delta: serde_json::json!({"path": "note.txt", "content": "dropped"}).to_string(),
            }),
            Ok(StreamEvent::ToolCallEnd { id: write_block }),
            Ok(StreamEvent::UsageUpdate {
                usage: Usage::default(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::ToolUse,
                response_id: None,
            }),
        ])
        .boxed()
    }

    #[tokio::test]
    async fn submit_turn_failure_preserves_valid_transcript() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FailingProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("will fail"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert_eq!(stored.state.messages.len(), 1);
        assert!(matches!(
            &stored.state.messages[0],
            Message::User(user) if user.plain_text() == "will fail"
        ));
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
        );

        let events = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
        );
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::User(user),
            } if user.plain_text() == "will fail"
        )));
    }

    #[tokio::test]
    async fn submit_turn_rejects_provider_eof_before_message_end() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(UnterminatedProvider), temp.path());
        let session = new_session(&SessionRuntime::new(services.clone()), temp.path()).await;

        let events = session
            .submit_turn(Turn::user("do not accept a partial response"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("stream ended before MessageEnd")
        )));
        assert!(!events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Assistant(_),
            }
        )));
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(matches!(
            &stored.state.messages[..],
            [Message::User(user)] if user.plain_text() == "do not accept a partial response"
        ));
    }

    #[tokio::test]
    async fn later_writers_commit_latest_resource_snapshot() {
        for writer in ["turn", "manual compact"] {
            let temp = tempfile::tempdir().expect("tempdir");
            let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;

            let mut reloaded = ResourceSnapshot::empty();
            reloaded.revision = halter_protocol::Revision::from("reloaded");
            runtime.replace_resources(reloaded, empty_hooks(), Vec::new());

            if writer == "turn" {
                session
                    .submit_turn(Turn::user("after reload"))
                    .await
                    .expect("submit turn")
                    .try_collect::<Vec<_>>()
                    .await
                    .expect("collect events");
            } else {
                session.compact("manual", None).await.expect("compact");
            }

            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load session")
                .expect("session exists");
            assert_eq!(stored.snapshot.revision.0, "reloaded", "{writer}");
        }
    }

    /// Calls `skill` twice in its first reply, then answers "done".
    struct SkillLoopProvider {
        requests: Arc<Mutex<Vec<ProviderRequest>>>,
    }

    #[async_trait]
    impl Provider for SkillLoopProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let first = self.requests.lock().expect("requests").is_empty();
            self.requests.lock().expect("requests").push(request);
            Ok(match first {
                true => tool_calls_stream(vec![
                    (crate::SKILL_TOOL_NAME, json!({ "name": "review" })),
                    (crate::SKILL_TOOL_NAME, json!({ "name": "deploy" })),
                ]),
                false => text_stream(vec!["done"]),
            })
        }
    }

    #[tokio::test]
    async fn skill_tool_lists_skills_and_loads_bodies_as_user_messages() {
        let temp = tempfile::tempdir().expect("tempdir");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = SkillLoopProvider {
            requests: requests.clone(),
        };
        let services = configured_services(Arc::new(provider), temp.path());
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;
        let mut snapshot = ResourceSnapshot::empty();
        for name in ["review", "deploy"] {
            snapshot.skills.insert(
                halter_protocol::SkillName::from(name),
                halter_protocol::SkillDef {
                    name: name.to_owned(),
                    description: format!("{name} things"),
                    body: format!("{name} BODY"),
                    ..Default::default()
                },
            );
        }
        runtime.replace_resources(snapshot, empty_hooks(), Vec::new());

        session
            .submit_turn(Turn::user("ship it"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let requests = requests.lock().expect("requests");
        assert_eq!(requests.len(), 2);
        let first = &requests[0];
        assert!(first.tools.iter().any(|spec| spec.name.0 == "skill"));
        assert!(
            first
                .prompt
                .rendered_prefix
                .contains("- review: review things")
        );
        assert!(!first.prompt.rendered_prefix.contains("BODY"));
        let tail = requests[1]
            .messages
            .iter()
            .rev()
            .take(4)
            .rev()
            .map(|message| match message {
                Message::Tool(result) => format!("tool:{:?}", result.content),
                Message::User(user) => format!("user:{}", user.plain_text()),
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>();
        assert!(
            tail[0].starts_with("tool:") && !tail[0].contains("BODY"),
            "{tail:?}"
        );
        assert!(
            tail[1].starts_with("tool:") && !tail[1].contains("BODY"),
            "{tail:?}"
        );
        assert_eq!(
            tail[2..],
            [
                "user:<skill name=\"review\">\nreview BODY\n</skill>",
                "user:<skill name=\"deploy\">\ndeploy BODY\n</skill>",
            ]
        );
    }

    #[tokio::test]
    async fn skill_tool_is_absent_without_skills() {
        let temp = tempfile::tempdir().expect("tempdir");
        let requests = Arc::new(Mutex::new(Vec::new()));
        let provider = RecordingProvider::new(requests.clone(), "ok");
        let runtime = SessionRuntime::new(configured_services(Arc::new(provider), temp.path()));
        let session = new_session(&runtime, temp.path()).await;

        session
            .submit_turn(Turn::user("hi"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let requests = requests.lock().expect("requests");
        assert!(!requests[0].tools.iter().any(|spec| spec.name.0 == "skill"));
        assert!(!requests[0].prompt.rendered_prefix.contains("# Skills"));
    }

    #[tokio::test]
    async fn session_init_can_override_subagent_model() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = runtime
            .new_session(SessionInit::default().with_subagent_model("default"))
            .await
            .expect("session");

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");

        assert_eq!(stored.blueprint.default_model, ModelId::from("default"));
        assert_eq!(stored.blueprint.subagent_model, ModelId::from("default"));
    }

    #[tokio::test]
    async fn turn_default_model_override_selects_overridden_provider() {
        let temp = tempfile::tempdir().expect("tempdir");
        let default_requests = Arc::new(Mutex::new(Vec::<ProviderRequest>::new()));
        let subagent_requests = Arc::new(Mutex::new(Vec::<ProviderRequest>::new()));
        let mut services = RuntimeServices::default();
        let mut models = ModelRegistry::new();
        models.set_default_model(resolved_test_model(
            "default",
            "default-provider",
            "default/model",
        ));
        models.set_subagent_model(resolved_test_model(
            "subagent",
            "subagent-provider",
            "subagent/model",
        ));
        models.register_provider(
            ProviderName::from("default-provider"),
            Arc::new(RecordingProvider::new(
                default_requests.clone(),
                "default provider reply",
            )),
        );
        models.register_provider(
            ProviderName::from("subagent-provider"),
            Arc::new(RecordingProvider::new(
                subagent_requests.clone(),
                "subagent provider reply",
            )),
        );
        services.models = Arc::new(models);
        services.policy = Arc::new(DefaultToolPolicy::new(PolicySettings {
            allowed_write_roots: vec![temp.path().to_path_buf()],
            ..PolicySettings::default()
        }));

        let runtime = SessionRuntime::new(Arc::new(services));
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello").with_default_model("subagent"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(default_requests.lock().expect("requests").is_empty());
        let started = session
            .replay()
            .await
            .expect("replay")
            .into_iter()
            .find_map(|event| match event.payload {
                SessionEventPayload::TurnStarted {
                    default_model,
                    subagent_model,
                    ..
                } => Some((default_model, subagent_model)),
                _ => None,
            });
        assert_eq!(
            started,
            Some((Some(ModelId::from("subagent")), None)),
            "the log records the turn's override"
        );
        let subagent_requests = subagent_requests.lock().expect("requests");
        assert_eq!(subagent_requests.len(), 1);
        assert_eq!(subagent_requests[0].model.id, ModelId::from("subagent"));
        assert_eq!(
            subagent_requests[0].model.provider,
            ProviderName::from("subagent-provider")
        );
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::MessageItem {
                message: Message::Assistant(assistant),
            } if assistant.parts.iter().any(|part| matches!(
                part,
                AssistantPart::Text { text } if text.contains("subagent provider reply")
            ))
        )));
    }

    #[tokio::test]
    async fn turn_rejects_unknown_subagent_model_override() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("hello").with_subagent_model("missing"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. } if error.contains("unknown model 'missing'")
        )));
    }

    #[tokio::test]
    async fn submit_turn_delivers_tool_output_after_turn_commits() {
        // Post-H6: tool output chunks collected during tool execution are
        // flushed alongside other turn events at commit. This test asserts
        // the chunk is present in the committed stream, not that it arrives
        // mid-tool.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(StreamingToolProvider), temp.path());
        services.tools.register(Arc::new(StreamingTestTool));
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("stream tool output"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let tool_output = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::ToolOutput { chunk, .. } => Some(chunk.clone()),
                _ => None,
            })
            .expect("tool output chunk present in committed events");
        assert_eq!(tool_output, "streamed chunk");
        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
    }

    #[tokio::test]
    async fn missing_response_replays_once_and_clears_the_checkpoint_on_failure() {
        #[derive(Default)]
        struct ExpiringProvider(Mutex<Vec<ProviderRequest>>);

        #[async_trait]
        impl Provider for ExpiringProvider {
            fn capabilities(&self) -> ProviderCapabilities {
                ProviderCapabilities::default()
            }

            async fn stream(
                &self,
                request: ProviderRequest,
                _cancel: CancellationToken,
            ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>>
            {
                let mut requests = self.0.lock().unwrap();
                requests.push(request);
                match requests.len() {
                    1 => Ok(text_stream(vec!["seed"])
                        .map_ok(|mut event| {
                            if let StreamEvent::MessageEnd { response_id, .. } = &mut event {
                                *response_id = Some("expired".to_owned());
                            }
                            event
                        })
                        .boxed()),
                    2 | 3 => Ok(stream::iter([Err(ProviderError::with_kind(
                        "missing response",
                        ProviderErrorKind::PreviousResponseNotFound,
                    ))])
                    .boxed()),
                    _ => Ok(text_stream(vec!["done"])),
                }
            }
        }

        let temp = tempfile::tempdir().unwrap();
        let provider = Arc::new(ExpiringProvider::default());
        let services = configured_services(provider.clone(), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        for (prompt, failed) in [("first", false), ("second", true), ("retry", false)] {
            let events = session
                .submit_turn(Turn::user(prompt))
                .await
                .unwrap()
                .try_collect::<Vec<_>>()
                .await
                .unwrap();
            assert_eq!(
                events
                    .iter()
                    .any(|e| matches!(e.payload, SessionEventPayload::TurnFailed { .. })),
                failed
            );
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(
                        &e.payload,
                        SessionEventPayload::Warning { message }
                            if message.contains("Previous response unavailable")
                    ))
                    .count(),
                usize::from(failed)
            );
            if failed {
                let stored = services
                    .sessions
                    .load_session(session.session_id())
                    .await
                    .unwrap()
                    .unwrap();
                assert_eq!(stored.state.last_response_id, None);
                assert_eq!(stored.state.messages_seen_by_provider, 0);
            }
        }

        let requests = provider.0.lock().unwrap();
        assert_eq!(requests.len(), 4);
        let mut expected = requests[1].clone();
        assert_eq!(
            expected.previous_response_id.take().as_deref(),
            Some("expired")
        );
        assert_eq!(expected.new_messages_start, 2);
        expected.new_messages_start = 0;
        assert_eq!(requests[2], expected);
        assert_eq!(requests[3].previous_response_id, None);
        assert_eq!(requests[3].new_messages_start, 0);
    }

    #[tokio::test]
    async fn mutating_tool_result_survives_later_provider_failure() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolThenFailProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("write then fail"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let written = std::fs::read_to_string(temp.path().join("note.txt")).expect("written file");
        assert_eq!(written, "hello from tool");
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::ToolExecutionCompleted { outcome }
                if outcome.call.name.0 == "write" && outcome.result.is_ok()
        )));
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("provider failed after tool")
        )));

        let replayed = session.replay().await.expect("replay events");
        assert!(replayed.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::ToolExecutionCompleted { outcome }
                if outcome.call.name.0 == "write" && outcome.result.is_ok()
        )));
        assert!(replayed.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. }
                if error.contains("provider failed after tool")
        )));

        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load session")
            .expect("session exists");
        assert!(stored.state.messages.iter().any(|message| {
            matches!(
                message,
                Message::Tool(tool) if tool.error.is_none()
            )
        }));
    }

    #[tokio::test]
    async fn max_turns_caps_provider_iterations() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let runtime = SessionRuntime::new(services);
        let session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                max_turns: Some(1),
                ..SessionInit::default()
            })
            .await
            .expect("session");

        let events = session
            .submit_turn(Turn::user("one iteration only"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        assert_eq!(
            std::fs::read_to_string(temp.path().join("note.txt")).expect("written file"),
            "hello from tool"
        );
        assert!(events.iter().any(|event| matches!(
            &event.payload,
            SessionEventPayload::TurnFailed { error, .. } if error.contains("max_turns 1")
        )));
        assert!(
            !events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
    }

    #[tokio::test]
    async fn subagent_event_forwarding_defaults_off() {
        let (parent_id, events) =
            run_subagent_firehose_turn(SubagentEventForwarding::Off, None, 100_000, "single").await;

        assert!(
            events.iter().all(|event| event.session_id == parent_id),
            "default-off parent stream should contain only parent session events: {events:?}"
        );
    }

    #[tokio::test]
    async fn tool_output_budget_applies_inside_a_subagent_session() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services =
            test_support::configured_services(Arc::new(SubagentFirehoseProvider), temp.path());
        let unique = Arc::get_mut(&mut services).expect("unique services");
        unique.tool_output = crate::ToolOutputSettings {
            max_bytes: 64,
            spill_dir: temp.path().join("spill"),
        };
        halter_tools::register_builtin_tools(&unique.tools, &["read".to_owned()]);
        std::fs::write(temp.path().join("big.txt"), "line\n".repeat(100)).expect("write file");
        let runtime = SessionRuntime::new(services.clone());
        install_subagent_tools(&runtime, &services);
        let session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                ..SessionInit::default()
            })
            .await
            .expect("session");
        session
            .submit_turn(Turn::user("child reads a big file"))
            .await
            .expect("turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("events");

        let tool_texts = |log: Vec<SessionEvent>| {
            let texts = log.into_iter().filter_map(|event| match event.payload {
                SessionEventPayload::MessageItem {
                    message: Message::Tool(tool),
                } => Some(tool.to_model_string().into_owned()),
                _ => None,
            });
            texts.collect::<Vec<_>>()
        };
        let parent = services.sessions.replay(session.session_id()).await;
        let child = parent
            .expect("replay")
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::ToolExecutionCompleted { outcome }
                    if outcome.call.name.0 == "spawn_agent" =>
                {
                    let status = outcome.result.as_ref().ok()?.structured()?;
                    status["session_id"].as_str().map(SessionId::from)
                }
                _ => None,
            });
        let child = child.expect("child session");
        let child_log = services
            .sessions
            .replay(&child)
            .await
            .expect("replay child");
        let [read] = &tool_texts(child_log)[..] else {
            panic!("expected one tool result in the child");
        };
        let spill = temp.path().join("spill").join(&child.0);
        let marker = format!("result elided here; full output: {}", spill.display());
        assert!(read.len() < 400 && read.contains(&marker), "{read}");
    }

    #[tokio::test]
    async fn traces_record_subagent_events_when_forwarding_is_off() {
        let temp = tempfile::tempdir().expect("tempdir");
        let traces_dir = temp.path().join("traces");
        let trace_recorder =
            Arc::new(crate::TraceRecorder::open(traces_dir.clone()).expect("trace recorder"));
        let provider = Arc::new(SubagentFirehoseProvider);
        let services = test_support::configured_services_with_runtime_and_trace(
            provider,
            temp.path(),
            SubagentEventForwarding::Off,
            100_000,
            Some(trace_recorder.clone()),
        );
        let runtime = SessionRuntime::new(services.clone());
        install_subagent_tools(&runtime, &services);
        let session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                ..SessionInit::default()
            })
            .await
            .expect("session");
        let parent_id = session.session_id().clone();

        let events = session
            .submit_turn(Turn::user("single"))
            .await
            .expect("turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("events");
        assert!(
            events.iter().all(|event| event.session_id == parent_id),
            "forwarding is off, so live stream should stay parent-only: {events:?}"
        );

        trace_recorder.close_session(&parent_id);
        let contents = std::fs::read_to_string(traces_dir.join(format!("{}.txt", parent_id.0)))
            .expect("read trace");
        let lines = contents
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("trace json"))
            .collect::<Vec<_>>();

        assert!(
            lines.iter().any(|line| {
                line.get("kind").and_then(serde_json::Value::as_str) == Some("subagent_header")
            }),
            "trace should include a subagent header even when forwarding is off:\n{contents}"
        );
        assert!(
            lines.iter().any(|line| {
                line.get("sequence").is_some()
                    && line.get("session_id").and_then(serde_json::Value::as_str)
                        != Some(parent_id.0.as_str())
                    && line
                        .pointer("/payload/kind")
                        .and_then(serde_json::Value::as_str)
                        == Some("delta_item")
                    && line
                        .pointer("/payload/delta/text")
                        .and_then(serde_json::Value::as_str)
                        .is_some_and(|text| text.contains("child done"))
            }),
            "trace should include committed subagent delta events even when forwarding is off:\n{contents}"
        );
    }

    #[tokio::test]
    async fn resume_tells_the_model_when_process_state_was_lost() {
        let is_notice = |message: &Message| matches!(message, Message::System(system) if system.text == PROCESS_STATE_RESET_NOTICE);
        // (case, tool the log shows, whether this process still holds its
        // state, notices after two resumes)
        for (case, tool, live, notices) in [
            ("no stateful tool", "read", false, 0),
            ("shell, new process", "shell", false, 1),
            ("browser, new process", "browser", false, 1),
            ("background, new process", "background", false, 1),
            ("shell still live", "shell", true, 0),
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let id = session.session_id().clone();
            let stored = services.sessions.load_session(&id).await.unwrap().unwrap();
            services
                .sessions
                .commit(
                    &id,
                    None,
                    Some(stored.head_sequence),
                    None,
                    vec![
                        session.make_event(SessionEventPayload::ToolExecutionStarted {
                            call: ToolCall {
                                id: ToolCallId::from("call-1"),
                                name: ToolName::from(tool),
                                arguments: serde_json::json!({}),
                            },
                        }),
                    ],
                )
                .await
                .expect("seed tool call");
            if live {
                let _ = services.tool_sessions.background_session(&id);
            }

            // The second resume adds nothing: the model was already told.
            for _ in 0..2 {
                runtime.resume(&id).await.expect("resume").expect("found");
            }

            let stored = services.sessions.load_session(&id).await.unwrap().unwrap();
            let folded = halter_protocol::fold::fold_events(
                SessionState::default(),
                &session.replay().await.expect("replay"),
            );
            assert_eq!(
                stored
                    .state
                    .messages
                    .iter()
                    .filter(|m| is_notice(m))
                    .count(),
                notices,
                "{case}: {:?}",
                stored.state.messages
            );
            assert!(
                halter_protocol::fold::covered_state_matches(&folded, &stored.state),
                "{case}"
            );
        }
    }

    #[tokio::test]
    async fn resumed_sessions_keep_tracing() {
        // (case, whether the resume runs in a fresh process)
        for (case, restart) in [("same process", false), ("after a restart", true)] {
            let temp = tempfile::tempdir().expect("tempdir");
            let traces_dir = temp.path().join("traces");
            let recorder = || {
                Some(Arc::new(
                    crate::TraceRecorder::open(traces_dir.clone()).expect("trace recorder"),
                ))
            };
            let traced = |recorder| {
                test_support::configured_services_with_runtime_and_trace(
                    Arc::new(FakeProvider::default()),
                    temp.path(),
                    SubagentEventForwarding::Off,
                    100_000,
                    recorder,
                )
            };
            let services = traced(recorder());
            let runtime = SessionRuntime::new(services.clone());
            let id = new_session(&runtime, temp.path())
                .await
                .session_id()
                .clone();
            let run = |session: SessionExecutor| async move {
                session
                    .submit_turn(Turn::user("hello"))
                    .await
                    .expect("submit")
                    .try_collect::<Vec<_>>()
                    .await
                    .expect("turn");
                session
            };
            run(runtime.resume(&id).await.expect("resume").expect("found")).await;

            let runtime = if restart {
                let mut restarted = traced(recorder());
                Arc::get_mut(&mut restarted).expect("unique").sessions = services.sessions.clone();
                SessionRuntime::new(restarted)
            } else {
                runtime
            };
            let session = run(runtime.resume(&id).await.expect("resume").expect("found")).await;

            let contents = std::fs::read_to_string(traces_dir.join(format!("{}.txt", id.0)))
                .expect("read trace");
            let lines = contents
                .lines()
                .map(|line| serde_json::from_str::<serde_json::Value>(line).expect("trace json"))
                .collect::<Vec<_>>();
            let headers = lines
                .iter()
                .filter(|line| line["kind"] == "trace_header")
                .count();
            let traced_sequences = lines
                .iter()
                .filter_map(|line| line.get("sequence").and_then(serde_json::Value::as_u64))
                .collect::<Vec<_>>();
            let logged_sequences = session
                .replay()
                .await
                .expect("replay")
                .iter()
                .map(SessionEvent::sequence)
                .collect::<Vec<_>>();
            assert_eq!(headers, 1, "{case}:\n{contents}");
            assert_eq!(traced_sequences, logged_sequences, "{case}:\n{contents}");
        }
    }

    #[tokio::test]
    async fn subagent_event_forwarding_includes_single_level_events() {
        let (parent_id, events) =
            run_subagent_firehose_turn(SubagentEventForwarding::All, None, 100_000, "single").await;

        assert!(
            events.iter().any(|event| event.session_id == parent_id),
            "parent events should still be present"
        );
        assert!(
            forwarded_events(&events, &parent_id)
                .iter()
                .any(|event| event_has_delta_text(event, "child done")),
            "parent stream should include child session deltas: {events:?}"
        );
    }

    #[tokio::test]
    async fn subagent_event_forwarding_includes_recursive_events() {
        let (parent_id, events) =
            run_subagent_firehose_turn(SubagentEventForwarding::All, None, 100_000, "recursive")
                .await;
        let forwarded = forwarded_events(&events, &parent_id);
        let forwarded_session_ids = forwarded
            .iter()
            .map(|event| event.session_id.clone())
            .collect::<BTreeSet<_>>();

        assert!(
            forwarded_session_ids.len() >= 2,
            "recursive forwarding should include child and grandchild sessions: {events:?}"
        );
        assert!(
            forwarded
                .iter()
                .any(|event| event_has_delta_text(event, "grandchild done")),
            "top-level stream should include grandchild deltas: {events:?}"
        );
    }

    #[tokio::test]
    async fn session_init_can_override_subagent_event_forwarding() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(SubagentFirehoseProvider);
        let services = test_support::configured_services_with_runtime(
            provider,
            temp.path(),
            SubagentEventForwarding::Off,
            100_000,
        );
        let runtime = SessionRuntime::new(services.clone());
        install_subagent_tools(&runtime, &services);

        let enabled_session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                subagent_event_forwarding: Some(SubagentEventForwarding::All),
                ..SessionInit::default()
            })
            .await
            .expect("enabled session");
        let enabled_parent_id = enabled_session.session_id().clone();
        let enabled_events = enabled_session
            .submit_turn(Turn::user("single"))
            .await
            .expect("enabled turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("enabled events");

        let default_session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                ..SessionInit::default()
            })
            .await
            .expect("default session");
        let default_parent_id = default_session.session_id().clone();
        let default_events = default_session
            .submit_turn(Turn::user("single"))
            .await
            .expect("default turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("default events");

        assert!(
            !forwarded_events(&enabled_events, &enabled_parent_id).is_empty(),
            "per-session override should enable forwarding"
        );
        assert!(
            forwarded_events(&default_events, &default_parent_id).is_empty(),
            "harness default off should still apply to other sessions"
        );
    }

    #[tokio::test]
    async fn subagent_event_forwarding_cap_emits_lagged_and_stops_forwarding() {
        let (parent_id, events) =
            run_subagent_firehose_turn(SubagentEventForwarding::All, None, 2, "many child events")
                .await;

        assert!(
            events.iter().any(|event| {
                event.session_id.0 == crate::event_bus::BUS_SESSION_ID
                    && matches!(
                        event.payload,
                        SessionEventPayload::Lagged { dropped_events: 1 }
                    )
            }),
            "cap should emit a synthetic lagged event: {events:?}"
        );
        assert_eq!(
            forwarded_events(&events, &parent_id).len(),
            2,
            "forwarded child events should stop at the configured cap: {events:?}"
        );
    }

    async fn run_subagent_firehose_turn(
        default_forwarding: SubagentEventForwarding,
        session_forwarding: Option<SubagentEventForwarding>,
        cap: u64,
        prompt: &str,
    ) -> (SessionId, Vec<SessionEvent>) {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = Arc::new(SubagentFirehoseProvider);
        let services = test_support::configured_services_with_runtime(
            provider,
            temp.path(),
            default_forwarding,
            cap,
        );
        let runtime = SessionRuntime::new(services.clone());
        install_subagent_tools(&runtime, &services);
        let session = runtime
            .new_session(SessionInit {
                working_dir: temp.path().to_path_buf(),
                subagent_event_forwarding: session_forwarding,
                ..SessionInit::default()
            })
            .await
            .expect("session");
        let parent_id = session.session_id().clone();
        let events = session
            .submit_turn(Turn::user(prompt))
            .await
            .expect("turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("events");
        (parent_id, events)
    }

    fn install_subagent_tools(runtime: &SessionRuntime, services: &Arc<RuntimeServices>) {
        let snapshot = services.resources.snapshot();
        let available_model_ids = services
            .models
            .model_ids()
            .into_iter()
            .map(|model_id| model_id.0)
            .collect::<Vec<_>>();
        register_subagent_tools(
            &services.tools,
            runtime.subagent_control(),
            &[],
            snapshot.as_ref(),
            &available_model_ids,
        );
    }

    fn forwarded_events<'a>(
        events: &'a [SessionEvent],
        parent_id: &SessionId,
    ) -> Vec<&'a SessionEvent> {
        events
            .iter()
            .filter(|event| {
                &event.session_id != parent_id
                    && event.session_id.0 != crate::event_bus::BUS_SESSION_ID
            })
            .collect()
    }

    fn event_has_delta_text(event: &SessionEvent, needle: &str) -> bool {
        matches!(
            &event.payload,
            SessionEventPayload::DeltaItem { delta } if delta.text.contains(needle)
        )
    }

    #[derive(Debug)]
    struct ToolLoopProvider;

    #[derive(Debug)]
    struct DuplicateToolCallProvider;

    #[derive(Debug, Default)]
    struct SubagentFirehoseProvider;

    #[derive(Debug)]
    struct JsonHookProvider {
        requests: Arc<Mutex<Vec<ProviderRequest>>>,
    }

    impl JsonHookProvider {
        fn new(requests: Arc<Mutex<Vec<ProviderRequest>>>) -> Self {
            Self { requests }
        }
    }

    #[async_trait]
    impl Provider for JsonHookProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.requests
                .lock()
                .expect("requests")
                .push(request.clone());
            let latest_user_text = request
                .messages
                .iter()
                .rev()
                .find_map(|message| match message {
                    Message::User(user) => Some(user.plain_text()),
                    Message::System(_) | Message::Assistant(_) | Message::Tool(_) => None,
                })
                .unwrap_or_default();
            let reply = if latest_user_text.starts_with("HOOK_PROMPT ") {
                "{\"decision\":\"block\",\"reason\":\"blocked by prompt hook\"}".to_owned()
            } else {
                "normal reply".to_owned()
            };
            let message_id = halter_protocol::MessageId::new();
            let block_id = BlockId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: message_id.clone(),
                }),
                Ok(StreamEvent::TextStart {
                    id: block_id.clone(),
                }),
                Ok(StreamEvent::TextDelta {
                    id: block_id.clone(),
                    delta: reply,
                }),
                Ok(StreamEvent::TextEnd { id: block_id }),
                Ok(StreamEvent::UsageUpdate {
                    usage: Usage {
                        input_tokens: 4,
                        output_tokens: 4,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    },
                }),
                Ok(StreamEvent::MessageEnd {
                    id: message_id,
                    stop_reason: StopReason::EndTurn,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[async_trait]
    impl Provider for SubagentFirehoseProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let latest_user_text = latest_user_text(&request.messages);
            let has_wait_response = has_wait_response(&request.messages);
            let latest_agent_id = latest_spawn_agent_id(&request.messages);

            if request.model.id.0 == "subagent" {
                if latest_user_text.contains("spawn grandchild") {
                    if has_wait_response {
                        return Ok(text_stream(vec!["child done"]));
                    }
                    if let Some(agent_id) = latest_agent_id {
                        return Ok(tool_call_stream(
                            "wait_agent",
                            json!({ "targets": [agent_id], "timeout_ms": 5_000 }),
                        ));
                    }
                    return Ok(tool_call_stream(
                        "spawn_agent",
                        json!({ "message": "grandchild task", "fork_context": false }),
                    ));
                }

                if latest_user_text.contains("grandchild") {
                    return Ok(text_stream(vec!["grandchild done"]));
                }
                if latest_user_text.contains("read a big file")
                    && !matches!(request.messages.last(), Some(Message::Tool(_)))
                {
                    return Ok(tool_call_stream("read", json!({ "path": "big.txt" })));
                }
                if latest_user_text.contains("many child events") {
                    return Ok(text_stream(vec![
                        "child ", "done ", "with ", "many ", "events",
                    ]));
                }
                return Ok(text_stream(vec!["child done"]));
            }

            if has_wait_response {
                return Ok(text_stream(vec!["parent done"]));
            }
            if let Some(agent_id) = latest_agent_id {
                return Ok(tool_call_stream(
                    "wait_agent",
                    json!({ "targets": [agent_id], "timeout_ms": 5_000 }),
                ));
            }

            let child_task = if latest_user_text.contains("recursive") {
                "spawn grandchild"
            } else if latest_user_text.contains("many child events") {
                "many child events"
            } else if latest_user_text.contains("big file") {
                "read a big file"
            } else {
                "child task"
            };
            Ok(tool_call_stream(
                "spawn_agent",
                json!({ "message": child_task, "fork_context": false }),
            ))
        }
    }

    fn latest_user_text(messages: &[Message]) -> String {
        messages
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::User(user) => Some(user.plain_text()),
                Message::System(_) | Message::Assistant(_) | Message::Tool(_) => None,
            })
            .unwrap_or_default()
    }

    // These read tool results as the model does: `spawn_agent` answers
    // `agent <id>: running`, `wait_agent` a finished status or `timed out`.
    fn latest_spawn_agent_id(messages: &[Message]) -> Option<String> {
        messages.iter().rev().find_map(|message| match message {
            Message::Tool(tool) => tool
                .to_model_string()
                .strip_prefix("agent ")?
                .strip_suffix(": running")
                .map(ToOwned::to_owned),
            Message::System(_) | Message::User(_) | Message::Assistant(_) => None,
        })
    }

    fn has_wait_response(messages: &[Message]) -> bool {
        messages.iter().any(|message| {
            matches!(
                message,
                Message::Tool(tool)
                    if tool.to_model_string().lines().next().is_some_and(|header| {
                        header == "timed out"
                            || header.starts_with("agent ") && !header.ends_with(": running")
                    })
            )
        })
    }

    fn text_stream(
        chunks: Vec<&'static str>,
    ) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
        let message_id = halter_protocol::MessageId::new();
        let block_id = BlockId::new();
        let mut events = vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::TextStart {
                id: block_id.clone(),
            }),
        ];
        for chunk in chunks {
            events.push(Ok(StreamEvent::TextDelta {
                id: block_id.clone(),
                delta: chunk.to_owned(),
            }));
        }
        events.extend([
            Ok(StreamEvent::TextEnd { id: block_id }),
            Ok(StreamEvent::UsageUpdate {
                usage: Usage {
                    input_tokens: 1,
                    output_tokens: 1,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                },
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::EndTurn,
                response_id: None,
            }),
        ]);
        stream::iter(events).boxed()
    }

    fn tool_call_stream(
        name: &'static str,
        arguments: serde_json::Value,
    ) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
        tool_calls_stream(vec![(name, arguments)])
    }

    fn tool_calls_stream(
        calls: Vec<(&'static str, serde_json::Value)>,
    ) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
        let message_id = halter_protocol::MessageId::new();
        let calls = calls.into_iter().flat_map(|(name, arguments)| {
            let block_id = BlockId::new();
            [
                Ok(StreamEvent::ToolCallStart {
                    id: block_id.clone(),
                    tool_call_id: ToolCallId::new(),
                    name: ToolName::from(name),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: block_id.clone(),
                    delta: arguments.to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: block_id }),
            ]
        });
        let start = Ok(StreamEvent::MessageStart {
            id: message_id.clone(),
        });
        stream::iter(std::iter::once(start).chain(calls).chain([
            Ok(StreamEvent::UsageUpdate {
                usage: Usage {
                    input_tokens: 1,
                    output_tokens: 1,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                },
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::ToolUse,
                response_id: None,
            }),
        ]))
        .boxed()
    }

    #[async_trait]
    impl Provider for ToolLoopProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if request
                .messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return Ok(stream::iter(vec![
                    Ok(StreamEvent::MessageStart {
                        id: halter_protocol::MessageId::new(),
                    }),
                    Ok(StreamEvent::TextStart { id: BlockId::new() }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "tool completed".to_owned(),
                    }),
                    Ok(StreamEvent::TextEnd { id: BlockId::new() }),
                    Ok(StreamEvent::UsageUpdate {
                        usage: Usage {
                            input_tokens: 10,
                            output_tokens: 2,
                            cache_creation_input_tokens: 0,
                            cache_read_input_tokens: 0,
                        },
                    }),
                    Ok(StreamEvent::MessageEnd {
                        id: halter_protocol::MessageId::new(),
                        stop_reason: StopReason::EndTurn,
                        response_id: None,
                    }),
                ])
                .boxed());
            }

            let block_id = BlockId::new();
            let message_id = halter_protocol::MessageId::new();
            let tool_call_id = ToolCallId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: message_id.clone(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: block_id.clone(),
                    tool_call_id,
                    name: halter_protocol::ToolName::from("write"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: block_id.clone(),
                    delta: serde_json::json!({
                        "path": "note.txt",
                        "content": "hello from tool"
                    })
                    .to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: block_id }),
                Ok(StreamEvent::UsageUpdate {
                    usage: Usage {
                        input_tokens: 8,
                        output_tokens: 0,
                        cache_creation_input_tokens: 0,
                        cache_read_input_tokens: 0,
                    },
                }),
                Ok(StreamEvent::MessageEnd {
                    id: message_id,
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    struct ToolThenFailProvider;

    #[async_trait]
    impl Provider for ToolThenFailProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if request
                .messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return Ok(stream::iter(vec![Err(ProviderError::new(
                    "provider failed after tool",
                    false,
                ))])
                .boxed());
            }

            let block_id = BlockId::new();
            let message_id = halter_protocol::MessageId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: message_id.clone(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: block_id.clone(),
                    tool_call_id: ToolCallId::new(),
                    name: ToolName::from("write"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: block_id.clone(),
                    delta: serde_json::json!({
                        "path": "note.txt",
                        "content": "hello from tool"
                    })
                    .to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: block_id }),
                Ok(StreamEvent::MessageEnd {
                    id: message_id,
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[async_trait]
    impl Provider for DuplicateToolCallProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if request
                .messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return Ok(stream::iter(vec![
                    Ok(StreamEvent::MessageStart {
                        id: halter_protocol::MessageId::new(),
                    }),
                    Ok(StreamEvent::TextStart { id: BlockId::new() }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "tool completed".to_owned(),
                    }),
                    Ok(StreamEvent::TextEnd { id: BlockId::new() }),
                    Ok(StreamEvent::MessageEnd {
                        id: halter_protocol::MessageId::new(),
                        stop_reason: StopReason::EndTurn,
                        response_id: None,
                    }),
                ])
                .boxed());
            }

            let first_block_id = BlockId::new();
            let second_block_id = BlockId::new();
            let tool_call_id = ToolCallId::from("call-dedupe");
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: halter_protocol::MessageId::new(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: first_block_id.clone(),
                    tool_call_id: tool_call_id.clone(),
                    name: ToolName::from("count_test"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: first_block_id.clone(),
                    delta: json!({ "value": 1 }).to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: first_block_id }),
                Ok(StreamEvent::ToolCallStart {
                    id: second_block_id.clone(),
                    tool_call_id,
                    name: ToolName::from("count_test"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: second_block_id.clone(),
                    delta: json!({ "value": 1 }).to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd {
                    id: second_block_id,
                }),
                Ok(StreamEvent::MessageEnd {
                    id: halter_protocol::MessageId::new(),
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[derive(Debug)]
    struct FailingProvider;

    #[async_trait]
    impl Provider for FailingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::iter(vec![Err(ProviderError::new("provider exploded", false))]).boxed())
        }
    }

    #[derive(Debug)]
    struct UnterminatedProvider;

    #[async_trait]
    impl Provider for UnterminatedProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: MessageId::new(),
                }),
                Ok(StreamEvent::TextDelta {
                    id: BlockId::new(),
                    delta: "partial response".to_owned(),
                }),
            ])
            .boxed())
        }
    }

    /// Provider whose error is flagged retryable. Used to verify the
    /// runtime preserves the `retryable` bit on `TurnFailed`.
    #[derive(Debug)]
    struct RetryableFailingProvider;

    #[async_trait]
    impl Provider for RetryableFailingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::iter(vec![Err(ProviderError::new("rate limited", true))]).boxed())
        }
    }

    /// Provider that emits MessageStart and then blocks on its child
    /// cancel token. Models a long-running provider that responds to
    /// cancellation cooperatively — used for shutdown-drain tests.
    #[derive(Debug)]
    struct CancellableBlockingProvider {
        started: Arc<Notify>,
    }

    #[async_trait]
    impl Provider for CancellableBlockingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let started = self.started.clone();
            let s = futures::stream::unfold(Some((cancel, started, false)), |state| async move {
                let (cancel, started, emitted) = state?;
                if !emitted {
                    started.notify_one();
                    return Some((
                        Ok(StreamEvent::MessageStart {
                            id: halter_protocol::MessageId::new(),
                        }),
                        Some((cancel, started, true)),
                    ));
                }
                cancel.cancelled().await;
                Some((Err(ProviderError::new("cancelled", false)), None))
            });
            Ok(s.boxed())
        }
    }

    /// Provider whose stream never yields and ignores its cancellation
    /// token. The runtime must cancel its own wait on the stream.
    #[derive(Debug)]
    struct UncancellableBlockingProvider {
        started: Arc<Notify>,
    }

    #[async_trait]
    impl Provider for UncancellableBlockingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let started = self.started.clone();
            let s = futures::stream::unfold(Some(started), |state| async move {
                let started = state?;
                started.notify_one();
                std::future::pending::<()>().await;
                #[allow(unreachable_code)]
                Some((
                    Ok(StreamEvent::MessageStart {
                        id: halter_protocol::MessageId::new(),
                    }),
                    None,
                ))
            });
            Ok(s.boxed())
        }
    }

    #[tokio::test]
    async fn turn_failed_carries_retryable_flag_from_provider_error() {
        // AC2.5: when a provider error is flagged retryable, TurnFailed
        // surfaces that flag rather than silently dropping it.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(RetryableFailingProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("retryable failure"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let live_failure = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { retryable, .. } => Some(*retryable),
                _ => None,
            })
            .expect("TurnFailed in live stream");
        assert!(live_failure, "live TurnFailed must preserve retryable=true");

        let replay = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let persisted = replay
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { retryable, .. } => Some(*retryable),
                _ => None,
            })
            .expect("TurnFailed in persisted store");
        assert!(
            persisted,
            "persisted TurnFailed must preserve retryable=true"
        );
    }

    #[tokio::test]
    async fn turn_failed_non_retryable_default_path() {
        // AC2.5 negative: a provider error with retryable=false stays
        // false — guards against a misguided "default to true" patch.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FailingProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("non-retryable failure"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let retryable = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { retryable, .. } => Some(*retryable),
                _ => None,
            })
            .expect("TurnFailed payload");
        assert!(!retryable);
    }

    #[tokio::test]
    async fn turn_failed_carries_originating_turn_id() {
        // AC2.4: the TurnId on the streamed and persisted TurnFailed must
        // match the TurnId of the submitted Turn.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FailingProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let turn = Turn::user("track id");
        let expected_id = turn.id.clone();
        let events = session
            .submit_turn(turn)
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let live_id = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { turn_id, .. } => Some(turn_id.clone()),
                _ => None,
            })
            .expect("TurnFailed in stream");
        assert_eq!(live_id, expected_id, "stream turn_id must match submission");

        let replay = services
            .sessions
            .replay(session.session_id())
            .await
            .expect("replay");
        let persisted_id = replay
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { turn_id, .. } => Some(turn_id.clone()),
                _ => None,
            })
            .expect("TurnFailed in store");
        assert_eq!(
            persisted_id, expected_id,
            "persisted turn_id must match submission"
        );
    }

    #[tokio::test]
    async fn shutdown_drains_cooperative_in_flight_turn() {
        // AC2.3: shutdown cancels the provider stream's child token,
        // the provider exits, the spawned turn task settles, and the
        // drain reports completion within the deadline.
        let temp = tempfile::tempdir().expect("tempdir");
        let started = Arc::new(Notify::new());
        let services = configured_services(
            Arc::new(CancellableBlockingProvider {
                started: started.clone(),
            }),
            temp.path(),
        );
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let _stream = session
            .submit_turn(Turn::user("blocking turn"))
            .await
            .expect("submit turn");

        // Wait for the provider stream to actually start before signaling
        // shutdown — otherwise we race the spawn and never observe the
        // cooperative-cancellation path.
        started.notified().await;

        assert_eq!(services.turn_registry.in_flight_count(), 1);

        let report = runtime.shutdown(Duration::from_secs(2)).await;
        assert!(!report.timed_out, "cooperative drain must not time out");
        assert_eq!(report.turns_drained, 1);
        assert_eq!(report.turns_aborted, 0);
        assert!(services.turn_registry.is_shutting_down());
    }

    #[tokio::test]
    async fn shutdown_cancels_a_provider_stream_that_ignores_its_token() {
        let temp = tempfile::tempdir().expect("tempdir");
        let started = Arc::new(Notify::new());
        let services = configured_services(
            Arc::new(UncancellableBlockingProvider {
                started: started.clone(),
            }),
            temp.path(),
        );
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let stream = session
            .submit_turn(Turn::user("stuck turn"))
            .await
            .expect("submit turn");
        started.notified().await;

        let report = runtime.shutdown(Duration::from_secs(2)).await;
        assert!(!report.timed_out, "runtime cancels its own stream wait");
        assert_eq!(report.turns_drained, 1);
        assert_eq!(report.turns_aborted, 0);
        let events = stream.try_collect::<Vec<_>>().await.expect("turn events");
        assert!(events.iter().any(|event| matches!(
            event.payload,
            SessionEventPayload::TurnFailed {
                cancelled: true,
                retryable: false,
                ..
            }
        )));
    }

    #[tokio::test]
    async fn submit_turn_after_shutdown_is_rejected() {
        // AC2.3 follow-on: the upfront shutdown check refuses to spawn
        // new turns once the registry is shutting down so callers fail
        // fast instead of seeing aborted-turn semantics.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let _ = runtime.shutdown(Duration::from_millis(0)).await;

        let err = match session.submit_turn(Turn::user("late submission")).await {
            Ok(_) => panic!("must reject post-shutdown submission"),
            Err(e) => e,
        };
        assert!(
            err.to_string().contains("runtime is shutting down"),
            "unexpected error: {err}"
        );
        assert!(
            err.downcast_ref::<ProviderError>()
                .is_some_and(ProviderError::is_cancelled),
            "shutdown rejection is identifiable as cancellation"
        );
    }

    #[tokio::test]
    async fn submit_turn_with_cancel_completes_when_not_cancelled() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn_with_cancel(Turn::user("hello"), CancellationToken::new())
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("turn events");

        assert!(
            events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
        );
    }

    #[tokio::test]
    async fn submit_turn_with_cancel_fails_turn_as_cancelled() {
        let temp = tempfile::tempdir().expect("tempdir");
        let started = Arc::new(Notify::new());
        let services = configured_services(
            Arc::new(CancellableBlockingProvider {
                started: started.clone(),
            }),
            temp.path(),
        );
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;
        let cancel = CancellationToken::new();

        let stream = session
            .submit_turn_with_cancel(Turn::user("blocking turn"), cancel.clone())
            .await
            .expect("submit turn");
        started.notified().await;
        cancel.cancel();

        let events = tokio::time::timeout(Duration::from_secs(5), stream.try_collect::<Vec<_>>())
            .await
            .expect("cancelled turn must end")
            .expect("turn events");
        assert!(
            events.iter().any(|event| matches!(
                event.payload,
                SessionEventPayload::TurnFailed {
                    cancelled: true,
                    ..
                }
            )),
            "caller cancellation must fail the turn as cancelled"
        );
    }

    #[tokio::test]
    async fn submit_turn_with_cancel_stops_waiting_for_the_lease() {
        let temp = tempfile::tempdir().expect("tempdir");
        let started = Arc::new(Notify::new());
        let services = configured_services(
            Arc::new(CancellableBlockingProvider {
                started: started.clone(),
            }),
            temp.path(),
        );
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;
        let _running = session
            .submit_turn(Turn::user("holds the lease"))
            .await
            .expect("first turn");
        started.notified().await;

        let cancel = CancellationToken::new();
        let waiting = session.submit_turn_with_cancel(Turn::user("queued"), cancel.clone());
        cancel.cancel();
        let error = match tokio::time::timeout(Duration::from_secs(5), waiting)
            .await
            .expect("cancelled submit must not wait for the lease")
        {
            Ok(_) => panic!("cancelled submit must fail"),
            Err(error) => error,
        };

        assert!(
            error
                .downcast_ref::<ProviderError>()
                .is_some_and(ProviderError::is_cancelled),
            "unexpected error: {error}"
        );
        let _ = runtime.shutdown(Duration::from_secs(2)).await;
    }

    #[tokio::test]
    async fn compact_with_cancel_rejects_a_cancelled_token() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        let runtime = SessionRuntime::new(services);
        let session = new_session(&runtime, temp.path()).await;
        let cancel = CancellationToken::new();
        cancel.cancel();

        let error = session
            .compact_with_cancel("manual", None, cancel)
            .await
            .expect_err("cancelled compaction must fail");

        assert!(
            error
                .downcast_ref::<ProviderError>()
                .is_some_and(ProviderError::is_cancelled),
            "unexpected error: {error}"
        );
    }

    #[derive(Debug)]
    struct RecordingProvider {
        requests: Arc<Mutex<Vec<ProviderRequest>>>,
        reply: &'static str,
    }

    impl RecordingProvider {
        fn new(requests: Arc<Mutex<Vec<ProviderRequest>>>, reply: &'static str) -> Self {
            Self { requests, reply }
        }
    }

    #[async_trait]
    impl Provider for RecordingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.requests.lock().expect("requests").push(request);
            let block_id = BlockId::new();
            let message_id = halter_protocol::MessageId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: message_id.clone(),
                }),
                Ok(StreamEvent::TextStart {
                    id: block_id.clone(),
                }),
                Ok(StreamEvent::TextDelta {
                    id: block_id.clone(),
                    delta: self.reply.to_owned(),
                }),
                Ok(StreamEvent::TextEnd { id: block_id }),
                Ok(StreamEvent::MessageEnd {
                    id: message_id,
                    stop_reason: StopReason::EndTurn,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[derive(Debug)]
    struct StreamingToolProvider;

    #[async_trait]
    impl Provider for StreamingToolProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if request
                .messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return Ok(stream::iter(vec![
                    Ok(StreamEvent::MessageStart {
                        id: halter_protocol::MessageId::new(),
                    }),
                    Ok(StreamEvent::TextStart { id: BlockId::new() }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "stream done".to_owned(),
                    }),
                    Ok(StreamEvent::TextEnd { id: BlockId::new() }),
                    Ok(StreamEvent::MessageEnd {
                        id: halter_protocol::MessageId::new(),
                        stop_reason: StopReason::EndTurn,
                        response_id: None,
                    }),
                ])
                .boxed());
            }

            let block_id = BlockId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: halter_protocol::MessageId::new(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: block_id.clone(),
                    tool_call_id: ToolCallId::new(),
                    name: ToolName::from("stream_test"),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: block_id.clone(),
                    delta: json!({}).to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: block_id }),
                Ok(StreamEvent::MessageEnd {
                    id: halter_protocol::MessageId::new(),
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[derive(Debug)]
    struct StreamingTestTool;

    #[derive(Debug)]
    struct CountingTool {
        executions: Arc<Mutex<usize>>,
    }

    impl CountingTool {
        fn new(executions: Arc<Mutex<usize>>) -> Self {
            Self { executions }
        }
    }

    #[async_trait]
    impl Tool for CountingTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: ToolName::from("count_test"),
                description: "Count tool executions".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
                concurrency: ToolConcurrency::Exclusive,
                capabilities: ToolCapabilities::default(),
                provider_aliases: Default::default(),
            }
        }

        async fn execute(
            &self,
            _context: ToolContext,
            _input: serde_json::Value,
        ) -> anyhow::Result<ToolResult> {
            *self.executions.lock().expect("executions") += 1;
            Ok(ToolResult::Json {
                value: json!({ "ok": true }),
            })
        }
    }

    #[derive(Debug)]
    struct ParallelBatchProvider {
        tool_name: &'static str,
    }

    #[async_trait]
    impl Provider for ParallelBatchProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if request
                .messages
                .iter()
                .any(|message| matches!(message, Message::Tool(_)))
            {
                return Ok(stream::iter(vec![
                    Ok(StreamEvent::MessageStart {
                        id: halter_protocol::MessageId::new(),
                    }),
                    Ok(StreamEvent::TextStart { id: BlockId::new() }),
                    Ok(StreamEvent::TextDelta {
                        id: BlockId::new(),
                        delta: "done".to_owned(),
                    }),
                    Ok(StreamEvent::TextEnd { id: BlockId::new() }),
                    Ok(StreamEvent::MessageEnd {
                        id: halter_protocol::MessageId::new(),
                        stop_reason: StopReason::EndTurn,
                        response_id: None,
                    }),
                ])
                .boxed());
            }
            let first_block = BlockId::new();
            let second_block = BlockId::new();
            Ok(stream::iter(vec![
                Ok(StreamEvent::MessageStart {
                    id: halter_protocol::MessageId::new(),
                }),
                Ok(StreamEvent::ToolCallStart {
                    id: first_block.clone(),
                    tool_call_id: ToolCallId::new(),
                    name: ToolName::from(self.tool_name),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: first_block.clone(),
                    delta: json!({}).to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: first_block }),
                Ok(StreamEvent::ToolCallStart {
                    id: second_block.clone(),
                    tool_call_id: ToolCallId::new(),
                    name: ToolName::from(self.tool_name),
                }),
                Ok(StreamEvent::ToolArgsDelta {
                    id: second_block.clone(),
                    delta: json!({}).to_string(),
                }),
                Ok(StreamEvent::ToolCallEnd { id: second_block }),
                Ok(StreamEvent::MessageEnd {
                    id: halter_protocol::MessageId::new(),
                    stop_reason: StopReason::ToolUse,
                    response_id: None,
                }),
            ])
            .boxed())
        }
    }

    #[derive(Debug)]
    struct BarrierTool {
        barrier: Arc<tokio::sync::Barrier>,
        concurrency: ToolConcurrency,
        name: &'static str,
    }

    #[async_trait]
    impl Tool for BarrierTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: ToolName::from(self.name),
                description: "barrier-synchronized tool".to_owned(),
                input_schema: json!({ "type": "object", "properties": {} }),
                concurrency: self.concurrency,
                capabilities: ToolCapabilities::default(),
                provider_aliases: Default::default(),
            }
        }

        async fn execute(
            &self,
            context: ToolContext,
            _input: serde_json::Value,
        ) -> anyhow::Result<ToolResult> {
            tokio::select! {
                _ = self.barrier.wait() => Ok(ToolResult::Empty),
                _ = context.cancel.cancelled() => anyhow::bail!("cancelled"),
            }
        }
    }

    #[tokio::test]
    async fn parallel_safe_tools_execute_concurrently() {
        // Two ParallelSafe tool calls in a single batch must run concurrently:
        // each awaits a 2-party barrier that only resolves when both are in
        // flight simultaneously. Serial execution would deadlock the barrier.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(
            Arc::new(ParallelBatchProvider {
                tool_name: "parallel_barrier",
            }),
            temp.path(),
        );
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        services.tools.register(Arc::new(BarrierTool {
            barrier: barrier.clone(),
            concurrency: ToolConcurrency::ParallelSafe,
            name: "parallel_barrier",
        }));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let result = tokio::time::timeout(
            Duration::from_secs(5),
            session
                .submit_turn(Turn::user("run in parallel"))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>(),
        )
        .await
        .expect("parallel-safe tools must not deadlock the barrier")
        .expect("collect events");

        let completed = result
            .iter()
            .filter(|event| {
                matches!(
                    event.payload,
                    SessionEventPayload::ToolExecutionCompleted { .. }
                )
            })
            .count();
        assert_eq!(
            completed, 2,
            "both parallel-safe tool executions must complete"
        );
    }

    #[tokio::test]
    async fn exclusive_tools_run_serially_in_batch() {
        // Two Exclusive tool calls in a single provider response must run in
        // distinct batches. Giving them a 2-party barrier means concurrent
        // execution would succeed and serial execution would hang — the
        // timeout branch catches the happy path and asserts serialization.
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(
            Arc::new(ParallelBatchProvider {
                tool_name: "exclusive_barrier",
            }),
            temp.path(),
        );
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        services.tools.register(Arc::new(BarrierTool {
            barrier: barrier.clone(),
            concurrency: ToolConcurrency::Exclusive,
            name: "exclusive_barrier",
        }));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let timed = tokio::time::timeout(
            Duration::from_millis(500),
            session
                .submit_turn(Turn::user("serialize exclusive"))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>(),
        )
        .await;
        assert!(
            timed.is_err(),
            "exclusive tools must serialize; barrier should deadlock"
        );
    }

    #[async_trait]
    impl Tool for StreamingTestTool {
        fn spec(&self) -> ToolSpec {
            ToolSpec {
                name: ToolName::from("stream_test"),
                description: "Emit output before completing".to_owned(),
                input_schema: json!({
                    "type": "object",
                    "properties": {}
                }),
                concurrency: ToolConcurrency::Exclusive,
                capabilities: ToolCapabilities {
                    mutating: false,
                    requires_approval: false,
                    cancellable: false,
                    long_running: true,
                },
                provider_aliases: Default::default(),
            }
        }

        async fn execute(
            &self,
            context: ToolContext,
            _input: serde_json::Value,
        ) -> anyhow::Result<ToolResult> {
            context.emit.emit(ToolRuntimeEvent::ToolOutput {
                tool_name: "stream_test".to_owned(),
                chunk: "streamed chunk".to_owned(),
            });
            tokio::time::sleep(Duration::from_millis(300)).await;
            Ok(ToolResult::Json {
                value: json!({ "ok": true }),
            })
        }
    }

    /// Records every request it streams and replays a single fixed reply (or an
    /// empty assistant message when `reply` is `None`), completing the turn in
    /// one inference. Used to assert FullTurn model-judge guidance injection.
    struct RecordingFakeProvider {
        requests: Arc<Mutex<Vec<ProviderRequest>>>,
        reply: Option<String>,
    }

    impl RecordingFakeProvider {
        fn new(reply: Option<&str>) -> Self {
            Self {
                requests: Arc::new(Mutex::new(Vec::new())),
                reply: reply.map(ToOwned::to_owned),
            }
        }
    }

    #[async_trait]
    impl Provider for RecordingFakeProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.requests.lock().unwrap().push(request);
            let message_id = halter_protocol::MessageId::new();
            let mut events = vec![Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            })];
            if let Some(reply) = &self.reply {
                let block = BlockId::new();
                events.push(Ok(StreamEvent::TextStart { id: block.clone() }));
                events.push(Ok(StreamEvent::TextDelta {
                    id: block.clone(),
                    delta: reply.clone(),
                }));
                events.push(Ok(StreamEvent::TextEnd { id: block }));
                events.push(Ok(StreamEvent::UsageUpdate { usage: usage(7, 3) }));
            }
            events.push(Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::EndTurn,
                response_id: None,
            }));
            Ok(stream::iter(events).boxed())
        }
    }

    /// Build services whose `default` slot is backed by a FullTurn model judge:
    /// the default model runs through `default_provider`, the single panelist
    /// through `panel_provider`, and the synthesis member through
    /// `synthesis_provider`.
    fn full_turn_judge_services(
        working_dir: &std::path::Path,
        default_provider: Arc<dyn Provider>,
        panel_provider: Arc<dyn Provider>,
        synthesis_provider: Arc<dyn Provider>,
    ) -> Arc<RuntimeServices> {
        let mut services = RuntimeServices::default();
        let mut models = ModelRegistry::new();
        models.set_default_model(resolved_test_model("default", "fake", "halter/default"));
        models.set_subagent_model(resolved_test_model("subagent", "fake", "halter/fake"));
        models.set_small_model(resolved_test_model("small", "fake", "halter/fake"));
        models.register_provider(ProviderName::from("fake"), default_provider);
        models.register_provider(ProviderName::from("panel"), panel_provider);
        models.register_model(resolved_test_model("panel-0", "panel", "halter/panel"));
        let synthesis = halter_providers::ModelJudgeMember {
            provider: synthesis_provider,
            model: resolved_test_model("synthesis", "synthesis", "halter/synthesis"),
        };
        models.register_full_turn_judge(
            &ModelId::from("default"),
            Arc::new(halter_providers::FullTurnJudgePlan {
                synthesis,
                panel: vec![halter_providers::FullTurnPanelist {
                    model_id: ModelId::from("panel-0"),
                    label: "panel-0".to_owned(),
                }],
                isolation: halter_protocol::PanelIsolation::ReadOnly,
            }),
        );
        services.models = Arc::new(models);
        services.policy = Arc::new(DefaultToolPolicy::new(PolicySettings {
            allowed_write_roots: vec![working_dir.to_path_buf()],
            ..PolicySettings::default()
        }));
        Arc::new(services)
    }

    fn request_carries_synthesis_guidance(requests: &[ProviderRequest]) -> bool {
        requests.iter().any(|request| {
            request.messages.iter().any(|message| match message {
                Message::User(user) => user.plain_text().contains("model_judge_synthesis"),
                _ => false,
            })
        })
    }

    fn usage(input_tokens: u64, output_tokens: u64) -> Usage {
        Usage {
            input_tokens,
            output_tokens,
            ..Usage::default()
        }
    }

    #[tokio::test]
    async fn full_turn_judge_logs_its_synthesis_and_guidance() {
        // (case, panel reply, default model guided, recorded messages, usage)
        type Case = (&'static str, Option<&'static str>, bool, usize, Usage);
        let cases: [Case; 2] = [
            // The default and the synthesis replies each report (7, 3).
            ("guided", Some("panel outcome"), true, 2, usage(14, 6)),
            // An empty panel outcome leaves nothing to synthesize.
            ("no panel outcome", None, false, 0, usage(7, 3)),
        ];
        for (case, panel_reply, guided, recorded, expected_usage) in cases {
            let temp = tempfile::tempdir().expect("tempdir");
            let default_provider = Arc::new(RecordingFakeProvider::new(Some("default answer")));
            let default_requests = default_provider.requests.clone();
            let services = full_turn_judge_services(
                temp.path(),
                default_provider,
                Arc::new(RecordingFakeProvider::new(panel_reply)),
                Arc::new(RecordingFakeProvider::new(Some("synthesis verdict"))),
            );
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            session
                .submit_turn(Turn::user("plan the work"))
                .await
                .expect("submit turn")
                .try_collect::<Vec<_>>()
                .await
                .expect("collect events");

            assert_eq!(
                request_carries_synthesis_guidance(&default_requests.lock().unwrap()),
                guided,
                "{case}"
            );
            let log = services
                .sessions
                .replay(session.session_id())
                .await
                .expect("replay");
            let logged = log
                .iter()
                .filter_map(|event| match &event.payload {
                    SessionEventPayload::MessageRecorded { message } => Some(message),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(logged.len(), recorded, "{case}");
            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("session");
            assert!(
                logged
                    .iter()
                    .all(|message| !stored.state.messages.contains(message)),
                "{case}: logged, not transcribed"
            );
            assert_eq!(stored.state.usage_so_far, expected_usage, "{case}");
            let folded = halter_protocol::fold::fold_events(SessionState::default(), &log);
            assert!(
                halter_protocol::fold::covered_state_matches(&folded, &stored.state),
                "{case}: the log rebuilds the checkpoint"
            );
        }
    }

    #[tokio::test]
    async fn full_turn_judge_panel_turn_spans_nest_under_the_parent_turn() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let temp = tempfile::tempdir().expect("tempdir");
        let services = full_turn_judge_services(
            temp.path(),
            Arc::new(RecordingFakeProvider::new(Some("default answer"))),
            Arc::new(RecordingFakeProvider::new(Some("panel outcome"))),
            Arc::new(RecordingFakeProvider::new(Some("synthesis verdict"))),
        );
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        session
            .submit_turn(Turn::user("plan the work"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let turns = capture.spans_named("turn");
        let parent = turns
            .iter()
            .find(|turn| {
                turn.field("session_id") == Some(session.session_id().to_string().as_str())
            })
            .expect("parent turn span");
        assert_eq!(parent.parent, None);
        let panel = turns
            .iter()
            .find(|turn| turn.field("model_id") == Some("panel-0"))
            .unwrap_or_else(|| panic!("panel turn span: {turns:?}"));
        assert_eq!(panel.parent, Some("turn"), "{panel:?}");
    }

    #[tokio::test]
    async fn subagent_lifecycle_hooks_queue_behind_the_parent_turn() {
        // Both hooks fire while the parent turn is mid-flight: SubagentStart
        // inside the spawn tool call, SubagentStop when the child finishes
        // while the parent waits on it. Committing either straight into the
        // parent log used to fail the parent turn with a head conflict.
        for event in [HookEventName::SubagentStart, HookEventName::SubagentStop] {
            let temp = tempfile::tempdir().expect("tempdir");
            let mut services =
                test_support::configured_services(Arc::new(SubagentFirehoseProvider), temp.path());
            let mut registered = RegisteredHooks::default();
            registered.register(
                PluginId::from("internal"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(event, |_input| async move {
                    HookResponse::passthrough().with_system_message("hooked")
                }),
            );
            Arc::get_mut(&mut services)
                .expect("unique")
                .registered_hooks = Arc::new(registered);
            let runtime = SessionRuntime::new(services.clone());
            install_subagent_tools(&runtime, &services);
            let session = test_support::new_session(&runtime, temp.path()).await;

            let streamed = session
                .submit_turn(Turn::user("go"))
                .await
                .expect("turn")
                .try_collect::<Vec<_>>()
                .await;
            assert!(
                streamed.is_ok(),
                "{event:?}: turn stream failed: {streamed:?}"
            );

            let log = session.replay().await.expect("replay");
            let own = |event: &&SessionEvent| event.session_id == *session.session_id();
            assert!(
                !log.iter()
                    .filter(own)
                    .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. })),
                "{event:?}: parent turn failed"
            );
            let completed_at = log
                .iter()
                .position(|e| matches!(e.payload, SessionEventPayload::TurnCompleted { .. }))
                .expect("turn completed");
            let hook_at = log
                .iter()
                .position(|e| matches!(&e.payload, SessionEventPayload::HookCompleted { run } if run.event_name == event.canonical_name()))
                .expect("hook recorded in parent log");
            assert!(
                hook_at > completed_at,
                "{event:?}: dispatch queued behind the turn"
            );
            let recorded_at = log
                .iter()
                .position(|e| matches!(e.payload, SessionEventPayload::SubagentUpdated { .. }))
                .expect("subagent recorded in parent log");
            assert!(
                recorded_at < completed_at,
                "{event:?}: the spawn's record commits with its tool result"
            );

            let stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("parent");
            assert!(
                stored.state.messages.iter().any(
                    |message| matches!(message, Message::System(system) if system.text == "hooked")
                ),
                "{event:?}: hook side effects reach the parent checkpoint"
            );
            assert_eq!(
                stored
                    .state
                    .subagents
                    .values()
                    .map(|record| record.status.state)
                    .collect::<Vec<_>>(),
                [halter_protocol::SubagentState::Completed],
                "{event:?}: the checkpoint holds the finished child"
            );
        }
    }

    #[tokio::test]
    async fn session_writers_wait_for_the_in_flight_turn() {
        let temp = tempfile::tempdir().expect("tempdir");
        let started = Arc::new(Notify::new());
        let services = test_support::configured_services(
            Arc::new(CancellableBlockingProvider {
                started: started.clone(),
            }),
            temp.path(),
        );
        let mut registered = RegisteredHooks::default();
        registered.register(
            PluginId::from("internal"),
            RegisteredHookPriority::AfterPlugins,
            Hook::callback(HookEventName::Notification, |_input| async move {
                HookResponse::passthrough()
            }),
        );
        let mut services = services;
        Arc::get_mut(&mut services)
            .expect("unique")
            .registered_hooks = Arc::new(registered);
        let runtime = SessionRuntime::new(services.clone());
        let session = test_support::new_session(&runtime, temp.path()).await;

        let cancel = CancellationToken::new();
        let first = session
            .submit_turn_with_cancel(Turn::user("blocking"), cancel.clone())
            .await
            .expect("first turn");
        started.notified().await;

        // A session-level writer submitted mid-turn waits for the turn,
        // while an out-of-turn hook dispatch queues and returns at once.
        let waiting_shutdown = tokio::spawn({
            let session = session.clone();
            async move { session.shutdown("test", CancellationToken::new()).await }
        });
        session
            .notify("info", "queued")
            .await
            .expect("notify queues");
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !waiting_shutdown.is_finished(),
            "shutdown waits for the turn"
        );
        let position = |log: &[SessionEvent], wanted: fn(&SessionEventPayload) -> bool| {
            log.iter().position(|event| wanted(&event.payload))
        };
        let notified: fn(&SessionEventPayload) -> bool = |payload| matches!(payload, SessionEventPayload::HookCompleted { run } if run.event_name == "Notification");
        let log = session.replay().await.expect("replay");
        assert_eq!(
            position(&log, notified),
            None,
            "dispatch deferred while leased"
        );
        let open_turn = || async {
            services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("session")
                .state
                .open_turn
        };
        assert!(
            open_turn().await.is_some(),
            "running turn is checkpointed open"
        );

        cancel.cancel();
        let _ = first.try_collect::<Vec<_>>().await;
        tokio::time::timeout(Duration::from_secs(2), waiting_shutdown)
            .await
            .expect("shutdown runs once the turn releases")
            .expect("join")
            .expect("shutdown");
        assert_eq!(open_turn().await, None, "cancelled turn is closed");

        let log = session.replay().await.expect("replay");
        let order = [
            position(&log, |p| {
                matches!(p, SessionEventPayload::TurnFailed { .. })
            }),
            position(&log, notified),
            position(&log, |p| {
                matches!(p, SessionEventPayload::SessionShutdownComplete)
            }),
        ]
        .map(|at| at.expect("event committed"));
        assert!(
            order.is_sorted(),
            "turn, then queued dispatch, then shutdown: {order:?}"
        );
    }

    /// Finding 2: forced shutdown and the session lease. A free lease is
    /// taken even when the cancel has already fired, so shutdown still
    /// commits `SessionShutdownComplete`; a lease held by a running turn is
    /// waited on only until the cancel. Mutations killed: putting the cancel
    /// arm first in `shutdown`'s biased select (row "free" returns cancelled
    /// without committing); dropping the cancel arm (row "held" hangs past
    /// the 5s guard).
    #[tokio::test]
    async fn forced_shutdown_takes_a_free_lease_and_abandons_a_held_one() {
        for (name, held) in [("free", false), ("held", true)] {
            let temp = tempfile::tempdir().expect("tempdir");
            let started = Arc::new(Notify::new());
            let services = test_support::configured_services(
                Arc::new(CancellableBlockingProvider {
                    started: started.clone(),
                }),
                temp.path(),
            );
            let runtime = SessionRuntime::new(services);
            let session = test_support::new_session(&runtime, temp.path()).await;
            let turn_cancel = CancellationToken::new();
            let _turn = if held {
                let turn = session
                    .submit_turn_with_cancel(Turn::user("blocking"), turn_cancel.clone())
                    .await
                    .expect("turn");
                started.notified().await;
                Some(turn)
            } else {
                None
            };
            let cancel = CancellationToken::new();
            cancel.cancel();

            let result =
                tokio::time::timeout(Duration::from_secs(5), session.shutdown("test", cancel))
                    .await
                    .expect("forced shutdown returns");

            let committed =
                session.replay().await.expect("replay").iter().any(|event| {
                    matches!(event.payload, SessionEventPayload::SessionShutdownComplete)
                });
            assert_eq!(
                (result.is_ok(), committed),
                (!held, !held),
                "{name}: {result:?}"
            );
            turn_cancel.cancel();
        }
    }

    #[tokio::test]
    async fn once_hooks_fire_once_across_out_of_turn_dispatches() {
        // (case, a turn holds the lease while both notifications arrive)
        for (case, held) in [("no writer", false), ("queued behind a turn", true)] {
            let temp = tempfile::tempdir().expect("tempdir");
            let started = Arc::new(Notify::new());
            let mut services = test_support::configured_services(
                Arc::new(CancellableBlockingProvider {
                    started: started.clone(),
                }),
                temp.path(),
            );
            let mut registered = RegisteredHooks::default();
            registered.register(
                PluginId::from("internal"),
                RegisteredHookPriority::AfterPlugins,
                Hook::callback(HookEventName::Notification, |_input| async move {
                    HookResponse::passthrough()
                })
                .with_once(true),
            );
            Arc::get_mut(&mut services)
                .expect("unique")
                .registered_hooks = Arc::new(registered);
            let runtime = SessionRuntime::new(services.clone());
            let session = test_support::new_session(&runtime, temp.path()).await;

            let cancel = CancellationToken::new();
            let turn = if held {
                let turn = session
                    .submit_turn_with_cancel(Turn::user("blocking"), cancel.clone())
                    .await
                    .expect("turn");
                started.notified().await;
                Some(turn)
            } else {
                None
            };
            for message in ["first", "second"] {
                session.notify("info", message).await.expect("notify");
            }
            if let Some(turn) = turn {
                cancel.cancel();
                let _ = turn.try_collect::<Vec<_>>().await;
            }

            let runs = session
                .replay()
                .await
                .expect("replay")
                .iter()
                .filter(|event| matches!(&event.payload, SessionEventPayload::HookCompleted { run } if run.event_name == "Notification"))
                .count();
            assert_eq!(runs, 1, "{case}");
        }
    }

    /// Store whose commits fail whenever they carry `TurnCompleted`.
    #[derive(Default)]
    struct RejectsTurnCompletionStore {
        inner: halter_session::InMemorySessionStore,
    }

    #[async_trait]
    impl SessionStore for RejectsTurnCompletionStore {
        async fn create_session(&self, session: StoredSession) -> anyhow::Result<()> {
            self.inner.create_session(session).await
        }
        async fn load_session(&self, id: &SessionId) -> anyhow::Result<Option<StoredSession>> {
            self.inner.load_session(id).await
        }
        async fn commit(
            &self,
            id: &SessionId,
            snapshot: Option<Arc<ResourceSnapshot>>,
            expected: Option<u64>,
            state: Option<SessionState>,
            events: Vec<PendingEvent>,
        ) -> anyhow::Result<Vec<SessionEvent>> {
            if events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnCompleted { .. }))
            {
                anyhow::bail!("store rejected turn completion");
            }
            self.inner
                .commit(id, snapshot, expected, state, events)
                .await
        }
        async fn replay(&self, id: &SessionId) -> anyhow::Result<Vec<SessionEvent>> {
            self.inner.replay(id).await
        }
        async fn replay_after(
            &self,
            id: &SessionId,
            after: u64,
        ) -> anyhow::Result<Vec<SessionEvent>> {
            self.inner.replay_after(id, after).await
        }
        async fn list_sessions(&self) -> anyhow::Result<Vec<SessionBlueprint>> {
            self.inner.list_sessions().await
        }
    }

    fn turn_failures(log: &[SessionEvent]) -> Vec<(TurnId, String)> {
        log.iter()
            .filter_map(|event| match &event.payload {
                SessionEventPayload::TurnFailed { turn_id, error, .. } => {
                    Some((turn_id.clone(), error.clone()))
                }
                _ => None,
            })
            .collect()
    }

    #[tokio::test]
    async fn turn_whose_final_commit_fails_is_recorded_as_failed() {
        let temp = tempfile::tempdir().expect("tempdir");
        let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
        Arc::get_mut(&mut services).expect("unique").sessions =
            Arc::new(RejectsTurnCompletionStore::default());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let turn = Turn::user("hello");
        let streamed = session
            .submit_turn(turn.clone())
            .await
            .expect("submit")
            .try_collect::<Vec<_>>()
            .await
            .expect("failure is reported as an event, not a stream error");
        assert!(
            streamed
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
        );

        let log = session.replay().await.expect("replay");
        let failures = turn_failures(&log);
        assert_eq!(failures.len(), 1);
        assert_eq!(failures[0].0, turn.id);
        assert!(failures[0].1.contains("store rejected turn completion"));
        let stored = services
            .sessions
            .load_session(session.session_id())
            .await
            .expect("load")
            .expect("session");
        assert_eq!(stored.state.open_turn, None, "failed turn is closed");
    }

    /// Store whose first `conflicts` commits carrying `TurnFailed` fail with
    /// `SessionCommitConflict`, counting every such attempt.
    #[derive(Default)]
    struct ConflictingFailureStore {
        inner: halter_session::InMemorySessionStore,
        conflicts: usize,
        attempts: std::sync::atomic::AtomicUsize,
    }

    #[async_trait]
    impl SessionStore for ConflictingFailureStore {
        async fn create_session(&self, session: StoredSession) -> anyhow::Result<()> {
            self.inner.create_session(session).await
        }
        async fn load_session(&self, id: &SessionId) -> anyhow::Result<Option<StoredSession>> {
            self.inner.load_session(id).await
        }
        async fn commit(
            &self,
            id: &SessionId,
            snapshot: Option<Arc<ResourceSnapshot>>,
            expected: Option<u64>,
            state: Option<SessionState>,
            events: Vec<PendingEvent>,
        ) -> anyhow::Result<Vec<SessionEvent>> {
            if events
                .iter()
                .any(|event| matches!(event.payload, SessionEventPayload::TurnFailed { .. }))
                && self
                    .attempts
                    .fetch_add(1, std::sync::atomic::Ordering::SeqCst)
                    < self.conflicts
            {
                return Err(halter_session::SessionCommitConflict {
                    session_id: id.clone(),
                    expected_head_sequence: expected.unwrap_or_default(),
                    actual_head_sequence: expected.unwrap_or_default() + 1,
                }
                .into());
            }
            self.inner
                .commit(id, snapshot, expected, state, events)
                .await
        }
        async fn replay(&self, id: &SessionId) -> anyhow::Result<Vec<SessionEvent>> {
            self.inner.replay(id).await
        }
        async fn replay_after(
            &self,
            id: &SessionId,
            after: u64,
        ) -> anyhow::Result<Vec<SessionEvent>> {
            self.inner.replay_after(id, after).await
        }
        async fn list_sessions(&self) -> anyhow::Result<Vec<SessionBlueprint>> {
            self.inner.list_sessions().await
        }
    }

    /// Finding 5: `force_interrupt_turn` retried `SessionCommitConflict`
    /// without a cap, so a store that kept conflicting held forced recovery
    /// and the session lease forever. Rows: conflicts that clear inside the
    /// budget still close the turn; a store that always conflicts returns
    /// the conflict after exactly `FORCE_INTERRUPT_ATTEMPTS` commits.
    /// Mutation killed: dropping the `attempt < FORCE_INTERRUPT_ATTEMPTS`
    /// guard (the second row never returns).
    #[tokio::test]
    async fn forced_interrupt_retries_conflicts_a_bounded_number_of_times() {
        let cap = SessionExecutor::FORCE_INTERRUPT_ATTEMPTS as usize;
        for (name, conflicts, closes, attempts) in [
            ("conflicts clear", 2, true, 3),
            ("always conflicting", usize::MAX, false, cap),
        ] {
            let temp = tempfile::tempdir().expect("tempdir");
            let store = Arc::new(ConflictingFailureStore {
                conflicts,
                ..ConflictingFailureStore::default()
            });
            let mut services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            Arc::get_mut(&mut services).expect("unique").sessions = store.clone();
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let turn_id = TurnId::new();
            let mut stored = services
                .sessions
                .load_session(session.session_id())
                .await
                .expect("load")
                .expect("session");
            stored.state.open_turn = Some(turn_id.clone());
            services
                .sessions
                .commit(
                    session.session_id(),
                    None,
                    Some(stored.head_sequence),
                    Some(stored.state),
                    vec![session.make_event(SessionEventPayload::TurnStarted {
                        turn_id: turn_id.clone(),
                        default_model: None,
                        subagent_model: None,
                    })],
                )
                .await
                .expect("open turn");

            let result = tokio::time::timeout(
                Duration::from_secs(5),
                session.force_interrupt_turn(&turn_id),
            )
            .await
            .expect("forced interrupt returns");

            match (result, closes) {
                (Ok(()), true) => {}
                (Err(error), false) => assert!(
                    error
                        .downcast_ref::<halter_session::SessionCommitConflict>()
                        .is_some(),
                    "{name}: {error:#}"
                ),
                (other, _) => panic!("{name}: unexpected {other:?}"),
            }
            assert_eq!(
                store.attempts.load(std::sync::atomic::Ordering::SeqCst),
                attempts,
                "{name}"
            );
        }
    }

    #[tokio::test]
    async fn interrupted_turns_are_closed_by_the_next_writer() {
        #[derive(Clone, Copy, Debug)]
        enum Recovery {
            Resume,
            NextTurn,
        }
        // (recovery path, a previous process died mid-turn)
        let cases = [
            (Recovery::Resume, true),
            (Recovery::Resume, false),
            (Recovery::NextTurn, true),
            (Recovery::NextTurn, false),
        ];
        for (recovery, interrupted) in cases {
            let case = format!("{recovery:?}, interrupted: {interrupted}");
            let temp = tempfile::tempdir().expect("tempdir");
            let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let id = session.session_id().clone();

            let dead_turn = TurnId::new();
            if interrupted {
                // What a crash after `TurnStarted` leaves behind.
                let mut stored = services.sessions.load_session(&id).await.unwrap().unwrap();
                stored.state.open_turn = Some(dead_turn.clone());
                services
                    .sessions
                    .commit(
                        &id,
                        None,
                        Some(stored.head_sequence),
                        Some(stored.state),
                        vec![session.make_event(SessionEventPayload::TurnStarted {
                            turn_id: dead_turn.clone(),
                            default_model: None,
                            subagent_model: None,
                        })],
                    )
                    .await
                    .expect("seed open turn");
            }

            let closes: fn(&SessionEventPayload) -> bool = match recovery {
                Recovery::Resume => {
                    runtime.resume(&id).await.expect("resume").expect("found");
                    |payload| matches!(payload, SessionEventPayload::SessionResumed)
                }
                Recovery::NextTurn => {
                    session
                        .submit_turn(Turn::user("hello"))
                        .await
                        .expect("submit")
                        .try_collect::<Vec<_>>()
                        .await
                        .expect("turn");
                    |payload| matches!(payload, SessionEventPayload::TurnStarted { .. })
                }
            };

            let log = session.replay().await.expect("replay");
            let failures = turn_failures(&log);
            let expected = if interrupted {
                vec![dead_turn.clone()]
            } else {
                vec![]
            };
            assert_eq!(
                failures
                    .iter()
                    .map(|(turn, _)| turn.clone())
                    .collect::<Vec<_>>(),
                expected,
                "{case}"
            );
            if interrupted {
                let failed_at = log
                    .iter()
                    .position(|e| matches!(e.payload, SessionEventPayload::TurnFailed { .. }))
                    .unwrap();
                assert!(closes(&log[failed_at + 1].payload), "{case}: {log:?}");
            }
            let stored = services.sessions.load_session(&id).await.unwrap().unwrap();
            assert_eq!(stored.state.open_turn, None, "{case}");
        }
    }

    #[test]
    fn unresolved_tool_calls_get_error_results() {
        let call = |id: &str| ToolCall {
            id: ToolCallId::from(id),
            name: ToolName::from("t"),
            arguments: json!({}),
        };
        let assistant = |ids: &[&str]| {
            Message::Assistant(AssistantMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: ids
                    .iter()
                    .map(|id| AssistantPart::ToolCall(call(id)))
                    .collect(),
                stop_reason: None,
                usage: None,
                replay_meta: ReplayMeta::default(),
            })
        };
        let result = |id: &str| {
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from(id),
                content: ToolResult::Empty,
                error: None,
                created_at: Utc::now(),
            })
        };
        const RAN: &str = "tool call interrupted while running; it may have partially completed";
        const NOT_RAN: &str = "tool call interrupted before it ran";
        // (case, transcript, started calls, expected (call id, error))
        type Case = (
            &'static str,
            Vec<Message>,
            &'static [&'static str],
            &'static [(&'static str, &'static str)],
        );
        let cases: [Case; 5] = [
            ("empty transcript", vec![], &[], &[]),
            ("no tool calls", vec![assistant(&[])], &[], &[]),
            (
                "all answered",
                vec![assistant(&["a"]), result("a")],
                &[],
                &[],
            ),
            (
                "earlier turn's calls are not revisited",
                vec![assistant(&["old"]), assistant(&["new"]), result("new")],
                &[],
                &[],
            ),
            (
                "started, not started and answered",
                vec![assistant(&["a", "b", "c"]), result("c")],
                &["a"],
                &[("a", RAN), ("b", NOT_RAN)],
            ),
        ];
        for (case, messages, started, expected) in cases {
            let mut state = SessionState {
                messages,
                ..SessionState::default()
            };
            for id in started {
                state.pending_tool_calls.insert(
                    ToolCallId::from(*id),
                    PendingToolCall {
                        call: call(id),
                        submitted_at: Utc::now(),
                    },
                );
            }
            let before = state.messages.len();

            let payloads = answer_unresolved_tool_calls(&mut state, interrupted_tool_call);

            let outcomes = payloads
                .iter()
                .filter_map(|payload| match payload {
                    SessionEventPayload::ToolExecutionCompleted { outcome } => Some((
                        outcome.call.id.0.as_str(),
                        outcome.result.as_ref().unwrap_err().message.as_str(),
                    )),
                    _ => None,
                })
                .collect::<Vec<_>>();
            assert_eq!(outcomes, expected, "{case}");
            assert_eq!(
                payloads.len(),
                expected.len() * 2,
                "{case}: result messages"
            );
            let appended = state.messages[before..]
                .iter()
                .map(|message| match message {
                    Message::Tool(result) => result.call_id.0.as_str(),
                    other => panic!("{case}: unexpected {other:?}"),
                })
                .collect::<Vec<_>>();
            assert_eq!(
                appended,
                expected.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                "{case}"
            );
            assert!(state.pending_tool_calls.is_empty(), "{case}");
        }
    }

    #[tokio::test]
    async fn tool_batches_are_checkpointed_and_recovered_after_a_crash() {
        let temp = tempfile::tempdir().expect("tempdir");
        let provider = || {
            Arc::new(ParallelBatchProvider {
                tool_name: "parallel_barrier",
            })
        };
        let services = configured_services(provider(), temp.path());
        // Three parties: both tools block until the test joins, which it never does.
        services.tools.register(Arc::new(BarrierTool {
            barrier: Arc::new(tokio::sync::Barrier::new(3)),
            concurrency: ToolConcurrency::ParallelSafe,
            name: "parallel_barrier",
        }));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        let id = session.session_id().clone();
        let _running = session
            .submit_turn(Turn::user("run in parallel"))
            .await
            .expect("submit");

        let load = || async { services.sessions.load_session(&id).await.unwrap().unwrap() };
        let in_flight = tokio::time::timeout(Duration::from_secs(5), async {
            loop {
                let stored = load().await;
                if stored.state.pending_tool_calls.len() == 2 {
                    return stored;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("running batch is checkpointed");
        assert!(in_flight.state.open_turn.is_some());
        assert!(
            matches!(in_flight.state.messages.last(), Some(Message::Assistant(_))),
            "tool_use is durable before the tools run"
        );

        // A second process over the same store: the first died mid-batch.
        let mut restarted = configured_services(provider(), temp.path());
        Arc::get_mut(&mut restarted).expect("unique").sessions = services.sessions.clone();
        SessionRuntime::new(restarted)
            .resume(&id)
            .await
            .expect("resume")
            .expect("found");

        let log = services.sessions.replay(&id).await.expect("replay");
        let tail = log
            .iter()
            .skip_while(|event| event.sequence() <= in_flight.head_sequence)
            .map(|event| match &event.payload {
                SessionEventPayload::ToolExecutionCompleted { outcome } => {
                    outcome.result.as_ref().unwrap_err().message.clone()
                }
                SessionEventPayload::MessageItem { .. } => "message".to_owned(),
                SessionEventPayload::TurnFailed { .. } => "turn failed".to_owned(),
                SessionEventPayload::SessionResumed => "resumed".to_owned(),
                other => format!("{other:?}"),
            })
            .collect::<Vec<_>>();
        let ran = "tool call interrupted while running; it may have partially completed";
        assert_eq!(
            tail,
            [ran, "message", ran, "message", "turn failed", "resumed"]
        );
        let recovered = load().await.state;
        assert!(recovered.pending_tool_calls.is_empty());
        assert_eq!(recovered.open_turn, None);
        assert!(
            recovered.messages[recovered.messages.len() - 2..]
                .iter()
                .all(|message| matches!(message, Message::Tool(_)))
        );
    }

    #[tokio::test]
    async fn cancelling_a_checkpointed_tool_batch_answers_its_calls() {
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(
            Arc::new(ParallelBatchProvider {
                tool_name: "parallel_barrier",
            }),
            temp.path(),
        );
        services.tools.register(Arc::new(BarrierTool {
            barrier: Arc::new(tokio::sync::Barrier::new(3)),
            concurrency: ToolConcurrency::ParallelSafe,
            name: "parallel_barrier",
        }));
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;
        let id = session.session_id().clone();
        let cancel = CancellationToken::new();
        let running = session
            .submit_turn_with_cancel(Turn::user("run in parallel"), cancel.clone())
            .await
            .expect("submit");
        let load = || async { services.sessions.load_session(&id).await.unwrap().unwrap() };
        tokio::time::timeout(Duration::from_secs(5), async {
            while load().await.state.pending_tool_calls.len() != 2 {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("running batch is checkpointed");

        cancel.cancel();
        let _ = tokio::time::timeout(Duration::from_secs(5), running.try_collect::<Vec<_>>())
            .await
            .expect("cancel ends the turn");

        let mut state = load().await.state;
        assert_eq!(state.open_turn, None);
        let results = state
            .messages
            .iter()
            .filter(|message| matches!(message, Message::Tool(_)))
            .count();
        assert_eq!(results, 2, "both cancelled calls have results");
        assert!(state.pending_tool_calls.is_empty());
        assert!(answer_unresolved_tool_calls(&mut state, interrupted_tool_call).is_empty());
    }

    #[tokio::test]
    async fn resume_restores_the_task_list_from_the_log() {
        let completed = |name: &str, result: Result<ToolResult, ToolError>| {
            SessionEventPayload::ToolExecutionCompleted {
                outcome: ToolExecutionOutcome {
                    call: ToolCall {
                        id: ToolCallId::from(name),
                        name: ToolName::from(name),
                        arguments: json!({}),
                    },
                    result,
                },
            }
        };
        let task = |id: u64, subject: &str| json!({ "task": { "id": id, "subject": subject, "status": "pending" } });
        // (case, the resuming process already holds a task list)
        for (case, live_list) in [("fresh process", false), ("same process", true)] {
            let temp = tempfile::tempdir().expect("tempdir");
            let services = configured_services(Arc::new(FakeProvider::default()), temp.path());
            let runtime = SessionRuntime::new(services.clone());
            let session = new_session(&runtime, temp.path()).await;
            let id = session.session_id().clone();
            let head = services
                .sessions
                .load_session(&id)
                .await
                .unwrap()
                .unwrap()
                .head_sequence;
            services
                .sessions
                .commit(
                    &id,
                    None,
                    Some(head),
                    None,
                    [
                        completed(
                            "task",
                            Ok(ToolResult::Json {
                                value: task(1, "logged"),
                            }),
                        ),
                        completed(
                            "other",
                            Ok(ToolResult::Json {
                                value: task(2, "foreign"),
                            }),
                        ),
                        completed("task", Err(ToolError::new("failed"))),
                    ]
                    .into_iter()
                    .map(|payload| session.make_event(payload))
                    .collect(),
                )
                .await
                .expect("seed log");

            let resumer = match live_list {
                true => {
                    services
                        .tool_sessions
                        .task_session(&id)
                        .lock()
                        .create("live".to_owned(), None);
                    services.clone()
                }
                false => {
                    let mut fresh =
                        configured_services(Arc::new(FakeProvider::default()), temp.path());
                    Arc::get_mut(&mut fresh).expect("unique").sessions = services.sessions.clone();
                    fresh
                }
            };
            SessionRuntime::new(resumer.clone())
                .resume(&id)
                .await
                .expect("resume")
                .expect("found");

            let subjects = resumer
                .tool_sessions
                .task_session(&id)
                .lock()
                .list()
                .into_iter()
                .map(|task| task.subject)
                .collect::<Vec<_>>();
            let expected = if live_list { ["live"] } else { ["logged"] };
            assert_eq!(subjects, expected, "{case}");
        }
    }

    // --- tracing span instrumentation ---

    fn turn_ids(events: &[SessionEvent]) -> (String, Usage) {
        let turn_id = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnStarted { turn_id, .. } => Some(turn_id.to_string()),
                _ => None,
            })
            .expect("turn started");
        let usage = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::TurnCompleted { usage, .. } => Some(usage.clone()),
                _ => None,
            })
            .unwrap_or_default();
        (turn_id, usage)
    }

    #[tokio::test]
    async fn turn_and_tool_call_spans_record_ids_usage_and_outcome() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        let events = session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");
        let (turn_id, usage) = turn_ids(&events);
        let call = events
            .iter()
            .find_map(|event| match &event.payload {
                SessionEventPayload::ToolExecutionStarted { call } => Some(call.clone()),
                _ => None,
            })
            .expect("tool execution started");

        let turns = capture.spans_named("turn");
        assert_eq!(turns.len(), 1, "{turns:?}");
        let turn = &turns[0];
        assert_eq!(
            turn.field("session_id"),
            Some(session.session_id().to_string().as_str())
        );
        assert_eq!(turn.field("turn_id"), Some(turn_id.as_str()));
        assert_eq!(turn.field("provider"), Some("fake"));
        assert_eq!(turn.field("model"), Some("halter/fake"));
        assert_eq!(turn.field("model_id"), Some("default"));
        assert_eq!(turn.field("provider_iterations"), Some("2"));
        assert_eq!(
            turn.field("input_tokens"),
            Some(usage.input_tokens.to_string().as_str())
        );
        assert_eq!(
            turn.field("output_tokens"),
            Some(usage.output_tokens.to_string().as_str())
        );
        assert!(usage.input_tokens > 0);
        assert_eq!(turn.field("outcome"), Some("completed"));

        let tool_calls = capture.spans_named("tool_call");
        assert_eq!(tool_calls.len(), 1, "{tool_calls:?}");
        let tool_call = &tool_calls[0];
        assert_eq!(tool_call.parent, Some("turn"));
        assert_eq!(tool_call.field("turn_id"), Some(turn_id.as_str()));
        assert_eq!(tool_call.field("tool_name"), Some(call.name.0.as_str()));
        assert_eq!(
            tool_call.field("tool_call_id"),
            Some(call.id.to_string().as_str())
        );
        assert_eq!(tool_call.field("outcome"), Some("ok"));
        assert_eq!(tool_call.field("is_error"), Some("false"));

        // Tool arguments never become span fields.
        for span in turns.iter().chain(&tool_calls) {
            assert!(
                span.fields
                    .values()
                    .all(|value| !value.contains("hello from tool")),
                "{span:?}"
            );
        }
    }

    #[tokio::test]
    async fn compact_output_repeats_no_turn_span_fields_across_iterations() {
        let buffer = crate::telemetry_capture::BufferWriter::default();
        let _guard = tracing::subscriber::set_default(
            crate::telemetry_capture::compact_subscriber(buffer.clone()),
        );
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let output = buffer.contents();
        // The second provider iteration's completion line carries the turn
        // span's fields; fields recorded after creation must appear once.
        let line = output
            .lines()
            .find(|line| line.contains("turn completed without tool calls"))
            .unwrap_or_else(|| panic!("completion line in: {output}"));
        for field in [" model_id=", " provider=", " model="] {
            assert_eq!(line.matches(field).count(), 1, "{field} in {line}");
        }
        let executing = output
            .lines()
            .find(|line| line.contains("executing tool call"))
            .unwrap_or_else(|| panic!("tool call line in: {output}"));
        // (`session_id`/`turn_id` are on both `turn` and `tool_call` spans on
        // purpose: OTel attributes are not inherited.)
        for field in [" tool_name=", " tool_call_id="] {
            assert_eq!(
                executing.matches(field).count(),
                1,
                "{field} in {executing}"
            );
        }
        for line in output.lines() {
            for field in [
                " model_id=",
                " provider_iterations=",
                " outcome=",
                " attempt=",
            ] {
                assert!(
                    line.matches(field).count() <= 1,
                    "{field} repeated in {line}"
                );
            }
        }
    }

    #[tokio::test]
    async fn blocked_tool_call_span_records_blocked_outcome() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(ToolLoopProvider), temp.path());
        register_builtin_tools(&services.tools, &[]);
        let (hooks_file, warnings) = HooksFile::from_json_bytes(
            br#"{
                "hooks": {
                    "PreToolUse": [
                        {
                            "matcher": "write",
                            "hooks": [
                                {
                                    "type": "command",
                                    "command": "echo blocked by hook >&2; exit 2"
                                }
                            ]
                        }
                    ]
                }
            }"#,
        )
        .expect("parse hooks");
        assert!(warnings.is_empty());
        install_file_hooks(&services, temp.path(), hooks_file);
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        session
            .submit_turn(Turn::user("write a note"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let tool_calls = capture.spans_named("tool_call");
        assert_eq!(tool_calls.len(), 1, "{tool_calls:?}");
        assert_eq!(tool_calls[0].field("outcome"), Some("blocked"));
        assert_eq!(tool_calls[0].field("is_error"), Some("true"));

        let decisions = capture.events_with_message("hooks.decision");
        let blocked = decisions
            .iter()
            .find(|event| event.field("blocked") == Some("true"))
            .unwrap_or_else(|| panic!("blocked hooks.decision event: {decisions:?}"));
        assert_eq!(blocked.level, tracing::Level::INFO);
        assert_eq!(blocked.scope.first().copied(), Some("hook_dispatch"));
        assert!(blocked.scope.contains(&"tool_call"), "{blocked:?}");
        assert!(
            blocked.fields.keys().all(|key| !key.contains("reason")),
            "{blocked:?}"
        );
    }

    #[tokio::test]
    async fn failed_turn_span_records_failed_outcome() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let temp = tempfile::tempdir().expect("tempdir");
        let services = configured_services(Arc::new(FailingProvider), temp.path());
        let runtime = SessionRuntime::new(services.clone());
        let session = new_session(&runtime, temp.path()).await;

        session
            .submit_turn(Turn::user("will fail"))
            .await
            .expect("submit turn")
            .try_collect::<Vec<_>>()
            .await
            .expect("collect events");

        let turns = capture.spans_named("turn");
        assert_eq!(turns.len(), 1, "{turns:?}");
        assert_eq!(turns[0].field("outcome"), Some("failed"));
        assert_eq!(turns[0].field("input_tokens"), Some("0"));
        assert_eq!(turns[0].field("output_tokens"), Some("0"));
    }
}
