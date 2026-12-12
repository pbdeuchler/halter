// pattern: Imperative Shell

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{Arc, RwLock};

use async_trait::async_trait;
use halter_protocol::{
    CloseSubagentRequest, CloseSubagentResponse, ResourceSnapshot, SendSubagentInputRequest,
    SessionBlueprint, SessionId, SessionState, SpawnSubagentRequest, SubagentStatus, ToolResult,
    ToolSpec, WaitSubagentRequest, WaitSubagentResponse,
};
use serde::Serialize;
use serde_json::Value;
use tokio_util::sync::CancellationToken;
use tracing::{debug, warn};

use crate::{PathLockMap, ToolPolicy, ToolSessionStore};

#[derive(Debug, Clone, PartialEq, Eq)]
/// Runtime event emitted while a tool executes.
pub enum ToolRuntimeEvent {
    Started { tool_name: String },
    Completed { tool_name: String },
    ToolOutput { tool_name: String, chunk: String },
}

/// Sink for tool runtime events.
pub trait ToolEventSink: Send + Sync {
    /// Emit one tool event.
    fn emit(&self, event: ToolRuntimeEvent);
}

#[derive(Debug, Default, PartialEq, Eq)]
/// Tool event sink that drops all events.
pub struct NoopToolEventSink;

impl ToolEventSink for NoopToolEventSink {
    fn emit(&self, _event: ToolRuntimeEvent) {}
}

#[derive(Debug, Clone)]
/// Parent-session material available to subagent tools.
pub struct SubagentParentContext {
    pub blueprint: SessionBlueprint,
    pub state: SessionState,
    pub snapshot: Arc<ResourceSnapshot>,
    pub model: halter_protocol::ModelId,
    pub subagent_model: halter_protocol::ModelId,
}

#[async_trait]
/// Control plane used by the built-in subagent tools.
pub trait SubagentControl: Send + Sync {
    /// Spawn a subagent from a parent session context. `cancel` is the
    /// calling tool's token: it bounds the spawn itself (start hooks), not the
    /// subagent, which outlives the parent turn.
    async fn spawn(
        &self,
        parent: &SubagentParentContext,
        request: SpawnSubagentRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<SubagentStatus>;
    /// Send additional input to a subagent after its current turn is terminal.
    async fn send_input(&self, request: SendSubagentInputRequest)
    -> anyhow::Result<SubagentStatus>;
    /// Wait for subagent progress or completion, returning early with an
    /// error when `cancel` fires.
    async fn wait(
        &self,
        request: WaitSubagentRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<WaitSubagentResponse>;
    /// Close a subagent, wait for cancellation and resource cleanup, and return
    /// its previous status. [`CloseSubagentRequest::timeout_ms`] bounds waiting;
    /// owned cleanup continues if that deadline expires.
    async fn close(&self, request: CloseSubagentRequest) -> anyhow::Result<CloseSubagentResponse>;
}

#[derive(Debug, Default)]
/// Subagent control implementation used when subagents are unavailable.
pub struct NoopSubagentControl;

#[async_trait]
impl SubagentControl for NoopSubagentControl {
    async fn spawn(
        &self,
        _parent: &SubagentParentContext,
        _request: SpawnSubagentRequest,
        _cancel: CancellationToken,
    ) -> anyhow::Result<SubagentStatus> {
        anyhow::bail!("failed to execute subagent tool: subagent control is unavailable")
    }

    async fn send_input(
        &self,
        _request: SendSubagentInputRequest,
    ) -> anyhow::Result<SubagentStatus> {
        anyhow::bail!("failed to execute subagent tool: subagent control is unavailable")
    }

    async fn wait(
        &self,
        _request: WaitSubagentRequest,
        _cancel: CancellationToken,
    ) -> anyhow::Result<WaitSubagentResponse> {
        anyhow::bail!("failed to execute subagent tool: subagent control is unavailable")
    }

    async fn close(&self, _request: CloseSubagentRequest) -> anyhow::Result<CloseSubagentResponse> {
        anyhow::bail!("failed to execute subagent tool: subagent control is unavailable")
    }
}

#[derive(Clone)]
/// Per-execution context passed to every tool.
pub struct ToolContext {
    pub session_id: SessionId,
    pub working_dir: PathBuf,
    pub path_locks: Arc<PathLockMap>,
    pub tool_sessions: Arc<ToolSessionStore>,
    pub snapshot: Arc<ResourceSnapshot>,
    pub cancel: CancellationToken,
    pub emit: Arc<dyn ToolEventSink>,
    pub policy: Arc<dyn ToolPolicy>,
    pub shell_timeout_secs: u64,
    pub subagent_parent: Option<Arc<SubagentParentContext>>,
}

#[async_trait]
/// Trait implemented by built-in and custom tools.
pub trait Tool: Send + Sync {
    /// Provider-visible tool specification.
    fn spec(&self) -> ToolSpec;
    /// Execute the tool with validated runtime context and raw JSON input.
    async fn execute(&self, context: ToolContext, input: Value) -> anyhow::Result<ToolResult>;
}

/// A tool's typed output. Its `Serialize` form is the structured value hosts
/// and UIs read; `to_model_string` is what the model reads.
pub trait ToolOutput: Serialize {
    /// Render for a model reader: text verbatim rather than JSON-escaped, and
    /// only the fields the model can act on.
    fn to_model_string(&self) -> String;

    /// Erase into the structured value and model text a [`Tool`] returns.
    fn to_tool_result(&self) -> serde_json::Result<ToolResult> {
        Ok(ToolResult::Rendered {
            value: serde_json::to_value(self)?,
            model_text: self.to_model_string(),
            elision: None,
        })
    }
}

#[async_trait]
/// A tool whose output type renders itself for the model. Every `TypedTool`
/// is a [`Tool`]; implement [`Tool`] directly only when the output cannot be
/// typed, as with a passthrough to an external tool server.
pub trait TypedTool: Send + Sync {
    /// Serialized as the result's structured value and rendered as its
    /// model text.
    type Output: ToolOutput + Send;
    /// Provider-visible tool specification, returned by [`Tool::spec`].
    fn describe(&self) -> ToolSpec;
    /// Execute the tool with validated runtime context and raw JSON input.
    async fn run(&self, context: ToolContext, input: Value) -> anyhow::Result<Self::Output>;
}

#[async_trait]
impl<T: TypedTool> Tool for T {
    fn spec(&self) -> ToolSpec {
        self.describe()
    }

    async fn execute(&self, context: ToolContext, input: Value) -> anyhow::Result<ToolResult> {
        Ok(self.run(context, input).await?.to_tool_result()?)
    }
}

#[derive(Default)]
/// Registry and dispatcher for tools.
pub struct ToolRuntime {
    tools: RwLock<HashMap<String, Arc<dyn Tool>>>,
}

impl ToolRuntime {
    /// Create an empty tool runtime.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register or replace a tool by its canonical spec name.
    pub fn register(&self, tool: Arc<dyn Tool>) {
        let spec = tool.spec();
        debug!(tool_name = %spec.name, "registering tool");
        self.tools
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(spec.name.0, tool);
    }

    /// Returns tool specs sorted alphabetically by canonical name.
    /// A stable order keeps the tools section of the prompt byte-identical
    /// across requests, which is the boundary that prefix caches key on.
    pub fn specs(&self) -> Vec<ToolSpec> {
        let mut specs: Vec<ToolSpec> = self
            .tools
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .map(|tool| tool.spec())
            .collect();
        specs.sort_by(|a, b| a.name.0.cmp(&b.name.0));
        specs
    }

    /// Look up the declared [`halter_protocol::ToolConcurrency`] for a registered tool by name.
    ///
    /// Returns `None` when the tool is not registered, letting the caller pick
    /// a conservative default (e.g. `Exclusive`) rather than guessing.
    #[must_use]
    pub fn concurrency_for(&self, name: &str) -> Option<halter_protocol::ToolConcurrency> {
        self.tools
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(name)
            .map(|tool| tool.spec().concurrency)
    }

    /// Clone a runtime containing the selected tools.
    ///
    /// `None` retains every registered tool. `Some` is an exact allowlist, so
    /// `Some(&[])` retains none.
    #[must_use]
    pub fn clone_filtered(&self, allowed: Option<&[String]>) -> Self {
        let allowed = allowed.map(|names| names.iter().collect::<std::collections::HashSet<_>>());
        let tools = self
            .tools
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .filter(|(name, _)| {
                allowed
                    .as_ref()
                    .is_none_or(|allowed| allowed.contains(name))
            })
            .map(|(name, tool)| (name.clone(), tool.clone()))
            .collect();
        Self {
            tools: RwLock::new(tools),
        }
    }

    /// Execute a registered tool by name.
    pub async fn execute(
        &self,
        name: &str,
        context: ToolContext,
        input: Value,
    ) -> anyhow::Result<ToolResult> {
        let tool = {
            let tools = self
                .tools
                .read()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tools.get(name).cloned().ok_or_else(|| {
                warn!(tool_name = name, "attempted to execute unknown tool");
                let mut available = tools.keys().map(String::as_str).collect::<Vec<_>>();
                available.sort_unstable();
                anyhow::anyhow!(
                    "failed to execute tool: unknown tool '{name}'; available tools: {}",
                    available.join(", ")
                )
            })?
        };

        debug!(session_id = %context.session_id, tool_name = name, "dispatching tool execution");
        tool.execute(context, input).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ReadTool, WriteTool};

    fn tool_names(runtime: &ToolRuntime) -> Vec<String> {
        runtime
            .specs()
            .into_iter()
            .map(|spec| spec.name.0)
            .collect()
    }

    #[test]
    fn clone_filtered_distinguishes_all_none_and_an_exact_subset() {
        let runtime = ToolRuntime::new();
        runtime.register(Arc::new(ReadTool));
        runtime.register(Arc::new(WriteTool));

        assert_eq!(tool_names(&runtime.clone_filtered(None)), ["read", "write"]);
        assert!(runtime.clone_filtered(Some(&[])).specs().is_empty());
        assert_eq!(
            tool_names(&runtime.clone_filtered(Some(&["read".to_owned()]))),
            ["read"]
        );
    }
}
