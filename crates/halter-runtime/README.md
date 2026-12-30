# halter-runtime

`halter-runtime` is the execution engine for halter sessions.

It is responsible for turning configuration, resources, provider models, tools, hooks, and persistence into an actual running agent session.

If `halter` is the assembly layer, `halter-runtime` is the component that does the work.

---

## Who this crate is for

### Primary: programmers embedding or extending halter

Use this crate when you need to:

- create or resume sessions programmatically
- submit messages and consume session events
- manage context compaction
- integrate custom prompt assembly or context strategies
- coordinate subagents
- hot-swap compiled resources
- build a service on top of halter without going through the CLI

### Secondary: advanced CLI users

The CLI is a thin wrapper over this runtime. If you want to understand what actually happens when you run:

- `halter run`
- `halter chat`
- `halter resources`

this crate explains the core machinery.

---

## Public API at a glance

Key exports include:

- `SessionRuntime`
- `SessionHandle`, `SessionEventStream`, `SessionError`, `Submission`
- `SessionInit`
- `RuntimeServices`
- `ResourceHandle`
- `EventBus`
- `ContextSettings`
- `ContextManager`, `DefaultContextManager`
- `PromptAssembler`, `DefaultPromptAssembler`
- hook runtime integration helpers
- `CompactionStrategy`, `ModelSummary`, `ProviderDefault`, `CleanWindow`

These are the building blocks for long-lived, tool-using, event-emitting agent sessions.

---

## Mental model

At a high level, `halter-runtime` owns the session lifecycle.

A typical flow looks like this:

1. create `SessionRuntime`
2. open a session with `create_session(...)`
3. receive a `SessionHandle` and continuous `SessionEventStream`
4. submit user messages with `submit(...)`
5. consume session events and watch foreground activity through the session handle
6. interrupt, compact, replay, close, or reopen the conversation

`SessionRuntime` is the factory and coordinator.
`SessionHandle` controls one live session driver.

---

## `SessionRuntime`

This is the main runtime object.

Important methods:

- `new`
- `subagent_control`
- `create_session`
- `resume_session`
- `shutdown`
- `list_sessions`
- `replace_resources`

### Responsibilities

A `SessionRuntime` bundles the services required to execute sessions:

- model registry / providers
- tool runtime
- hook engine integration
- session persistence
- prompt assembly
- context management
- resource handle
- event publication

In other words, it is the runtime environment in which sessions live.

---

## `SessionInit`

`SessionInit` controls how a session starts.

Fields include:

- `session_id`
- `parent_session_id`
- `working_dir`
- `system_prompt_seed`
- `max_turns`
- `default_model`
- `subagent_model`
- `subagent_event_forwarding`
- `subagent_depth`

### Typical use

```rust
use halter_runtime::{SessionInit, SubagentEventForwarding};

let init = SessionInit {
    working_dir: std::env::current_dir()?,
    subagent_event_forwarding: Some(SubagentEventForwarding::All),
    ..SessionInit::default()
};
```

A parent session spawning a subagent would set:

- `parent_session_id`
- `subagent_depth`
- often `subagent_model`

---

## Creating a session

```rust
use halter_runtime::{SessionInit, SessionRuntime};

async fn start(runtime: &SessionRuntime) -> anyhow::Result<()> {
    let (session, events) = runtime.create_session(SessionInit {
        working_dir: std::env::current_dir()?,
        ..SessionInit::default()
    }).await?;

    session.shutdown(None).await?;
    Ok(())
}
```

The top-level SDK exposes this as `Halter::new_session`.

---

## `SessionHandle`

The handle is cloneable; one event receiver accompanies each newly opened driver.
Keep a handle to submit more input across idle periods. Dropping the last handle
releases the driver after foreground work, queued runnable input, background jobs,
and subagents finish. It does not cancel active execution. Event streams and status
receivers do not retain the session. Dropping a stream does not stop execution.

Release runs resource cleanup and the `SessionEnd` hook with reason
`session_released`. Deferred input and history remain stored for `resume_session`,
which opens a fresh idle driver. Use `shutdown(None)` to cancel work and close the
session explicitly. Old handles stay closed when the stored conversation is reopened.

Release closes child agents, including completed ones, just as explicit shutdown
does. Reopening the parent does not reactivate those agents. Spawn replacements,
or reopen a child's stored conversation separately by its session ID.

A persistent PTY or background job can keep a session open indefinitely after
its last handle is dropped. Keep a handle if you need to stop that work
explicitly; otherwise only runtime shutdown can close it.

Important methods:

- `id()` / `session_id()`
- `submit(Message::user(...))`
- `discard(&message_id)`
- `status()` / `subscribe_status()`
- `interrupt(timeout)`
- `shutdown(timeout)`
- `replay()` / `export_trace()`
- `compact(trigger, custom_instructions)`

### `submit(...)`

Returns `Submission { message_id, sequence }` after input commits to the session
store. `sequence` identifies the acknowledged `InputAccepted` event. Idle
sessions start execution. During inference or a foreground tool, accepted input
queues until a safe boundary after outstanding tool results. `InputDelivered`
records delivery alongside the user `MessageItem`. The pending inbox lives outside the compaction
window, so rollover cannot discard accepted input.

Only user messages are accepted. Assistant responses and tool results remain
runtime-owned. Admission is bounded; submission can return `InboxFull` or
`Closed`. Recoverability after process exit depends on the configured store.

`InputRejected` records removal without delivery. `InputDeferred` reports input still
queued after interruption, failure, shutdown, or idle resume. Deferral preserves
the input for later execution. These events describe admission and delivery;
they do not promise a final reply or completion of background work.

`ExecutionFailed` defers the input whose attempt failed before delivery. New
messages skip that entry; resubmit its ID to retry it or discard it while idle.
`ExecutionStopped` marks untouched inputs after that failure. They remain eligible
for delivery when a later submission starts foreground work.

The `retryable` flag describes the failure, not a scheduling policy. Even when
it is `true`, an `ExecutionFailed` input needs an explicit resubmission of its ID.

The receipt's sequence identifies the acceptance in replay. Submitting the same queued ID
records a fresh acceptance boundary with its original contents, without adding
a duplicate inbox entry. A delivered or rejected ID is an idempotent lookup:
submission returns its ID and recorded acceptance sequence without a new event
or execution. Use `replay()` to read its recorded events.

### `status()` and `subscribe_status()`

`status()` reads the current `Idle`, `Running`, or `Closed` state of this handle.
`subscribe_status()` returns a watch receiver initialized with that value. Changes
may coalesce; the receiver exposes current activity, not a durable transition log.
Activity includes inference, foreground tools, and compaction. Background processes
can remain active while the session is idle. Status belongs to the live incarnation
and is not persisted or restored from the session log.

A clean event stream closure emits one transient
`SessionStatusChanged { status: Closed }` after all committed events, then ends.
This notification has sequence zero and is absent from replay. Status receivers
also report `Closed`; neither kind of receiver keeps the driver alive.

### `discard(&message_id)`

Remove queued input while idle, recording `InputRejected` without adding it to
history. The method returns `true` when it removes an entry and `false` when the
ID is no longer pending. It returns `Busy` during execution, compaction, or
cancellation cleanup; use `interrupt(None)` first when necessary. All retained
input counts toward inbox capacity, including deferred entries, so discarding
an unwanted entry also releases capacity.

### `interrupt(timeout)`

`interrupt(None)` cancels foreground execution and waits for tool cleanup and
final commits. `Some(duration)` bounds the caller's wait for cooperative
cancellation. If it expires, the method returns `SessionError::TimedOut` and
requests forced recovery; call `interrupt(None)` to await settlement. In-flight
storage writes or blocking code can delay final settlement.
Earlier pending input remains recorded without automatically restarting execution.
A later submission starts work again. Cancellation cannot undo completed effects,
and custom tools must honor their token and settle their owned resources.

The SDK's `HalterSession` prelude alias names `SessionHandle`; clients submit
messages and control the session without constructing turns.

### `replay()`

Returns the session's committed event log in sequence order.

This is useful for:

- transcript display
- testing
- UI hydration after reconnect
- postmortem debugging

The log is the session's source of truth: on load, the runtime folds any
events past the persisted state checkpoint back onto it
(`halter_protocol::fold`), so replay and resumed state cannot drift apart.

### `export_trace()`

Serializes the session's trace — including subagent sessions — from the
committed event log, in the same JSONL format the live `TraceRecorder`
writes (minus the pre-commit `pending_event` preview lines). Because it is
derived from the store, it works for any persisted session whether or not
`traces_dir` was configured while it ran. Also available store-level as
`export_session_trace(store, session_id)`.

The live trace survives resume: `resume` reopens `<session_id>.txt` for
appending (writing the header only for a new file), and each restored
subagent rejoins its parent's trace without a second `subagent_header`.

### `compact(...)`

Runs one compaction pass through the configured `CompactionStrategy`, with
`PreCompact`/`PostCompact` hooks around it, and applies the result the same
way automatic compaction does. Unlike the automatic path, a strategy failure
propagates to the caller, who asked for compaction explicitly.

When there is nothing to compact the call still returns `Ok(())` and logs
`ContextCompacted { summary: "No compaction needed.", effects: None }`, a
marker that changes no state. `PostCompact` does not fire and the
`SessionStart` hooks are not re-armed. A rewrite, manual or automatic, arms
them with source `compact` for the next turn. `PreCompact` fires only if the
strategy's `needs_compaction` could not rule the pass out up front.

With `ProviderDefault` installed by hand on a provider that cannot compact
natively (the builder refuses that combination from config), you can see an
error like:

> `failed to compact session: provider '{}' does not support compaction`

### `shutdown(timeout)`

Closes the live driver, cancels foreground work, and awaits cleanup of owned
subagents and tool resources. The event stream ends. Stored history remains
available to `resume_session`, which creates a fresh driver starting idle.
`None` waits for cleanup. `Some(duration)` bounds the wait; on timeout the method
returns `SessionError::TimedOut` and requests forced process cleanup. The session
stays fenced against reopening until cleanup and final commits settle. Call
`shutdown(None)` to await that cleanup.

---

## Event flow

## `EventBus`

The runtime exposes a publish/subscribe event bus.

Important methods:

- `EventBus::new(capacity)`
- `publish(...)`
- `subscribe()`
- `dropped_events()`

### Why it matters

This lets you separate execution from observation.

You can:

- stream session events to a terminal UI
- feed them into logs or metrics
- power a web frontend
- react to tool starts/stops
- inspect event drops under backpressure

Example sketch:

```rust
use halter_runtime::EventBus;

let bus = EventBus::new(1024);
let mut rx = bus.subscribe();

// elsewhere: bus.publish(event)
// consumer: read events from rx
```

If consumers fall behind, `dropped_events()` provides visibility into loss.

---

## Context management

Large sessions need compaction.

This crate exports:

- `ContextSettings` and `ContextCapExceeded` — the trigger threshold, the
  hard cap, and the typed error the cap raises
- `ContextManager` and `DefaultContextManager` — planning the next request
- `CompactionStrategy`, `CompactionContext`, `CompactionTrigger`, and
  `CompactionEffects` — the strategy seam
- `ModelSummary` — the default strategy: the session's model writes a
  context checkpoint and the next window starts from it
- `ProviderDefault` — the provider's native compaction, on Halter's trigger
- `CleanWindow` — model-managed notes and history recovery after a clean wipe

### Who decides what

The runtime owns *when*. Every append goes through `SessionState::append`,
which advances the session's `TokenLedger` (the last completed response's
reported context size, a heuristic estimate of everything appended since,
and the current prompt/tool request base).
At each consistent boundary — right after an assistant response with no tool
calls, and before every provider request once the pending appends have landed
— a ledger at or past `ContextSettings::compaction_threshold` runs the
strategy, and then `max_tokens` is enforced with `ContextCapExceeded`. After a
strategy failure the rest of the turn waits for the ledger to grow by half the
threshold before trying again (`ContextSettings::compaction_due_after`). A tool
call is never separated from its result, and server-side auto-compaction is
never used.

The strategy owns *what happens*. `compact(ctx)` receives a
`CompactionContext` that reads the session (state, ledger, prompt segments,
tool specs, the default model and its provider) and can act through the
runtime: `append` puts a message in the transcript and the event log
(`MessageItem`), `record` logs one without touching the transcript
(`MessageRecorded`), `infer` runs one inference with the turn's own static
prefix (so it shares the prompt cache) and records its reply, and `execute_tool_calls` runs tools through hooks and policy. It
returns the replacement window and compacted prefix as `CompactionEffects`,
which `apply` writes through the same `halter_protocol::fold::apply_event`
replay uses, so live and replayed sessions agree. Strategies can also
contribute tools and system-prompt segments. At each boundary,
`context_boundary` receives the session id, logical window, effective counts,
threshold, and persisted notification ids; it returns exactly-once reminders
for the current window and nothing else: the trigger stays the runtime's.
Each delivered reminder is logged as `CompactionNotified { id }` followed by
its `MessageItem`, so the delivered set replays from the log. A
`Message::System` reminder lands at the end of the history, not in the
system prompt, so it does not invalidate the prompt cache.
When a pass returns `Err` or `Ok(None)` after appending, the runtime records a
`ContextRestored` event that puts the window back; the pass's messages, tool
runs, and usage stay in the log and the session totals. An error whose chain
holds a `ProviderCompactionRejected` was billed: the runtime first logs its
text and usage as a `MessageRecorded` assistant reply, so that usage reaches
the session totals and, for an automatic pass, the turn's usage. Before any hook, the
runtime asks `needs_compaction(state, capabilities, trigger)` (default
`true`); `false` skips the pass without `PreCompact`, `PostCompact`, or a
state change, which is how `ModelSummary` skips an empty session and
`ProviderDefault` skips a pass that would shed no message (a manual pass over
an existing prefix still runs). A strategy that
can only tell by doing the work returns `Ok(None)` from `compact`: `PreCompact`
has fired, `PostCompact` does not, and an automatic pass backs off as after
a failure. So does a rewrite that leaves the context still at or over the
threshold, with a `Warning`, so the turn does not pay for the same rewrite at
every boundary. Install one with `HalterBuilder::with_compaction`.

`ModelSummary` runs up to two inferences: when the `task` tool is registered,
a nudge to persist remaining work (only that reply's `task` calls run; its text
and other calls never reach the next request, though the event log keeps the
whole reply), then the built-in checkpoint instructions
(`default_compaction_prompt`, plus a manual pass's custom instructions). The
reply becomes the next window as one user-role message after the static
prefix, with a todo reminder when the nudge ran calls. The same message
carries the user's first request and, when it differs, the latest one,
verbatim up to 4,000 bytes each (`CARRIED_REQUEST_MAX_BYTES`), as separate
text parts; the first is copied from the previous checkpoint, so it stays
byte-identical across compactions. A reply that stopped
early (`max_tokens`, a refusal, a pause) or has no text fails the pass. `ProviderDefault`
hands `Provider::compact` the window its
`ProviderCapabilities::compaction_strategy` allows: everything before the
latest assistant block for a dedicated endpoint; for an inline request,
everything before the current turn's latest assistant block, with the latest
user message kept verbatim at the head of the window. In both cases the
summary remains before the preserved messages in the next provider request.
An automatic pass that would shed no messages is skipped instead of
re-summarizing the existing summary; a manual pass still runs.

### CleanWindow

Select `context.compaction = "clean_window"` to keep continuity in durable
notes and session history. The system prompt explains that saturation wipes
the conversation. `notes`, `session_search`, and `new_context` are always
installed, including in child sessions with tool allowlists. These tools
manage session continuity; they do not grant access to project files.

The runtime owns this strategy's trigger policy too: reminders at 50% and
75% of `compaction_threshold`, then a forced rollover strictly above 90%.
Milestone IDs are persisted with the session checkpoint and reset by each
window transition. A successful `new_context` call requests rollover at the
next consistent boundary, after all pending tool results have been recorded.
It does not spend another inference asking for a checkpoint.

For forced rollover, the runtime asks for a checkpoint and allows at most
four checkpoint replies. Only `notes`, `session_search`, and `new_context`
calls execute. Every other call gets an error result naming those three, so
each call is answered and the model learns why it did nothing; the offered
tools are not narrowed, because that would make the window's largest request
miss the prompt cache. Text stays in the reply. The reminder does not ask for
item IDs, which the model cannot see; it asks for what only the model knows,
and the model can use `session_search` to quote earlier requests exactly. A
failed or refused call, such as a rejected `notes` write, gets its error back
and another reply, even if `new_context` succeeded in the same reply. The
exchange ends, and the window is wiped, when `new_context` succeeds in a
reply with no failed call, when a reply makes no tool call, when the provider
request fails or the hard cap blocks it, when tool execution fails, or when
the four replies are spent. Cancellation stops the turn and keeps the window
for the next boundary. A PreCompact hook that blocks rollover fails the turn
before another provider request. PostCompact hooks run after successful
rollover.

PreToolUse hooks govern the three recovery tools like any other tool; they
are not exempt. A blocked call returns the hook's reason to the model as a
tool error. A blocked `notes` write is not counted as saved, so the notice
says "nothing was saved". A blocked `new_context` gets another reply, and a
window whose `new_context` stays blocked is still wiped when the reply
budget runs out (or, outside the exchange, by the forced rollover above
90%), so a hook cannot strand the session in a full window.

`ContextWindowRolledOver` commits the new window's opening notice, advances
the logical window, clears the old transcript, provider response chain,
dynamic prompt additions, and file-view cache, and rebuilds the token
ledger. The static system prefix stays unchanged. The current turn continues
from one user message, built once and never edited, so it stays a stable
cache prefix for the whole window. It opens with `CLEAN_WINDOW_BOOTSTRAP`
and says how the window ended, for example:

> Session context has been wiped. This notice comes from the harness, not
> the user.
> Window 0 ended: it filled up and was wiped automatically; notes were
> saved during the checkpoint exchange, which ended because new_context was
> called.
> Notes files written in window 0: "checkpoint". Read one with notes
> read_file; notes list_files_by_prefix lists every file, older ones
> included.
> The full history of every window stays searchable: session_search
> list_items with role "user" lists every user request, read_item reads any
> item in full, and search_contents finds text.
> First: read your notes, re-read the user requests quoted below and check
> the notes against them, check the task list, then continue the work.

The other endings are "you called new_context, so no checkpoint exchange
ran", or "nothing was saved" with "a reply made no tool call", "the model
request failed", "the tool calls could not run", or "its reply budget ran
out". The notice names only tools the session offers: without `task` it
skips the task list. It lists at most ten notes paths,
then "and N more", and points to `notes list_files_by_prefix` for the rest.
When background jobs, running subagents, or the PTY session outlive the
wipe, it lists them by id under "Still running across the wipe; manage them
by these ids:", ten at most and 200 bytes each.

The notice then quotes the session's first user request and the latest one
before the wipe, each as a separate text part labelled as history and capped
at 4,000 bytes with a pointer to `session_search`. Messages the harness wrote
(this notice, the checkpoint reminder, Stop-hook continuations, skill
injections) are never quoted as requests: they carry `UserMessage::harness`
IDs, and `session_search` indexes them under role `harness`, so `list_items`
with role `user` returns only real requests. The first request is carried
verbatim from notice to notice. If window 0 had no text request, a later
window labels its first one "Earliest user request this notice can quote,
from window N" rather than the session's first. With both quotes the notice
costs at most about 2,000 tokens per window, and only when requests are
long.

The notice has to fit: the turn fails if the new window starts above 90% of
the threshold. CleanWindow gives the notice half of what the static prefix
leaves under that line and, when it does not fit, rebuilds it with quotes
capped at 1,000 bytes, then 250, then none. Shorter quotes also list fewer
notes paths and running items (none once quotes are 250 bytes; counts
remain). The wipe statement, how the window ended, the `session_search`
instructions, and the first steps never shrink.

The session-scoped `task` list survives rollover. Its default store is still
in memory; it does not survive restarting the harness process. Notes survive
resume when the same root is used. History survives according to the chosen
session store (SQLite for persistence across process restarts).

The remaining 10% of the threshold, plus the default 20,000-token gap to the
model limit, provides room for the checkpoint exchange. Large tool results
can consume that room in one step, and so can a `session_search` read
during the checkpoint. The hard cap applies to checkpoint requests too; if
it prevents a checkpoint, CleanWindow warns and wipes, and the notice says
the model request failed. Choose a threshold that leaves room for your tools and model.
If even the bare notice exceeds the rollover threshold, the turn fails with
an actionable configuration error instead of repeatedly wiping the window.

| Tool | Actions and limits |
| --- | --- |
| `notes` | `write_file`, `append_to_file`, `read_file`, `list_files_by_prefix`, `search_contents`. Virtual paths reject empty, `.` and `..` segments; `~` is literal. Files hold at most 1,000,000 UTF-8 bytes. Reads cover the full file or an inclusive one-based line range in bounded pages; pass `next_byte` as `start_byte` to continue, including within long lines. Listings and literal searches paginate in stable file-ID order with `next_after` passed as `after`; use prefixes to narrow them. Each response is at most 32,000 serialized bytes. Corrupt files appear as individual error entries. |
| `session_search` | `list_windows`, `list_items`, `read_item`, `search_contents`. Includes all committed windows, including the live one. Items use stable opaque IDs derived from window and event sequence. Filter by window, role, or tool; paginate with `next_after` passed as `after`. Reads use one-based inclusive line ranges. Responses cap rows and bytes; continue a truncated read, including within long lines, by passing `next_byte` as `start_byte`. |
| `new_context` | Takes `{}`. Save notes before calling it. |

Default tool descriptions call notes and history private model-only state.
Embedders can replace that wording and storage through the typed backends:

```rust,no_run
use std::sync::Arc;
use halter::compaction::{CleanWindow, FsNotes, StoreSearch};
use halter::session::{SessionStore, SqliteSessionStore};

# fn example() -> anyhow::Result<()> {
let store: Arc<dyn SessionStore> = Arc::new(SqliteSessionStore::open("sessions.db")?);
let strategy = CleanWindow::new(FsNotes::new("notes")?, StoreSearch::new(store.clone()));
let builder = halter::Halter::builder()
    .with_session_store(store)
    .with_compaction(Arc::new(strategy));
# Ok(())
# }
```

This example requires the `sqlite` feature. Supply implementations of
`NotesBackend` and `SessionSearchBackend` to `CleanWindow::new` for custom
storage; each trait also exposes `description()`. The default filesystem
backend hashes session IDs and virtual paths into private storage filenames,
uses atomic replacement for writes, and fixes its root independently of
session working directories. A bounded metadata header lets scans filter by
prefix without reading unrelated file bodies; listings read only metadata.
Legacy JSON notes remain readable and upgrade on their next write or append.
`StoreSearch::new(store)` caches the most recently queried session and indexes
only events committed after its cached sequence. Switching sessions evicts the
cache. Window listings follow chronological ordinal order, including empty
windows. Text searches still scan the indexed history; very long logs may
benefit from a custom backend with a text-search index.

The context manager then plans the request from the (possibly compacted)
state: the full transcript window, the carried prefix, prompt segments, and
the ledger's effective count as the size estimate.

### Practical implication

If you are building long-lived coding sessions, context management is what keeps them alive without unbounded prompt growth.

---

## Prompt assembly

Prompt assembly is exposed through:

- `PromptAssembler`
- `DefaultPromptAssembler`

The runtime includes an embedded default system prompt sourced from:

- `crates/halter-runtime/prompts/default-system.md`

### What prompt assembly combines

A realistic prompt assembly pass can include:

- built-in system prompt
- `system_prompt_seed` from `SessionInit`
- configured prompt overrides
- compiled resource instructions
- the skill index (names and descriptions; bodies arrive as user messages when the model calls `skill`)
- selected conversation history, including hook system messages and hook
  additional context

System messages after the first other message stay where they are in the
history: providers encode them in place rather than in the system prompt, so
adding one leaves the cached prefix intact (see `SystemMessage`). Hook
additional context is appended to the history as a system message too; it no
longer edits the system prompt.

### Keeping the cached prefix stable

Within one context window, each request repeats the previous request's
system prompt, tools, cache breakpoints and messages byte for byte and only
adds messages. Compaction and CleanWindow rollover start a new window, and
system messages added before a window's first other message join its system
prompt. `prefix_stability_tests` checks this over a scripted session with
hooks on every event, tool batches, a compaction and a resume.

The embedder can still change the prefix mid-window, and each of these costs
one cache write of the whole window:

- `replace_resources` with different skills changes the skill index and the
  tool list from the next turn.
- Registering a tool on the shared `ToolRuntime` changes the tool list from
  the next request.
- A turn with a different model (`Turn::default_model`) uses that model's
  cache, and a different reasoning effort changes the request options.

This is important because the final model request is not just "the last user message".

---

## Resource hot-swapping

`SessionRuntime::replace_resources(...)` lets you atomically swap the resource handle used by future prompt assembly and runtime lookups.

This is useful when:

- you recompiled repo-local skills/plugins
- a project changed instructions on disk
- you want to reload policy or prompt resources without rebuilding the whole runtime

Existing sessions keep running against the runtime, but new prompt assembly operations use the updated resource set. That includes the skill index and whether the `skill` tool is offered. Each turn and each manual `compact` binds to the resources current when it starts and stores that snapshot with its commit, so a resumed session runs against the current resources, not the ones it was created with.

---

## Resuming and listing sessions

### `resume_session(session_id)`

Reopens a stored conversation with a fresh handle and event stream, starting idle.
Recorded tool results remain history; tools and old background processes are not restarted.

Use this when you have a durable session store and want continuity across process restarts.

What the log cannot carry is reset. If the session used the `shell`, `pty` or
`browser` tool since it was last resumed and this process holds none of that
state, resume appends a system message telling the model its shell directory,
environment and variables, pty sessions and browser pages are gone. State
kept inside Function hooks or custom tools is the embedder's to restore.
`once` hooks are remembered by position, so reorder hooks between runs only
if re-firing (or skipping) them is acceptable.

### `list_sessions()`

Returns the session inventory known to the backing store.

This is useful for:

- building admin UIs
- selecting resumable sessions
- cleanup or maintenance workflows

---

## Subagent support

Subagents are not a bolt-on feature. The runtime has first-class support for them.

Key components include:

- `subagent_control()` on `SessionRuntime`
- `parent_session_id` and `subagent_depth` in `SessionInit`
- dedicated subagent modules in the crate

### Why this matters

A parent session can delegate work while preserving:

- lineage
- policy constraints
- event attribution
- model routing
- persistence

Subagent control is also coordinated with the tool layer, where tools like
`spawn_agent`, `wait_agent`, `send_input`, and `close_agent` live.
`send_input` is accepted only after the target child turn is terminal; use
`wait_agent` while work is running, or `close_agent` to cancel it. A timed-out
`wait_agent` response includes `target_statuses` so callers can see the current
state of every requested child.
`close_agent` accepts optional `timeout_ms` to bound waiting for cancellation and
cleanup. Omitting it waits without a deadline. Expiry returns a timeout error
and requests forced cleanup; final settlement can continue afterward.

The parent's log records each child. Every spawn, turn start, turn finish and
close appends a `SubagentUpdated` event, which is folded into
`SessionState::subagents`. A record older than the generation already held is
ignored. `SessionRuntime::resume` rebuilds the registry from that state, so
`wait_agent`, `send_input` and `close_agent` work on the parent's agents in a
new process. A child that was still running when its process stopped comes
back `Cancelled`, with an error that says it was interrupted; `send_input`
continues it.
A child turn that fails (a provider error, for example) ends the child
`Failed`, with the turn's error and its whole cause chain.

---

## Hooks integration

An SDK `PreToolUse` hook registered with `with_block_on_failure(true)`
blocks tool execution if its handler returns an error, times out or is
cancelled. The run summary retains the failure or cancellation for
diagnostics. Only a completed response consumes a one-time hook.

This runtime is where hooks become operational.

It is responsible for invoking hook dispatch around meaningful lifecycle boundaries like:

- session start/end
- user prompt submission
- tool execution
- permission requests
- compaction
- subagent lifecycle

If you're debugging why a tool call was blocked or why extra system guidance appeared in the conversation, the hook invocation path through `halter-runtime` is usually where to look.

### How a failed tool call reaches the model

A call fails, and the tool result carries a `ToolError`, when:

- a `PreToolUse` hook blocks it (the error is the block reason);
- its arguments are not valid JSON. The provider stream keeps the text it
  received in `ToolCall::arguments` as a JSON string, and the runtime answers
  `invalid tool input: the arguments are not valid JSON (<serde error>), so the
  tool did not run; send the call again with its arguments as one JSON object.
  Received: <text>`. The check runs after `PreToolUse` hooks, so a hook that
  returns `updated_input` can repair the call;
- the tool returns an error. The message is the whole `anyhow` chain (`{:#}`);
- the tool panics. The message is `tool '<name>' panicked: <payload>; it may
  have partially completed`, and the turn goes on.

Error text is bounded like any other output (`tools.output`). Anthropic gets
the message with `is_error: true`. The OpenAI Responses and Chat Completions
dialects have no such flag, so a failed result with no content is sent as
`error: <message>`, one with text as `<text>\n\nerror: <message>`, and one
with JSON as `{"error":<message>,"result":<value>}`. Successful results are
sent unchanged.

---

## Runtime services

`RuntimeServices` and `ResourceHandle` help package runtime dependencies and the currently active compiled resources.

You will care about these when building a custom embedding, custom runtime composition layer, or resource reload system.

---

## Realistic embedding pattern

A service embedding halter-runtime directly often looks like this architecturally:

1. load config with `halter-config`
2. build providers and model registry with `halter-providers`
3. build tool runtime with `halter-tools`
4. load/compile resources with `halter`
5. create a durable session store with `halter-session`
6. construct `SessionRuntime`
7. create/resume sessions on demand
8. subscribe to event streams for UI/logging

If you don't want to assemble all of that manually, use `halter::Halter`.

---

## Failure modes and operational concerns

### Provider capability mismatch

The default `ModelSummary` strategy only needs the provider to answer a
request, so it works everywhere. `ProviderDefault` needs native compaction;
`HalterBuilder::build` rejects `context.compaction = "provider_default"` when
the default model's provider lacks it. For these two summary strategies, a
failed automatic pass degrades to an uncompacted turn with a `Warning` event
and a failed manual `compact(...)` returns the error. Past
`context.max_tokens`, the turn fails with `ContextCapExceeded` before the
provider is called.


### Event backpressure

The underlying `EventBus` can drop events for slow subscribers. The session
stream uses committed sequence numbers to recover its own events from storage.

The session stream also includes subagent events when `subagent_event_forwarding`
is enabled. Forwarded events keep the child `session_id` and use a bounded,
128-event buffer. Slow consumers receive a synthetic `Lagged` event when that
buffer overflows. The configured forwarding cap also emits `Lagged` and stops
forwarding for the current execution when exceeded. These transient events do
not advance the parent's replay cursor; recover child history from its log or
export the parent's trace to include child activity.

### Persistence conflicts and the session write lease

An open session driver serializes commits, including input acceptance while a
provider or tool runs. The executor's store operations route through that driver,
which owns the current commit head. The execution lease still protects internal
conversation operations and hook ordering. Manual `compact` returns `Busy` during
execution. Avoid calling it from a hook on its own active session.

The lease and driver registry are process-local. Two processes writing the same
session still surface `SessionCommitConflict` from `halter-session`.

A provider refusal (`StopReason::Refusal`) ends the turn with `TurnFailed { refusal: Some(..), retryable: false, cancelled: false }`; `error` is the refusal's `Display` text. The refused reply's tool calls never run, even if they finished streaming. It is logged as `MessageRecorded` rather than as a transcript `MessageItem`, and the provider response chain is reset, so the next turn starts from the last valid transcript. Separately, a tool call still open when a stream ends is executed only when the stream said it finished (`EndTurn` or `ToolUse`); after `MaxTokens`, an error, an interruption, a refusal, or no `MessageEnd` at all it is dropped.

A turn that never finished, because the process crashed or the turn task was aborted, stays open in `SessionState::open_turn`. The next writer (`resume` or the next turn) closes it with `TurnFailed { cancelled: true, retryable: false }` before logging anything else. Tool batches are checkpointed before they run and after their results. Any tool call still without a result when a turn is closed, whether interrupted or failed, gets an error result that says whether it had started (so it may have had side effects) or never ran.

### Misconfigured subagent depth or model routing

If tool policy and runtime session init disagree about subagent constraints, delegation may fail.
When a parent session runs under a wrapper model such as a full-turn model judge,
configure `models.subagent = "auto_resolve"` if children should inherit the
parent's concrete model instead of recursively entering the wrapper again.

---

## Guidance for advanced users

- Use the default assembler and context manager first; replace them only if you have a concrete reason.
- Subscribe to the event bus early in development. It makes runtime behavior dramatically easier to understand.
- Treat session replay as a first-class debugging tool.
- Use durable session backends if you want resumability across restarts.
- Be explicit about default vs subagent model roles.

---

## Example: keeping a session open

```rust
use futures::StreamExt;
use halter_protocol::Message;
use halter_runtime::{SessionInit, SessionRuntime};

pub async fn interact(runtime: &SessionRuntime, prompt: &str) -> anyhow::Result<()> {
    let (session, mut events) = runtime.create_session(SessionInit {
        working_dir: std::env::current_dir()?,
        ..SessionInit::default()
    }).await?;
    let listener = tokio::spawn(async move {
        while let Some(event) = events.next().await {
            println!("{:?}", event?.payload);
        }
        Ok::<(), anyhow::Error>(())
    });
    session.submit(Message::user(prompt)).await?;
    tokio::signal::ctrl_c().await?;
    session.shutdown(None).await?;
    listener.await??;
    Ok(())
}
```


The event listener stays attached across foreground executions and idle periods.
The client chooses when to shut down the session.

---

## Related docs

- `../halter/README.md` — high-level builder and convenience layer
- `../halter-session/README.md` — session persistence backing the runtime
- `../halter-tools/README.md` — tool execution surface used inside turns
- `../halter-hooks/README.md` — event interception and policy overlays
- `../halter-providers/README.md` — model backends invoked by the runtime
- `../halter-cli/README.md` — command-line wrapper over this engine
