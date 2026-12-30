# Changelog

All notable changes to this project are documented in this file.

The format loosely follows [Keep a Changelog](https://keepachangelog.com/)
and this project adheres to [Semantic Versioning](https://semver.org/)
once a `1.0.0` line is cut.

## [Unreleased]

Provider safety and classifier refusals become a first-class outcome instead
of an ordinary reply, an error string, or a silent end of turn. The new
`StopReason::Refusal` variant (which also makes `StopReason` no longer
`Copy`) and the new `TurnFailed::refusal` field make this a minor release on
the pre-1.0 line: `0.12.0` when cut.

### Added

- `StopReason::Refusal(Refusal)` and `halter_protocol::Refusal { category,
  explanation }`, both optional strings. On the wire the variant is
  `{"refusal":{"category":..,"explanation":..}}`; the unit variants keep
  their bare-string form. `Refusal` implements `Display` and
  `std::error::Error`.
- `TurnFailed { refusal: Option<Refusal> }`, omitted from JSON when absent,
  so older logs decode unchanged.
- `FakeProvider::refusing(refusal)` ends every reply as that refusal.
- SDK `PreToolUse` checks can opt into `Hook::with_block_on_failure(true)`.
  Incomplete checks deny the call and leave one-time checks armed. Code
  constructing `Hook` or `ConfiguredHandler` by struct literal needs the
  new `block_on_failure` field. Use `false` for existing observer behavior.

### Changed

- Every provider reports a policy block as `MessageEnd` with
  `StopReason::Refusal`:
  - Anthropic: `stop_reason: "refusal"`, with `stop_details.category` and
    `stop_details.explanation` from `message_delta` or the response.
  - OpenAI Responses: refusal content parts and `response.refusal.*` events
    (no longer streamed as assistant text), `incomplete_details.reason`
    `content_filter`, and `*_policy` / `*policy_violation` error codes in
    `response.failed`, in-stream `error` frames and HTTP error bodies. These
    errors are no longer surfaced as provider failures or retried.
  - OpenRouter: the moderation 403 (`error.metadata.reasons`) becomes a
    refusal with category `moderation`; upstream reasons such as Gemini
    `SAFETY`, `PROHIBITED_CONTENT`, `BLOCKLIST`, `SPII` and `RECITATION` map
    to a refusal carrying that reason as the category.
- A refused reply ends the turn with `TurnFailed { refusal: Some(..),
  retryable: false, cancelled: false }`. Its tool calls never run, and it is
  logged as `MessageRecorded` (with the refusal as its `stop_reason`), not as
  a transcript `MessageItem`, so the next turn's request carries no refused
  turn and starts a fresh provider response chain.
- A model-judge panelist that refuses is dropped; a refused synthesis falls
  back to the default member. A refused prompt hook or compaction checkpoint
  fails with the refusal rather than parsing its text. Refused replies never
  count as usable token-ledger reports.

### Fixed

- A tool call left open by a stream that did not finish normally is now
  dropped instead of auto-closed and executed. Only a `MessageEnd` of
  `EndTurn` or `ToolUse` auto-closes an open call; `MaxTokens`, `Error`,
  `Interrupted`, `Refusal` and a stream with no `MessageEnd` drop it, with a
  warning. A call truncated by `max_tokens` whose arguments happened to parse
  used to run.

## [0.11.0] - 2026-11-22

The shell tool drops the embedded brush interpreter for a fresh detected
shell per call, guarded by a tree-sitter-bash argv allowlist. `edit` takes a
list of edits applied all-or-nothing. Compaction gets its own timeout,
rejects refused or truncated summaries, sheds long tool turns, and stops
firing `PostCompact` for passes that changed nothing. Hook context and
mid-conversation system messages move in-band so they no longer invalidate
the prompt cache, and a round of timer fixes stops timeouts pre-empting,
tying with or outliving the recovery they guard. Public struct fields
(`ProviderTimeouts::compact`, `ReplayMeta::wire_model`,
`PolicySettings::max_tool_timeout_secs`), a new `PolicyError` variant,
changed constructor signatures, removed types, and changed tool input
schemas and hook semantics make this a minor release on the pre-1.0 line.

Published crates: `halter-protocol`, `halter-hooks`, `halter-config`,
`halter-providers`, `halter-session`, `halter-tools`, `halter-runtime`, and
`halter` at `0.11.0`. `halter-cli` also moves to `0.11.0` but remains
`publish = false`. The vendored `halter-brush-core` and
`halter-brush-builtins` crates are gone and will not be published again.

### Added

- [docs/timeouts.md](docs/timeouts.md) lists every timeout and retry in the
  harness, what encloses what, and every way each wait can end.
- `[resilience.timeouts] compact_secs` (default 300, also a per-provider
  override) and `ProviderTimeouts::compact`, which bound one whole unary
  compaction request. Compaction used `request_secs`, which for streams covers
  only the time to response headers, so a compaction that legitimately took
  longer than 60s to write its summary always timed out.
  **Breaking:** `ProviderTimeouts` struct literals must set `compact`, and
  `ResilienceTimeoutsConfig` literals `compact_secs`.
- `Provider::resilience_policy` (default `None`; the built-in providers and
  `ModelJudgeProvider` report the policy they wrap) and
  `ResiliencePolicy::recovery_window`, the shortest outer deadline that lets
  a provider detect one stalled attempt and retry it.
- `halter_protocol::ProviderCompactionRejected { reason, text, usage }`: the
  error a compaction returns for a response it was billed for but cannot
  apply. The Anthropic and OpenRouter adapters return it for a refused,
  truncated or incomplete summary, and `ProviderDefault` for an empty one;
  `ResilientProvider` passes it through unretried. Additive. For embedders:
  return it from a custom `Provider::compact` or `CompactionStrategy` that
  rejects a paid-for response, and the runtime counts its usage.

### Changed

- **Breaking:** the `edit` tool takes a list of edits. Its input is now
  `{"edits": [{"path", "old_string", "new_string", "replace_all"}, ...],
  "expected_sha256"}`; the top-level `path`, `old_string`, `new_string` and
  `replace_all` are gone, with no single-edit shorthand. A call in the old
  shape, or with an empty `edits`, is refused with an error that shows the new
  shape. Edits apply in order, a later edit to a file matching the text the
  earlier ones left, and they may span files. If any edit fails (no match, an
  ambiguous match, a denied path, a stale hash, an unreadable file), no file is
  written and the error names the edit by index and path. Each file then gets
  one atomic write; a failed write restores the files written before it, but a
  crash between two writes can still leave some files edited. `expected_sha256`
  is refused when the edits touch more than one file. The output is now
  `{files: [{path, file_hash_before, file_hash_after}], edits: [{path,
  occurrences_in_file, replacements_applied}]}`, and the model sees one line per
  file. Hooks that read an `edit` call's `path` must read `edits[].path`.
- **Breaking:** the `shell` tool no longer runs commands in an embedded brush
  shell. Each call now starts a fresh `<shell> -c <command>` (Codex/pi style),
  so `cd`, `export`, and shell variables don't carry over between calls. Pass
  `cwd` and `env` instead.
- The shell is detected once per process: `$SHELL` if it names bash, zsh, or a
  POSIX sh, otherwise `bash`, `zsh`, then `sh` on `PATH`. On Windows the order
  is Git Bash, `pwsh`, then `powershell`. The tool description names the
  shell, its version, and notes for its dialect and the host OS (zsh globbing,
  bash 3 and POSIX sh gaps, PowerShell syntax, BSD userland on macOS).
- Each command runs in its own process group, which is terminated (TERM, a
  500 ms grace period, then KILL) when the command exits, times out, is
  cancelled, or the session stops. Children started with `&` no longer outlive
  the call; use `background` for long-running processes. A timeout or
  cancellation now returns the output captured so far.
- `background` jobs run in the same detected shell instead of `/bin/sh`, and
  spawning no longer requires Unix.
- `pty` runs in the detected shell with the same scrubbed environment as
  `shell`, instead of `/bin/sh` with its own variable list.
- Command hooks with `shell = "bash"` use the detected shell. Bash and zsh
  still run as login shells (`-lc`); a POSIX sh, including ksh, now runs with
  `-c`. A `$SHELL` such as fish no longer drops hooks to `/bin/sh`: the
  `PATH` fallback (bash, then zsh) is used.
- The detected shell is public as `halter_tools::{detected_shell, Shell, ShellKind}`.
- `env` entries with an empty key, `=` or NUL in the key, or NUL in the value
  are rejected by `shell` and `background`.
- **Breaking (hook contract):** `PostCompact` fires only after a compaction
  replaced the context. Before, an automatic or manual pass that found
  nothing to compact still ran `PostCompact` with the summary
  `"No compaction needed."`; after the skip of automatic prefix-only passes
  (below) that happened at every busy boundary. Now:
  - A strategy can say up front that it has nothing to do with the new
    `CompactionStrategy::needs_compaction(state, capabilities, trigger)`
    (default `true`). The runtime asks before any hook. On `false` the pass
    is skipped: no `PreCompact`, no `compact` call, no `PostCompact`, no
    SessionStart re-arm. `ModelSummary` and `ProviderDefault` implement it.
  - When `compact` returns `Ok(None)` after doing work, `PreCompact` has
    already fired and `PostCompact` does not. An automatic pass backs off
    like a failed one (see `compaction_due_after` below), so the same work
    and its `PreCompact` are not repeated at the next boundary.
  - A manual `compact(..)` that finds nothing to do still returns `Ok(())` and
    still logs `ContextCompacted { summary: "No compaction needed.", effects:
    None }`, but fires no `PostCompact` and no longer re-arms the
    `SessionStart` hooks with source `compact`.
  - A blocking `PreCompact` hook is unchanged: it is asked again at the next
    due boundary.

  For embedders: a `PostCompact` hook can now treat its call as proof that
  the context was rewritten, and `compact_summary` is always a real summary.
  A hook that used `PostCompact` as "a compaction was attempted" should move
  to `PreCompact`, or watch the event stream for `ContextCompacted`. A custom
  strategy whose `compact` returns `Ok(None)` without doing work should
  implement `needs_compaction` so its hooks stay quiet.

- **Breaking (hook contract):** an automatic compaction that rewrites the
  context, including a CleanWindow rollover, now arms the `SessionStart`
  hooks with source `compact` for the next turn, as a manual rewrite always
  did. Before, only `compact(..)` did, so a `SessionStart` hook matching
  `compact` (the place to put back context a summary drops) never ran in
  sessions that only compacted on the ledger's trigger. It fires once per
  turn however many rewrites the previous turn saw, and never after a pass
  that skipped, failed, was blocked, or declined. For embedders: a hook that
  assumed `compact` meant "a caller asked" should read the `PostCompact`
  `trigger` instead.

- `ModelSummary`'s checkpoint now carries the user's first request and,
  when it differs, the latest one, verbatim, as extra text parts after the
  summary (`FIRST_REQUEST_LABEL`, `LATEST_REQUEST_LABEL`, each request
  clipped to `CARRIED_REQUEST_MAX_BYTES` = 4,000 bytes). Before, both
  survived only as the model's paraphrase, and after a second compaction as
  a paraphrase of a paraphrase. The first request is copied from the
  previous checkpoint, so it stays byte-identical however often the session
  compacts. A checkpoint grows by at most about 8 KB. For embedders: the
  checkpoint message may now have up to three parts, so code that compared
  its `plain_text()` with `CHECKPOINT_PREFIX` plus the summary should read
  its first part.
- **Breaking:** `OpenAiProvider::new_with_headers_and_resilience`,
  `OpenAiProvider::new_with_oauth_headers_and_resilience`, and
  `OpenRouterProvider::new_with_headers_and_resilience` take a new
  `halter_providers::ResponsesOptions` argument before the resilience policy.
  The shorter constructors use `ResponsesOptions::default()`.
- `[providers.openai]` and `[providers.openrouter]` accept `strict_tools`
  (default `false`), the `strict` value sent on every Responses function tool.
  Setting it for `[providers.anthropic]` fails validation.
- OpenAI and OpenRouter replay reasoning items. The Responses stream decoder
  now stores the whole `reasoning` output item as JSON in
  `ThinkingBlock::signature` (before, only its `encrypted_content`). Requests
  send each stored item back ahead of that turn's text and tool calls when the
  message came from the same provider and upstream model, so stateless
  (`store: false`) requests keep the model's reasoning, as pi and rig do. On
  OpenAI with `store: false` only items carrying `encrypted_content` are
  replayed, since OpenAI keeps no item to resolve an id-only reference against.
  OpenRouter, which reads the item's own content, and stored OpenAI requests
  replay every item. Signatures stored by older versions are not replayed.
- **Breaking:** `ReplayMeta` has a new `wire_model` field: the upstream model
  id (`ResolvedModel::model`) of the request that produced the message, recorded
  at materialization. Reasoning replay compares it instead of the configured
  alias in `ReplayMeta::model`, so repointing an alias at another model stops
  replay, and renaming an alias does not. It is optional in serialized
  transcripts, and messages without it never replay Responses reasoning items.
  Code that builds `ReplayMeta` with a struct literal must set it or use
  `..Default::default()`.
- `AssembledPrompt::rendered_prefix` (and `rendered`) no longer contain the
  compacted prefix items; `prefix_cache_key` still covers them, over the same
  bytes as before. Codecs send the items from `ProviderRequest::compacted_prefix`.
- OpenRouter requests now ask for `include: ["reasoning.encrypted_content"]`
  for models with a reasoning effort. `include_encrypted_reasoning` in
  `[providers.openai]` and `[providers.openrouter]` (default `true`) and
  `ResponsesOptions::include_encrypted_reasoning` turn it off.
- Built-in tools read their input leniently. None rejects a field it does not
  know (`notes` and `session_search` dropped `deny_unknown_fields`), and an
  optional parameter given as `null`, a blank string, `0`, `[]` or `{}` counts
  as absent, so a model that fills every schema property gets the defaults
  instead of an error. Required fields and real values of the wrong type are
  still errors. `halter_tools::placeholder_as_default` gives serde-typed tool
  inputs the same rule.
- `write` takes `create_dirs` (default `false`). When true, missing parent
  directories are created first, each one approved by the write policy before
  it exists. Without it, a missing parent is an error that names the directory
  and the flag.
- `edit` ignores an `expected_sha256` that is not a 64-digit hex sha256 (such as
  `""` or `"unused"`), and accepts one in upper case. A stale one names the
  file's current hash.
- Calling an unknown tool returns an error that lists the available tools.
- Tool call arguments that are not valid JSON are no longer replaced with `{}`.
  `ToolCall::arguments` keeps the text as a JSON string, and the call is
  answered with `invalid tool input: the arguments are not valid JSON (<serde
  error>), so the tool did not run; send the call again with its arguments as
  one JSON object. Received: <text>`. The tool does not run. The check follows
  `PreToolUse` hooks, so a hook can repair the arguments. Anthropic replays such
  a call with `input: {}`.
- A tool error reaches the model with its whole `anyhow` cause chain, as do
  background-job failures, subagent failures and `TurnFailed` errors.
- On the OpenAI Responses and Chat Completions dialects, which have no error
  flag on a tool result, a failed result with no content is sent as
  `error: <message>` instead of the bare message. Anthropic, which has
  `is_error`, is unchanged, and so are successful results on every dialect.
- A panic in a tool fails that call with `tool '<name>' panicked: <payload>;
  it may have partially completed` and the turn continues. Before, the panic
  failed the whole turn (`session execution panicked`) and the call was
  answered `tool call interrupted while running; it may have partially
  completed`.
- `session_search` input errors start with `invalid tool input:` like other
  built-in tools. `halter_tools::parse_input` is public.
- CleanWindow opens each new window with a harness notice instead of a fixed
  sentence. `CLEAN_WINDOW_BOOTSTRAP` is now its fixed first line, so match it
  with `starts_with`, not equality. The notice says how the window ended and
  whether a checkpoint was saved, lists the notes files written in that
  window, names the `session_search` calls that recover every user request,
  says what to do first, and quotes the session's first user request and the
  latest one before the wipe (each capped at 4,000 bytes). It is built once
  per rollover, so it stays a stable cache prefix for the whole window.
- The CleanWindow checkpoint reminder no longer asks for window and item IDs
  the model cannot see. It asks for what only the model knows (requirements
  from other messages, decisions, verified progress, files changed,
  learnings, next steps), and `session_search` now runs during the checkpoint
  exchange alongside `notes` and `new_context`. The 50% and 75% reminders no
  longer mention stable history IDs.
- `UserMessage::harness(text)` builds a user-role message the harness wrote,
  marked by a `harness-` ID prefix, and `UserMessage::is_harness()` tests for
  it. Stop-hook continuations, skill injections, the CleanWindow notice and
  reminder, and the model-summary and judge guidance messages use it.
  `session_search` indexes these messages under the new role `harness`, so
  `list_items` with role `user` returns only real user requests.
- CleanWindow's notice names only the tools the session offers, lists the
  background jobs, running subagents, and PTY session that outlive the wipe
  (ten at most, by id), and caps its notes-path list at ten with a pointer to
  `notes list_files_by_prefix`. When it would start the new window above 90%
  of the threshold it shrinks its quotes (4,000, then 1,000, then 250 bytes,
  then none) and its lists instead of failing the turn; the wipe statement
  and the `session_search` instructions always remain. A window after one
  that had no text request labels its first quote "Earliest user request
  this notice can quote" instead of the session's first.
- **Breaking:** the shell allowlist (`policy.shell.allow`,
  `HALTER_POLICY_SHELL_ALLOW`, `PolicySettings::allowed_shell_commands`) now
  holds argv patterns instead of program names, and covers `shell`,
  `background` and `pty`. tree-sitter-bash parses each command line, and
  every command it would run must match a pattern. That includes each stage
  of a pipeline or list, subshells, `$(…)` and backquotes, function bodies,
  literal `sh -c` / `eval` scripts, and the commands that `sudo`, `env`,
  `timeout`, `nice`, `nohup`, `time`, `exec`, `command` and `builtin` run.
  A pattern is whitespace-separated globs, one per argv word, and a trailing
  `*` matches the remaining words: `"git diff *"`, `"cargo test *"`. A run-time
  word (`$VAR`, a glob, a substitution) matches only that trailing `*`, a
  command line that doesn't parse is rejected, and under PowerShell only
  `["*"]` permits commands. The default is `["git *", "cargo *", "rg *",
  "ls *", "find *", "true", "cd *"]`; `["*"]` turns the check off. An old
  entry such as `"git"` now allows only a bare `git`, so append ` *`.
  `ToolPolicy::check_shell_command` (defaulting to `check_shell_enabled`) and
  `PolicyError::ShellCommandRejected` carry the check;
  `halter_tools::default_shell_allow()` is the default list.

### Removed

- **Breaking:** shell strict mode. `policy.shell.mode` is gone from the config
  (and now fails as an unknown field).
- **Breaking:** `ShellMode`, `PolicySettings::shell_mode`,
  `ToolPolicy::{shell_mode, check_shell_command_strict}`, `ShellModeConfig`,
  and `ToolSessionStore::shell_session`. `ToolSessionStore::background_session` and
  `BackgroundRegistry` are now public.
- The vendored `halter-brush-core` and `halter-brush-builtins` crates and the
  `vendor/` directory. They are no longer published.
- **Breaking:** `SessionCommand::AppendSystemPrompt`. Nothing handled it, and
  editing the system prompt mid-window would invalidate the prompt cache.
  Set system-prompt text at creation with `SessionInit::append_system_prompt`,
  or add it later from a hook (`with_additional_context`,
  `with_system_message`), which lands in-band.

### Fixed

- The `background` tool's spawn takes the `id` it is passed: the job runs
  under that id and spawn returns it, where it used to ignore the id, start
  the job under another, and leave the model addressing one that did not
  exist. An id already in use in the session is refused before anything
  starts; an omitted or blank id is assigned as before. The schema says what
  `id` is, and an unknown id's error lists the session's job ids.
- Anthropic requests replay a thinking block only to the provider that recorded
  it. Before, every block was sent with its signature whatever its origin, so
  after a switch from OpenAI or OpenRouter a Responses reasoning item reached
  Anthropic as a thinking signature, which the API rejects. Thinking from
  another provider is dropped; that turn's text and tool calls are kept.
- Anthropic requests drop empty user text parts, and a user message left with
  no content, instead of sending `{"type":"text","text":""}`, which the API
  rejects. Tool results on either side of such a message stay in one user
  message. Non-empty transcripts encode as before.
- OpenAI and OpenRouter Responses requests no longer send the compacted prefix
  twice. The assembler rendered its items as JSON into `rendered_prefix`, which
  became the developer message (or `instructions`), while the codec also sent
  them as input items. The Anthropic single-string `system` field, used when a
  request has no system or skills breakpoint, now renders the compacted prefix
  as the block path does, inside `<compacted_context>`, instead of as raw JSON.
- `ProviderDefault` inline compaction (Anthropic, OpenRouter) can now shed a
  long tool-using turn. The window it keeps verbatim is the latest user
  message, then the current turn's latest assistant block and its tool
  results; everything before that block is summarized. Before, only messages
  before the latest user message were eligible, so a single long turn never
  shrank and every later pass reported "Compacted 0 older messages".
- Automatic `ProviderDefault` passes that would only re-summarize the existing
  compacted prefix are skipped. Before, each one cost a provider call, rewrote
  the summary, and invalidated the prompt cache behind it. A manual
  `compact(..)` still runs one. `compacted_count` now counts the messages that
  left the window.
- The Anthropic compaction transcript no longer quotes thinking blocks as
  `[thinking]` text, which the API refused as reasoning extraction.
- Anthropic compaction rejects a response whose `stop_reason` is not
  `end_turn` or `stop_sequence` (refusal, `max_tokens`, missing), and
  OpenRouter compaction rejects a `status` other than `completed`. Before, a
  truncated or refused summary replaced the session history.
- Usage billed by a rejected compaction response now reaches the session's
  `usage_so_far` and, for an automatic pass, the turn's `TurnCompleted`
  usage. The runtime logs the rejected reply as a `MessageRecorded`
  assistant message carrying its usage (no new event kind; the window is
  restored as before, so the model never sees it). Before, the tokens of a
  refused or truncated summary, and of an empty `ProviderDefault` response,
  were lost. `ModelSummary`'s checkpoint inference already counted its
  usage; a stream that fails mid-reply still loses its partial usage, as any
  turn does.
- `ModelSummary` rejects a checkpoint reply that stopped early
  (`max_tokens`, a refusal, or a pause), as the provider adapters already
  did for `ProviderDefault`. Before, the fragment replaced the window. The
  pass fails like an empty summary: a warning and a backoff when automatic,
  an error when manual; its usage is counted.
- OpenRouter compaction sends its instructions as the last user input instead
  of top-level `instructions`. Behind a transcript that ended on the
  assistant, models continued the conversation and that reply became the
  summary.
- After an automatic compaction fails, or its strategy declines after doing
  work, the turn waits for the ledger to grow by half the threshold before
  trying again (`ContextSettings::compaction_due_after`). Before, the same
  request was resent at every boundary.
- An automatic compaction that rewrites the context but leaves it at or over
  the threshold now backs off like a failed pass (until the ledger grows by
  half the threshold) and logs a `Warning`. Before, every later boundary of
  the turn paid for another rewrite. This happens with `ModelSummary` when
  the static prompt, tools and checkpoint alone reach the threshold, and with
  any strategy whose kept window does.
- OpenAI and OpenRouter Responses requests send `"strict": false` on every
  function tool. Before, `strict` was omitted, which the Responses API defines
  as `true`, so whether tool schemas were enforced depended on the upstream.
  Halter's built-in tools have optional properties and do not meet strict
  mode's schema rules.
- A system message after the first other message is encoded in place
  instead of in the system prompt, so it no longer invalidates the prompt
  cache. On Anthropic it is a user turn wrapped in `<system-reminder>` tags,
  on Responses a `developer` item, and on Chat Completions a `system`
  message. This covers CleanWindow's 50% and 75% reminders, hook system
  messages, rejected-input reasons and the resume notice. Each CleanWindow
  reminder used to re-write the whole window to the cache: about 113-121k
  extra cache-write tokens per Opus eval run. One a hook appends inside a
  tool batch follows the batch's results. System messages before the first
  other message still join the system prompt, so sessions without later
  system messages encode exactly as before.
- Chained Responses requests (`previous_response_id`) no longer drop later
  system messages, and the Responses compaction request includes them.
- **Behaviour change for embedders:** hook `additional_context` is appended as
  a system message where the hook ran, just before the hook's own system
  message, instead of being added to the system prompt. Context from a hook
  that runs before a window's first request (SessionStart, the first
  UserPromptSubmit, PostCompact) still joins the system prompt. Later context
  is in-band, so it no longer rewrites the cached prefix: before, each
  PreToolUse or PostToolUse context invalidated the cache for the next
  request. Context now lives in the transcript, so compaction can summarize or
  drop it, where before it stayed in the system prompt until a CleanWindow
  rollover. It also no longer piles up in the system prompt: a
  UserPromptSubmit hook used to add another copy every turn. Sessions recorded
  by earlier versions keep the segments they recorded until a rollover clears
  them, so they encode as before.
- The subagent tools (`spawn_agent`, `wait_agent`, `send_input`,
  `close_agent`) emit `ToolRuntimeEvent::Completed` on every error path, so
  each `Started` has a matching end.
- A subagent whose turn ends in `TurnFailed` (a provider error, for example)
  is reported `Failed` with that error, or `Cancelled` when the failure was a
  cancellation. It was reported `Completed` with no output.
- `PolicyError::Io` no longer prints its `io::Error` twice when the chain is
  shown with `{:#}`. Its plain `Display` no longer includes the cause.
- A rejected CleanWindow checkpoint write no longer wipes the window
  silently. The model gets the error and another reply, up to four checkpoint
  replies in all, and a `new_context` beside a failed call does not end the
  exchange. The new window's notice reports whether anything was saved and
  why the exchange ended: `new_context`, no checkpoint call, a failed or
  over-cap model request, failed tool execution, or a spent budget.
- A CleanWindow checkpoint call to a tool other than `notes`,
  `session_search`, or `new_context` is answered with an error result naming
  those three, and the model gets another reply. Before, the call and the
  reply's text were dropped silently. An exchange whose reply makes no tool
  call now ends with "a reply made no tool call".
- The CleanWindow notice no longer quotes a Stop-hook continuation such as
  "Continue." as the latest user request.
- PreToolUse hooks that block a recovery tool during the checkpoint exchange
  are reported accurately: the model sees the hook's reason, a blocked
  `notes` write is not counted as saved, and a blocked `new_context` gets
  another reply until the budget runs out, after which the window is wiped.
- The default read roots use the system temp dir (`std::env::temp_dir()`)
  instead of `$TMPDIR` falling back to `/tmp`. On Windows, where `TMPDIR` is
  unset, `/tmp` resolved to a missing `<drive>:\tmp`, so every read under the
  default `PolicySettings` failed with "allowed root does not exist". Unix
  behaviour is unchanged.
- The default scratch write root is `<temp dir>/halter`
  (`halter_tools::default_write_root()`) instead of `/tmp/halter`, in both
  `PolicySettings` and `PolicyConfig`, and the policy creates it the first time
  a check needs it. Before, a missing `/tmp/halter` failed every write check
  with "allowed root does not exist", on any platform. A configured root that
  doesn't exist is still an error. On macOS the scratch root moves from
  `/tmp/halter` to the per-user `$TMPDIR/halter`. The starter config template no
  longer lists `allowed_write_roots` explicitly, so it keeps the default.
- **Breaking:** `[resilience.request_retry] deadline_secs` (`RetryPolicy::deadline`)
  is now a budget for the total backoff slept between attempts, not wall time
  from before the first attempt. Before, any attempt that ran at least
  `deadline_secs` exhausted the budget by itself, so at the defaults (60s
  deadline, 60s `request_secs`, 60s `stream_idle_secs`) a stalled request or
  stream timed out and was never retried. Time inside an attempt is bounded by
  the timeouts; a retry sequence is bounded by `max_attempts` and this budget.
  Configs that set a large deadline only to cover attempt time can lower it.
- The streaming HTTP client no longer sets a reqwest `read_timeout` of
  `stream_idle_secs`. That timer started at send, so it raced `request_secs`
  for the response headers and won with a less specific error whenever
  `request_secs` was the longer one. The body stays bounded by the per-event
  `stream_idle_secs` timer.
- **Breaking:** config validation rejects `timeouts.connect_secs` that is not
  less than `timeouts.request_secs`, globally and in each provider's effective
  config, with an error naming both keys. Such a connect timeout could never
  fire.
- The OpenAI rate-limit wait (an open cooldown or a full request or token
  window) no longer counts against `request_secs`. It ran inside the attempt's
  request timer, so a Retry-After cooldown longer than `request_secs` timed out
  every attempt before it was sent. The timer now starts when the permit is
  granted. The wait still ends on cancellation.
- Provider transports use one HTTP client with only a connect timeout. The
  unary client's reqwest `timeout(request_secs)` started after, and tied
  with, the compaction timer, so it could never fire first; the Anthropic
  streaming send's own `request_secs` timer was likewise dominated by the
  setup timer around it. Both are removed; `ResilientProvider`'s timers are
  the only request bounds.
- Prompt and agent hooks wait at least the model provider's recovery window
  (at the defaults about 121s) instead of their configured timeout alone (30s
  and 60s by default). The hook timer fired before the provider's own 60s
  request and idle timers could, and hooks fail open, so any provider stall
  silently dropped the hook's decision, including a block. A longer
  configured timeout is kept.
- A bounded session shutdown (`shutdown(Some(timeout))`) cancels running
  SessionEnd hooks when its deadline passes; they are recorded as cancelled
  and `SessionShutdownComplete` is still committed. Before, SessionEnd hooks
  got a cancellation token that never fired, so they ran on for their own
  timeout (600s for command hooks) after the caller had stopped waiting, and
  a CLI exit killed them mid-run with nothing recorded. A wait for a session
  lease held by another writer also ends at that deadline; a free lease is
  still taken. `shutdown(None)` is unchanged.
- Bounded `SessionHandle::interrupt`, `SessionHandle::shutdown`, runtime
  shutdown and `close_agent` keep waiting up to `FORCED_RECOVERY_GRACE` (5s,
  newly public) after their deadline, where forced recovery starts, and return
  its result. Before, the caller's timer and the driver's shared one instant,
  so a bounded call always returned `TimedOut` even when forced recovery
  settled at once, and the caller could not tell a recovered session from a
  stuck one. A bounded `close_agent` that bounds an earlier unbounded close now
  forces it at its own deadline. **Behavior change:** a bounded call can
  return up to 5s after its timeout, and returns `Ok` where it used to return
  `TimedOut`.
- An unbounded `close_agent` (no `timeout_ms`) ends when its tool call is
  cancelled, returning `cancelled`; the close itself is still requested and
  cleanup continues in the background. Before, cancelling the parent turn
  could not end the call while a child's cleanup hung. `close_agent` now
  reports `cancellable: true`.
- Forced turn recovery (`force_interrupt_turn`, used when an interrupt,
  shutdown or subagent close passes its deadline) retries a
  `SessionCommitConflict` at most 8 times, with a 10ms-per-attempt backoff,
  then returns the conflict. It retried without a cap or pause, so a store
  that kept conflicting spun forever while holding the session lease.
- `halter auth openai login` no longer aborts on one bad connection to its
  callback listener. A socket that closed or stalled before its headers, a
  malformed request, or a callback with a stale state (an old browser tab)
  each returned an error that ended the login; they now count against the
  16-request stray budget. A provider error or a missing code under the
  expected state still ends the login.
- `policy.max_tool_timeout_secs` (default 3600) and
  `PolicySettings::max_tool_timeout_secs` cap the `timeout_ms` a model may
  pass to `shell`, `pty`, `wait_agent` and `close_agent`; `ToolPolicy` gains
  `max_tool_timeout` (default one hour). A larger value is rejected with an
  error naming the maximum, before anything runs. Before, any value was
  accepted, so `timeout_ms: 18446744073709551615` made a command or wait
  effectively unbounded. **Breaking:** `PolicySettings` and `PolicyConfig`
  struct literals must set the new field; a model call above one hour that
  used to run is now rejected.
- Zero timeouts that meant something other than what they said are refused.
  Config validation rejects `policy.shell.timeout_secs = 0` (it silently ran
  every command with a 1s timeout) and `policy.max_tool_timeout_secs = 0`
  (it rejected every model timeout). A hook `timeout = 0` (or `timeout_sec`)
  now loads with a `zero_timeout` warning and the handler's default timeout:
  hooks fail open, so a zero timeout made a blocking hook allow everything.
  **Breaking:** configs with either policy zero no longer load. The zeros
  that remain, `wait_agent`/`close_agent` `timeout_ms: 0` and a
  `Some(Duration::ZERO)` interrupt or shutdown deadline, mean "poll" or
  "force now" and are documented in [docs/timeouts.md](docs/timeouts.md).
- Provider timeout messages print the configured duration (`50ms`, `1.5s`)
  instead of whole seconds, which read "after 0s" for sub-second timeouts.
- `spawn_agent`, `send_input`, `wait_agent` and `close_agent` return serde's account
  of what is wrong with a malformed input ("invalid tool input: missing field
  `target`") instead of a bare "invalid input" that hid it from the model.

### Upgrading from 0.10

- Building `halter-tools` now compiles tree-sitter's C sources, so a C
  compiler must be available. The brush crates are no longer dependencies.
- `edit` calls send `{"edits": [{path, old_string, new_string,
  replace_all}], expected_sha256}`. Hooks that read an `edit` call's `path`
  read `edits[].path`; code that reads its output reads `files[]` and
  `edits[]`.
- `shell` no longer keeps state between calls: pass `cwd` and `env` instead
  of `cd` and `export`, and use `background` for anything started with `&`.
- `policy.shell.allow` entries are argv patterns: append ` *` to a bare
  program name (`"git"` becomes `"git *"`). The list now also gates
  `background` and `pty` commands, and every command in a pipeline or
  substitution, so a custom list may need entries it did not before.
  `policy.shell.mode` must be removed from configs.
- Code that used `ShellMode`, `PolicySettings::shell_mode`,
  `ToolPolicy::{shell_mode, check_shell_command_strict}`, `ShellModeConfig`
  or `ToolSessionStore::shell_session` moves to
  `ToolPolicy::check_shell_command`. Exhaustive matches on `PolicyError`
  need a `ShellCommandRejected` arm.
- `ProviderTimeouts` literals set `compact`, `ResilienceTimeoutsConfig`
  literals `compact_secs`, `PolicySettings` and `PolicyConfig` literals
  `max_tool_timeout_secs`, and `ReplayMeta` literals `wire_model` (or use
  `..Default::default()`).
- `OpenAiProvider::new_with_headers_and_resilience`,
  `new_with_oauth_headers_and_resilience` and
  `OpenRouterProvider::new_with_headers_and_resilience` take a
  `ResponsesOptions` before the policy; pass `ResponsesOptions::default()`.
- Replace `SessionCommand::AppendSystemPrompt` with
  `SessionInit::append_system_prompt` or a hook's `with_system_message`.
- Configs fail to load with `policy.shell.timeout_secs = 0`,
  `policy.max_tool_timeout_secs = 0`, or a `connect_secs` not below
  `request_secs`. Model tool timeouts above one hour are rejected.
- `[resilience.request_retry] deadline_secs` now budgets backoff sleep only;
  a value raised to cover attempt time can come down.
- A `PostCompact` hook no longer runs for a pass that changed nothing; use
  `PreCompact` or `ContextCompacted` for "a compaction was attempted". A
  `SessionStart` hook matching `compact` now also runs after automatic
  rewrites; read the `PostCompact` `trigger` to tell them apart. A custom
  `CompactionStrategy` whose `compact` returns `Ok(None)` without working
  should implement `needs_compaction`.
- Match `CLEAN_WINDOW_BOOTSTRAP` with `starts_with`, and read the first part
  of a `ModelSummary` checkpoint rather than its whole `plain_text()`.

## [0.10.0] - 2026-11-14

Tools now return typed output: a structured value for hosts and separate text
for the model, with a per-result budget on that text. The release also adds
opt-in `tracing` and OpenTelemetry support and fixes long replies failing on
their delta count. `ToolResult` gains a variant, `ToolsConfig` and
`RuntimeServices` gain fields, the transcript no longer holds a tool's
structured value, and the MSRV moves to 1.89, requiring a minor release on
the pre-1.0 line.

Published crates: `halter-protocol`, `halter-hooks`, `halter-config`,
`halter-providers`, `halter-session`, `halter-tools`, `halter-runtime`, and
`halter` at `0.10.0`. `halter-cli` also moves to `0.10.0` but remains
`publish = false`. `halter-brush-core` stays at `0.6.0` and
`halter-brush-builtins` at `0.3.0`: the only vendored change is a lint entry
in `halter-brush-core`'s manifest, which does not affect the built crate.

### Added

- `telemetry` feature on the `halter` crate with `halter::telemetry`, an
  opt-in `tracing` subscriber helper: `TelemetryConfig` (`try_init`,
  `try_init_with(layer)`, and `env_filter()`/`fmt_layer()` for manual
  composition), `LogFormat`, `compose_directives`, and
  `NOISY_TARGET_SUPPRESSIONS`. Library crates still never install a
  subscriber; without the feature, `tracing-subscriber` is not a dependency.
- `tracing` spans with stable names and identifier fields: `turn`
  (`session_id`, `turn_id`; records `provider`, `model`, `model_id`,
  `provider_iterations`, token usage, and `outcome`), `tool_call`
  (`tool_name`, `tool_call_id`, `outcome`, `is_error`), `provider_request` and
  `provider_compaction` (`provider`, `provider_kind`, `model`, `model_id`,
  `attempt`, `outcome`, `error_kind`), `subagent` (`agent_id`, `session_id`,
  `parent_session_id`, `outcome`; a root span linked with `follows_from`), and
  the debug-level `hook_dispatch`.
- `halter-hooks` emits `hooks.matched` (debug) and `hooks.decision` events.
  Blocks, stops, and deny/ask permission decisions log at info; reasons are
  only logged at debug.
- README "Observability" section documenting the subscriber boundary, the span
  reference, and the logging conventions.
- `otel` feature on the `halter` crate (implies `telemetry`) with
  `halter::telemetry::otel`: an OTLP trace and metric exporter built on OTLP
  HTTP/protobuf via the workspace's existing `reqwest` client (no `tonic`,
  no second `reqwest` major version). `OtelConfig` builds `tracing_subscriber`
  layers (trace via `tracing-opentelemetry`, including the `subagent`
  `follows_from` link exported as a real OTel span link; metrics via a custom
  layer that derives instruments from the span/event contract so library
  crates stay free of an OTel dependency), each layer already carrying its
  own per-layer filter so OTel exports `info`-level halter spans regardless
  of `RUST_LOG`, plus an `OtelGuard` that flushes and shuts down both
  providers within a bounded timeout (precisely honored for the tracer;
  `opentelemetry_sdk` 0.33's meter provider uses its own internal ~5s bound
  instead). `TelemetryConfig::try_init_with_otel` composes the console
  formatter and the OTel layers as siblings so both keep their own filter —
  use it instead of `try_init_with(layers.combined())`, which nests
  everything under one shared filter and would otherwise silently export
  nothing with `RUST_LOG` unset. Honors the standard `OTEL_*` env vars
  (endpoint, service name, resource attributes, sampler) with builder
  overrides for each. Opt-in only: enabling the feature adds no behavior, and
  no OTel exporter, provider, or global state is installed unless the
  embedder explicitly calls `OtelConfig::build()`. Metrics: GenAI token
  usage, turn/tool-call/provider-request durations, tool-call and provider
  retry/rate-limit counters, and a subagent concurrency gauge, all with
  low-cardinality attributes only (never `session_id`, `turn_id`,
  `tool_call_id`, or `agent_id`). `halter-cli` adds a matching `otel` feature
  that forwards to `halter/otel` and only activates export when
  `OTEL_EXPORTER_OTLP_ENDPOINT` is set.
- Typed tool output. `halter_tools::ToolOutput` (`Serialize` plus
  `to_model_string`) separates the structured value hosts read from the text
  the model reads, and `halter_tools::TypedTool` (`type Output: ToolOutput`,
  `describe`, `run`) is a `Tool` through a blanket impl. `ToolResult` gains
  `Rendered { value, model_text, elision }`, with
  `ToolResult::to_model_string`, `ToolResult::structured`, and
  `ToolResultMessage::to_model_string`.
- Tool output budget. `[tools] max_output_bytes` (default `51200`; `0`
  disables) bounds the model text of every tool result before it is
  committed. A larger result keeps its head and tail around one marker line,
  unless the marker would cost as much as the cut saves, in which case the
  result is committed whole. The full output is written to
  `<tools.output_dir>/<sanitized session id>/<message id>.txt`, where the
  session id has every character outside `[A-Za-z0-9_-]` replaced by `_` and
  the message id is that of the tool result message. The default directory
  is `halter-<user>/tool-output` under the system temporary directory
  (`<user>` from `USER`; `halter/tool-output` when it is unset); a relative
  `output_dir` is resolved against the process working directory when the
  runtime is built. Files are readable by their owner only. A
  `ToolResult::Json` is written pretty-printed so it can be searched by
  line. The marker states how much of the result was cut, names the file,
  and says to `grep` it or `read` it with `offset` and `limit`; its sizes
  describe the result, not the file. The `ToolExecutionCompleted` event records
  `elision.original_bytes` and `elision.spill_path`; the structured `value`
  is not cut. Oversized tool error messages, including a pre-tool hook's
  block reason, are bounded the same way. `RuntimeServices` gains
  `tool_output: ToolOutputSettings`. Building a runtime warns when the output
  directory is outside the allowed read roots.

### Changed

- **Breaking:** `ToolResult` has a fourth variant, `Rendered`. Hosts that
  match on it exhaustively must add an arm; `to_model_string()` and
  `structured()` cover the common cases without a match. Session logs written
  by earlier versions load unchanged.
- **Breaking:** the transcript no longer holds a tool's structured value.
  `ToolExecutionCompleted` carries the whole `Rendered` result: `value`,
  `model_text`, and `elision`. The transcript `ToolResultMessage` carries
  `Text` holding the same model text and nothing else, so the model text is
  stored in both places and the structured value only in the event. A host
  that read a structured value from a transcript tool message must read it
  from the completion event.
- **Breaking:** `ToolsConfig` gains `max_output_bytes` and `output_dir`, and
  `RuntimeServices` gains `tool_output`; struct literals need the new fields
  or `..Default::default()`.
- Every in-tree tool returns `ToolResult::Rendered` instead of
  `ToolResult::Json`. `value` keeps the previous JSON shape, so
  `result.structured()` reads it as before, but the serialized `kind` is
  `"rendered"`, which is what hooks see in `tool_response`. The model now
  reads rendered text instead of escaped JSON: `read` returns the file text
  under a one-line header, `grep` and `glob` one hit per line, `write` and
  `edit` a one-line confirmation, `shell` its output followed by a status
  line only when the exit was not a plain `0`, and `wait_agent` the child's
  final message under a one-line status header. The `read` tool with
  `line_numbers = true` shows `N<tab>line` text; the `lines` array is still
  in `value`. A truncated `grep` names the `offset` that continues it, also
  as `next_offset` in `value`; in `count` and `files_with_matches` modes,
  which do not page, it says to raise `max_matches` instead. `notes`, `session_search`, `browser`, and
  `image` render `key: value` lines in key order through `halter_tools::Report`.
- Every provider codec, the session-history search text, and the token ledger
  render tool results through `ToolResult::to_model_string`. The ledger now
  counts a tool result's error text, which it previously skipped; its
  accounting version is 3, so persisted ledgers are rebuilt once.
- **Breaking:** workspace MSRV raised from 1.88 to 1.89. `rusqlite` moves
  from 0.32 to 0.42, which bundles SQLite 3.54 or later and clears
  RUSTSEC-2026-0459 (CVE-2026-119375); every `rusqlite` release that does
  so requires Rust 1.89. Only the `sqlite` feature of `halter-session`
  links SQLite.
- `halter-cli` builds its subscriber with `halter::telemetry`, with the same
  defaults (`RUST_LOG`, default `warn`, noisy-target suppression, JSON with
  `--output-file`). Log lines now include span context when spans are enabled
  (`RUST_LOG=info` or more verbose).
- `ResilientProvider` log events name the adapter label `provider_kind` instead
  of `provider`; retry events also carry `error_kind`.
- Unparseable tool-call argument warnings log `raw_arguments_len`; the raw
  arguments are logged only at trace.
- The "started subagent turn" event no longer logs the task text at info; it is
  logged at trace.
- The "executing tool call", "tool call blocked by hook", and "tool call
  completed" events no longer repeat `session_id`, `tool_call_id`, and
  `tool_name`; they come from the enclosing `tool_call` span (under `span` /
  `spans` in JSON output). "tool call failed" (warn) keeps them.
- The minimum supported `tokio` is now 1.54. Streaming shell pipes register
  with `AsyncFd::register`, which replaces the deprecated `AsyncFd::new`.
- `playwright-rs` (behind `browser-tools`) is upgraded from 0.12.0 to 0.20.1,
  which bundles Playwright driver 1.64. This drops the `zip` 8 build
  dependency affected by RUSTSEC-2026-0367, RUSTSEC-2026-0368, and
  RUSTSEC-2026-0369. Builds no longer need `PLAYWRIGHT_DRIVER_VERSION`.

### Fixed

- A long reply no longer fails the turn because of how many text deltas the
  provider split it into. Past 8,192 deltas (about 120 kB of text at
  Anthropic's chunk size) the turn failed with `provider stream text exceeded
  event cap`, discarding the reply and its usage. Deltas beyond the budget are
  now coalesced into the preceding text `DeltaItem`, so the events still
  concatenate to the full text and the 4 MiB output cap is the only fatal
  bound. Provider metadata has its own budget of 1,024 events, so neither it
  nor text can crowd the other out. A turn's stream therefore yields at most
  8,192 text events plus 1,024 metadata events, plus up to 1,024 further text
  events where a metadata event separates a coalesced delta from the text
  event before it.
- The core prompt no longer tells the model that dedicated tools "aren't gated
  by the shell allowlist", which was false for hosts that register their own
  unrestricted shell tool. It now gives the reason that holds everywhere:
  structured, bounded output that costs less context.
- `grep` with `max_columns` no longer takes time quadratic in line length when
  it measures or truncates a match. Grapheme lookup re-segmented the line from
  its first byte on every step, so one matching multi-megabyte line (one-line
  JSON, minified JS) could pin a blocking thread for hours. Truncation is now
  a single linear pass.
- A subagent status update (`SubagentUpdated`) is no longer lost when the
  parent-session commit carrying it fails. A record queued behind a running
  turn was dropped with that turn's failed commit, and records committed at
  lease release or with no writer were dropped on failure too, leaving the
  parent's log and checkpoint showing a closed or completed subagent as
  running (and, after resume, as interrupted). Failed records are now
  redelivered, in order, ahead of the session's next write.
- A session write lease is no longer leaked when the task releasing it is
  cancelled mid-release. A subagent turn aborted while releasing its lease
  left the subagent's session locked, so closing that subagent, and any
  parent shutdown waiting on the close, hung indefinitely (runtime shutdown
  with a deadline timed out too). Lease release now runs to completion in
  its own task.

### Upgrading from 0.9

- Build with Rust 1.89 or later.
- Exhaustive matches on `ToolResult` need a `Rendered { value, model_text,
  elision }` arm. To get the text the model reads, call
  `ToolResult::to_model_string()`; for the structured value, call
  `structured()`.
- Every in-tree tool now returns `Rendered`, so code that matched
  `ToolResult::Json { value }` on a built-in tool's result stops matching.
  `structured()` returns the same JSON shape as before.
- Read a tool's structured value from the `ToolExecutionCompleted` event. The
  transcript `ToolResultMessage` now holds only the model text.
- `ToolsConfig` literals need `max_output_bytes` and `output_dir`, and
  `RuntimeServices` literals need `tool_output`, or `..Default::default()`.
- Tool results over 51,200 bytes of model text are now cut, with the full
  output written to a file. Set `[tools] max_output_bytes = 0` to keep the
  previous unbounded behavior.
- Hooks that inspect `tool_response` see `kind = "rendered"` for built-in
  tools instead of `"json"`.
- A custom tool keeps working unchanged. To give it separate model text,
  implement `TypedTool` with an `Output: ToolOutput` instead of `Tool`.
- With `browser-tools`, drop `PLAYWRIGHT_DRIVER_VERSION` from the build
  environment; `playwright-rs` 0.20.1 bundles its driver.
- Requires `tokio` 1.54 or later.

## [0.9.0] - 2026-10-01

Sessions now accept user messages through a durable inbox and return one
continuous event stream. Input submitted during execution steers the model at
the next safe boundary; background work belongs to the session. This changes
the public SDK/runtime signatures, public enum variants, and event protocol,
requiring a minor release on the pre-1.0 line.

Published crates: `halter-protocol`, `halter-hooks`, `halter-config`,
`halter-providers`, `halter-session`, `halter-tools`, `halter-runtime`, and
`halter` at `0.9.0`; `halter-brush-core` at `0.6.0` and
`halter-brush-builtins` at `0.3.0`. `halter-cli` also moves to `0.9.0` but remains
`publish = false`. The brush crates move to new minor versions because cancelled
waits now terminate owned processes and builtins use the new core crate.

### Added

- `Message::user(...)` and `SessionHandle::submit(message)`. Submission returns
  `Submission { message_id, sequence }` after input commits, acknowledging
  admission rather than a reply or completion of background work.
- `Halter::resume_session(id)` and `SessionRuntime::resume_session(id)` reopen
  stored history and pending input with a fresh, idle handle and stream. Old
  handles stay closed; reopening does not restart pending input automatically.
  An already-open session returns `SessionError::AlreadyOpen`.
- `SessionState::pending_inputs` and the lossless `InputAccepted`,
  `InputDelivered`, `InputRejected`, and `InputDeferred` events. The inbox stays
  outside the replaceable transcript window, so compaction cannot discard it.
  `SessionHandle::discard(&message_id)` removes queued input while idle and
  records `InputRejected` without adding it to history.
- `SessionStatus`, `status()`, and `subscribe_status()` expose current foreground
  activity. Status watches may coalesce changes; neither status nor delivery
  events promise a final response or completion of background jobs.
- The `background` tool (`BackgroundTool`) manages session-owned commands with
  `spawn`, `list`, `output`, `kill`, and `prune` actions. Jobs survive foreground
  completion and interruption, use independent shells, and retain the latest
  64 KiB of combined stdout/stderr with byte cursors and truncation indicators.
  There is no job-count cap; finished records remain until pruning or shutdown.
  Spawn applies the shell command and working-directory read policies.
  Spawn is currently Unix-only. The tool is registered when `tools.enabled` is
  empty; explicit tool lists must include `"background"`.
- `SessionStore::synchronize(session_id)`, a recovery barrier for writes whose
  callers were cancelled. The default is a no-op; stores whose writes can outlive
  dropped futures must override it. SQLite waits for its admitted writes.
- `bin/release` cuts a release from clean, synchronized `main`: it updates crate
  versions and the changelog, checks the workspace, then commits, tags, pushes,
  and creates the GitHub release. Confirmation is required unless `--yes` is
  supplied. Tag publication triggers the crates.io workflow.

### Changed

- **Breaking:** `Halter::new_session` returns
  `Result<(SessionHandle, SessionEventStream), SessionError>`. Runtime callers use
  `SessionRuntime::create_session` instead of `new_session` and `resume_session`
  instead of `resume`; missing sessions return `SessionError::NotFound` rather
  than `Ok(None)`. The cloneable handle submits user messages while an explicit
  driver state machine owns execution, admission, compaction, and cleanup.
  Operation errors retain their concrete
  types through `SessionError::operation_error()`.
- `SessionHandle::interrupt(timeout)` stops foreground work and commits its final
  state without closing the session; `shutdown(timeout)` closes the driver and
  its owned resources. Both take `Option<Duration>`: `None` waits indefinitely;
  expiry returns `SessionError::TimedOut` and requests forced cleanup. Cleanup
  continues with reopening fenced until settlement. `Halter::shutdown`,
  `SessionRuntime::shutdown`, and `TurnRegistry::shutdown` also accept `None`,
  while existing `Duration` arguments remain valid.
- Dropping the last handle automatically releases an idle session once runnable
  input, foreground work, background jobs, and subagents have finished. Parked
  input stays durable and does not prevent release; event streams and status
  receivers do not retain ownership. `SessionEnd` receives `session_released`
  for release and `session_closed` for explicit shutdown. Cleanup closes completed
  children too; reopening the parent does not reactivate them. A persistent PTY
  or background job can retain a handleless session until runtime shutdown.
- `InputDeferredReason::ExecutionFailed` parks the input whose attempt failed
  before delivery. Retry requires resubmitting the same ID, even when
  `retryable` is true; unrelated submissions skip it. `ExecutionStopped` marks
  untouched followers, which remain eligible alongside later submitted input.
  Interrupted input also stays queued until a later submission or explicit retry.
- Foreground status is no longer stored in session checkpoints or emitted as
  durable Running/Idle transitions. A clean stream ends with one transient
  `SessionStatusChanged { status: Closed }` event at sequence zero, then EOF.
  Legacy stored status events remain readable but do not affect durable state.
- The CLI and software-factory anchor their foreground result on matching
  `InputDelivered`, then wait for `TurnCompleted` or `TurnFailed`. Matching input
  rejection or deferral fails promptly. This handles steering and buffered
  earlier-stage events without waiting for Running/Idle transitions or background
  completion. Software-factory now uses submission receipts and `shutdown(None)`.
- **Breaking:** `CloseSubagentRequest` gains `timeout_ms: Option<u64>`, also
  exposed by `close_agent`. Omission waits for cleanup indefinitely; a timeout
  bounds the caller's wait and requests forced cleanup. Closed children reject
  `send_input`; their stored conversations can be reopened independently.
- **Breaking for direct tool consumers:** process tools require admission through
  `ToolSessionStore::open_session(id)`; the runtime manages this automatically.
  `shell_session` now returns `Arc<ShellSession>`. `BrowserSession::close` now
  returns `anyhow::Result<()>` and reports provider release failures.
- `SESSION_LOG_FORMAT` increases from 1 to 2 for the durable inbox protocol.
  This build reads older logs; 0.8.0 refuses writes to sessions created or
  committed by this build. Process ownership and background output remain local
  to the process; resume does not relaunch jobs and now includes managed
  background commands in the process-state-reset notice.

### Removed

- **Breaking:** the public runtime `HalterSession` executor and its turn-oriented
  `submit_turn`, `submit_turn_with_cancel`, `compact_with_cancel`, and `notify`
  methods. The SDK prelude's `HalterSession` alias now names the new
  `SessionHandle`, and `Turn` is no longer in that prelude. `halter_protocol::Turn`
  and turn IDs remain available for protocol events and internal execution.
- **Breaking:** the runtime's public `run_*` lifecycle-hook dispatch helpers.
  Lifecycle dispatch now belongs to the internal executor.

### Fixed

- Cancellation preserves received assistant text, excludes reasoning and tool
  calls from an aborted provider response, resets response chaining, and supplies
  error results for committed unanswered tool calls. Results distinguish calls that
  may have started from calls that never ran, keeping the next request valid.
- Execution panics follow failure finalization. Errors before execution starts
  defer the attempted input instead of closing the whole driver or repeatedly
  blocking every later message behind the same failing input. Unrecoverable
  finalization failures surface on the session stream instead of appearing to
  succeed.
- SQLite retries rolled-back `BUSY`/`LOCKED` transactions within its existing
  contention budget. Cancellation recovery waits for outstanding native writes
  before repairing history, avoiding late commits after forced cancellation.
- Session streams recover committed events from storage after bus lag, skip
  unrelated-session wakeups, and stop at their incarnation's final head so an
  old stream cannot consume events from a reopened session.
- Repeated shutdown and late resource lookups cannot recreate cancelled tool
  slots. Closed sessions leave no process-admission tombstones. Descendant
  cleanup releases reopen fences even on failure, and failed unpublished
  subagent reservations do not add spurious closure records to the parent's log.
- Temporary model-judge panelists and hook agents settle their executor and
  close isolated tool sessions on success, failure, timeout, or cancellation.
  Dropping the caller also starts cleanup, preventing unowned shell, PTY, and
  background processes from surviving these invocations.
- Brush shell cancellation terminates and reaps owned processes instead of
  abandoning their waits; forced cancellation also signals separate workers.
  Session shutdown cleans up owned shell jobs, managed background processes, and
  PTYs. PTY kill waits for process, worker, and reader cleanup; cancellable readers
  prevent an inherited slave descriptor from hanging shutdown. Unix PTY input
  uses nonblocking writes so a full input buffer cannot hang shutdown or bypass
  the PTY timeout, including when the child exits before consuming input.
- PTY working directories default to the session directory, resolve relative
  paths against it, and pass read-policy authorization before spawning.
- Browser cleanup attempts cloud release independently of page closure, so a
  dead page or missing page-close response cannot prevent successful release.

### Upgrading from 0.8

- Destructure `(session, events)` on creation or resume, submit `Message::user`,
  and keep the event stream across idle periods. Use `interrupt(None)` or
  `shutdown(None)` for an unlimited wait, or pass `Some(duration)` to bound it.
- Exhaustive event matches need the new input variants and
  `SessionStatusChanged`. `SessionState` literals need `pending_inputs` (or
  `..Default::default()`); `CloseSubagentRequest` literals need `timeout_ms`.
- Submitting a delivered or rejected ID returns its existing acceptance receipt
  without a new event or execution. Read `replay()` for the recorded outcome;
  waiting for a fresh delivery event would hang. A queued-ID retry records a new
  acceptance sequence without duplicating the inbox entry or replacing its contents.
- SQLite log upgrades are one-way for writes: do not expect a 0.8.0 build to
  resume execution in a session this build has written. Older readers may skip
  unknown events and cannot reconstruct the new inbox faithfully.
- Earlier unreleased revisions exposed `InputSettled` and persisted status.
  `InputDelivered` replaces `InputSettled` and acknowledges delivery only.
  The format remains 2 within this unreleased branch; there is no migration or
  compatibility guarantee for logs written by intermediate format-2 revisions.

## [0.8.0] - 2026-09-29

Cancellation now reaches every external call a turn makes. The turn's
`CancellationToken` flows through provider HTTP/SSE, rate-limit waits, the
model judge, hooks, subagent spawn/wait and browser actions, and callers can
cancel a turn or compaction themselves. This is a minor release on the pre-1.0
line because `SubagentControl::spawn`/`wait` gain a parameter and `HookInput`
gains a field.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`, `halter-session`,
and `halter-tools`. `halter-cli` also moves to `0.8.0` but remains
`publish = false`. The vendored `halter-brush-core` (0.5.0) and
`halter-brush-builtins` (0.2.0) are unchanged.

### Added

- `SessionHandle::submit_turn_with_cancel` (now public) and `SessionHandle::compact_with_cancel`: run a turn or a compaction under a caller-owned `CancellationToken`, including while waiting for the session's write lease.
- `HookInput::cancel`: SDK hooks receive the token for the turn they run in. **Breaking:** `HookInput` literals must set it.
- `TurnRegistry::child_token`: a token that fires on runtime shutdown, for work not yet registered as a turn.

### Changed

- **Breaking:** `SubagentControl::spawn` and `SubagentControl::wait` take a `CancellationToken`. `wait_agent` without a timeout now returns when its turn is cancelled.
- `submit_turn`, `compact` and `notify` stop at runtime shutdown. Dropping a turn's event stream still does not cancel it.
- The Browserbase client, the GitHub plugin fetcher and the CLI's OpenAI OAuth client have connect and request timeouts. Browser actions stop when the turn is cancelled.

### Fixed

- A cancelled rate-limit wait, response-body read, or stream setup now surfaces as a cancellation instead of a fatal or retryable error.
- The cancellation marker on a provider stream is no longer dropped when the event channel is full.
- A cancelled model-judge turn no longer falls back to the default model, and its panels stop when the turn is cancelled or dropped.
- A command hook that times out now kills its child process.
- Agent hooks cancel their sub-turn when they time out or are dropped.
- A turn cancelled between model rounds stops instead of starting another round.

Known gaps that remain are tracked in [#211](https://github.com/pbdeuchler/halter/issues/211).

## [0.7.0] - 2026-09-29

The session log now carries the session. A resumed session, in a new process,
gets back its subagents, task list, open-turn and tool-call bookkeeping,
compaction notifications, per-turn models and judge advisories from the log,
and replaying the log reproduces the checkpoint. Writers on one session are
serialised behind a write lease instead of failing each other's turns. The
work came out of a review of the session log prompted by
[#210](https://github.com/pbdeuchler/halter/issues/210). This is a minor
release on the pre-1.0 line because it adds variants to the exhaustive
`SessionEventPayload` enum and changes an existing one, adds fields to public
structs (`SessionState`, `RuntimeServices`), removes public types, and changes
`run_panel_synthesis`'s return type.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`, `halter-session`,
and `halter-tools`. `halter-cli` also moves to `0.7.0` but remains
`publish = false`. The vendored `halter-brush-core` (0.5.0) and
`halter-brush-builtins` (0.2.0) are unchanged.

### Added

- `ToolSessionStore::has_process_state`: whether this process holds a shell, pty or browser session for a session.
- `resume` tells the model when process state is gone: if the session used `shell`, `pty` or `browser` since its last resume and this process holds none of their state, it appends a system message saying the shell directory, environment, pty sessions and browser pages were reset.
- `halter_session::default_db_path()` (sqlite feature): the path `SqliteSessionStore::open_default()` opens.
- `RuntimeServices::session_leases`: a per-session write lease. A turn, `compact`, `shutdown` or `resume` holds it for its whole duration, and a second writer on the same session waits instead of racing on the commit head. Custom `RuntimeServices` literals must add `session_leases: Arc::new(SessionLeases::default())`.
- `SessionState::open_turn`: the turn that has started but not finished. `SessionState` literals must add `open_turn: None` (or use `..Default::default()`).
- `TaskList::from_results` and `ToolSessionStore::restore_task_session`, which rebuild a session's task list from the `task` tool results in its log.
- `SessionEventPayload::SubagentUpdated`, `SubagentRecord` and `SessionState::subagents`: the parent's log records each subagent's status and generation. `SessionState` literals must add `subagents: Default::default()` (or use `..Default::default()`).
- `SessionEventPayload::TurnStarted` carries the turn's `default_model` and `subagent_model` overrides, so the log says which models ran each turn. Older logs read as no override. **Breaking:** exhaustive `TurnStarted { turn_id }` patterns need `..`.
- `SESSION_LOG_FORMAT` and `SessionEventPayload::Unknown`. The sqlite store stamps each session with the log format that wrote it and refuses commits to a session stamped newer than the running build. Event kinds a build does not know decode as `Unknown`, which the fold skips, so older builds can still read and list newer logs. **Breaking:** exhaustive matches on `SessionEventPayload` need an `Unknown` arm.
- `SessionEventPayload::CompactionNotified`: records the id of each compaction-strategy notification delivered in the current window, ahead of its `MessageItem`.
- `SessionEventPayload::MessageRecorded`: a message in the log that is not in the transcript. `CompactionContext::record` and `infer` now emit it instead of `MessageItem`. Log readers that want a compaction pass's exchange with the model must match both variants.

### Removed

- `SessionState::file_view_cache`, `ContextPlan::file_views` and the `FileViewCache`, `FileViewEntry`, `FileViewSlice`, `ViewedRange` and `LineAnchor` types. Nothing wrote the cache and nothing read the plan field. Stored checkpoints that still carry `file_view_cache` load as before. **Breaking** for code that names them.

### Fixed

- The snapshot revision is now a hash of the whole serialised snapshot. Previously v0.6 snapshots with skills (whose new `SkillDef.root` field was not hashed) collided with stored rows and failed every sqlite commit with `revision already exists with different data`.
- `SubagentStart` and `SubagentStop` hooks, and `notify`, no longer fail the parent's in-flight turn with `event log advanced concurrently`. Their dispatches queue behind the turn and commit right after it.
- The CLI drains in-flight turns before running session-end hooks.
- CleanWindow notes for a default sqlite store (`backend = "sqlite"` with no `sqlite_path`) now sit beside the default database instead of in the temp dir, so they survive a reboot like the sessions that refer to them.
- The sqlite store runs `synchronous=FULL` instead of `NORMAL`. Under `NORMAL`, a power loss or OS crash could drop the last commits, whose side effects (edited files, spent tokens) had already happened. The cost is one WAL fsync per commit.
- The live trace now survives resume. `resume` reopened nothing, so a session resumed by a new process lost every later event; `TraceRecorder::open_session` truncated the file on create; and restored subagents never rejoined the parent's trace. `open_session` now appends (header only for a new file) and is a no-op for an open session; `resume` calls it, and restored subagents are aliased to the parent's writer.
- A turn whose final commit fails is now recorded as `TurnFailed`. Previously the log was left with an unmatched `TurnStarted`.
- A turn interrupted by a crash, abort or shutdown is closed with a cancelled `TurnFailed` on the next `resume` or turn, so the log never keeps a dangling turn.
- Tool calls are checkpointed before each batch runs and again after its results, so a crash mid-tool no longer loses the assistant's tool calls, the turn's usage, or earlier batches' results. When the turn is closed, calls left without a result get an error result saying whether they may have run.
- A `fork_context` subagent no longer starts from a transcript that ends in the parent's unanswered `spawn_agent` call, which strict providers reject. The inherited in-flight calls get a result saying the parent handles them.
- The `task` todo list survives `resume`. It is rebuilt from the session log. Previously a resumed session in a new process started with an empty list, although compaction and clean-window rollover promise that todos persist.
- Replaying the log of a compaction pass that talked to the model and then gave up no longer adds the pass's messages to the transcript. `MessageItem` used to mean both "append" and "only logged", so the fold disagreed with the checkpoint. It also means a compaction summary is no longer taken as a subagent's output or as the CLI's final result.
- A `once` hook on `SubagentStart`, `SubagentStop` or `Notification` no longer runs again while its first dispatch is still queued behind the parent's turn (for example across two spawns in one turn).
- A FullTurn model judge's synthesis reply and the guidance the default model saw are now in the parent's log as `MessageRecorded`, and the synthesis usage counts toward the turn and the session's usage. Previously neither was recorded. **Breaking:** `halter_providers::run_panel_synthesis` returns `(String, Usage)`.
- Which compaction notifications a window has already delivered is now in the log (`CompactionNotified`), not only in the checkpoint, so replaying the log rebuilds it and no notification repeats.
- Manual `compact` now runs against the current resources and stores them, as turns do. It used the snapshot stored at the last turn.
- Loading a session no longer fails with `replay sequence N exceeds advertised head` when another commit lands between reading the checkpoint and reading the log tail. Hydration stops at the head it loaded.
- A resumed parent keeps its subagents ([#210](https://github.com/pbdeuchler/halter/issues/210)). The registry is rebuilt from the parent's log, so `wait_agent`, `send_input` and `close_agent` work in a new process. A child that was running when its process stopped comes back `Cancelled` with an interrupted error, and `send_input` continues it.

### Upgrading from 0.6

- Exhaustive matches on `SessionEventPayload` need arms for `SubagentUpdated`,
  `CompactionNotified`, `MessageRecorded` and `Unknown`, and
  `TurnStarted { turn_id }` patterns need `..` for its new
  `default_model` / `subagent_model` fields.
- `SessionState` literals must add `open_turn: None` and
  `subagents: Default::default()`, and drop `file_view_cache`; or use
  `..Default::default()`.
- Custom `RuntimeServices` literals must add
  `session_leases: Arc::new(SessionLeases::default())`.
- Code naming `FileViewCache`, `FileViewEntry`, `FileViewSlice`,
  `ViewedRange`, `LineAnchor` or `ContextPlan::file_views` must drop them;
  nothing ever filled them.
- `halter_providers::run_panel_synthesis` returns `(String, Usage)`; take
  `.0` for the previous value.
- Code that reads a compaction pass's model exchange from the log must match
  `MessageRecorded` as well as `MessageItem`.
- Upgrading is one-way for sqlite stores. 0.7 adds schema migration 3
  (`sessions.log_format`) and writes events and checkpoints 0.6 cannot read,
  so do not point a 0.6 build at a database 0.7 has written to. Stores
  written by 0.6 load unchanged. From 0.7 on, a build refuses to commit to a
  session stamped by a newer log format instead of corrupting it.
- A default sqlite store (`backend = "sqlite"`, no `sqlite_path`) now keeps
  CleanWindow notes in `<data dir>/halter/notes` instead of the temp dir.
  Move old notes there if you want to keep them, or set
  `context.notes_root`.

## [0.6.0] - 2026-09-28

Compaction v2 replaces signal-scored pruning with a session token ledger,
Halter-owned compaction triggers, a hard context cap, and a public
`CompactionStrategy` API with three built-in strategies. Skills now load
progressively through a runtime-owned `skill` tool, and Anthropic requests use
adaptive thinking for every model. This is a minor release on the pre-1.0 line
because it changes public function and trait signatures, removes public items,
adds struct fields, and adds variants to exhaustive public enums; the default
compaction behavior also changes.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`, `halter-session`,
and `halter-tools`. `halter-cli` also moves to `0.6.0` but remains
`publish = false`. The vendored `halter-brush-core` (0.5.0) and
`halter-brush-builtins` (0.2.0) are unchanged.

### Added

- Skills load progressively. The system prompt lists each skill by name and
  description only; when the resource snapshot holds any skills, every request
  also offers a runtime-owned `skill` tool. Calling it appends the skill body
  (frontmatter stripped, tagged with its base directory) as a user message
  after the step's tool results, so the cached prefix is unchanged. The index
  and tool track the live snapshot, so `replace_resources` takes effect on
  later requests. `SkillDef` gained `root`.

- **Compaction v2 (3/3): CleanWindow** (`context.compaction = "clean_window"`).
  Installs `notes`, `session_search`, and `new_context`; reminders fire once
  per window at 50% and 75%, and forced rollover runs strictly above 90%.
  Rollover records a `ContextWindowRolledOver` boundary, clears the old
  conversation, and continues the turn from a recovery prompt. Todos survive
  within the harness process; notes and stored history support session resume.
  Public `NotesBackend` / `SessionSearchBackend` traits override storage and
  descriptions. `context.notes_root` configures the filesystem root.
  Recovery reads are paginated within 32,000-byte responses. Notes scans use
  metadata headers, stable file-ID cursors, and per-file corruption errors;
  history queries incrementally index new events and list windows chronologically.
  **API additions affecting exhaustive matches and struct literals:**
  `CompactionStrategyKind::CleanWindow`, `CompactionTrigger::Rollover`,
  `SessionEventPayload::ContextWindowRolledOver`, and `ContextConfig::notes_root`.
  `CompactionStrategy::window_policy` defaults to ordinary compaction; the
  runtime owns both its original threshold and the CleanWindow rollover rule.

- `[providers.openrouter.routing]` pins which upstream provider OpenRouter
  routes to. `order` lists OpenRouter provider slugs most-preferred first and
  `allow_fallbacks = false` turns that list into an exact allowlist. The
  preference is sent as the `provider` object of every OpenRouter request body,
  streaming turns and compaction alike. SDK callers pass the same
  `halter_protocol::OpenRouterRouting` to
  `OpenRouterProvider::new_with_headers(...)`.
  `OpenRouterRouting::normalized` is the single door for the invariant — it
  trims slugs and rejects an empty order, blank slugs, and repeated slugs —
  and both the config resolver and the provider constructors apply it, so a
  value handed straight to the SDK cannot reach a request body unchecked.
- `policy.shell.allow = ["*"]` allows every program, mirroring the wildcard
  `policy.network.allowed_hosts` already accepts. Deployments that want
  arbitrary shell execution no longer have to allowlist `bash` and route every
  command through `bash -c`. `policy.shell.mode` remains the only shell
  restriction under a wildcard, and an empty list still denies everything.
- `policy.allowed_read_roots`, `policy.sensitive_path_patterns`, and
  `policy.shell.mode` — the last `PolicySettings` fields the builder pinned to
  their defaults — are now configurable. Unset read roots keep the built-in
  working-directory and temporary-directory roots; an explicit list replaces
  them, and configured `allowed_write_roots` stay readable either way. Unset
  sensitive patterns keep the built-in globs; an explicit list replaces them
  and an empty list disables the check. `mode` is `"strict"` (default) or
  `"relaxed"`.
- Compaction v2, part 1: a session **token ledger**, Halter-owned triggers, a
  hard context cap, and a public compaction strategy API (#194).
  - `SessionState::token_ledger` (`halter_protocol::TokenLedger`) carries the
    context size the provider reported with the last completed assistant
    response plus a heuristic estimate of every message appended since. It is
    advanced by `SessionState::append`, the single door for transcript growth
    that the runtime and the event fold share, and rebuilt from the compacted
    state by compaction. Plan-time transcript scans are gone.
  - Compaction now runs at two Halter-side trigger points: immediately after
    an assistant response with no tool calls, and before every provider
    request once the appends since the last one have landed, so a tool call is
    never separated from its result. Server-side auto-compaction is never used;
    the invariant is documented on `CompactionStrategy`.
  - `context.max_tokens` hard-caps the session context. It defaults to
    `models.default.max_input_tokens` and is checked before every provider
    request, after compaction has had its chance; a turn past it fails with
    `halter_runtime::ContextCapExceeded`.
  - `context.compaction_threshold` defaults to `models.default.max_input_tokens`
    minus `COMPACTION_HEADROOM_TOKENS` (20,000) and `context.pre_compaction_target`
    to three quarters of the resolved threshold. A config that sets neither the
    threshold nor the window fails when loaded or built. `ContextConfig::resolve`
    and `HarnessConfig::resolved_context` expose the resolved values.
  - `halter_runtime::CompactionStrategy` (with `CompactionContext`,
    `CompactionTrigger`, and `CompactionEffects`) is the seam above the provider:
    the runtime owns *when*, the strategy owns *what happens*, and may also
    contribute tools, system-prompt segments, and threshold reminders. Install
    one with `HalterBuilder::with_compaction(...)`; the default
    `ProviderCompaction` re-homes the provider-delegated flow. Re-exported from
    `halter::compaction`.
  - `PreCompact`/`PostCompact` hooks now fire around automatic compaction too,
    with trigger `auto`; a blocking `PreCompact` hook skips the pass with a
    `Warning` event.
- Compaction v2, part 2: the two request-rewriting strategies, selectable
  from config, and the pruning machinery they replace deleted (#195).
  - `ModelSummary` is the new default. When the `task` tool is registered it
    first nudges the model to persist its remaining work (only that reply's
    `task` calls run; its text and other calls never reach the next request,
    though the event log keeps the whole reply), then sends the built-in
    checkpoint instructions, and the reply becomes the next window as a
    single user-role message after the static prefix, with a todo reminder
    when the nudge ran calls. No tail of old messages is kept.
  - `ProviderDefault` delegates the rewrite to the provider's native
    compaction, on Halter's trigger only, and derives the window it may
    replace from `ProviderCapabilities::compaction_strategy`. Anthropic keeps
    the inline summarization request: the shipped `compact_20260112` context
    edit fires only on the server's own token trigger (50,000 tokens minimum)
    and cannot be invoked on demand.
  - `context.compaction = "model_summary" | "provider_default"`
    (`CompactionStrategyKind`). Selecting `provider_default` with a default
    model whose provider cannot compact fails `HalterBuilder::build` with an
    actionable error, never the first compaction.
  - `CompactionContext` is now a runtime-backed engine rather than a bag of
    references: `append`, `record`, `infer`, and `execute_tool_calls` let a
    strategy drive the model and tools through the turn's own planning,
    prompt cache, hooks, policy, and event log; reads go through `state()`,
    `model()`, `provider()`, `prompt_segments()`, `tool_specs()`, and
    `trigger()`. `halter::compaction` re-exports `ModelSummary`,
    `ProviderDefault`, `CompactionStrategyKind`, and
    `compaction_instructions`.
  - `default_compaction_prompt()` is now the context-checkpoint request the
    model receives; it ends by asking for plain text and no tool calls.

### Changed

- Anthropic requests use adaptive thinking for every model when reasoning is
  requested, and every effort level other than `none`/`minimal` is transmitted
  verbatim — `xhigh` is no longer clamped to `high` outside `claude-opus-4-7`.
  Token-budget thinking is deprecated; set
  `DEPRECATED_ANTHROPIC_THINKING_BUDGET=1` to opt back into it. Halter does not
  fall back automatically for endpoints that reject adaptive thinking.
- **Breaking:** the builder reserves the `skill` tool name; custom or strategy
  tools named `skill` fail `HalterBuilder::build`.
- **Breaking:** `OpenRouterProvider::new_with_headers` and
  `OpenRouterProvider::new_with_headers_and_resilience` take an additional
  `Option<OpenRouterRouting>` argument after `temperature`. Pass `None` for the
  previous behavior. `OpenRouterProvider::new` is unchanged.
- **Breaking:** `ContextConfig::compaction_threshold` and
  `pre_compaction_target` are `Option<u64>` and the struct gained `max_tokens`.
  Wrap literal values in `Some(..)` and add `max_tokens: None`. The fixed
  80,000/60,000 defaults are gone (see Added).
- **Breaking:** `ContextManager::plan` no longer takes a compaction model and
  provider, `ContextManager::compact_now` is removed, and `DefaultContextManager`
  is a unit struct (`new`, `from_settings`, and `settings` are gone). Planning
  is read-only; compaction happens before it through the strategy.
- **Breaking:** `CompactionOutcome` is removed. `CompactionEffects` is
  `{ messages, compacted_context, result, usage }` and `apply` returns the
  `CompactionResult` plus the `ContextCompacted` payload that records it.
  `CompactionEventEffects` likewise gained `usage`. `ContextPlan` lost
  `compaction` and `compaction_warning`.
- **Breaking:** `SessionState::usage_anchor_floor` is replaced by
  `token_ledger`; `estimate_context_tokens`, `find_usage_anchor`, and
  `UsageAnchor` are gone. The estimator (`estimate_text_tokens`,
  `estimate_message_tokens`, `estimate_messages_tokens`,
  `estimate_segment_tokens`, `estimate_summary_tokens`,
  `estimate_compacted_prefix_tokens`, `estimate_json_tokens`, `stable_json`,
  `TokenEstimator`, `CharHeuristicEstimator`) moved to `halter-protocol`.
- **Breaking:** `halter_runtime::resolve_response_chain` takes
  `(last_response_id, messages_seen_by_provider, total_messages, has_compacted_prefix)`;
  the window-size and compacted-this-turn arguments were always derivable.
- **Breaking:** `RuntimeServices` gained `context: ContextSettings` and
  `compaction: Arc<dyn CompactionStrategy>`, and `ContextSettings` gained
  `max_tokens`.
- **Breaking:** `context.pre_compaction_target` and
  `context.prune_signal_threshold` are removed along with signal-scored
  pruning; `ContextConfig` and `ResolvedContextConfig` gained `compaction`
  and `ContextSettings` lost the two pruning fields. `MessageSignal`,
  `PruneSignalThreshold`, `CompactionWindow`, `SummarySlice`,
  `SessionState::summaries`, `ContextPlan::carried_summaries`,
  `estimate_summary_tokens`, and `halter_runtime::score_message` are gone;
  `TokenLedger::inferred_from` takes `(compacted_prefix, messages)`.
- **Breaking:** `Provider::compaction_window` is removed from the provider
  trait; which messages a rewrite preserves is strategy policy, derived from
  `ProviderCapabilities::compaction_strategy`. `FakeProvider` now reports
  `Some(Dedicated)`.
- **Breaking:** `ProviderCompaction` is replaced by `ProviderDefault` (no
  settings) and the interim provider-delegated default by `ModelSummary`.
  `CompactionContext`'s fields are private; use its accessors. `plan()` no
  longer renders carried summaries into the prefix.
- **Breaking:** the default compaction behavior changed from provider-native
  compaction to a model-written checkpoint. Set
  `context.compaction = "provider_default"` to keep the previous behavior.
- **Breaking:** `CompactionStrategy::threshold_notifications` is replaced by
  per-session `context_boundary(CompactionBoundary)`, which returns
  `CompactionNotification`s: exactly-once, per-window reminders whose ids the
  runtime persists. It cannot move or veto the trigger; the runtime compacts
  on `context.compaction_threshold` whatever it returns. `SessionState` gained
  `context_window` and `compaction_notifications`.
- **Breaking:** `SessionEventPayload` gained `ContextProjectionUpdated` for
  replayable request-base accounting and `ContextRestored` for the window a
  failed or no-op compaction pass puts back. Exhaustive matches must add both
  arms. `TokenLedger` gained request-base and accounting-version fields;
  downstream struct literals should use `..TokenLedger::default()`.

### Fixed

- The token ledger and hard cap now include prompt segments, tool declarations,
  media-only messages, and hook-added context. Legacy ledgers rebuild before
  use instead of loading as a permanent zero estimate.
- A compaction pass that fails or finds nothing to do after appending to the
  transcript no longer leaves its half-finished exchange for the model: the
  window goes back to what it was through a logged `ContextRestored`
  transition. Nothing is removed from the event log, and every token the
  pass spent reaches the session totals and `TurnCompleted`. Empty model or
  provider summaries are rejected the same way, and successful compaction
  usage is counted too.
- Inline provider compaction summarizes an older prefix and preserves the
  suffix, keeping the summary in chronological order. Automatic compaction
  now triggers exactly at the configured threshold rather than 100 tokens
  early.

### Upgrading from 0.5

- `ContextConfig`: wrap `compaction_threshold` in `Some(..)`, drop
  `pre_compaction_target` and `prune_signal_threshold`, and add
  `max_tokens: None`, `compaction: Default::default()`, and
  `notes_root: None` (or use `..Default::default()`). A config must set either
  `context.compaction_threshold` or `models.default.max_input_tokens`.
- To keep 0.5's provider-native compaction, set
  `context.compaction = "provider_default"`.
- `OpenRouterProvider::new_with_headers[_and_resilience]`: pass `None` for the
  new routing argument after `temperature`.
- Custom `ContextManager` implementations: `plan` no longer receives a
  compaction model/provider, and `compact_now` is gone.
- Custom `Provider` implementations: delete `compaction_window`.
- Custom `CompactionStrategy` implementations: replace
  `threshold_notifications` with `context_boundary`.
- Exhaustive matches on `SessionEventPayload` need `ContextWindowRolledOver`,
  `ContextProjectionUpdated`, and `ContextRestored` arms; on
  `CompactionTrigger`, a `Rollover` arm; on `CompactionStrategyKind`,
  a `CleanWindow` arm.
- `SessionState::usage_anchor_floor` / `estimate_context_tokens` users read
  `SessionState::token_ledger` instead; estimator helpers are imported from
  `halter_protocol`.
- `resolve_response_chain` takes
  `(last_response_id, messages_seen_by_provider, total_messages, has_compacted_prefix)`.
- `SkillDef` literals add `root` (or use `..Default::default()`); rename any
  tool called `skill`.
- Anthropic endpoints that only accept budget thinking need
  `DEPRECATED_ANTHROPIC_THINKING_BUDGET=1`.

## [0.5.0] - 2026-07-27


The OpenAI Responses adapter no longer fails a turn when the upstream sends a
stream event it does not model. This requires a minor release on the pre-1.0
line because surfacing the event's payload adds a variant to two public
exhaustive enums, which breaks downstream exhaustive matches.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`, `halter-session`,
and `halter-tools`. `halter-cli` also moves to `0.5.0` but remains
`publish = false`.

### Added

- `StreamEvent::ProviderMetadata` and `SessionEventPayload::ProviderMetadata`,
  carrying out-of-band annotations a provider attaches to a response as
  verbatim JSON text. The OpenAI Responses adapter populates them from
  `response.metadata` events, whose payload carries moderation scores and
  verification recommendations. The runtime forwards them to the consumer
  event stream and does not otherwise interpret them.

### Fixed

- The OpenAI Responses stream no longer fails the turn on an event type the
  `async-openai` schema does not model. `response.metadata` — emitted by the
  ChatGPT/Codex backend — aborted the turn with a deserialization error;
  unrecognized `response.*` frames are now logged and skipped, so a single
  unmodelled frame costs one event rather than the whole turn.

### Upgrading from 0.4

- `StreamEvent` and `SessionEventPayload` each gained a variant. Exhaustive
  matches over either enum need a `ProviderMetadata { metadata }` arm;
  consumers with nothing to do with provider annotations can ignore it
  alongside their existing catch-all.

## [0.4.0] - 2026-07-26

This release expands the public `ReasoningEffort` enum, which requires a
minor release on the pre-1.0 line because downstream exhaustive matches must
handle the new variants.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`, `halter-session`,
and `halter-tools`. `halter-cli` also moves to `0.4.0` but remains
`publish = false`.

### Added

- `ReasoningEffort::{None, Minimal, Max}`, serialized as `"none"`,
  `"minimal"`, and `"max"`. OpenAI-compatible requests preserve these wire
  values. Anthropic requests disable thinking for `None`, normalize
  `Minimal` to its lowest supported effort, preserve `Max` for adaptive
  thinking, and cap `Max` at the existing 8,192-token legacy budget.

### Upgrading from 0.3

- Exhaustive matches on `ReasoningEffort` must add the three new variants.
- Use `reasoning = "none"` (not `"non"`) to explicitly disable reasoning in
  configuration. Omitting `reasoning` still leaves provider behavior
  unspecified.

## [0.3.0] - 2026-07-26

This release cuts the `0.3` line. The minor bump is required: public
protocol and runtime types gained fields and `estimate_context_tokens`
gained a parameter, so `0.2` struct literals and call sites do not
compile against it.

Published crates: `halter`, `halter-config`, `halter-hooks`,
`halter-protocol`, `halter-providers`, `halter-runtime`,
`halter-session`, `halter-tools`. `halter-cli` also moves to `0.3.0` but
remains `publish = false`.

This release also carries the first publish of the rebased vendored
shell crates — `halter-brush-core` `0.4.0` → `0.5.0` and
`halter-brush-builtins` `0.1.0` → `0.2.0` — whose version bumps landed
with the brush rebase below and have not shipped before.

### Upgrading from 0.2

- `ContextPlan`, `SessionState`, and `CompactionOutcome` each gained a
  public field. Struct literals need the new field; `..Default::default()`
  construction is unaffected.
- `estimate_context_tokens` takes a trailing `usage_anchor_floor: usize`.
  Pass `SessionState::usage_anchor_floor`, or `0` to keep the previous
  whole-transcript behavior.
- `Usage::input_tokens` from the Anthropic provider now includes cache
  traffic, so reported input totals for Anthropic turns increase. Code
  that summed `input_tokens + cache_read_input_tokens +
  cache_creation_input_tokens` to get a total should now read
  `input_tokens` alone, or `Usage::context_tokens()` for input+output.

### Event-log-unified sessions

Sessions are now **log-authoritative with checkpoints** (see
`docs/event-log-unification.md`): the append-only per-session event log is
the source of truth, the persisted `SessionState` is a checkpoint stamped
with the log position it reflects, and traces/telemetry derive from the same
log.

#### Added

- `halter_protocol::fold` — the pure fold from committed events onto
  `SessionState` (`apply_event`, `fold_events`, `covered_state_matches`),
  covering `messages`, `compacted_prefix`, and `usage_so_far`. The store
  conformance suite now verifies `fold(replay()) == checkpoint` on the
  covered fields for every backend, while property tests exercise ordered
  replay and re-folding from arbitrary checkpoint boundaries.
- `SessionEventPayload::ContextCompacted` carries optional
  `CompactionEventEffects` (post-compaction message window + provider-native
  prefix), making compaction — the one operation that rewrites history —
  reproducible from the log. Legacy effect-less events still deserialize.
- `SessionEventPayload::SessionResumed`, appended by
  `SessionRuntime::resume` so every state mutation advances the log.
- `SessionStore::replay_after(session_id, after_sequence)` (default filters
  `replay`; SQLite pushes the bound into the query), and
  `StoredSession::{state_sequence, head_sequence}` plus
  `StoredSession::new`. Loaders hydrate a lagging checkpoint by folding the
  log tail and reject inconsistent positions, gaps, reordered events, and
  cross-session tails before mutating the checkpoint.
- `HalterSession::export_trace()` / `halter_runtime::export_session_trace`:
  serialize a session's trace (including subagent sessions) from the store's
  event log in the trace-file format, available with or without a configured
  `traces_dir`. Live and exported traces share the version-2 header schema
  (`generated_at`), and export rejects cyclic or duplicate ancestry. (A
  `halter trace` CLI subcommand over this is follow-up work.)
- `Usage::saturating_accumulate`, used by both the runtime and the fold so
  lifetime token counters cannot overflow and the two accumulations cannot
  diverge.

#### Changed

- **Breaking (custom `SessionStore` impls):** `commit` takes
  `expected_head_sequence: Option<u64>` instead of
  `expected_state: Option<SessionState>`; optimistic concurrency is now an
  event-log head check (`SessionCommitConflict` reports expected/actual
  heads) rather than a structural state comparison. `create_session`
  rejects records with non-zero sequences.
- SQLite schema migration v2 adds `sessions.state_sequence`, backfilled to
  each session's log head (v1 states reflected everything committed).
- Mid-turn flushes no longer clone-and-compare the entire expected
  `SessionState` per commit; the turn loop threads a `u64` head instead,
  and state-only intermediate changes ride the next event-ful flush or the
  final turn commit.

### Compaction

#### Fixed

- OpenAI OAuth (ChatGPT Codex) compaction reached the wrong endpoint. The
  OAuth URL rewrite collapsed every Responses-shaped path onto a single
  constant, so `/v1/responses/compact` resolved to `.../codex/responses` —
  the streaming turn endpoint — which rejects compaction bodies with
  `Store must be set to false`. Each ChatGPT-served endpoint now keeps its
  own path, matching the reference Codex client
  (`.../codex/responses/compact`). Automatic compaction was therefore
  unreachable for OAuth sessions, which combined with the issue below made
  every turn past the compaction threshold fail outright.

#### Changed

- Context estimation now anchors on provider-reported usage instead of
  estimating the whole transcript with a character heuristic. When the
  transcript contains a usable report from a completed assistant turn,
  `estimate_context_tokens` takes that figure as ground truth and estimates
  only the messages after it, bounding heuristic error (documented at ±20%
  for code-heavy text) to one turn's tail rather than letting it compound
  across the entire context. Interrupted turns, errored turns, and zero-usage
  reports are rejected as anchors, and a session with none falls back to the
  previous whole-transcript estimate.
- `SessionState` gained `usage_anchor_floor`. Compaction preserves a tail of
  real messages whose usage describes the *pre*-compaction context; without a
  floor, that stale figure re-triggers compaction on every following turn
  indefinitely. Compaction advances the floor past the preserved tail, in
  both the runtime (`CompactionEffects::apply`) and the event fold, so
  replayed and resumed sessions agree. Forked subagents start with no anchor,
  since the parent's reports describe a different system prompt and tool set.
- **`Usage::input_tokens` now uniformly means total input including cache
  traffic.** OpenAI already reported it that way; Anthropic reports cache
  reads and writes as separate counters, and its decoder now folds them in,
  keeping `cache_read_input_tokens` / `cache_creation_input_tokens` as
  breakdown fields. Without this, a mostly-cached Anthropic prompt reported a
  small `input_tokens` and context budgeting under-counted the live context.
  This changes reported Anthropic input totals — including the accumulated
  `usage_so_far` — for turns recorded after the upgrade; historical values in
  existing sessions are unaffected.
- Automatic compaction is now best-effort. A provider that cannot compact —
  failing endpoint, missing capability, or no compaction window — degrades
  the turn to an uncompacted context and emits
  `SessionEventPayload::Warning` instead of failing the turn. `ContextPlan`
  gained `compaction_warning` to carry the reason. Manual `compact()` is
  unchanged and still propagates its errors, since the caller asked for
  compaction explicitly.

Blank-slate review fixes on top of the provider resilience primitive
(issue #183). Highlights:

### Changed

- Vendored brush shell crates rebased wholesale onto upstream releases
  (`brush-core` 0.5.0 and `brush-builtins` 0.2.0, with `brush-parser`
  bumped to 0.4.0); the only functional divergence carried forward is
  the cancellation plumbing, reimplemented on the new base. The
  pre-0.5.0 fork's bespoke Windows layer and other drift are dropped
  (upstream 0.5.0 builds for Windows on stable natively). See
  `vendor/VENDORING.md` for the exact divergence inventory.
- **Breaking:** `AnthropicProvider` is now built around the same
  `ResilientProvider` wrapping as the OpenAI and OpenRouter providers,
  so all provider families share one retry/backoff/classification
  strategy. `AnthropicProvider::new_with_headers_and_timeouts` is
  replaced by `new_with_headers_and_resilience`.
- **Breaking:** workspace MSRV raised from 1.86 to 1.88 (the declared
  1.86 was already unbuildable due to transitive dependencies).
- Session-store optimistic concurrency now uses structural state
  equality in both the SQLite and in-memory backends (previously the
  backends could disagree on conflicts for logically-equal states); a
  shared conformance suite locks the contract in.
- The SQLite session store serves reads from a read-only WAL
  connection pool; writes keep the single writer connection.
- Setup-time provider errors are classified (deterministic
  encode/validation failures are fatal and no longer burn the retry
  budget), Anthropic errors route through the shared retryability
  classifier, and backoff jitter now respects `max_backoff`.
- Hook execution is wired into the turn cancellation graph: an
  interrupted turn aborts in-flight and pending hooks.
- Session hook eviction is session-scoped rather than handle-scoped,
  so subagent hook dispatch no longer resets the parent session's
  stateful hooks.
- Git working-tree probes run off the async executor, once per turn,
  with hostile-repo hardening (`core.fsmonitor`, `core.hooksPath`, and
  ambient git config neutralized).
- CI now covers the default (no-sqlite) feature set, MSRV, a Windows
  check, and `cargo audit`, with per-ref run cancellation.

## [0.2.0] - 2026-06-24

This release cuts the first `0.2` line for the Halter crates. The minor
version bump is intentional: several public protocol, hooks, runtime,
and facade APIs changed in ways that are not patch-compatible with the
`0.1` line.

Published crates:

- `halter`
- `halter-config`
- `halter-hooks`
- `halter-protocol`
- `halter-providers`
- `halter-runtime`
- `halter-session`
- `halter-tools`

`halter-cli` also moves to `0.2.0`, but remains `publish = false`.
The vendored `halter-brush-core` and `halter-brush-builtins` crates are
unchanged in this release.

### Security hardening

- **Capability-oriented tool policy.** `ToolPolicy` is now a typed
  capability trait (`check_read_path`, `check_write_path`,
  `check_process_signal`, `check_shell_enabled`,
  `check_shell_command_strict`, `check_network`,
  `check_subagent_spawn_typed`). The previous name-based
  `check_shell(program)` surface with magic-string bypasses for
  `"shell"` and `"process"` is removed. Every built-in tool routes
  through the new surface. A new `halter-tools/src/policy/security_tests.rs`
  module covers symlink escape, allowlist bypass via
  builtins/functions/aliases, `sh -lc` rc-file inheritance, and
  reads on sensitive paths.
- **Write-path TOCTOU closed.** Canonicalization happens inside the
  blocking task immediately before open/write under the `CanonicalPath`
  parent-fd contract. Applies to `read`, `write`, `edit`, `image`, and
  `ast/replace`.
- **PTY no longer sources user rc files.** `sh -c` replaces `sh -lc`;
  environment is `env_clear()`ed then overlaid with a strict
  `PTY_ENV_ALLOWLIST`.
- **Hook runtime network policy.** All hook URLs flow through
  `policy.check_network`. `allowed_loopback` is explicit and
  deny-by-default; `127.0.0.0/8` is no longer a blanket allow.
  Response bodies stream via `Response::chunk()` with a 1 MiB cap;
  oversize replies surface `HookError::ResponseTooLarge`.
- **Hook-template UTF-8 correctness.** `expand_env_placeholders` uses
  `str`-indexed scanning; multi-byte codepoints no longer corrupt
  template output or HMAC-signed request bodies.
- **`SecretString`.** API keys in `AnthropicProvider`,
  `ResponsesTransport`, and the rate limiter are now `SecretString` with
  redacting `Debug`/`Display`.
- **Instance-scoped rate-limit registry.** The `'static
  OPENAI_RATE_LIMITS` map is gone; each `ResponsesTransport` owns its
  own `Arc<Mutex<HashMap<_,_>>>`, restoring test isolation and removing
  the monotonic-growth leak.

### API changes

- **`MergeConflict.field`.** `MergeConflict.field` is now a typed
  `ConflictField` enum (`UpdatedInput`, `UpdatedOutput`) instead of a
  `&'static str`; the rendered form in `hooks.merge_conflict` tracing
  output is unchanged. `ConflictField` and `MergeConflict` are now
  re-exported from `halter_hooks`.
- **`PanelIsolation`.** Model-judge full-turn panelists can run in
  read-only, shared-full, or worktree isolation mode.
- **`WaitSubagentResponse.target_statuses`.** Timed-out waits now
  include the current status of every requested target.
- **`SessionHandle` / `SessionInner`.** `HalterSession` no longer
  derives `Clone + Drop` over shared state. `SessionHandle` is the
  public cheap-clonable surface; `SessionInner` holds the owned graph.
  Turn submission returns a `JoinHandle`;
  `SessionRuntime::shutdown` drains in-flight turns.
- **`TransportError { Cancelled, Retryable, Fatal }`.** Replaces
  anyhow round-tripping in `ResponsesTransport::stream_response`.
  A single `classify(&OpenAIError) -> Retryability` drives both the
  retry gate and the reported `ProviderError.retryable` flag.
- **`ProviderError::cancelled()` / `is_cancelled()`.** Cancellation is
  now distinguishable from provider failure at the type level.
- **`RetryGate` + `RetryPolicy`.** Retries are bounded by attempt count
  and cumulative deadline with jittered exponential backoff and a
  server-hint cap; the previous unbounded `loop { ... }` keyed on a
  `contains("rate limit")` substring is gone.
- **Commit-then-publish event pipeline.** `make_event` returns a
  `PendingEvent`; `commit_and_publish` is the sole publication surface.
  `SessionEvent.sequence` is crate-private; renumbering is
  `max(sequence)+1` in both `InMemorySessionStore` and the sqlite
  backend.
- **`ToolConcurrency` honored.** `execute_tool_calls` runs `Exclusive`
  tools alone; `ReadOnly`/`ParallelSafe` runs dispatch via
  `futures::join_all`.
- **`ModelRole`** is a closed enum (snake_case serde);
  `ModelRegistry` grows a `plan_model` resolver.
- **`SkillId`** is now content-addressed off the canonical `SKILL.md`
  root; stable across reloads.

### Features

- **Model judge.** `models.default` and `models.subagent` accept
  `"model_judge"`, referencing a shared `[models.model_judge]` block
  with a `default` model, a `synthesis` model, and a `panel`.
  `ModelJudgeProvider` multiplexes each call to the panel, asks the synthesis
  model to stack-rank responses via `rank_responses`, then gives the
  synthesis output to the default model as internal guidance. Panel
  responses, the synthesis message, and rankings are emitted as
  structured `tracing` telemetry on the `halter::model_judge` target.
- **Resource and plugin loading.** `halter-config` now exposes loaded
  skill, plugin, hook, MCP, LSP, executable, output-style, and agent
  resource types. The facade re-exports these from `halter-config`.
- **Remote plugins.** The `remote-plugins` feature adds in-memory
  GitHub plugin loading without forcing callers to unpack plugin
  archives to disk.
- **Prompt configuration.** Config can select a built-in system prompt
  preset, append extra system prompt text, and access built-in prompt
  segment helpers through the runtime and facade crates.
- **Line-numbered reads.** The `read` tool can return line-numbered
  output while preserving byte-limit handling.
- **Software-factory example.** A full example harness was added with
  panel planning, file-output coordination, worktree handling, and
  stricter trigger-role defaults.

### Protocol additions

- `Message::Meta` - out-of-band synthesis messages for model-judge
  guidance.
- `ProviderError::Cancelled` — first-class cancellation signal at the
  provider boundary.
- `SessionEventPayload::Lagged { dropped_events }` — emitted by
  `EventBus` when a broadcast subscriber falls behind.
- `ExecutedHookDispatch` event — hook lifecycle flows through the
  session event pipeline on the same commit boundary as other events.

### Observability

- CLI default log level is `warn` (was `off`). `HALTER_LOG=…`
  overrides.
- `observe_state` populates `git_branch` / `git_dirty` from a real
  `git` probe.
- `tool_output` events include per-PID kill results on
  `process.kill_tree` (`Vec<KillTreeEntry { pid, killed }>`) instead
  of a bare count.

### Correctness fixes

- Pagination in `grep`'s sequential path no longer double-applies
  `offset`.
- `EditTool` reports `occurrences_in_file` + `replacements_applied`
  (old `matches_replaced` field removed).
- Compaction now plans once per turn (was calling `execute_compaction`
  twice); bulk-eviction replaced with iterative evict-until-target.
- PTY `start` reports spawn failures synchronously via a
  `sync_channel<Result<()>>(1)` bridge.
- OpenAI `reset_*` / `Retry-After` durations accept fractional values
  (`1.2s`, `0.5`).
- SQLite migration table has a compile-time strict-monotonicity
  assertion; silently-skipped entries in an unsorted future table are
  now a build error.
- CLI noisy-target log suppressions now layer *under* the user's
  `RUST_LOG` filter instead of overriding it; an explicit
  `RUST_LOG=hyper=trace` is honored while `RUST_LOG=debug` still
  suppresses noisy targets to `warn`. (#99)
- Bounded provider IDs now truncate on character boundaries in release
  builds instead of relying on debug-only ASCII assertions.
- Snapshot truncation preserves line ordering and avoids extra
  `format!` allocations.
- Shell working-directory handling and software-factory worktree resume
  behavior were fixed.

### Release tooling

- `bin/crate-release-candidates` now emits `halter-hooks` before
  `halter-config`, matching the actual dependency graph for fresh
  coordinated crate publishes.

### Known follow-ups

Tracked in the roadmap's "Deferred findings" section:

- **H19** Anthropic incremental streaming.
- **H25** SQLite optimistic-concurrency hash column.
- **M4** subagent parent-context fork-on-write.
- **M13** `SharedFileWriter` contention.
- **M37** glob bounded-heap mtime sort.
- **L2** `session.rs` split.
- **L3** clippy pedantic + `redundant_clone`.
- **L4** `.expect` / `.context` / `anyhow::bail!` consistency.
- **L5** `run_output.rs` signature-stripping fuzzer.
- **L7** `string_wrapper!` phantom-typed `Id<Tag>`.
- **L10** `wiremock` / `mockito` adoption.
- **L11** provider registry `set_/get_` pairs collapse.
- **L28** `tools/process.rs` PID width.

One roadmap item was rescoped rather than deferred:

- **L8** `hooks_runtime.rs` split. At 1759 lines the module remains a
  single coherent trust-boundary surface; splitting would scatter
  policy, HTTP, matcher, and failure-reporting coupling. Dropped from
  the roadmap.
