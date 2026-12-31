// pattern: Imperative Shell

use std::collections::HashSet;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Duration;

use async_trait::async_trait;
use futures::{SinkExt, Stream, StreamExt, channel::mpsc, stream::BoxStream};
use halter_protocol::{
    MessageId, ProviderCapabilities, ProviderCompactionRejected, ProviderCompactionRequest,
    ProviderCompactionResponse, ProviderError, ProviderErrorKind, ProviderRequest, StreamEvent,
};
use tokio::select;
use tokio_util::sync::CancellationToken;
use tracing::field::Empty;
use tracing::{Instrument, debug, info, info_span, warn};

use crate::Provider;
use crate::retry::{RetryGate, RetryPolicy};

/// Bound on events buffered between the retry worker and a slow consumer.
/// Small power of two: enough to smooth bursts, small enough that a stalled
/// consumer exerts backpressure instead of accumulating a whole stream.
const EVENT_CHANNEL_CAPACITY: usize = 64;

tokio::task_local! {
    /// Present while a [`request_timer`] runs; `true` while the attempt is
    /// waiting for client-side admission ([`outside_request_timer`]).
    static ADMISSION_WAIT: tokio::sync::watch::Sender<bool>;
}

/// Runs `wait` without charging it to the enclosing [`request_timer`]: the
/// timer pauses while `wait` runs and restarts with its full limit when
/// `wait` ends (by completion, error, or drop). Transports wrap their
/// rate-limit admission in this so a client-side queue cannot exhaust the
/// attempt's request budget before the request is sent. Outside a request
/// timer it is a plain await. `wait` must observe cancellation itself.
pub(crate) async fn outside_request_timer<F: Future>(wait: F) -> F::Output {
    struct Resume(Option<tokio::sync::watch::Sender<bool>>);
    impl Drop for Resume {
        fn drop(&mut self) {
            if let Some(admission) = &self.0 {
                admission.send_replace(false);
            }
        }
    }
    let resume = Resume(ADMISSION_WAIT.try_with(Clone::clone).ok());
    if let Some(admission) = &resume.0 {
        admission.send_replace(true);
    }
    wait.await
}

/// `tokio::time::timeout` whose clock excludes [`outside_request_timer`]
/// waits inside `attempt`: it fires only after `limit` elapses with no
/// admission wait in progress, counted from the end of the last one.
/// Returns `None` on expiry.
pub(crate) async fn request_timer<F: Future>(limit: Duration, attempt: F) -> Option<F::Output> {
    let (admission, mut waiting) = tokio::sync::watch::channel(false);
    let attempt = ADMISSION_WAIT.scope(admission, attempt);
    tokio::pin!(attempt);
    let mut deadline = tokio::time::Instant::now() + limit;
    loop {
        let paused = *waiting.borrow_and_update();
        select! {
            biased;
            output = &mut attempt => return Some(output),
            Ok(()) = waiting.changed() => {
                if !*waiting.borrow() {
                    deadline = tokio::time::Instant::now() + limit;
                }
            }
            () = tokio::time::sleep_until(deadline), if !paused => return None,
        }
    }
}

/// Per-attempt provider timers. Every one is inside the retry loop, so each
/// bounds one attempt and none can exhaust the backoff budget
/// ([`RetryPolicy::deadline`]). See `docs/timeouts.md` for how they nest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProviderTimeouts {
    /// TCP/TLS connect, enforced by the HTTP client. Must be less than
    /// `request` and `compact`, which enclose it.
    pub connect: Duration,
    /// Stream setup: from the request being sent (after any client-side
    /// rate-limit admission) to the response headers.
    pub request: Duration,
    /// Longest gap between two stream events.
    pub stream_idle: Duration,
    /// A whole unary compaction request, body included. Separate from
    /// `request` because a compaction generates its entire summary before
    /// responding, while `request` only covers a stream's time to headers.
    pub compact: Duration,
}

impl Default for ProviderTimeouts {
    fn default() -> Self {
        Self {
            connect: Duration::from_secs(10),
            request: Duration::from_secs(60),
            stream_idle: Duration::from_secs(60),
            compact: Duration::from_secs(300),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ResiliencePolicy {
    pub timeouts: ProviderTimeouts,
    pub request_retry: RetryPolicy,
}

impl ResiliencePolicy {
    /// Shortest outer deadline that still lets one stalled streaming attempt
    /// be detected by its own timer (`request` or `stream_idle`), back off
    /// once, and run a second attempt of the same length:
    /// `2 * max(request, stream_idle) + first backoff (with full jitter)`.
    /// An outer timer shorter than this always fires before the provider can
    /// recover from a stall, so the retry policy never runs. It is a floor
    /// for one provider request; it does not include client-side rate-limit
    /// admission, which ends only on a permit or cancellation.
    #[must_use]
    pub fn recovery_window(&self) -> Duration {
        let attempt = self.timeouts.request.max(self.timeouts.stream_idle);
        let retry = &self.request_retry;
        let first_backoff = if retry.max_attempts > 1 {
            (retry.base_backoff + retry.base_backoff * retry.jitter_pct / 100)
                .min(retry.max_backoff)
        } else {
            Duration::ZERO
        };
        let attempts = if retry.max_attempts > 1 { 2 } else { 1 };
        attempt * attempts + first_backoff
    }
}

pub trait ProviderErrorClassifier: Send + Sync {
    fn classify(&self, error: ProviderError) -> ProviderError;
}

#[derive(Debug, Default)]
pub struct DefaultProviderErrorClassifier;

impl ProviderErrorClassifier for DefaultProviderErrorClassifier {
    fn classify(&self, error: ProviderError) -> ProviderError {
        error
    }
}

/// Decorator that adds bounded retries with backoff to an inner [`Provider`].
///
/// `stream` retries pre-commit retryable failures (transport faults, rate
/// limits, in-band error events) and never retries once user-visible content
/// has been emitted. `compact` is unary and gets the same retry/timeout
/// treatment: attempts whose error carries a retryable [`ProviderError`]
/// (attached by the built-in transports) are retried; untyped errors are
/// treated as fatal so capability errors like "provider does not support
/// compaction" are not retry-looped.
///
/// All built-in providers ([`crate::AnthropicProvider`],
/// [`crate::OpenAiProvider`], [`crate::OpenRouterProvider`]) construct this
/// wrapper internally; the higher-level builder only supplies the policy.
#[derive(Clone)]
pub struct ResilientProvider<P> {
    label: &'static str,
    inner: Arc<P>,
    policy: ResiliencePolicy,
    classifier: Arc<dyn ProviderErrorClassifier>,
}

impl<P> fmt::Debug for ResilientProvider<P> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResilientProvider")
            .field("label", &self.label)
            .field("policy", &self.policy)
            .finish_non_exhaustive()
    }
}

impl<P> ResilientProvider<P> {
    /// Configure one provider without changing any previously cloned instances.
    pub(crate) fn inner_mut(&mut self) -> &mut P
    where
        P: Clone,
    {
        Arc::make_mut(&mut self.inner)
    }

    pub fn new(label: &'static str, inner: P, policy: ResiliencePolicy) -> Self {
        Self::new_with_classifier(
            label,
            inner,
            policy,
            Arc::new(DefaultProviderErrorClassifier),
        )
    }

    pub fn new_with_classifier(
        label: &'static str,
        inner: P,
        policy: ResiliencePolicy,
        classifier: Arc<dyn ProviderErrorClassifier>,
    ) -> Self {
        Self {
            label,
            inner: Arc::new(inner),
            policy,
            classifier,
        }
    }
}

#[async_trait]
impl<P> Provider for ResilientProvider<P>
where
    P: Provider + 'static,
{
    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    fn resilience_policy(&self) -> Option<ResiliencePolicy> {
        Some(self.policy)
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        let stream_cancel = cancel.child_token();
        let task_cancel = stream_cancel.clone();
        let inner = self.inner.clone();
        let policy = self.policy;
        let classifier = self.classifier.clone();
        let label = self.label;
        // One span per logical request, covering setup, streaming, and
        // retries. Built-in providers all wrap `ResilientProvider`, so this
        // is the single provider-request instrumentation point. The worker
        // task carries the span via `.instrument`, so `Span::current()`
        // inside it (and in the helpers it awaits) is this span.
        let span = info_span!(
            "provider_request",
            provider = %request.model.provider,
            provider_kind = label,
            model = %request.model.model,
            model_id = %request.model.id,
            session_id = %request.session_id,
            turn_id = %request.turn_id,
            attempt = Empty,
            outcome = Empty,
            error_kind = Empty,
        );
        let attempts = AttemptCount::new(span.clone());

        tokio::spawn(async move {
            let cancel = task_cancel;
            let mut tx = tx;
            let mut gate = RetryGate::new(policy.request_retry);
            let mut commit_dedup = CommitDedup::default();
            // Move the whole guard into the task (not just the field the
            // loop assigns) so it drops when the request ends;
            // declared after `tx` so it records before the stream closes.
            let mut attempts = attempts;

            loop {
                let attempt_id = gate.next_attempt_id();
                attempts.latest = attempt_id;
                let attempt_cancel = cancel.child_token();
                // Every exit from this attempt (retry, terminal error, return)
                // releases the attempt's upstream reader.
                let _attempt_guard = attempt_cancel.clone().drop_guard();
                let setup = select! {
                    biased;
                    _ = cancel.cancelled() => {
                        send_cancelled(&mut tx).await;
                        return;
                    }
                    setup = request_timer(
                        policy.timeouts.request,
                        inner.stream(request.clone(), attempt_cancel.clone()),
                    ) => setup,
                };
                let mut attempt_stream = match setup {
                    Some(Ok(stream)) => stream,
                    Some(Err(error)) => {
                        // Recover the typed classification when the provider
                        // attached one (deterministic setup failures are
                        // Fatal); only untyped errors default to Transient.
                        let error = classifier.classify(setup_provider_error(error));
                        attempt_cancel.cancel();
                        if !retry_or_emit(
                            RetryContext {
                                label,
                                attempt_id,
                                gate: &mut gate,
                                tx: &mut tx,
                                cancel: &cancel,
                            },
                            error,
                        )
                        .await
                        {
                            return;
                        }
                        continue;
                    }
                    None => {
                        let error = provider_timeout_error(
                            format!(
                                "failed to execute provider request: request timed out after {:?}",
                                policy.timeouts.request
                            ),
                            None,
                        );
                        attempt_cancel.cancel();
                        if !retry_or_emit(
                            RetryContext {
                                label,
                                attempt_id,
                                gate: &mut gate,
                                tx: &mut tx,
                                cancel: &cancel,
                            },
                            error,
                        )
                        .await
                        {
                            return;
                        }
                        continue;
                    }
                };

                let mut pending_events = Vec::new();
                let mut committed = false;

                loop {
                    let item = select! {
                        biased;
                        _ = cancel.cancelled() => {
                            drop(attempt_stream);
                            send_cancelled(&mut tx).await;
                            return;
                        }
                        item = tokio::time::timeout(policy.timeouts.stream_idle, attempt_stream.next()) => item,
                    };

                    match item {
                        Err(_) => {
                            let error = provider_timeout_error(
                                format!(
                                    "failed to execute provider request: stream idle timeout after {:?}",
                                    policy.timeouts.stream_idle
                                ),
                                None,
                            );
                            if !committed && error.retryable() {
                                warn!(
                                    provider_kind = label,
                                    attempt = attempt_id,
                                    error = %error,
                                    "retryable pre-commit provider stream timeout"
                                );
                                attempt_cancel.cancel();
                                if retry_or_emit(
                                    RetryContext {
                                        label,
                                        attempt_id,
                                        gate: &mut gate,
                                        tx: &mut tx,
                                        cancel: &cancel,
                                    },
                                    error,
                                )
                                .await
                                {
                                    break;
                                }
                                return;
                            }
                            let _ = forward(&mut tx, &cancel, Err(error)).await;
                            return;
                        }
                        Ok(Some(Ok(StreamEvent::Error { error }))) => {
                            let error = classifier.classify(error);
                            if !committed && error.retryable() {
                                warn!(
                                    provider_kind = label,
                                    attempt = attempt_id,
                                    error = %error,
                                    backoff_hint = ?error.backoff_hint,
                                    "retryable pre-commit provider stream error event"
                                );
                                attempt_cancel.cancel();
                                if retry_or_emit(
                                    RetryContext {
                                        label,
                                        attempt_id,
                                        gate: &mut gate,
                                        tx: &mut tx,
                                        cancel: &cancel,
                                    },
                                    error,
                                )
                                .await
                                {
                                    break;
                                }
                                return;
                            }
                            let _ = forward(&mut tx, &cancel, Err(error)).await;
                            return;
                        }
                        Ok(Some(Ok(event))) => {
                            if committed {
                                if commit_dedup.allow(&event)
                                    && !forward(&mut tx, &cancel, Ok(event)).await
                                {
                                    return;
                                }
                                continue;
                            }

                            pending_events.push(event);
                            if pending_events
                                .last()
                                .is_some_and(stream_event_commits_attempt)
                            {
                                committed = true;
                                for event in pending_events.drain(..) {
                                    if !commit_dedup.allow(&event) {
                                        continue;
                                    }
                                    if !forward(&mut tx, &cancel, Ok(event)).await {
                                        return;
                                    }
                                }
                            }
                        }
                        Ok(Some(Err(error))) => {
                            let error = classifier.classify(error);
                            if !committed && error.retryable() {
                                warn!(
                                    provider_kind = label,
                                    attempt = attempt_id,
                                    error = %error,
                                    backoff_hint = ?error.backoff_hint,
                                    "retryable pre-commit provider stream failure"
                                );
                                attempt_cancel.cancel();
                                if retry_or_emit(
                                    RetryContext {
                                        label,
                                        attempt_id,
                                        gate: &mut gate,
                                        tx: &mut tx,
                                        cancel: &cancel,
                                    },
                                    error,
                                )
                                .await
                                {
                                    break;
                                }
                                return;
                            }
                            let _ = forward(&mut tx, &cancel, Err(error)).await;
                            return;
                        }
                        Ok(None) => {
                            for event in pending_events.drain(..) {
                                if !commit_dedup.allow(&event) {
                                    continue;
                                }
                                if !forward(&mut tx, &cancel, Ok(event)).await {
                                    return;
                                }
                            }
                            record_request_outcome("completed", None);
                            debug!(provider_kind = label, "provider stream completed");
                            return;
                        }
                    }
                }
            }
        }
        .instrument(span));

        Ok(CancelOnDrop::new(rx, stream_cancel).boxed())
    }

    async fn compact(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        let span = info_span!(
            "provider_compaction",
            provider = %request.model.provider,
            provider_kind = self.label,
            model = %request.model.model,
            model_id = %request.model.id,
            session_id = %request.session_id,
            attempt = Empty,
            outcome = Empty,
            error_kind = Empty,
        );
        let mut attempts = AttemptCount::new(span.clone());
        let result = self
            .compact_with_retries(request, cancel, &mut attempts.latest)
            .instrument(span.clone())
            .await;
        match &result {
            Ok(_) => span.record("outcome", "completed"),
            Err(error) => match error.downcast_ref::<ProviderError>() {
                Some(error) if error.is_cancelled() => span.record("outcome", "cancelled"),
                Some(error) => span
                    .record("outcome", "error")
                    .record("error_kind", tracing::field::debug(&error.kind)),
                None => span.record("outcome", "error"),
            },
        };
        result
    }
}

impl<P: Provider + 'static> ResilientProvider<P> {
    async fn compact_with_retries(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
        latest_attempt: &mut u32,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        let mut gate = RetryGate::new(self.policy.request_retry);
        loop {
            let attempt_id = gate.next_attempt_id();
            *latest_attempt = attempt_id;
            let attempt = select! {
                biased;
                _ = cancel.cancelled() => return Err(anyhow::Error::new(ProviderError::cancelled())),
                attempt = request_timer(
                    self.policy.timeouts.compact,
                    self.inner.compact(request.clone(), cancel.child_token()),
                ) => attempt,
            };
            let error = match attempt {
                Some(Ok(response)) => return Ok(response),
                // A billed rejection is final, and its usage must reach the
                // runtime intact.
                Some(Err(error))
                    if error.downcast_ref::<ProviderCompactionRejected>().is_some() =>
                {
                    return Err(error);
                }
                // Untyped errors default to Fatal here (unlike stream setup):
                // the trait's own compact fallback rejects unsupported
                // compaction with an untyped error, which must not be
                // retry-looped. Built-in transports attach typed errors.
                Some(Err(error)) => self.classifier.classify(compact_provider_error(error)),
                None => provider_timeout_error(
                    format!(
                        "failed to compact session: request timed out after {:?}",
                        self.policy.timeouts.compact
                    ),
                    None,
                ),
            };
            if !error.retryable() {
                return Err(anyhow::Error::new(error));
            }
            match gate.record_failure_and_next_backoff(error.backoff_hint) {
                Some(delay) => {
                    info!(
                        provider_kind = self.label,
                        attempt = attempt_id,
                        error_kind = ?error.kind,
                        retry_in_ms = delay.as_millis() as u64,
                        "retrying provider compaction request"
                    );
                    select! {
                        _ = cancel.cancelled() => {
                            return Err(anyhow::Error::new(ProviderError::cancelled()));
                        }
                        _ = tokio::time::sleep(delay) => {}
                    }
                }
                None => {
                    warn!(
                        provider_kind = self.label,
                        attempt = attempt_id,
                        kind = ?error.kind,
                        "provider compaction retry budget exhausted"
                    );
                    return Err(anyhow::Error::new(error));
                }
            }
        }
    }
}

/// Classify a stream-setup failure: prefer the typed [`ProviderError`]
/// attached by the provider, default the rest to `Transient` (network-layer
/// failures from foreign `Provider` impls are more often recoverable).
fn setup_provider_error(error: anyhow::Error) -> ProviderError {
    match error.downcast::<ProviderError>() {
        Ok(provider_error) => provider_error,
        Err(error) => ProviderError::with_kind(format!("{error:#}"), ProviderErrorKind::Transient),
    }
}

/// Classify a compaction failure: prefer the typed [`ProviderError`],
/// default the rest to `Fatal` so untyped capability errors short-circuit.
fn compact_provider_error(error: anyhow::Error) -> ProviderError {
    match error.downcast::<ProviderError>() {
        Ok(provider_error) => provider_error,
        Err(error) => ProviderError::with_kind(format!("{error:#}"), ProviderErrorKind::Fatal),
    }
}

/// Send an item to the consumer, racing the cancellation token so a pending
/// item is abandoned once the stream is cancelled. Returns `false` when the
/// worker should stop (consumer dropped or stream cancelled); the cancel case
/// ends the stream with the cancellation marker.
async fn forward(
    tx: &mut mpsc::Sender<Result<StreamEvent, ProviderError>>,
    cancel: &CancellationToken,
    item: Result<StreamEvent, ProviderError>,
) -> bool {
    // Every terminal provider error reaches the consumer through here. Each
    // branch records the outcome at most once: re-recorded span fields are
    // repeated by the compact formatter.
    let terminal_error = item.as_ref().err().cloned();
    select! {
        biased;
        _ = cancel.cancelled() => {
            send_cancelled(tx).await;
            false
        }
        result = tx.send(item) => {
            match &terminal_error {
                Some(error) if error.is_cancelled() => record_request_outcome("cancelled", None),
                Some(error) => record_request_outcome("error", Some(error)),
                None => {}
            }
            result.is_ok()
        }
    }
}

/// Terminate the stream with the cancellation marker. This waits for channel
/// capacity rather than `try_send`ing, so a full buffer cannot swallow the
/// marker and leave the consumer with a silent end-of-stream; it returns as
/// soon as the consumer drops the receiver.
async fn send_cancelled(tx: &mut mpsc::Sender<Result<StreamEvent, ProviderError>>) {
    record_request_outcome("cancelled", None);
    let _ = tx.send(Err(ProviderError::cancelled())).await;
}

/// Records the final attempt number on a request span once, when dropped
/// (request finished, failed, or its worker was dropped). Recording at the
/// start of every attempt would make the compact formatter repeat `attempt`
/// on every line.
struct AttemptCount {
    span: tracing::Span,
    latest: u32,
}

impl AttemptCount {
    fn new(span: tracing::Span) -> Self {
        Self { span, latest: 0 }
    }
}

impl Drop for AttemptCount {
    fn drop(&mut self) {
        if self.latest > 0 {
            self.span.record("attempt", self.latest);
        }
    }
}

/// Record the terminal outcome on the `provider_request` span. Only called
/// from the instrumented worker task (directly or through `forward`,
/// `send_cancelled`, and `retry_or_emit`), so `Span::current()` is that span.
fn record_request_outcome(outcome: &'static str, error: Option<&ProviderError>) {
    let span = tracing::Span::current();
    span.record("outcome", outcome);
    if let Some(error) = error {
        span.record("error_kind", tracing::field::debug(&error.kind));
    }
}

struct RetryContext<'a> {
    label: &'static str,
    attempt_id: u32,
    gate: &'a mut RetryGate,
    tx: &'a mut mpsc::Sender<Result<StreamEvent, ProviderError>>,
    cancel: &'a CancellationToken,
}

async fn retry_or_emit(context: RetryContext<'_>, error: ProviderError) -> bool {
    if !error.retryable() {
        let _ = forward(context.tx, context.cancel, Err(error)).await;
        return false;
    }

    match context
        .gate
        .record_failure_and_next_backoff(error.backoff_hint)
    {
        Some(delay) => {
            info!(
                provider_kind = context.label,
                attempt = context.attempt_id,
                error_kind = ?error.kind,
                retry_in_ms = delay.as_millis() as u64,
                "retrying provider request"
            );
            select! {
                biased;
                _ = context.cancel.cancelled() => {
                    send_cancelled(context.tx).await;
                    false
                }
                _ = tokio::time::sleep(delay) => true,
            }
        }
        None => {
            warn!(
                provider_kind = context.label,
                attempt = context.attempt_id,
                kind = ?error.kind,
                "provider retry budget exhausted"
            );
            let _ = forward(context.tx, context.cancel, Err(error)).await;
            false
        }
    }
}

fn provider_timeout_error(message: String, backoff_hint: Option<Duration>) -> ProviderError {
    ProviderError::with_kind(message, ProviderErrorKind::Transient).with_backoff_hint(backoff_hint)
}

/// Stream wrapper that cancels its token when dropped. Used to propagate
/// consumer drop back into provider worker tasks so idle streams do not leak.
pub(crate) struct CancelOnDrop<S> {
    inner: S,
    cancel: CancellationToken,
}

impl<S> CancelOnDrop<S> {
    pub(crate) fn new(inner: S, cancel: CancellationToken) -> Self {
        Self { inner, cancel }
    }
}

impl<S: Stream + Unpin> Stream for CancelOnDrop<S> {
    type Item = S::Item;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.inner).poll_next(cx)
    }
}

impl<S> Drop for CancelOnDrop<S> {
    fn drop(&mut self) {
        self.cancel.cancel();
    }
}

/// Suppresses duplicate `MessageStart` events *within a single committed
/// stream* — a defensive guard against upstreams that replay the boundary
/// event. Retries never cross the commit boundary, so this never has to (and
/// does not) dedup across attempts.
#[derive(Debug, Default)]
struct CommitDedup {
    seen_message_starts: HashSet<MessageId>,
}

impl CommitDedup {
    fn allow(&mut self, event: &StreamEvent) -> bool {
        if let StreamEvent::MessageStart { id } = event {
            return self.seen_message_starts.insert(id.clone());
        }
        true
    }
}

/// Whether an event represents real generated content that forecloses
/// retrying the attempt. `ProviderWarning` is deliberately excluded: an
/// early warning is diagnostic, not user-visible content, and must not
/// spend the retry budget before anything was delivered.
fn stream_event_commits_attempt(event: &StreamEvent) -> bool {
    matches!(
        event,
        StreamEvent::TextDelta { .. }
            | StreamEvent::ThinkingDelta { .. }
            | StreamEvent::ToolCallStart { .. }
            | StreamEvent::ToolArgsDelta { .. }
            | StreamEvent::ToolCallEnd { .. }
            | StreamEvent::MessageEnd { .. }
    )
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    use async_trait::async_trait;
    use futures::{StreamExt, stream};
    use halter_protocol::{
        ApiKind, AssembledPrompt, BlockId, CacheBreakpoints, ModelId, ModelRole, ProviderKind,
        ProviderName, ResolvedModel, SessionId, StopReason, TurnId,
    };

    use super::*;

    type Script = Vec<Result<StreamEvent, ProviderError>>;

    #[derive(Debug)]
    struct ScriptedProvider {
        attempts: Arc<AtomicUsize>,
        produced: Arc<AtomicUsize>,
        scripts: Arc<Mutex<VecDeque<Script>>>,
    }

    impl ScriptedProvider {
        fn new(scripts: Vec<Script>) -> Self {
            Self {
                attempts: Arc::new(AtomicUsize::new(0)),
                produced: Arc::new(AtomicUsize::new(0)),
                scripts: Arc::new(Mutex::new(scripts.into())),
            }
        }

        fn attempts(&self) -> Arc<AtomicUsize> {
            self.attempts.clone()
        }

        /// Count of items the resilience worker has pulled off the inner
        /// stream — the observable for backpressure assertions.
        fn produced_events(&self) -> Arc<AtomicUsize> {
            self.produced.clone()
        }
    }

    #[async_trait]
    impl Provider for ScriptedProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            let script = self
                .scripts
                .lock()
                .expect("script mutex")
                .pop_front()
                .unwrap_or_default();
            let produced = self.produced.clone();
            Ok(stream::iter(script)
                .inspect(move |_| {
                    produced.fetch_add(1, Ordering::SeqCst);
                })
                .boxed())
        }
    }

    #[derive(Debug)]
    struct StartupFailureProvider {
        attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for StartupFailureProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                anyhow::bail!("temporary transport failure");
            }
            Ok(stream::iter(success_events("msg_startup", "ok")).boxed())
        }
    }

    #[derive(Debug)]
    struct HangingStartupProvider {
        attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for HangingStartupProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            std::future::pending::<()>().await;
            Ok(stream::empty().boxed())
        }
    }

    #[derive(Debug)]
    struct PendingStreamProvider;

    #[async_trait]
    impl Provider for PendingStreamProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::pending().boxed())
        }
    }

    struct StartupClassifier;

    impl ProviderErrorClassifier for StartupClassifier {
        fn classify(&self, error: ProviderError) -> ProviderError {
            if error.message.contains("temporary transport") {
                return ProviderError::with_kind(error.message, ProviderErrorKind::Transient);
            }
            error
        }
    }

    #[tokio::test]
    async fn retries_pre_commit_retryable_stream_failure() {
        let provider = ScriptedProvider::new(vec![
            vec![Err(transient_error("rate limited"))],
            success_events("msg_retry", "done"),
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let events = collect_events(resilient).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::MessageStart { .. }))
                .count(),
            1
        );
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
    }

    #[tokio::test]
    async fn provider_request_span_records_attempt_and_outcome() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let provider = ScriptedProvider::new(vec![
            vec![Err(transient_error("rate limited"))],
            success_events("msg_retry", "done"),
        ]);
        let resilient = ResilientProvider::new("test", provider, test_policy(3));
        let request = sample_request();

        let mut stream = resilient
            .stream(request.clone(), CancellationToken::new())
            .await
            .expect("stream");
        while stream.next().await.is_some() {}

        let spans = capture.spans_named("provider_request");
        assert_eq!(spans.len(), 1, "{spans:?}");
        let span = &spans[0];
        assert_eq!(span.parent, None);
        assert_eq!(span.field("provider_kind"), Some("test"));
        assert_eq!(
            span.field("provider"),
            Some(request.model.provider.to_string().as_str())
        );
        assert_eq!(span.field("model"), Some(request.model.model.as_str()));
        assert_eq!(
            span.field("session_id"),
            Some(request.session_id.to_string().as_str())
        );
        assert_eq!(span.field("attempt"), Some("2"));
        assert_eq!(span.field("outcome"), Some("completed"));
        assert_eq!(span.field("error_kind"), None);

        let retries = capture.events_with_message("retrying provider request");
        assert_eq!(retries.len(), 1, "{retries:?}");
        assert_eq!(retries[0].level, tracing::Level::INFO);
        assert_eq!(retries[0].field("provider_kind"), Some("test"));
        assert!(retries[0].field("error_kind").is_some());
        assert_eq!(retries[0].scope.first().copied(), Some("provider_request"));
    }

    #[tokio::test]
    async fn compact_output_does_not_repeat_attempt() {
        let buffer = crate::telemetry_capture::BufferWriter::default();
        let _guard = tracing::subscriber::set_default(
            crate::telemetry_capture::compact_subscriber(buffer.clone()),
        );
        let provider = ScriptedProvider::new(vec![
            vec![Err(transient_error("rate limited"))],
            vec![Err(transient_error("rate limited"))],
            success_events("msg_retry", "done"),
        ]);
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let mut stream = resilient
            .stream(sample_request(), CancellationToken::new())
            .await
            .expect("stream");
        while stream.next().await.is_some() {}

        let output = buffer.contents();
        let retries = output
            .lines()
            .filter(|line| line.contains("retrying provider request"))
            .collect::<Vec<_>>();
        assert_eq!(retries.len(), 2, "{output}");
        for line in retries {
            assert!(line.contains("provider_request"), "{line}");
            assert_eq!(line.matches(" attempt=").count(), 1, "{line}");
        }
    }

    #[tokio::test]
    async fn provider_request_span_records_fatal_error() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let provider = ScriptedProvider::new(vec![vec![Err(ProviderError::with_kind(
            "bad request",
            ProviderErrorKind::Fatal,
        ))]]);
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let items = collect_items(resilient, CancellationToken::new()).await;
        assert_eq!(items.len(), 1);

        let spans = capture.spans_named("provider_request");
        assert_eq!(spans.len(), 1, "{spans:?}");
        assert_eq!(spans[0].field("attempt"), Some("1"));
        assert_eq!(spans[0].field("outcome"), Some("error"));
        assert_eq!(spans[0].field("error_kind"), Some("Fatal"));
    }

    #[tokio::test]
    async fn provider_compaction_span_records_attempt_and_outcome() {
        let capture = crate::telemetry_capture::Capture::default();
        let _guard = tracing::subscriber::set_default(capture.subscriber());
        let provider = ScriptedCompactProvider::new(vec![
            Err(anyhow::Error::new(ProviderError::with_kind(
                "rate limited",
                ProviderErrorKind::RateLimited,
            ))),
            Ok(compaction_response()),
        ]);
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect("compaction succeeds after retry");

        let spans = capture.spans_named("provider_compaction");
        assert_eq!(spans.len(), 1, "{spans:?}");
        assert_eq!(spans[0].field("provider_kind"), Some("test"));
        assert_eq!(spans[0].field("attempt"), Some("2"));
        assert_eq!(spans[0].field("outcome"), Some("completed"));
    }

    #[tokio::test]
    async fn does_not_retry_after_commit_boundary() {
        let provider = ScriptedProvider::new(vec![
            vec![
                Ok(StreamEvent::MessageStart {
                    id: MessageId::from("msg_committed"),
                }),
                Ok(StreamEvent::TextDelta {
                    id: BlockId::from("text_committed"),
                    delta: "partial".to_owned(),
                }),
                Err(transient_error("upstream reset")),
            ],
            success_events("msg_second", "should not run"),
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let mut stream = resilient
            .stream(sample_request(), CancellationToken::new())
            .await
            .expect("stream");
        let mut saw_error = false;
        while let Some(item) = stream.next().await {
            if item.is_err() {
                saw_error = true;
            }
        }

        assert!(saw_error, "post-commit error should be propagated");
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    /// The consumer sees the events of exactly one attempt, so a retry can
    /// never duplicate output or a tool call. Rows: a failed attempt's
    /// pre-commit events (`MessageStart`, `ProviderWarning`) are discarded and
    /// only the retried attempt is delivered; a tool call commits the attempt,
    /// so a later failure is surfaced and the call is delivered once, never
    /// re-run. Mutations killed: forwarding events before the commit boundary
    /// (row one gains the failed attempt's events); dropping `ToolCallStart`
    /// from `stream_event_commits_attempt` (row two retries and delivers the
    /// second attempt's text).
    #[tokio::test]
    async fn retry_delivers_events_of_exactly_one_attempt() {
        let warning = StreamEvent::ProviderWarning {
            message: "degraded".into(),
        };
        let start = |id: &str| StreamEvent::MessageStart {
            id: MessageId::from(id),
        };
        let tool_start = StreamEvent::ToolCallStart {
            id: BlockId::from("tool_block"),
            tool_call_id: halter_protocol::ToolCallId::new(),
            name: halter_protocol::ToolName::from("shell"),
        };
        let ok = |events: Vec<StreamEvent>| events.into_iter().map(Ok).collect::<Script>();
        let winning: Vec<StreamEvent> = success_events("msg_b", "done")
            .into_iter()
            .map(Result::unwrap)
            .collect();
        let cases = [
            (
                "pre-commit events of the failed attempt are discarded",
                vec![
                    [
                        ok(vec![start("msg_a"), warning.clone()]),
                        vec![Err(transient_error("reset"))],
                    ]
                    .concat(),
                    success_events("msg_b", "done"),
                ],
                winning,
                false,
                2,
            ),
            (
                "a tool call commits the attempt and is never re-run",
                vec![
                    [
                        ok(vec![start("msg_a"), tool_start.clone()]),
                        vec![Err(transient_error("reset"))],
                    ]
                    .concat(),
                    success_events("msg_b", "should not run"),
                ],
                vec![start("msg_a"), tool_start],
                true,
                1,
            ),
        ];
        for (name, scripts, expected_events, expected_error, expected_attempts) in cases {
            let provider = ScriptedProvider::new(scripts);
            let attempts = provider.attempts();
            let items = collect_items(
                ResilientProvider::new("test", provider, test_policy(3)),
                CancellationToken::new(),
            )
            .await;
            let events: Vec<StreamEvent> =
                items.iter().filter_map(|item| item.clone().ok()).collect();
            assert_eq!(events, expected_events, "{name}");
            assert_eq!(items.iter().any(Result::is_err), expected_error, "{name}");
            assert_eq!(attempts.load(Ordering::SeqCst), expected_attempts, "{name}");
        }
    }

    #[tokio::test]
    async fn classifier_can_make_startup_errors_retryable() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let provider = StartupFailureProvider {
            attempts: attempts.clone(),
        };
        let resilient = ResilientProvider::new_with_classifier(
            "test",
            provider,
            test_policy(2),
            Arc::new(StartupClassifier),
        );

        let events = collect_events(resilient).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "ok"
        )));
    }

    #[derive(Debug)]
    struct TypedFatalStartupProvider {
        attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for TypedFatalStartupProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            Err(anyhow::Error::new(ProviderError::with_kind(
                "failed to encode request",
                ProviderErrorKind::Fatal,
            )))
        }
    }

    /// A setup `Err` carrying a typed Fatal `ProviderError` must
    /// short-circuit: previously every setup error was rewrapped as
    /// `Transient` and burned the whole retry budget.
    #[tokio::test]
    async fn typed_fatal_startup_error_short_circuits_retry_budget() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let provider = TypedFatalStartupProvider {
            attempts: attempts.clone(),
        };
        let resilient = ResilientProvider::new("test", provider, test_policy(5));

        let items = collect_items(resilient, CancellationToken::new()).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert_eq!(items.len(), 1);
        let error = items[0].as_ref().expect_err("fatal setup error");
        assert_eq!(error.kind, ProviderErrorKind::Fatal);
        assert_eq!(error.message, "failed to encode request");
    }

    #[tokio::test]
    async fn retries_startup_errors_by_default() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let provider = StartupFailureProvider {
            attempts: attempts.clone(),
        };
        let resilient = ResilientProvider::new("test", provider, test_policy(2));

        let events = collect_events(resilient).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "ok"
        )));
    }

    #[tokio::test]
    async fn exhausts_retry_budget_and_emits_final_error() {
        let provider = ScriptedProvider::new(vec![
            vec![Err(transient_error("first"))],
            vec![Err(transient_error("final"))],
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(2));

        let items = collect_items(resilient, CancellationToken::new()).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert_eq!(items.len(), 1);
        let error = items[0].as_ref().expect_err("final item should be error");
        assert_eq!(error.message, "final");
        assert!(error.retryable());
    }

    #[tokio::test]
    async fn emits_fatal_pre_commit_error_without_retry() {
        let provider = ScriptedProvider::new(vec![
            vec![Err(ProviderError::with_kind(
                "bad request",
                ProviderErrorKind::Fatal,
            ))],
            success_events("msg_second", "should not run"),
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let items = collect_items(resilient, CancellationToken::new()).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert_eq!(items.len(), 1);
        let error = items[0].as_ref().expect_err("fatal item should be error");
        assert_eq!(error.kind, ProviderErrorKind::Fatal);
    }

    #[tokio::test]
    async fn retries_pre_commit_in_band_error_event() {
        let provider = ScriptedProvider::new(vec![
            vec![Ok(StreamEvent::Error {
                error: transient_error("provider event error"),
            })],
            success_events("msg_retry_event", "done"),
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let events = collect_events(resilient).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
    }

    #[tokio::test]
    async fn request_setup_timeout_emits_retryable_error() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let provider = HangingStartupProvider {
            attempts: attempts.clone(),
        };
        let resilient = ResilientProvider::new("test", provider, timeout_policy());

        let items = collect_items(resilient, CancellationToken::new()).await;

        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        let error = items
            .first()
            .and_then(|item| item.as_ref().err())
            .expect("timeout should emit an error");
        assert_eq!(error.kind, ProviderErrorKind::Transient);
        assert!(error.message.contains("request timed out"));
    }

    #[tokio::test]
    async fn stream_idle_timeout_emits_retryable_error() {
        let resilient = ResilientProvider::new("test", PendingStreamProvider, timeout_policy());

        let items = collect_items(resilient, CancellationToken::new()).await;

        let error = items
            .first()
            .and_then(|item| item.as_ref().err())
            .expect("idle timeout should emit an error");
        assert_eq!(error.kind, ProviderErrorKind::Transient);
        assert!(error.message.contains("stream idle timeout"));
    }

    #[tokio::test]
    async fn cancellation_during_backoff_emits_cancelled_error() {
        let provider = ScriptedProvider::new(vec![
            vec![Err(transient_error("retry me"))],
            success_events("msg_late", "late"),
        ]);
        let attempts = provider.attempts();
        let policy = ResiliencePolicy {
            request_retry: RetryPolicy {
                base_backoff: Duration::from_secs(30),
                max_backoff: Duration::from_secs(30),
                ..test_policy(3).request_retry
            },
            ..test_policy(3)
        };
        let resilient = ResilientProvider::new("test", provider, policy);
        let cancel = CancellationToken::new();
        let mut stream = resilient
            .stream(sample_request(), cancel.clone())
            .await
            .expect("stream");

        tokio::task::yield_now().await;
        cancel.cancel();
        let item = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("cancel should produce an item")
            .expect("cancelled item");

        assert!(
            item.expect_err("item should be cancellation")
                .is_cancelled()
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn cancellation_during_setup_emits_cancelled_error() {
        // The inner provider ignores its token while opening the stream; the
        // request timeout is far away, so only the cancel race can end it.
        let attempts = Arc::new(AtomicUsize::new(0));
        let policy = ResiliencePolicy {
            timeouts: ProviderTimeouts {
                request: Duration::from_secs(30),
                ..test_policy(1).timeouts
            },
            ..test_policy(1)
        };
        let resilient = ResilientProvider::new(
            "test",
            HangingStartupProvider {
                attempts: attempts.clone(),
            },
            policy,
        );
        let cancel = CancellationToken::new();
        let mut stream = resilient
            .stream(sample_request(), cancel.clone())
            .await
            .expect("stream");

        tokio::task::yield_now().await;
        cancel.cancel();
        let item = tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .expect("cancel must end stream setup")
            .expect("cancelled item");

        assert!(item.expect_err("cancellation").is_cancelled());
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    #[derive(Debug)]
    struct FloodThenPendingProvider;

    #[async_trait]
    impl Provider for FloodThenPendingProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let deltas = (0..EVENT_CHANNEL_CAPACITY * 3).map(|index| {
                Ok(StreamEvent::TextDelta {
                    id: BlockId::from("text"),
                    delta: index.to_string(),
                })
            });
            Ok(stream::iter(deltas).chain(stream::pending()).boxed())
        }
    }

    #[tokio::test]
    async fn cancellation_marker_survives_a_full_channel() {
        let resilient = ResilientProvider::new("test", FloodThenPendingProvider, test_policy(1));
        let cancel = CancellationToken::new();
        let stream = resilient
            .stream(sample_request(), cancel.clone())
            .await
            .expect("stream");

        // The worker fills the channel and observes the cancel while it is
        // still full: only then could a `try_send` drop the marker.
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();
        tokio::time::sleep(Duration::from_millis(50)).await;
        let items = tokio::time::timeout(Duration::from_secs(1), stream.collect::<Vec<_>>())
            .await
            .expect("cancelled stream must end");

        let last = items.last().expect("items").as_ref();
        assert!(
            last.expect_err("the stream must end with the cancellation marker")
                .is_cancelled()
        );
    }

    /// L6: a `ProviderWarning` before any content must not commit the
    /// attempt — a subsequent transient failure is still retried. Under the
    /// old behavior the warning committed, attempts stayed at 1, and the
    /// error was surfaced instead of retried.
    #[tokio::test]
    async fn provider_warning_does_not_commit_attempt() {
        let provider = ScriptedProvider::new(vec![
            vec![
                Ok(StreamEvent::ProviderWarning {
                    message: "provider degraded".into(),
                }),
                Err(transient_error("upstream reset")),
            ],
            success_events("msg_after_warning", "done"),
        ]);
        let attempts = provider.attempts();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let events = collect_events(resilient).await;

        assert_eq!(
            attempts.load(Ordering::SeqCst),
            2,
            "warning must not foreclose the retry"
        );
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
    }

    /// M13: the worker-to-consumer channel is bounded. A consumer that never
    /// polls must stall the worker after roughly the channel capacity, not
    /// let it drain (and buffer) the entire upstream.
    #[tokio::test]
    async fn bounded_channel_applies_backpressure_to_stalled_consumer() {
        let total_events = 1_000usize;
        let mut script: Vec<Result<StreamEvent, ProviderError>> =
            vec![Ok(StreamEvent::MessageStart {
                id: MessageId::from("msg_backpressure"),
            })];
        script.extend((0..total_events).map(|index| {
            Ok(StreamEvent::TextDelta {
                id: BlockId::from("text_backpressure"),
                delta: format!("chunk {index}"),
            })
        }));
        let provider = ScriptedProvider::new(vec![script]);
        let produced = provider.produced_events();
        let resilient = ResilientProvider::new("test", provider, test_policy(1));

        let stream = resilient
            .stream(sample_request(), CancellationToken::new())
            .await
            .expect("stream");

        // Give the worker ample time to pull as much as the channel allows
        // while the consumer never polls.
        tokio::time::sleep(Duration::from_millis(100)).await;
        let pulled = produced.load(Ordering::SeqCst);
        assert!(
            pulled <= EVENT_CHANNEL_CAPACITY + 8,
            "worker pulled {pulled} events despite a stalled consumer"
        );

        // Draining the consumer must release the backpressure and deliver
        // every event without loss.
        let events: Vec<_> = stream.collect().await;
        assert_eq!(events.len(), total_events + 1);
    }

    /// M13: a stalled consumer must not wedge the worker past cancellation —
    /// the blocked send races the token and the stream terminates.
    #[tokio::test]
    async fn cancellation_unblocks_worker_wedged_on_stalled_consumer() {
        let mut script: Vec<Result<StreamEvent, ProviderError>> =
            vec![Ok(StreamEvent::MessageStart {
                id: MessageId::from("msg_wedged"),
            })];
        script.extend((0..1_000).map(|index| {
            Ok(StreamEvent::TextDelta {
                id: BlockId::from("text_wedged"),
                delta: format!("chunk {index}"),
            })
        }));
        let provider = ScriptedProvider::new(vec![script]);
        let resilient = ResilientProvider::new("test", provider, test_policy(1));
        let cancel = CancellationToken::new();

        let stream = resilient
            .stream(sample_request(), cancel.clone())
            .await
            .expect("stream");
        tokio::time::sleep(Duration::from_millis(50)).await;
        cancel.cancel();

        // The worker must exit (dropping its sender), so draining the
        // buffered items terminates promptly instead of hanging.
        let drained = tokio::time::timeout(Duration::from_secs(1), stream.collect::<Vec<_>>())
            .await
            .expect("worker must exit after cancellation");
        assert!(drained.len() <= EVENT_CHANNEL_CAPACITY + 8);
    }

    #[derive(Debug)]
    struct ScriptedCompactProvider {
        attempts: Arc<AtomicUsize>,
        results: Arc<Mutex<VecDeque<anyhow::Result<ProviderCompactionResponse>>>>,
    }

    impl ScriptedCompactProvider {
        fn new(results: Vec<anyhow::Result<ProviderCompactionResponse>>) -> Self {
            Self {
                attempts: Arc::new(AtomicUsize::new(0)),
                results: Arc::new(Mutex::new(results.into())),
            }
        }
    }

    #[async_trait]
    impl Provider for ScriptedCompactProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::empty().boxed())
        }

        async fn compact(
            &self,
            _request: ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<ProviderCompactionResponse> {
            self.attempts.fetch_add(1, Ordering::SeqCst);
            self.results
                .lock()
                .expect("results mutex")
                .pop_front()
                .unwrap_or_else(|| anyhow::bail!("script exhausted"))
        }
    }

    fn compaction_response() -> ProviderCompactionResponse {
        ProviderCompactionResponse {
            output: Vec::new(),
            usage: Default::default(),
        }
    }

    fn sample_compaction_request() -> ProviderCompactionRequest {
        ProviderCompactionRequest {
            session_id: SessionId::new(),
            model: sample_request().model,
            compacted_prefix: Vec::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            instructions: "Summarize".to_owned(),
        }
    }

    #[tokio::test]
    async fn compact_returns_first_success() {
        let provider = ScriptedCompactProvider::new(vec![Ok(compaction_response())]);
        let attempts = provider.attempts.clone();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect("compaction succeeds");

        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    /// M11: `compact` now gets the same retry treatment as `stream` — a
    /// typed retryable failure is retried. Previously compact delegated
    /// directly and any failure was final.
    #[tokio::test]
    async fn compact_retries_typed_retryable_failures() {
        let provider = ScriptedCompactProvider::new(vec![
            Err(anyhow::Error::new(ProviderError::with_kind(
                "rate limited",
                ProviderErrorKind::RateLimited,
            ))),
            Ok(compaction_response()),
        ]);
        let attempts = provider.attempts.clone();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect("compaction succeeds after retry");

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    #[tokio::test]
    async fn compact_exhausts_retry_budget_and_returns_typed_error() {
        let provider = ScriptedCompactProvider::new(vec![
            Err(anyhow::Error::new(ProviderError::with_kind(
                "first",
                ProviderErrorKind::Transient,
            ))),
            Err(anyhow::Error::new(ProviderError::with_kind(
                "final",
                ProviderErrorKind::Transient,
            ))),
        ]);
        let attempts = provider.attempts.clone();
        let resilient = ResilientProvider::new("test", provider, test_policy(2));

        let error = resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect_err("budget exhaustion should fail");

        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        let provider_error = error
            .downcast::<ProviderError>()
            .expect("typed provider error");
        assert_eq!(provider_error.message, "final");
    }

    /// Untyped compact failures (e.g. the trait's own "does not support
    /// compaction" fallback) must not be retry-looped.
    #[tokio::test]
    async fn compact_does_not_retry_untyped_or_fatal_failures() {
        for scripted in [
            anyhow::anyhow!("failed to compact session: provider does not support compaction"),
            anyhow::Error::new(ProviderError::with_kind(
                "bad request",
                ProviderErrorKind::Fatal,
            )),
        ] {
            let provider = ScriptedCompactProvider::new(vec![Err(scripted)]);
            let attempts = provider.attempts.clone();
            let resilient = ResilientProvider::new("test", provider, test_policy(3));

            let error = resilient
                .compact(sample_compaction_request(), CancellationToken::new())
                .await
                .expect_err("fatal compaction should fail");

            assert_eq!(attempts.load(Ordering::SeqCst), 1, "{error:#}");
        }
    }

    /// A billed rejection is final and keeps its type, so the runtime can
    /// count its usage. Kills: deleting the passthrough arm (the error is
    /// rebuilt as an untyped-message `ProviderError` and the downcast fails).
    #[tokio::test]
    async fn compact_passes_a_billed_rejection_through_once_with_its_usage() {
        let rejected = ProviderCompactionRejected {
            reason: "refused".to_owned(),
            text: "partial".to_owned(),
            usage: halter_protocol::Usage {
                input_tokens: 40,
                output_tokens: 5,
                ..Default::default()
            },
        };
        let provider = ScriptedCompactProvider::new(vec![
            Err(anyhow::Error::new(rejected.clone())),
            Ok(compaction_response()),
        ]);
        let attempts = provider.attempts.clone();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));

        let error = resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect_err("a rejection is final");

        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert_eq!(
            error.downcast_ref::<ProviderCompactionRejected>(),
            Some(&rejected)
        );
    }

    #[derive(Debug)]
    struct HangingCompactProvider;

    #[async_trait]
    impl Provider for HangingCompactProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            Ok(stream::empty().boxed())
        }

        async fn compact(
            &self,
            _request: ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<ProviderCompactionResponse> {
            std::future::pending().await
        }
    }

    #[tokio::test]
    async fn compact_times_out_hanging_requests() {
        let resilient = ResilientProvider::new("test", HangingCompactProvider, timeout_policy());

        let error = resilient
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect_err("hanging compaction should time out");

        let provider_error = error
            .downcast::<ProviderError>()
            .expect("typed provider error");
        assert_eq!(provider_error.kind, ProviderErrorKind::Transient);
        assert!(provider_error.message.contains("timed out"));
    }

    #[derive(Debug, Clone, Copy)]
    enum HangStage {
        Setup,
        Idle,
        Compact,
    }

    /// Hangs at `stage` on the first attempt and succeeds on every later one.
    #[derive(Debug)]
    struct HangOnceProvider {
        stage: HangStage,
        attempts: Arc<AtomicUsize>,
    }

    #[async_trait]
    impl Provider for HangOnceProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            let first = self.attempts.fetch_add(1, Ordering::SeqCst) == 0;
            match (first, self.stage) {
                (true, HangStage::Setup) => std::future::pending().await,
                (true, _) => Ok(stream::pending().boxed()),
                (false, _) => Ok(stream::iter(success_events("msg_retry", "ok")).boxed()),
            }
        }

        async fn compact(
            &self,
            _request: ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<ProviderCompactionResponse> {
            if self.attempts.fetch_add(1, Ordering::SeqCst) == 0 {
                std::future::pending::<()>().await;
            }
            Ok(compaction_response())
        }
    }

    /// Regression for the retry deadline being measured from before attempt
    /// 1: an attempt timer (setup `request`, `stream_idle`, compact
    /// `request`) at least as long as the retry budget used to exhaust it, so
    /// the recoverable timeout was never retried. Each row's timer (30ms)
    /// exceeds the budget (5ms) and must still get its second attempt.
    /// Mutation killed: charging `started.elapsed()` instead of `waited` in
    /// `RetryGate::record_failure_and_next_backoff`.
    #[tokio::test]
    async fn attempt_timeout_longer_than_retry_budget_is_still_retried() {
        let policy = ResiliencePolicy {
            timeouts: ProviderTimeouts {
                connect: Duration::from_millis(10),
                request: Duration::from_millis(30),
                stream_idle: Duration::from_millis(30),
                compact: Duration::from_millis(30),
            },
            request_retry: RetryPolicy {
                max_attempts: 2,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(1),
                deadline: Duration::from_millis(5),
                jitter_pct: 0,
            },
        };
        for stage in [HangStage::Setup, HangStage::Idle, HangStage::Compact] {
            let attempts = Arc::new(AtomicUsize::new(0));
            let provider = HangOnceProvider {
                stage,
                attempts: attempts.clone(),
            };
            let resilient = ResilientProvider::new("test", provider, policy);
            match stage {
                HangStage::Compact => {
                    resilient
                        .compact(sample_compaction_request(), CancellationToken::new())
                        .await
                        .expect("second compaction attempt succeeds");
                }
                _ => {
                    let items = collect_items(resilient, CancellationToken::new()).await;
                    assert!(
                        items.iter().all(Result::is_ok),
                        "{stage:?}: second attempt must succeed: {items:?}"
                    );
                }
            }
            assert_eq!(attempts.load(Ordering::SeqCst), 2, "{stage:?}");
        }
    }

    /// Waits `admission` inside [`outside_request_timer`], then `work` on the
    /// request clock, then succeeds.
    #[derive(Debug)]
    struct AdmissionProvider {
        admission: Duration,
        work: Duration,
    }

    impl AdmissionProvider {
        async fn admit_then_work(&self) {
            outside_request_timer(tokio::time::sleep(self.admission)).await;
            tokio::time::sleep(self.work).await;
        }
    }

    #[async_trait]
    impl Provider for AdmissionProvider {
        fn capabilities(&self) -> ProviderCapabilities {
            ProviderCapabilities::default()
        }

        async fn stream(
            &self,
            _request: ProviderRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
            self.admit_then_work().await;
            Ok(stream::iter(success_events("msg_admitted", "ok")).boxed())
        }

        async fn compact(
            &self,
            _request: ProviderCompactionRequest,
            _cancel: CancellationToken,
        ) -> anyhow::Result<ProviderCompactionResponse> {
            self.admit_then_work().await;
            Ok(compaction_response())
        }
    }

    /// Finding D: a client-side admission wait (OpenAI rate-limit permit)
    /// used to run on the attempt's request clock, so a cooldown longer than
    /// `request` timed every attempt out before it was sent. The clock now
    /// starts when admission ends, and still bounds the work after it.
    /// Mutations killed: dropping `if !paused` (row 1 times out) and not
    /// resetting `deadline` when admission ends (row 1 times out: 150ms of
    /// admission already exceeds the original 60ms deadline); removing the
    /// timer entirely (row 2 hangs past its 2s guard).
    #[tokio::test]
    async fn request_clock_starts_after_admission_wait() {
        let timeouts = ProviderTimeouts {
            request: Duration::from_millis(60),
            ..test_policy(1).timeouts
        };
        let policy = ResiliencePolicy {
            timeouts,
            ..test_policy(1)
        };
        for (admission_ms, work_ms, succeeds) in [(150, 0, true), (150, 5_000, false)] {
            let provider = || AdmissionProvider {
                admission: Duration::from_millis(admission_ms),
                work: Duration::from_millis(work_ms),
            };
            let guard = Duration::from_secs(2);
            let streamed = tokio::time::timeout(
                guard,
                collect_items(
                    ResilientProvider::new("test", provider(), policy),
                    CancellationToken::new(),
                ),
            )
            .await
            .expect("request timer must still bound post-admission work");
            assert_eq!(
                streamed.iter().all(Result::is_ok),
                succeeds,
                "stream admission={admission_ms}ms work={work_ms}ms: {streamed:?}"
            );
            let compacted = tokio::time::timeout(
                guard,
                ResilientProvider::new("test", provider(), policy)
                    .compact(sample_compaction_request(), CancellationToken::new()),
            )
            .await
            .expect("request timer must still bound post-admission work");
            assert_eq!(
                compacted.is_ok(),
                succeeds,
                "compact admission={admission_ms}ms work={work_ms}ms: {compacted:?}"
            );
        }
    }

    /// Every public provider reports the policy of the `ResilientProvider` it
    /// wraps, and a bare provider reports none. Mutation killed: any wrapper
    /// dropping its `resilience_policy` delegation (its row reads `None`).
    #[test]
    fn public_providers_report_their_resilience_policy() {
        let policy = test_policy(4);
        let classifier: Arc<dyn ProviderErrorClassifier> = Arc::new(DefaultProviderErrorClassifier);
        let providers: Vec<(&str, Arc<dyn Provider>, Option<ResiliencePolicy>)> = vec![
            (
                "anthropic",
                Arc::new(
                    crate::AnthropicProvider::new_with_headers_and_resilience(
                        "key",
                        "http://127.0.0.1:9",
                        &[],
                        None,
                        policy,
                        classifier,
                    )
                    .unwrap(),
                ),
                Some(policy),
            ),
            (
                "openai",
                Arc::new(
                    crate::OpenAiProvider::new_with_headers("key", "http://127.0.0.1:9", &[], None)
                        .unwrap(),
                ),
                Some(ResiliencePolicy::default()),
            ),
            (
                "openrouter",
                Arc::new(crate::OpenRouterProvider::new("key", "http://127.0.0.1:9").unwrap()),
                Some(ResiliencePolicy::default()),
            ),
            (
                "google",
                Arc::new(crate::GoogleProvider::new("key", "http://127.0.0.1:9").unwrap()),
                Some(ResiliencePolicy::default()),
            ),
            ("fake", Arc::new(crate::FakeProvider::default()), None),
        ];
        for (name, provider, want) in providers {
            assert_eq!(provider.resilience_policy(), want, "{name}");
        }
    }

    /// Finding E: a unary compaction is bounded by `compact`, not `request`
    /// (which only covers a stream's time to headers). Mutation killed:
    /// timing `compact_with_retries` with `timeouts.request` (row 1 fails).
    #[tokio::test]
    async fn compaction_is_bounded_by_the_compact_timeout() {
        let ms = Duration::from_millis;
        for (request, compact, succeeds) in [(ms(20), ms(2_000), true), (ms(2_000), ms(20), false)]
        {
            let policy = ResiliencePolicy {
                timeouts: ProviderTimeouts {
                    request,
                    compact,
                    ..test_policy(1).timeouts
                },
                ..test_policy(1)
            };
            let provider = AdmissionProvider {
                admission: Duration::ZERO,
                work: ms(100),
            };
            let result = ResilientProvider::new("test", provider, policy)
                .compact(sample_compaction_request(), CancellationToken::new())
                .await;
            assert_eq!(
                result.is_ok(),
                succeeds,
                "{request:?}/{compact:?}: {result:?}"
            );
        }
    }

    #[tokio::test]
    async fn compact_honors_pre_cancelled_token() {
        let provider = ScriptedCompactProvider::new(vec![Ok(compaction_response())]);
        let attempts = provider.attempts.clone();
        let resilient = ResilientProvider::new("test", provider, test_policy(3));
        let cancel = CancellationToken::new();
        cancel.cancel();

        let error = resilient
            .compact(sample_compaction_request(), cancel)
            .await
            .expect_err("cancelled compaction should fail");

        assert!(
            error
                .downcast::<ProviderError>()
                .expect("typed provider error")
                .is_cancelled()
        );
        assert_eq!(attempts.load(Ordering::SeqCst), 0);
    }

    #[test]
    fn cancel_on_drop_cancels_token_on_drop() {
        let token = CancellationToken::new();
        {
            let _wrapper = CancelOnDrop::new(futures::stream::empty::<i32>(), token.clone());
            assert!(!token.is_cancelled());
        }
        assert!(token.is_cancelled());
    }

    #[tokio::test]
    async fn cancel_on_drop_passes_through_stream_items() {
        let token = CancellationToken::new();
        let mut wrapper = CancelOnDrop::new(futures::stream::iter(vec![1, 2, 3]), token.clone());
        assert_eq!(wrapper.next().await, Some(1));
        assert_eq!(wrapper.next().await, Some(2));
        assert_eq!(wrapper.next().await, Some(3));
        assert_eq!(wrapper.next().await, None);
        assert!(!token.is_cancelled());
        drop(wrapper);
        assert!(token.is_cancelled());
    }

    #[test]
    fn commit_dedup_suppresses_duplicate_message_start() {
        let mut dedup = CommitDedup::default();
        let id = MessageId::from("msg_alpha");
        let other = MessageId::from("msg_beta");

        assert!(dedup.allow(&StreamEvent::MessageStart { id: id.clone() }));
        assert!(!dedup.allow(&StreamEvent::MessageStart { id: id.clone() }));
        assert!(dedup.allow(&StreamEvent::MessageStart { id: other }));
    }

    #[test]
    fn commit_dedup_passes_through_non_message_start_events() {
        let mut dedup = CommitDedup::default();
        let block = BlockId::from("blk_one");
        let event = StreamEvent::TextStart { id: block.clone() };
        assert!(dedup.allow(&event));
        assert!(dedup.allow(&event));
        assert!(dedup.allow(&StreamEvent::TextEnd { id: block }));
    }

    async fn collect_events(
        provider: ResilientProvider<impl Provider + 'static>,
    ) -> Vec<StreamEvent> {
        let mut stream = provider
            .stream(sample_request(), CancellationToken::new())
            .await
            .expect("stream");
        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            events.push(item.expect("stream event"));
        }
        events
    }

    async fn collect_items(
        provider: ResilientProvider<impl Provider + 'static>,
        cancel: CancellationToken,
    ) -> Vec<Result<StreamEvent, ProviderError>> {
        let mut stream = provider
            .stream(sample_request(), cancel)
            .await
            .expect("stream");
        let mut items = Vec::new();
        while let Some(item) = stream.next().await {
            items.push(item);
        }
        items
    }

    fn success_events(message_id: &str, text: &str) -> Vec<Result<StreamEvent, ProviderError>> {
        let message_id = MessageId::from(message_id);
        let block_id = BlockId::from(format!("text_{message_id}"));
        vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::TextDelta {
                id: block_id,
                delta: text.to_owned(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: StopReason::EndTurn,
                response_id: None,
            }),
        ]
    }

    fn transient_error(message: &str) -> ProviderError {
        ProviderError::with_kind(message, ProviderErrorKind::Transient)
    }

    fn test_policy(max_attempts: u32) -> ResiliencePolicy {
        ResiliencePolicy {
            timeouts: ProviderTimeouts {
                connect: Duration::from_secs(1),
                request: Duration::from_secs(1),
                stream_idle: Duration::from_secs(1),
                compact: Duration::from_secs(1),
            },
            request_retry: RetryPolicy {
                max_attempts,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(1),
                deadline: Duration::from_secs(5),
                jitter_pct: 0,
            },
        }
    }

    fn timeout_policy() -> ResiliencePolicy {
        ResiliencePolicy {
            timeouts: ProviderTimeouts {
                connect: Duration::from_millis(20),
                request: Duration::from_millis(20),
                stream_idle: Duration::from_millis(20),
                compact: Duration::from_millis(20),
            },
            request_retry: RetryPolicy {
                max_attempts: 1,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(1),
                deadline: Duration::from_millis(50),
                jitter_pct: 0,
            },
        }
    }

    fn sample_request() -> ProviderRequest {
        ProviderRequest {
            session_id: SessionId::new(),
            turn_id: TurnId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("default"),
                provider: ProviderName::from("test"),
                provider_kind: ProviderKind::OpenAi,
                api_kind: ApiKind::OpenAiResponses,
                model: "test-model".to_owned(),
                max_input_tokens: None,
                max_output_tokens: None,
                reasoning: None,
                tokens_per_minute: None,
            },
            prompt: AssembledPrompt {
                segments: Vec::new(),
                transcript: Vec::new(),
                ordered_segments: Vec::new(),
                prefix_cache_key: String::new(),
                rendered_prefix: String::new(),
                rendered_transcript: String::new(),
                rendered: String::new(),
                cache_breakpoints: CacheBreakpoints::default(),
                system_segment_count: 0,
                skill_segment_count: 0,
            },
            compacted_prefix: Vec::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            previous_response_id: None,
            new_messages_start: 0,
        }
    }
}
