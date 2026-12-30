// pattern: Imperative Shell

use std::time::Duration;

use anyhow::Context;
use async_openai::{
    error::{ApiError, OpenAIError, StreamError},
    types::responses::ResponseStreamEvent,
};
use eventsource_stream::Eventsource;
use futures::StreamExt;
use halter_protocol::{ProviderError, ProviderErrorKind};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, HeaderValue};
use reqwest::{Client as ReqwestClient, Response, StatusCode};
use serde_json::Value;
use thiserror::Error;
use tokio::select;
use tokio::sync::mpsc;
use tokio_stream::wrappers::UnboundedReceiverStream;
use tokio_util::sync::CancellationToken;
use tracing::{Instrument, info, warn};

use crate::header_overrides::HeaderOverrides;
use crate::http_client::{join_url, provider_http_client};
use crate::openai_error::{
    SYNTHETIC_SERVER_ERROR_CODE, classify, openai_api_error_retry_after, parse_openai_http_error,
    parse_openai_stream_error,
};
use crate::openai_rate_limit::{OpenAiRateLimitPermit, OpenAiRateLimiter};
use crate::openai_rate_limit_policy::OpenAiReservation;
use crate::resilience::ProviderTimeouts;
use crate::secret::SecretString;

/// Result of a transport-layer call. The variant carries the retryability
/// decision so callers do not re-classify by inspecting message text.
#[derive(Debug, Error)]
pub(crate) enum TransportError {
    /// Client-initiated cancellation. Maps to `ProviderError::cancelled()`
    /// at the provider boundary; never retried.
    #[error("failed to execute provider request: request cancelled")]
    Cancelled,
    #[error("previous response not found")]
    PreviousResponseNotFound,
    /// Upstream signaled a transient failure (rate limit, 5xx, network
    /// blip). Caller may retry; `backoff_hint` carries any server-supplied
    /// delay (e.g. `Please try again in 1.25s`).
    #[error("retryable provider failure: {source}")]
    Retryable {
        #[source]
        source: OpenAIError,
        backoff_hint: Option<Duration>,
    },
    /// Upstream signaled a permanent failure (4xx, malformed request,
    /// non-retryable decode error). Caller must propagate.
    #[error("fatal provider failure: {source}")]
    Fatal {
        #[source]
        source: OpenAIError,
    },
}

impl TransportError {
    pub(crate) fn from_openai(source: OpenAIError) -> Self {
        let retryability = classify(&source);
        if retryability.kind.retryable() {
            Self::Retryable {
                source,
                backoff_hint: retryability.backoff_hint,
            }
        } else {
            Self::Fatal { source }
        }
    }

    pub(crate) fn from_reqwest(error: reqwest::Error, label: &str) -> Self {
        let wrapped = OpenAIError::Reqwest(error);
        let retryability = classify(&wrapped);
        if retryability.kind.retryable() {
            Self::Retryable {
                source: OpenAIError::ApiError(ApiError {
                    message: format!("failed to execute {label} request: {wrapped}"),
                    r#type: None,
                    param: None,
                    code: Some(SYNTHETIC_SERVER_ERROR_CODE.to_owned()),
                }),
                backoff_hint: retryability.backoff_hint,
            }
        } else {
            Self::Fatal { source: wrapped }
        }
    }
}

/// Convert a [`TransportError`] to a typed [`ProviderError`], preserving the
/// retryability decision and any backoff hint.
pub(crate) fn provider_error_from_transport(error: TransportError) -> ProviderError {
    match error {
        TransportError::Cancelled => ProviderError::cancelled(),
        TransportError::PreviousResponseNotFound => ProviderError::with_kind(
            error.to_string(),
            ProviderErrorKind::PreviousResponseNotFound,
        ),
        TransportError::Retryable {
            source,
            backoff_hint,
        } => provider_error_from_openai(source).with_backoff_hint(backoff_hint),
        TransportError::Fatal { source } => provider_error_from_openai(source),
    }
}

/// Convert an `OpenAIError` to a typed `ProviderError`. Centralizing the
/// formatting here ensures every error string has the same prefix.
pub(crate) fn provider_error_from_openai(error: OpenAIError) -> ProviderError {
    let retryability = classify(&error);
    let message = match &error {
        OpenAIError::ApiError(api_error) => {
            format!("failed to execute provider request: {}", api_error.message)
        }
        OpenAIError::JSONDeserialize(json_error, content) => format!(
            "failed to execute provider request: failed to deserialize api response: error:{json_error} content:{content}"
        ),
        other => format!("failed to execute provider request: {other}"),
    };
    ProviderError::with_kind(message, retryability.kind)
        .with_backoff_hint(retryability.backoff_hint)
}

fn previous_response_not_found(body: &[u8]) -> bool {
    let Ok(value) = serde_json::from_slice::<Value>(body) else {
        return false;
    };
    let error = &value["error"];
    if !error["code"].is_null() {
        return error["code"] == "previous_response_not_found";
    }
    // oMLX returns a null code and a specific message for evicted state.
    error["type"] == "previous_response_not_found"
        || error["message"] == "previous_response_not_found"
        || (error["type"] == "not_found_error"
            && error["message"]
                == concat!(
                    "Response state not found for previous_response_id. ",
                    "It may have been deleted, evicted, or lost after restart."
                ))
}

const RESPONSES_PATH: &str = "/v1/responses";
const RESPONSES_COMPACT_PATH: &str = "/v1/responses/compact";
const CHAT_COMPLETIONS_PATH: &str = "/chat/completions";
const CHATGPT_CODEX_BASE_URL: &str = "https://chatgpt.com/backend-api/codex";
const CHATGPT_CODEX_RESPONSES_PATH: &str = "/responses";
const CHATGPT_CODEX_RESPONSES_COMPACT_PATH: &str = "/responses/compact";

/// An event sent by the OpenAI Responses streaming API that the `async-openai`
/// SDK does not yet model (e.g. `keepalive` heartbeat pings).
#[derive(Debug, Clone)]
enum NonStandardStreamEvent {
    Keepalive {
        sequence_number: u64,
    },
    /// `response.metadata`: out-of-band annotations (moderation scores,
    /// verification recommendations) the upstream attaches to a response.
    /// `None` when the frame carries no payload to forward.
    Metadata {
        metadata: Option<Value>,
    },
}

impl NonStandardStreamEvent {
    fn parse(data: &Value) -> Option<Self> {
        match data.get("type")?.as_str()? {
            "keepalive" => Some(Self::Keepalive {
                sequence_number: data.get("sequence_number")?.as_u64()?,
            }),
            "response.metadata" => Some(Self::Metadata {
                metadata: data.get("metadata").cloned(),
            }),
            _ => None,
        }
    }
}

/// One frame of a Responses SSE stream. `ResponseStreamEvent` is a closed
/// enum, so events the upstream schema does not model need their own carrier
/// rather than a deserialization failure.
// `Event` dwarfs `Metadata`, but it is the variant every text delta travels
// in; boxing it to even the enum out would trade one allocation per stream
// frame for a saving on the one or two metadata frames in a turn.
#[expect(clippy::large_enum_variant, reason = "hot variant, cold alternative")]
#[derive(Debug, Clone)]
pub(crate) enum ResponsesFrame {
    Event(ResponseStreamEvent),
    /// Payload of a `response.metadata` event, forwarded to consumers as-is.
    Metadata(Value),
}

pub(crate) type ResponsesFrameStream =
    std::pin::Pin<Box<dyn futures::Stream<Item = Result<ResponsesFrame, OpenAIError>> + Send>>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponsesRateLimitStrategy {
    OpenAiHeaders,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponsesEndpointMode {
    PublicApi,
    ChatGptCodexOAuth,
}

#[derive(Debug, Clone)]
pub(crate) struct ResponsesTransportRequest {
    pub provider_label: &'static str,
    pub model: String,
    pub reservation: OpenAiReservation,
    pub rate_limit_strategy: Option<ResponsesRateLimitStrategy>,
    pub tokens_per_minute: Option<u64>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResponsesTransport {
    client: ReqwestClient,
    bearer_token: SecretString,
    base_url: String,
    endpoint_mode: ResponsesEndpointMode,
    openai_rate_limiter: OpenAiRateLimiter,
    header_overrides: HeaderOverrides,
}

impl ResponsesTransport {
    #[cfg(test)]
    pub(crate) fn try_new(
        bearer_token: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
    ) -> anyhow::Result<Self> {
        Self::try_new_with_endpoint_mode(
            bearer_token,
            base_url,
            header_overrides,
            ResponsesEndpointMode::PublicApi,
            ProviderTimeouts::default(),
        )
    }

    pub(crate) fn try_new_with_endpoint_mode(
        bearer_token: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        endpoint_mode: ResponsesEndpointMode,
        timeouts: ProviderTimeouts,
    ) -> anyhow::Result<Self> {
        let bearer_token = bearer_token.into();
        let base_url = base_url.into();
        Ok(Self {
            openai_rate_limiter: OpenAiRateLimiter::new(&bearer_token, &base_url),
            client: provider_http_client(timeouts)?,
            bearer_token,
            base_url,
            endpoint_mode,
            header_overrides: HeaderOverrides::new(header_overrides)?,
        })
    }

    pub(crate) async fn responses_stream(
        &self,
        request: Value,
        request_meta: ResponsesTransportRequest,
        cancel: CancellationToken,
    ) -> Result<ResponsesFrameStream, TransportError> {
        let response = self
            .send_json_request(
                RESPONSES_PATH,
                request,
                request_meta.clone(),
                cancel.clone(),
            )
            .await?;
        Ok(stream_response(
            response,
            OpenAiStreamRateLimitObserver {
                limiter: self.openai_rate_limiter.clone(),
                model: request_meta.model,
                tokens_per_minute: request_meta.tokens_per_minute,
            },
            cancel,
        ))
    }

    pub(crate) async fn responses_compact(
        &self,
        request: Value,
        request_meta: ResponsesTransportRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<Value> {
        let provider_label = request_meta.provider_label;
        let response = self
            .send_json_request(
                RESPONSES_COMPACT_PATH,
                request,
                request_meta,
                cancel.child_token(),
            )
            .await
            .map_err(transport_error_to_anyhow)?;
        select! {
            biased;
            _ = cancel.cancelled() => return Err(ProviderError::cancelled().into()),
            result = response.json::<Value>() => result,
        }
        .map_err(|error| {
            anyhow::anyhow!(
                "failed to decode {} compaction response: {error}",
                provider_label
            )
        })
    }

    pub(crate) async fn responses_json(
        &self,
        request: Value,
        request_meta: ResponsesTransportRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<Value> {
        let provider_label = request_meta.provider_label;
        let response = self
            .send_json_request(RESPONSES_PATH, request, request_meta, cancel.child_token())
            .await
            .map_err(transport_error_to_anyhow)?;
        select! {
            biased;
            _ = cancel.cancelled() => return Err(ProviderError::cancelled().into()),
            result = response.json::<Value>() => result,
        }
        .map_err(|error| anyhow::anyhow!("failed to decode {} response: {error}", provider_label))
    }

    async fn send_json_request(
        &self,
        path: &str,
        request: Value,
        request_meta: ResponsesTransportRequest,
        cancel: CancellationToken,
    ) -> Result<Response, TransportError> {
        // Admission is client-side queueing, not request latency: it pauses
        // the resilience layer's per-attempt request timer, so a long
        // Retry-After cooldown cannot time the attempt out before it is
        // sent. The wait still ends on `cancel`.
        let mut permit = crate::resilience::outside_request_timer(
            self.rate_limit_permit(&request_meta, cancel.child_token()),
        )
        .await
        .map_err(|error| {
            if cancel.is_cancelled() {
                return TransportError::Cancelled;
            }
            TransportError::Fatal {
                source: OpenAIError::ApiError(ApiError {
                    message: format!("failed to acquire rate-limit permit: {error}"),
                    r#type: None,
                    param: None,
                    code: None,
                }),
            }
        })?;
        let body_bytes = serde_json::to_vec(&request).map_err(|error| TransportError::Fatal {
            source: OpenAIError::ApiError(ApiError {
                message: format!(
                    "failed to encode {} request body: {error}",
                    request_meta.provider_label
                ),
                r#type: None,
                param: None,
                code: None,
            }),
        })?;
        let headers = self
            .request_headers()
            .map_err(|error| TransportError::Fatal {
                source: OpenAIError::ApiError(ApiError {
                    message: format!(
                        "failed to build {} request headers: {error}",
                        request_meta.provider_label
                    ),
                    r#type: None,
                    param: None,
                    code: None,
                }),
            })?;
        let request_builder = self
            .client
            .post(provider_url(&self.base_url, path, self.endpoint_mode))
            .headers(headers)
            .body(body_bytes);

        let response = select! {
            _ = cancel.cancelled() => return Err(TransportError::Cancelled),
            result = request_builder.send() => result,
        }
        .map_err(|error| TransportError::from_reqwest(error, request_meta.provider_label))?;
        let status = response.status();
        let headers = response.headers().clone();
        if let Some(permit) = permit.as_mut() {
            permit.update_from_headers(&headers, status);
        }

        if !status.is_success() {
            let body = select! {
                _ = cancel.cancelled() => return Err(TransportError::Cancelled),
                result = response.bytes() => result,
            }
            .map_err(|error| TransportError::from_reqwest(error, request_meta.provider_label))?;
            // Only an explicit rejection before streaming can safely trigger a replay.
            if path == RESPONSES_PATH
                && status == StatusCode::NOT_FOUND
                && request
                    .get("previous_response_id")
                    .is_some_and(Value::is_string)
                && previous_response_not_found(&body)
            {
                return Err(TransportError::PreviousResponseNotFound);
            }
            let error = decode_openai_error(status, &body);
            // Push the server-supplied backoff hint into the rate limiter
            // here (single classification source). The classifier extracts
            // the same hint downstream when callers retry.
            if let OpenAIError::ApiError(api_error) = &error
                && let Some(retry_after) = openai_api_error_retry_after(api_error)
            {
                self.openai_rate_limiter.apply_retry_after(
                    &request_meta.model,
                    request_meta.tokens_per_minute,
                    retry_after,
                );
            }
            return Err(TransportError::from_openai(error));
        }

        Ok(response)
    }

    fn request_headers(&self) -> anyhow::Result<HeaderMap> {
        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
        if !self.header_overrides.contains("authorization") {
            let mut auth_value =
                HeaderValue::from_str(&format!("Bearer {}", self.bearer_token.expose_secret()))
                    .context("failed to encode Authorization header")?;
            auth_value.set_sensitive(true);
            headers.insert(AUTHORIZATION, auth_value);
        }
        self.header_overrides.apply_to_map(&mut headers);
        Ok(headers)
    }

    async fn rate_limit_permit(
        &self,
        request_meta: &ResponsesTransportRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<Option<OpenAiRateLimitPermit>> {
        match request_meta.rate_limit_strategy {
            Some(ResponsesRateLimitStrategy::OpenAiHeaders) => Ok(Some(
                self.openai_rate_limiter
                    .acquire(
                        &request_meta.model,
                        request_meta.reservation,
                        request_meta.tokens_per_minute,
                        cancel,
                    )
                    .await?,
            )),
            None => Ok(None),
        }
    }
}

/// Preserve the transport's retryability classification in the returned
/// `anyhow` error so callers (e.g. `ResilientProvider::compact`) can recover
/// the typed [`ProviderError`] by downcast instead of re-classifying text.
fn transport_error_to_anyhow(error: TransportError) -> anyhow::Error {
    anyhow::Error::new(provider_error_from_transport(error))
}

/// ChatGPT-issued OAuth tokens are not accepted by OpenAI's public Platform
/// API, so OAuth mode intentionally ignores the configured `base_url` for the
/// endpoints the ChatGPT Codex backend serves. That backend exposes each
/// endpoint at its own path — dedicated compaction lives at
/// `/responses/compact`, not `/responses` — so the mapping must preserve the
/// suffix rather than collapsing every Responses-shaped path onto one URL.
/// Chat Completions-shaped payloads are the exception: the backend accepts
/// them at the plain `/responses` endpoint. This is private ChatGPT routing,
/// not public OpenAI Platform API behavior.
fn provider_url(base_url: &str, path: &str, endpoint_mode: ResponsesEndpointMode) -> String {
    match endpoint_mode {
        ResponsesEndpointMode::PublicApi => join_url(base_url, path),
        ResponsesEndpointMode::ChatGptCodexOAuth => match path {
            RESPONSES_PATH | CHAT_COMPLETIONS_PATH => {
                join_url(CHATGPT_CODEX_BASE_URL, CHATGPT_CODEX_RESPONSES_PATH)
            }
            RESPONSES_COMPACT_PATH => {
                join_url(CHATGPT_CODEX_BASE_URL, CHATGPT_CODEX_RESPONSES_COMPACT_PATH)
            }
            _ => join_url(base_url, path),
        },
    }
}

#[derive(Debug, Clone)]
struct OpenAiStreamRateLimitObserver {
    limiter: OpenAiRateLimiter,
    model: String,
    /// Plumbed through so a mid-stream rate-limit signal can re-reserve the
    /// permit window with the correct TPM ceiling (H21). Without this, a
    /// 429 observed *during* an SSE stream would call `apply_retry_after`
    /// with `None`, dropping the model's TPM context.
    tokens_per_minute: Option<u64>,
}

impl OpenAiStreamRateLimitObserver {
    fn record_api_error(&self, error: &ApiError) {
        if let Some(retry_after) = openai_api_error_retry_after(error) {
            self.limiter
                .apply_retry_after(&self.model, self.tokens_per_minute, retry_after);
        }
    }
}

fn stream_response(
    response: Response,
    rate_limits: OpenAiStreamRateLimitObserver,
    cancel: CancellationToken,
) -> ResponsesFrameStream {
    let stream = response.bytes_stream().eventsource();
    let (tx, rx) = mpsc::unbounded_channel();

    tokio::spawn(
        async move {
            let mut stream = Box::pin(stream);
            loop {
                // Bias cancellation over the byte stream so a dropped consumer
                // (which fires `CancelOnDrop` upstream) takes precedence over an
                // already-buffered SSE chunk. Without `biased`, a noisy stream
                // could starve the cancel arm and leak the spawned task.
                select! {
                    biased;
                    _ = cancel.cancelled() => break,
                    event = stream.next() => match event {
                        None => break,
                        Some(Err(error)) => {
                            if tx
                                .send(Err(OpenAIError::StreamError(Box::new(
                                    StreamError::EventStream(error.to_string()),
                                ))))
                                .is_err()
                            {
                                break;
                            }
                        }
                        Some(Ok(event)) => {
                            if event.data == "[DONE]" {
                                break;
                            }

                            match decode_stream_event(&event.data, &rate_limits) {
                                Ok(Some(event)) => {
                                    if tx.send(Ok(event)).is_err() {
                                        break;
                                    }
                                }
                                Ok(None) => {} // non-standard event already handled (e.g. keepalive)
                                Err(err) => {
                                    if tx.send(Err(err)).is_err() {
                                        break;
                                    }
                                }
                            }
                        }
                    },
                }
            }
        }
        // Runs inside the caller's `provider_request` span.
        .in_current_span(),
    );

    Box::pin(UnboundedReceiverStream::new(rx))
}

fn decode_stream_event(
    data: &str,
    rate_limits: &OpenAiStreamRateLimitObserver,
) -> Result<Option<ResponsesFrame>, OpenAIError> {
    if let Some(api_error) = parse_openai_stream_error(data) {
        rate_limits.record_api_error(&api_error);
        return Err(OpenAIError::ApiError(api_error));
    }

    let mut raw = serde_json::from_str::<Value>(data)
        .map_err(|error| OpenAIError::JSONDeserialize(error, data.to_owned()))?;

    if let Some(event) = NonStandardStreamEvent::parse(&raw) {
        return Ok(match event {
            NonStandardStreamEvent::Keepalive { sequence_number } => {
                info!(sequence_number, "received keepalive from responses stream");
                None
            }
            NonStandardStreamEvent::Metadata { metadata } => metadata.map(ResponsesFrame::Metadata),
        });
    }

    patch_missing_output_tokens_details(&mut raw);

    match serde_json::from_value::<ResponseStreamEvent>(raw) {
        Ok(event) => Ok(Some(ResponsesFrame::Event(event))),
        // The upstream ships new `response.*` event types faster than the SDK
        // models them, and every unmodelled type fails to deserialize here.
        // Dropping the frame costs at most one event; propagating the error
        // costs the whole turn, including text already streamed to the user.
        // This mirrors the reference Codex CLI, which skips SSE frames it
        // cannot parse.
        Err(error) => {
            warn!(%error, event = %data, "skipping unrecognized responses stream event");
            Ok(None)
        }
    }
}

// Some upstreams (e.g. OpenRouter proxying Fireworks) omit
// `output_tokens_details` from the responses-API `usage` block even though
// `async-openai` models it as required. Defaulting `reasoning_tokens` to 0 is
// accurate for providers that don't track reasoning and preserves the field
// verbatim when it is present.
fn patch_missing_output_tokens_details(value: &mut Value) {
    let Some(usage) = value
        .pointer_mut("/response/usage")
        .and_then(Value::as_object_mut)
    else {
        return;
    };
    if !usage.contains_key("output_tokens_details") {
        usage.insert(
            "output_tokens_details".to_owned(),
            serde_json::json!({ "reasoning_tokens": 0 }),
        );
    }
}

fn decode_openai_error(status: StatusCode, body: &[u8]) -> OpenAIError {
    // 5xx without a parseable JSON body → stamp the synthetic code so the
    // shared `classify` routes it as Retryable without needing the original
    // HTTP status. This replaces ad-hoc substring tests on the message.
    if status.is_server_error() {
        let message = String::from_utf8_lossy(body).trim().to_owned();
        return OpenAIError::ApiError(ApiError {
            message,
            r#type: None,
            param: None,
            code: Some(SYNTHETIC_SERVER_ERROR_CODE.to_owned()),
        });
    }

    let mut api_error = parse_openai_http_error(body).unwrap_or_else(|| ApiError {
        message: String::from_utf8_lossy(body).trim().to_owned(),
        r#type: None,
        param: None,
        code: None,
    });
    augment_unauthorized_message(status, &mut api_error);
    OpenAIError::ApiError(api_error)
}

/// OpenRouter rejects bearer tokens whose format it does not recognize
/// (e.g. a Fireworks key sent to the default `https://openrouter.ai/api`
/// base URL) with the misleading body `"Missing Authentication header"` —
/// even though the request did carry an `Authorization` header. The
/// transport always populates that header from the configured bearer
/// credential, so a 401 with this exact phrase is unambiguous: the supplied
/// credential has the wrong format for the endpoint we just talked to. Rewrite
/// the message to say so instead of letting users chase a phantom
/// missing-header bug.
fn augment_unauthorized_message(status: StatusCode, error: &mut ApiError) {
    if status != StatusCode::UNAUTHORIZED {
        return;
    }
    if !error
        .message
        .eq_ignore_ascii_case("Missing Authentication header")
    {
        return;
    }
    error.message = "Missing Authentication header — the upstream rejected the supplied \
         bearer credential format despite the Authorization header being sent. Verify the \
         credential matches the configured provider (OpenRouter API keys begin with \
         `sk-or-v1-`); a credential from a different provider routed to OpenRouter will surface this exact \
         message."
        .to_owned();
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::json;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    use super::*;
    use crate::openai_rate_limit_policy::estimate_openai_request_cost;
    use crate::test_http::read_http_request;

    #[test]
    fn recognizes_only_missing_response_errors() {
        assert!(previous_response_not_found(
            br#"{"error":{"code":"previous_response_not_found"}}"#
        ));
        assert!(previous_response_not_found(
            br#"{"error":{"type":"previous_response_not_found"}}"#
        ));
        assert!(previous_response_not_found(
            br#"{"error":{"message":"previous_response_not_found"}}"#
        ));
        let evicted = json!({"error": {
            "type": "not_found_error",
            "code": null,
            "message": concat!("Response state not found for previous_response_id. ",
                              "It may have been deleted, evicted, or lost after restart."),
        }});
        assert!(previous_response_not_found(evicted.to_string().as_bytes()));
        assert!(!previous_response_not_found(
            br#"{"error":{"code":"model_not_found","message":"previous_response_not_found"}}"#
        ));
        assert!(!previous_response_not_found(
            br#"{"error":{"type":"not_found_error","message":"Not found"}}"#
        ));
        assert!(!previous_response_not_found(b"Not Found"));
        assert!(
            !provider_error_from_transport(TransportError::PreviousResponseNotFound).retryable()
        );
    }

    #[test]
    fn provider_url_resolves_public_api_paths_against_base_url() {
        let cases = [
            (
                "trim_trailing_slash",
                "https://api.openai.com/",
                RESPONSES_PATH,
                "https://api.openai.com/v1/responses",
            ),
            (
                "chat_completions",
                "https://proxy.example.com/api",
                CHAT_COMPLETIONS_PATH,
                "https://proxy.example.com/api/chat/completions",
            ),
        ];

        for (name, base_url, path, want) in cases {
            let got = provider_url(base_url, path, ResponsesEndpointMode::PublicApi);
            assert_eq!(got, want, "{name}");
        }
    }

    /// Each ChatGPT-served endpoint must keep its own path. Collapsing
    /// `/v1/responses/compact` onto `/responses` sent dedicated compaction
    /// bodies to the streaming turn endpoint, which rejects them with
    /// "Store must be set to false".
    #[test]
    fn provider_url_rewrites_chatgpt_codex_oauth_paths() {
        let cases = [
            (
                "responses",
                RESPONSES_PATH,
                "https://chatgpt.com/backend-api/codex/responses",
            ),
            (
                "responses_compact",
                RESPONSES_COMPACT_PATH,
                "https://chatgpt.com/backend-api/codex/responses/compact",
            ),
            (
                "chat_completions",
                CHAT_COMPLETIONS_PATH,
                "https://chatgpt.com/backend-api/codex/responses",
            ),
        ];

        for (name, path, want) in cases {
            let got = provider_url(
                "https://api.openai.com",
                path,
                ResponsesEndpointMode::ChatGptCodexOAuth,
            );
            assert_eq!(got, want, "{name}");
        }
    }

    /// Responses-prefixed paths the ChatGPT backend does not serve must fall
    /// through to the configured base URL rather than being silently
    /// rewritten onto an unrelated endpoint.
    #[test]
    fn provider_url_leaves_unmapped_oauth_responses_children_on_base_url() {
        let got = provider_url(
            "https://api.openai.com",
            "/v1/responses/child/path",
            ResponsesEndpointMode::ChatGptCodexOAuth,
        );

        assert_eq!(got, "https://api.openai.com/v1/responses/child/path");
    }

    #[test]
    fn provider_url_leaves_non_responses_prefix_oauth_paths_on_base_url() {
        let cases = [
            (
                "responses_prefix_without_boundary",
                "/v1/responses-other",
                "https://api.openai.com/v1/responses-other",
            ),
            (
                "unrelated",
                "/v1/models",
                "https://api.openai.com/v1/models",
            ),
        ];

        for (name, path, want) in cases {
            let got = provider_url(
                "https://api.openai.com/",
                path,
                ResponsesEndpointMode::ChatGptCodexOAuth,
            );

            assert_eq!(got, want, "{name}");
        }
    }

    #[test]
    fn request_headers_use_configured_bearer_token_unless_overridden() {
        let cases = [
            (
                "default_bearer",
                Vec::<(String, String)>::new(),
                Some("Bearer oauth-access-token"),
            ),
            (
                "override_bearer",
                vec![(
                    "authorization".to_owned(),
                    "Bearer override-token".to_owned(),
                )],
                Some("Bearer override-token"),
            ),
        ];

        for (name, overrides, want) in cases {
            let transport = ResponsesTransport::try_new(
                "oauth-access-token",
                "https://api.openai.com",
                &overrides,
            )
            .expect("transport");
            let headers = transport.request_headers().expect("headers");
            let got = headers
                .get(AUTHORIZATION)
                .map(|value| value.to_str().expect("valid auth header"));

            assert_eq!(got, want, "{name}");
        }
    }

    #[tokio::test]
    async fn responses_stream_honors_openai_header_waits() {
        let request_times = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let base_url = spawn_sse_server(request_times.clone(), 2).await;
        let transport =
            ResponsesTransport::try_new("test-key", base_url, &[]).expect("responses transport");
        let request = json!({
            "model": "gpt-5",
            "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "hello" }] }],
            "stream": true,
        });
        let request_meta = ResponsesTransportRequest {
            provider_label: "openai",
            model: "gpt-5".to_owned(),
            reservation: estimate_openai_request_cost(request.to_string().len(), Some(32)),
            rate_limit_strategy: Some(ResponsesRateLimitStrategy::OpenAiHeaders),
            tokens_per_minute: None,
        };

        let mut first = transport
            .responses_stream(
                request.clone(),
                request_meta.clone(),
                CancellationToken::new(),
            )
            .await
            .expect("first stream");
        first.next().await.expect("first event").expect("ok event");

        let mut second = transport
            .responses_stream(request, request_meta, CancellationToken::new())
            .await
            .expect("second stream");
        second
            .next()
            .await
            .expect("second event")
            .expect("ok event");

        let request_times = request_times.lock().await.clone();
        assert_eq!(request_times.len(), 2);
        let gap = request_times[1].saturating_duration_since(request_times[0]);
        assert!(
            gap >= Duration::from_millis(100),
            "expected limiter to delay second request, saw gap {gap:?}"
        );
    }

    async fn spawn_sse_server(
        request_times: Arc<tokio::sync::Mutex<Vec<Instant>>>,
        expected_requests: usize,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            for _ in 0..expected_requests {
                let (mut socket, _) = listener.accept().await.expect("accept socket");
                read_http_request(&mut socket).await.expect("read request");
                request_times.lock().await.push(Instant::now());

                let event = json!({
                    "type": "response.created",
                    "sequence_number": 0,
                    "response": {
                        "id": "resp_test",
                        "created_at": 0,
                        "model": "gpt-5",
                        "object": "response",
                        "output": [],
                        "status": "in_progress"
                    }
                });
                let body = format!("data: {event}\n\ndata: [DONE]\n\n");
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nx-ratelimit-limit-requests: 1\r\nx-ratelimit-remaining-requests: 0\r\nx-ratelimit-reset-requests: 120ms\r\nx-ratelimit-limit-tokens: 1000\r\nx-ratelimit-remaining-tokens: 900\r\nx-ratelimit-reset-tokens: 120ms\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                socket
                    .write_all(response.as_bytes())
                    .await
                    .expect("write response");
            }
        });

        format!("http://{address}")
    }

    /// AC3.1 / AC3.2 leak test. With cancel-aware select biased over the SSE
    /// reader, cancelling the parent token mid-stream must close the channel
    /// promptly even when the upstream socket is still alive (no bytes flowing).
    #[tokio::test]
    async fn responses_stream_exits_when_token_is_cancelled_mid_stream() {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let address = listener.local_addr().expect("addr");
        let stall = Arc::new(tokio::sync::Notify::new());
        let stall_signal = stall.clone();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            // Drain the request so the client can transition to receiving.
            let _ = read_http_request(&mut socket).await;
            // Send headers + one event so the consumer can confirm the stream
            // is live, then hold the socket open without further data so the
            // SSE decoder is parked on `byte_stream.next()`.
            let event = json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_test",
                    "created_at": 0,
                    "model": "gpt-5",
                    "object": "response",
                    "output": [],
                    "status": "in_progress"
                }
            });
            let body = format!("data: {event}\n\n");
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: keep-alive\r\n\r\n{:x}\r\n{}\r\n",
                body.len(),
                body
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write headers");
            // Park until the test releases us.
            stall_signal.notified().await;
        });

        let transport = ResponsesTransport::try_new("test-key", format!("http://{address}"), &[])
            .expect("responses transport");
        let request = json!({
            "model": "gpt-5",
            "input": [{ "role": "user", "content": [{ "type": "input_text", "text": "hi" }] }],
            "stream": true,
        });
        let request_meta = ResponsesTransportRequest {
            provider_label: "openai",
            model: "gpt-5".to_owned(),
            reservation: estimate_openai_request_cost(request.to_string().len(), Some(32)),
            rate_limit_strategy: None,
            tokens_per_minute: None,
        };
        let cancel = CancellationToken::new();
        let mut stream = transport
            .responses_stream(request, request_meta, cancel.clone())
            .await
            .expect("stream");

        // Confirm the spawned task has produced its first event before we
        // exercise cancellation; otherwise we'd be testing the request-startup
        // cancel arm (covered separately) instead of the SSE decode loop.
        stream.next().await.expect("first event").expect("ok event");

        cancel.cancel();

        // The cancel-aware select biases on cancel; the channel should close
        // and surface as `None` in well under 50ms.
        let result = tokio::time::timeout(Duration::from_millis(50), stream.next()).await;
        assert!(
            matches!(result, Ok(None)),
            "stream did not exit promptly after cancel: {result:?}"
        );

        // Release the server task so the test cleanly tears down.
        stall.notify_one();
        let _ = server.await;
    }

    // AC2.3: Integration test verifying that send_json_request error branch
    // threads TPM into apply_retry_after when decoding a 429 error with a
    // retry-after hint in the JSON body.
    #[tokio::test]
    async fn responses_json_error_branch_passes_tpm_to_apply_retry_after() {
        // Spin up a listener that returns 429 with a JSON error body whose
        // message carries a "try again in 0.05s" Retry-After hint
        // (matches the same pattern asserted by openai.rs's
        // spawn_retrying_stream_server).
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            // Read & discard the request bytes.
            let _ = read_http_request(&mut socket).await;

            let body = serde_json::json!({
                "error": {
                    "type": "tokens",
                    "code": "rate_limit_exceeded",
                    "message": "Rate limit reached. Please try again in 0.05s.",
                    "param": null
                }
            })
            .to_string();
            let response = format!(
                "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body,
            );
            socket.write_all(response.as_bytes()).await.expect("write");
        });

        let transport = ResponsesTransport::try_new("test-key", format!("http://{address}"), &[])
            .expect("responses transport");

        // Build the request_meta explicitly (struct does not implement
        // Default — definition at responses_transport.rs:107-114).
        let request_meta = ResponsesTransportRequest {
            provider_label: "openai",
            model: "gpt-5".to_owned(),
            reservation: OpenAiReservation {
                requests: 1,
                tokens: 1,
            },
            rate_limit_strategy: Some(ResponsesRateLimitStrategy::OpenAiHeaders),
            tokens_per_minute: Some(500_000),
        };

        // Use the public(crate) `responses_json` entrypoint. It calls
        // `send_json_request` internally; on a non-2xx, the error branch
        // calls `apply_retry_after` with `request_meta.tokens_per_minute`.
        let result = transport
            .responses_json(
                serde_json::json!({"model": "gpt-5", "input": []}),
                request_meta,
                CancellationToken::new(),
            )
            .await;
        assert!(result.is_err(), "expected anyhow error from 429 response",);

        // The error-branch must have wired TPM into apply_retry_after.
        // Verify cooldown was set on the (scope, "gpt-5") entry.
        let cooldown = transport
            .openai_rate_limiter
            .cooldown_for_test("gpt-5", Some(500_000));
        assert!(
            cooldown.is_some(),
            "send_json_request error branch must thread TPM into apply_retry_after",
        );
    }

    #[tokio::test]
    async fn cancelled_rate_limit_wait_is_a_cancellation_not_a_fatal_error() {
        // No server: the request must end while waiting on the cooldown.
        let transport = ResponsesTransport::try_new("test-key", "http://127.0.0.1:9", &[])
            .expect("responses transport");
        transport.openai_rate_limiter.apply_retry_after(
            "gpt-5",
            Some(500_000),
            Duration::from_secs(60),
        );
        let request_meta = ResponsesTransportRequest {
            provider_label: "openai",
            model: "gpt-5".to_owned(),
            reservation: OpenAiReservation {
                requests: 1,
                tokens: 1,
            },
            rate_limit_strategy: Some(ResponsesRateLimitStrategy::OpenAiHeaders),
            tokens_per_minute: Some(500_000),
        };
        let cancel = CancellationToken::new();
        let trigger = cancel.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(20)).await;
            trigger.cancel();
        });

        let error = tokio::time::timeout(
            Duration::from_secs(5),
            transport.responses_json(json!({"model": "gpt-5", "input": []}), request_meta, cancel),
        )
        .await
        .expect("cancel must end the rate-limit wait")
        .expect_err("cancelled request must fail");

        assert!(
            error
                .downcast_ref::<ProviderError>()
                .is_some_and(ProviderError::is_cancelled),
            "{error:#}"
        );
    }

    /// Finding D at the transport: the rate-limit cooldown (120ms) outlasts
    /// the request timer (30ms), yet the attempt reaches the network (the
    /// refused connection is the observable) instead of timing out in the
    /// queue. Mutation killed: dropping `outside_request_timer` around
    /// `rate_limit_permit` in `send_json_request` (the timer then fires).
    #[tokio::test]
    async fn rate_limit_wait_is_not_charged_to_the_request_timer() {
        let transport = ResponsesTransport::try_new("test-key", "http://127.0.0.1:9", &[])
            .expect("responses transport");
        transport.openai_rate_limiter.apply_retry_after(
            "gpt-5",
            Some(500_000),
            Duration::from_millis(120),
        );
        let request_meta = ResponsesTransportRequest {
            provider_label: "openai",
            model: "gpt-5".to_owned(),
            reservation: OpenAiReservation {
                requests: 1,
                tokens: 1,
            },
            rate_limit_strategy: Some(ResponsesRateLimitStrategy::OpenAiHeaders),
            tokens_per_minute: Some(500_000),
        };

        let outcome = crate::resilience::request_timer(
            Duration::from_millis(30),
            transport.responses_json(
                json!({"model": "gpt-5", "input": []}),
                request_meta,
                CancellationToken::new(),
            ),
        )
        .await
        .expect("admission wait must not run on the request clock");

        let error = outcome.expect_err("nothing listens on port 9");
        assert!(
            !error
                .downcast_ref::<ProviderError>()
                .is_some_and(ProviderError::is_cancelled),
            "{error:#}"
        );
    }

    /// AC2.2: Observer-side TPM-passthrough unit test. Constructs an
    /// `OpenAiStreamRateLimitObserver` directly with `Some(500_000)` TPM,
    /// calls `record_api_error` with a rate-limit ApiError, and asserts:
    /// 1. Cooldown was set (proving apply_retry_after was called)
    /// 2. The token window was seeded with the observer's TPM, not None
    ///
    /// This pins the observer-side wiring: if a future refactor swapped
    /// `self.tokens_per_minute` for `None` in `record_api_error`, the
    /// token_window_limit assertion would fail.
    #[test]
    fn observer_record_api_error_threads_tpm_to_apply_retry_after() {
        // Construct a limiter directly.
        let limiter =
            OpenAiRateLimiter::new(&SecretString::from("test-key"), "https://api.openai.com");

        // Construct an observer with explicit Some(500_000) TPM.
        let observer = OpenAiStreamRateLimitObserver {
            limiter: limiter.clone(),
            model: "gpt-5".to_owned(),
            tokens_per_minute: Some(500_000),
        };

        // Construct a rate-limit ApiError carrying a retry-after hint.
        let api_error = ApiError {
            message: "Rate limit reached. Please try again in 0.05s.".to_owned(),
            r#type: Some("tokens".to_owned()),
            param: None,
            code: Some("rate_limit_exceeded".to_owned()),
        };

        // Call record_api_error, which should thread tokens_per_minute to
        // apply_retry_after.
        observer.record_api_error(&api_error);

        // Assert cooldown was set (proves apply_retry_after was called).
        assert!(
            limiter.cooldown_for_test("gpt-5", Some(500_000)).is_some(),
            "observer must call apply_retry_after",
        );

        // Assert the token window was seeded with the OBSERVER's TPM,
        // not None. This pins that the observer threaded Some(500_000).
        assert_eq!(
            limiter.token_window_limit_for_test("gpt-5", Some(500_000)),
            Some(500_000),
            "observer must thread Some(500_000) TPM, not None",
        );
    }

    fn observer() -> OpenAiStreamRateLimitObserver {
        OpenAiStreamRateLimitObserver {
            limiter: OpenAiRateLimiter::new(
                &SecretString::from("test-key"),
                "https://api.openai.com",
            ),
            model: "gpt-5".to_owned(),
            tokens_per_minute: None,
        }
    }

    #[test]
    fn decode_stream_event_fills_missing_output_tokens_details() {
        // OpenRouter/Fireworks-style event: `output_tokens_details` absent.
        let data = json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_1",
                "created_at": 0,
                "model": "qwen3p6-plus",
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "input_tokens_details": { "cached_tokens": 0 }
                }
            }
        })
        .to_string();

        let decoded = decode_stream_event(&data, &observer())
            .expect("decode succeeds")
            .expect("event present");
        match decoded {
            ResponsesFrame::Event(ResponseStreamEvent::ResponseCompleted(event)) => {
                let usage = event.response.usage.expect("usage parsed");
                assert_eq!(usage.output_tokens_details.reasoning_tokens, 0);
            }
            other => panic!("expected ResponseCompleted, got {other:?}"),
        }
    }

    #[test]
    fn decode_stream_event_preserves_present_output_tokens_details() {
        // Standard OpenAI event: field present and non-zero.
        let data = json!({
            "type": "response.completed",
            "sequence_number": 1,
            "response": {
                "id": "resp_1",
                "created_at": 0,
                "model": "gpt-5",
                "object": "response",
                "output": [],
                "status": "completed",
                "usage": {
                    "input_tokens": 10,
                    "output_tokens": 5,
                    "total_tokens": 15,
                    "input_tokens_details": { "cached_tokens": 0 },
                    "output_tokens_details": { "reasoning_tokens": 3 }
                }
            }
        })
        .to_string();

        let decoded = decode_stream_event(&data, &observer())
            .expect("decode succeeds")
            .expect("event present");
        match decoded {
            ResponsesFrame::Event(ResponseStreamEvent::ResponseCompleted(event)) => {
                let usage = event.response.usage.expect("usage parsed");
                assert_eq!(usage.output_tokens_details.reasoning_tokens, 3);
            }
            other => panic!("expected ResponseCompleted, got {other:?}"),
        }
    }

    /// The ChatGPT/Codex backend interleaves `response.metadata` frames
    /// carrying moderation scores. `async-openai` does not model the type, so
    /// this used to abort the turn; it must now surface as a metadata frame
    /// with the payload intact.
    #[test]
    fn decode_stream_event_forwards_response_metadata() {
        let data = json!({
            "type": "response.metadata",
            "response_id": "resp_08a0",
            "sequence_number": 26,
            "metadata": {
                "openai_chatgpt_moderation_metadata": {
                    "prompt": { "omnimod": { "outputs": [{ "is_blocked": false }] } }
                }
            }
        })
        .to_string();

        let decoded = decode_stream_event(&data, &observer())
            .expect("decode succeeds")
            .expect("frame present");
        match decoded {
            ResponsesFrame::Metadata(metadata) => {
                assert_eq!(
                    metadata.pointer(
                        "/openai_chatgpt_moderation_metadata/prompt/omnimod/outputs/0/is_blocked"
                    ),
                    Some(&Value::Bool(false)),
                    "metadata payload forwarded verbatim"
                );
                assert!(
                    metadata.get("sequence_number").is_none(),
                    "only the metadata object is forwarded, not the envelope"
                );
            }
            other => panic!("expected Metadata frame, got {other:?}"),
        }
    }

    /// A `response.metadata` frame with nothing to forward is dropped rather
    /// than surfaced as an empty payload.
    #[test]
    fn decode_stream_event_drops_response_metadata_without_payload() {
        let data = json!({
            "type": "response.metadata",
            "sequence_number": 26
        })
        .to_string();

        assert!(
            decode_stream_event(&data, &observer())
                .expect("decode succeeds")
                .is_none()
        );
    }

    /// Any `response.*` type the SDK has not modelled yet must be skipped, not
    /// propagated as a stream error that kills the turn.
    #[test]
    fn decode_stream_event_skips_unmodelled_event_type() {
        let data = json!({
            "type": "response.some_future_event",
            "sequence_number": 7,
            "payload": { "anything": true }
        })
        .to_string();

        assert!(
            decode_stream_event(&data, &observer())
                .expect("decode succeeds")
                .is_none()
        );
    }

    /// Skipping applies to unparseable frames, not to unparseable *bytes* — a
    /// non-JSON SSE payload still fails loudly.
    #[test]
    fn decode_stream_event_rejects_non_json_payload() {
        let error = decode_stream_event("not json at all", &observer())
            .expect_err("decode fails on malformed json");
        assert!(
            matches!(error, OpenAIError::JSONDeserialize(..)),
            "expected JSONDeserialize, got {error:?}"
        );
    }

    /// OpenRouter returns `{"error":{"message":"Missing Authentication header","code":401}}`
    /// for HTTP 401 when the supplied bearer token has a format it does not
    /// recognize (e.g. a Fireworks key sent to the default OpenRouter base
    /// URL). The transport always populates the Authorization header from the
    /// resolved bearer credential, so the upstream's phrasing is misleading.
    /// Verify the decoded ApiError carries the augmented hint instead of the
    /// literal upstream message.
    #[test]
    fn decode_openai_error_rewrites_openrouter_missing_auth_header() {
        let body = json!({
            "error": {
                "message": "Missing Authentication header",
                "code": 401
            }
        })
        .to_string();
        let error = decode_openai_error(StatusCode::UNAUTHORIZED, body.as_bytes());
        match error {
            OpenAIError::ApiError(api_error) => {
                assert!(
                    api_error
                        .message
                        .starts_with("Missing Authentication header — the upstream rejected"),
                    "expected augmented hint, saw: {}",
                    api_error.message
                );
                assert!(
                    api_error.message.contains("sk-or-v1-"),
                    "expected key-format hint, saw: {}",
                    api_error.message
                );
            }
            other => panic!("expected ApiError, got {other:?}"),
        }
    }

    /// 401s with messages we don't have a hint for must pass through
    /// untouched — the augmentation only fires for the OpenRouter-specific
    /// "Missing Authentication header" phrase.
    #[test]
    fn decode_openai_error_leaves_other_unauthorized_messages_untouched() {
        let body = json!({
            "error": {
                "message": "Invalid API key",
                "code": 401
            }
        })
        .to_string();
        let error = decode_openai_error(StatusCode::UNAUTHORIZED, body.as_bytes());
        match error {
            OpenAIError::ApiError(api_error) => assert_eq!(api_error.message, "Invalid API key"),
            other => panic!("expected ApiError, got {other:?}"),
        }
    }

    /// The augmentation must not fire for non-401 statuses — only the exact
    /// upstream signature warrants the hint.
    #[test]
    fn decode_openai_error_leaves_non_401_missing_auth_untouched() {
        let body = json!({
            "error": {
                "message": "Missing Authentication header",
                "code": 400
            }
        })
        .to_string();
        let error = decode_openai_error(StatusCode::BAD_REQUEST, body.as_bytes());
        match error {
            OpenAIError::ApiError(api_error) => {
                assert_eq!(api_error.message, "Missing Authentication header")
            }
            other => panic!("expected ApiError, got {other:?}"),
        }
    }
}
