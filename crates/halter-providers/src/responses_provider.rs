// pattern: Imperative Shell

use futures::{
    StreamExt,
    stream::{self, BoxStream},
};
use halter_protocol::{
    ApiKind, OpenRouterRouting, ProviderCapabilities, ProviderCompactionRequest,
    ProviderCompactionResponse, ProviderCompactionStrategy, ProviderError, ProviderErrorKind,
    ProviderRequest, StreamEvent,
};
use serde_json::{Map, Value};
use tokio_util::sync::CancellationToken;
use tracing::{debug, error, info};

use crate::Provider;
use crate::openai_codec::{self, ResponsesInstructionMode, ResponsesRequestOptions};
use crate::openai_error::api_error_refusal;
use crate::openai_rate_limit_policy::estimate_openai_request_cost;
use crate::resilience::ResiliencePolicy;
use crate::responses_transport::{
    ResponsesEndpointMode, ResponsesFrame, ResponsesRateLimitStrategy, ResponsesTransport,
    ResponsesTransportRequest, TransportError, provider_error_from_openai,
    provider_error_from_transport,
};
use crate::secret::SecretString;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompactStrategy {
    DedicatedEndpoint,
    InlineResponses,
}

/// Embedder-tunable request options for the Responses-backed providers,
/// [`OpenAiProvider`](crate::OpenAiProvider) and
/// [`OpenRouterProvider`](crate::OpenRouterProvider).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResponsesOptions {
    /// Sent as `strict` on every function tool; `false` by default. The
    /// field is always present on the wire because the Responses API treats
    /// an omitted `strict` as `true`.
    ///
    /// `true` makes the upstream enforce each tool's `parameters` schema,
    /// and the upstream only accepts schemas built for that: every object
    /// lists all of its properties in `required` (optional ones become
    /// nullable) and sets `"additionalProperties": false`. Halter sends the
    /// schemas unchanged; one that does not qualify fails the request with
    /// the upstream's invalid-request error, which is not retried. Turn it on
    /// only when every tool the provider serves has such a schema. Halter's
    /// built-in tools have optional properties and do not.
    pub strict_tools: bool,
    /// Requests `include: ["reasoning.encrypted_content"]` whenever the model
    /// has a reasoning effort; `true` by default. On a stateless request
    /// (`store: false`) the encrypted content is what lets a replayed
    /// reasoning item carry the model's reasoning into the next request.
    /// OpenRouter replays the reasoning items the upstream returns either
    /// way, with whatever the upstream put in them. OpenAI with
    /// `store: false` replays only items that carry encrypted content, so
    /// turning this off there drops reasoning from later requests.
    pub include_encrypted_reasoning: bool,
}

impl Default for ResponsesOptions {
    fn default() -> Self {
        Self {
            strict_tools: false,
            include_encrypted_reasoning: true,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResponsesProviderRequestConfig {
    pub store: Option<bool>,
    pub include_prompt_cache_key: bool,
    pub include_encrypted_reasoning: bool,
    pub strict_tools: bool,
    pub reasoning_summary: Option<&'static str>,
    pub instruction_mode: ResponsesInstructionMode,
}

#[derive(Debug, Clone)]
pub(crate) struct ResponsesProviderConfig {
    pub label: &'static str,
    pub capabilities: ProviderCapabilities,
    pub request: ResponsesProviderRequestConfig,
    pub compact_strategy: Option<CompactStrategy>,
    pub rate_limit_strategy: Option<ResponsesRateLimitStrategy>,
    /// Resilience policy used by the outer provider decorator and the raw
    /// transport's HTTP client.
    pub resilience_policy: ResiliencePolicy,
    /// OpenRouter upstream routing preference sent as the `provider` object of
    /// every stream and compaction request. `None` for provider families that
    /// have no such concept.
    pub routing: Option<OpenRouterRouting>,
}

#[derive(Debug, Clone)]
pub(crate) struct ResponsesProvider {
    config: ResponsesProviderConfig,
    /// Effective capabilities, precomputed once so `capabilities()` does not
    /// rebuild the compaction fields on every call.
    capabilities: ProviderCapabilities,
    transport: ResponsesTransport,
    extra_body: Map<String, Value>,
    temperature: Option<f32>,
}

impl ResponsesProvider {
    pub(crate) fn try_new(
        config: ResponsesProviderConfig,
        bearer_token: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
    ) -> anyhow::Result<Self> {
        Self::try_new_with_endpoint_mode(
            config,
            bearer_token,
            base_url,
            header_overrides,
            temperature,
            ResponsesEndpointMode::PublicApi,
        )
    }

    pub(crate) fn try_new_with_endpoint_mode(
        config: ResponsesProviderConfig,
        bearer_token: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
        endpoint_mode: ResponsesEndpointMode,
    ) -> anyhow::Result<Self> {
        let timeouts = config.resilience_policy.timeouts;
        Ok(Self {
            transport: ResponsesTransport::try_new_with_endpoint_mode(
                bearer_token,
                base_url,
                header_overrides,
                endpoint_mode,
                timeouts,
            )?,
            extra_body: Map::new(),
            capabilities: effective_capabilities(&config),
            config,
            temperature,
        })
    }

    pub(crate) fn set_extra_body(&mut self, fields: Map<String, Value>) -> anyhow::Result<()> {
        // Protect the request contract even when a particular turn omits
        // a field (e.g. no tools or no previous response on the first turn).
        for name in [
            "model",
            "input",
            "instructions",
            "messages",
            "stream",
            "background",
            "tools",
            "tool_choice",
            "n",
            "max_tokens",
            "max_completion_tokens",
            "max_output_tokens",
            "reasoning",
            "include",
            "store",
            "previous_response_id",
            "conversation",
            "context_management",
            "truncation",
            "prompt_cache_key",
            "provider",
        ] {
            anyhow::ensure!(
                !fields.contains_key(name),
                "reserved Responses field: {name}"
            );
        }
        anyhow::ensure!(
            self.temperature.is_none() || !fields.contains_key("temperature"),
            "reserved Responses field: temperature"
        );
        self.extra_body = fields;
        Ok(())
    }

    async fn stream_inner(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        // Deterministic setup failures (wrong api kind, unencodable request)
        // surface as a single Fatal in-stream error so the resilience layer
        // short-circuits instead of burning its retry budget on a request
        // that fails identically every attempt.
        if let Err(error) = validate_responses_request(self.config.label, &request) {
            return Ok(fatal_setup_stream(error));
        }
        info!(
            provider = self.config.label,
            session_id = %request.session_id,
            turn_id = %request.turn_id,
            model = %request.model.model,
            message_count = request.messages.len(),
            tool_count = request.tools.len(),
            "starting responses request"
        );

        let mut request_body = match openai_codec::encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: true,
                store: self.config.request.store,
                prompt_cache_key: self
                    .config
                    .request
                    .include_prompt_cache_key
                    .then_some(request.prompt.prefix_cache_key.as_str()),
                include_encrypted_reasoning: self.config.request.include_encrypted_reasoning,
                strict_tools: self.config.request.strict_tools,
                reasoning_summary: self.config.request.reasoning_summary,
                instruction_mode: self.config.request.instruction_mode,
                temperature: self.temperature,
                routing: self.config.routing.as_ref(),
            },
        ) {
            Ok(request_body) => request_body,
            Err(error) => return Ok(fatal_setup_stream(error)),
        };
        if !self.extra_body.is_empty() {
            let Some(body) = request_body.as_object_mut() else {
                return Ok(fatal_setup_stream(anyhow::anyhow!(
                    "expected a Responses object"
                )));
            };
            for (name, value) in &self.extra_body {
                if body.contains_key(name) {
                    return Ok(fatal_setup_stream(anyhow::anyhow!(
                        "reserved Responses field: {name}"
                    )));
                }
                body.insert(name.clone(), value.clone());
            }
        }
        let request_bytes = request_body.to_string().len();
        debug!(
            provider = self.config.label,
            request_bytes, "encoded responses request"
        );
        let request_meta = ResponsesTransportRequest {
            provider_label: self.config.label,
            model: request.model.model.clone(),
            reservation: estimate_openai_request_cost(
                request_bytes,
                request.model.max_output_tokens,
            ),
            rate_limit_strategy: self.config.rate_limit_strategy,
            tokens_per_minute: request.model.tokens_per_minute,
        };
        let track_response_id = self.config.request.store != Some(false);
        let mut decoder = openai_codec::ResponsesStreamDecoder::new(&request, track_response_id);
        // A policy block can arrive as an HTTP error or an in-stream error
        // frame; either way it ends the message as a refusal, not a failure.
        let response_stream = match self
            .transport
            .responses_stream(request_body, request_meta, cancel)
            .await
        {
            Ok(stream) => stream,
            Err(error) => {
                let refusal = match &error {
                    TransportError::Fatal { source } | TransportError::Retryable { source, .. } => {
                        api_error_refusal(source)
                    }
                    TransportError::Cancelled => None,
                };
                return Ok(match refusal {
                    Some(refusal) => {
                        stream::iter(decoder.refuse(refusal).into_iter().map(Ok)).boxed()
                    }
                    None => stream::iter([Err(provider_error_from_transport(error))]).boxed(),
                });
            }
        };
        let provider_label = self.config.label;
        Ok(response_stream
            .flat_map(move |item| {
                let events = match item {
                    Ok(ResponsesFrame::Metadata(metadata)) => {
                        vec![Ok(StreamEvent::ProviderMetadata {
                            metadata: metadata.to_string(),
                        })]
                    }
                    Ok(ResponsesFrame::Event(event)) => match decoder.decode(event) {
                        Ok(events) => events.into_iter().map(Ok).collect::<Vec<_>>(),
                        Err(error) => {
                            error!(
                                provider = provider_label,
                                error = %error,
                                "failed to decode responses stream"
                            );
                            vec![Err(ProviderError::with_kind(
                                error.to_string(),
                                ProviderErrorKind::Fatal,
                            ))]
                        }
                    },
                    Err(error) => match api_error_refusal(&error) {
                        Some(refusal) => decoder.refuse(refusal).into_iter().map(Ok).collect(),
                        None => vec![Err(provider_error_from_openai(error))],
                    },
                };
                stream::iter(events)
            })
            .boxed())
    }

    async fn compact_inner(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        validate_responses_compaction_request(self.config.label, &self.config, &request)?;
        info!(
            provider = self.config.label,
            session_id = %request.session_id,
            model = %request.model.model,
            compacted_prefix_items = request.compacted_prefix.len(),
            message_count = request.messages.len(),
            "starting responses compaction request"
        );

        match self.config.compact_strategy {
            Some(CompactStrategy::DedicatedEndpoint) => {
                self.compact_via_endpoint(&request, cancel).await
            }
            Some(CompactStrategy::InlineResponses) => {
                self.compact_via_responses(&request, cancel).await
            }
            None => anyhow::bail!(
                "failed to compact session: {} provider does not support compaction",
                self.config.label
            ),
        }
    }
}

impl ResponsesProvider {
    async fn compact_via_endpoint(
        &self,
        request: &ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        let request_body = openai_codec::encode_responses_compact_request(request)?;
        let request_bytes = request_body.to_string().len();
        let response = self
            .transport
            .responses_compact(
                request_body,
                self.compaction_transport_request(request, request_bytes),
                cancel,
            )
            .await?;
        openai_codec::decode_responses_compact_response(&response)
    }

    async fn compact_via_responses(
        &self,
        request: &ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        let request_body =
            openai_codec::encode_openrouter_compact_request(request, self.config.routing.as_ref())?;
        let request_bytes = request_body.to_string().len();
        let response = self
            .transport
            .responses_json(
                request_body,
                self.compaction_transport_request(request, request_bytes),
                cancel,
            )
            .await?;
        openai_codec::decode_openrouter_compact_response(&response)
    }

    fn compaction_transport_request(
        &self,
        request: &ProviderCompactionRequest,
        request_bytes: usize,
    ) -> ResponsesTransportRequest {
        ResponsesTransportRequest {
            provider_label: self.config.label,
            model: request.model.model.clone(),
            reservation: estimate_openai_request_cost(
                request_bytes,
                request.model.max_output_tokens,
            ),
            rate_limit_strategy: self.config.rate_limit_strategy,
            tokens_per_minute: request.model.tokens_per_minute,
        }
    }
}

#[async_trait::async_trait]
impl Provider for ResponsesProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        self.capabilities.clone()
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        self.stream_inner(request, cancel).await
    }

    async fn compact(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        self.compact_inner(request, cancel).await
    }
}

fn effective_capabilities(config: &ResponsesProviderConfig) -> ProviderCapabilities {
    let mut capabilities = config.capabilities.clone();
    capabilities.supports_compaction = config.compact_strategy.is_some();
    capabilities.compaction_strategy = config.compact_strategy.map(|strategy| match strategy {
        CompactStrategy::DedicatedEndpoint => ProviderCompactionStrategy::Dedicated,
        CompactStrategy::InlineResponses => ProviderCompactionStrategy::Inline,
    });
    capabilities
}

/// A stream whose only item is a `Fatal` provider error, used for
/// deterministic request-setup failures.
fn fatal_setup_stream(
    error: anyhow::Error,
) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
    stream::iter([Err(ProviderError::with_kind(
        format!("{error:#}"),
        ProviderErrorKind::Fatal,
    ))])
    .boxed()
}

fn validate_responses_request(label: &str, request: &ProviderRequest) -> anyhow::Result<()> {
    if request.model.api_kind != ApiKind::OpenAiResponses {
        anyhow::bail!(
            "failed to execute provider request: {label} provider requires openai_responses api kind"
        );
    }

    Ok(())
}

fn validate_responses_compaction_request(
    label: &str,
    config: &ResponsesProviderConfig,
    request: &ProviderCompactionRequest,
) -> anyhow::Result<()> {
    if request.model.api_kind != ApiKind::OpenAiResponses {
        anyhow::bail!(
            "failed to compact session: {label} provider requires openai_responses api kind"
        );
    }
    if config.compact_strategy.is_none() {
        anyhow::bail!("failed to compact session: {label} provider does not support compaction");
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use futures::StreamExt;
    use halter_protocol::{
        AssembledPrompt, ModelId, ModelRole, ProviderKind, ProviderName, Refusal, ResolvedModel,
        SessionId, StopReason, TurnId,
    };
    use serde_json::json;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    use super::*;
    use crate::openai_error::classify;
    use crate::test_http::read_http_request;
    use crate::{ResilientProvider, RetryPolicy};

    fn sample_config(label: &'static str, policy: ResiliencePolicy) -> ResponsesProviderConfig {
        ResponsesProviderConfig {
            label,
            capabilities: ProviderCapabilities::default(),
            request: ResponsesProviderRequestConfig {
                store: Some(false),
                include_prompt_cache_key: false,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
            },
            compact_strategy: None,
            rate_limit_strategy: None,
            resilience_policy: policy,
            routing: None,
        }
    }

    /// Deterministic setup failures must surface as a single in-stream
    /// `Fatal` error, not a stream-construction `Err` that the resilience
    /// layer would previously retry as `Transient` (H4).
    #[tokio::test]
    async fn responses_provider_surfaces_wrong_api_kind_as_fatal_stream_error() {
        let provider = ResponsesProvider::try_new(
            sample_config("responses-test", ResiliencePolicy::default()),
            "test-key",
            "http://127.0.0.1:1",
            &[],
            None,
        )
        .expect("responses provider");
        let mut request = sample_responses_request();
        request.model.api_kind = ApiKind::OpenAiChat;

        let mut stream = provider
            .stream(request, CancellationToken::new())
            .await
            .expect("setup failures must be in-stream errors");
        let error = stream
            .next()
            .await
            .expect("one item")
            .expect_err("item should be the setup error");

        assert_eq!(error.kind, ProviderErrorKind::Fatal);
        assert!(error.message.contains("openai_responses api kind"));
        assert!(stream.next().await.is_none());
    }

    /// The old bad behavior: a validation failure burned the full retry
    /// budget as `Transient`. Now the resilience wrapper must observe the
    /// `Fatal` classification and stop after one attempt.
    #[tokio::test]
    async fn resilient_wrapper_does_not_retry_setup_validation_failures() {
        let policy = ResiliencePolicy {
            request_retry: RetryPolicy {
                max_attempts: 5,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(1),
                deadline: Duration::from_secs(5),
                jitter_pct: 0,
            },
            ..ResiliencePolicy::default()
        };
        let provider = ResilientProvider::new(
            "responses-test",
            ResponsesProvider::try_new(
                sample_config("responses-test", policy),
                "test-key",
                "http://127.0.0.1:1",
                &[],
                None,
            )
            .expect("responses provider"),
            policy,
        );
        let mut request = sample_responses_request();
        request.model.api_kind = ApiKind::OpenAiChat;

        let started = std::time::Instant::now();
        let mut stream = provider
            .stream(request, CancellationToken::new())
            .await
            .expect("provider stream");
        let mut items = Vec::new();
        while let Some(item) = stream.next().await {
            items.push(item);
        }

        assert_eq!(items.len(), 1, "fatal setup error must not be retried");
        let error = items[0].as_ref().expect_err("setup error");
        assert_eq!(error.kind, ProviderErrorKind::Fatal);
        assert!(
            started.elapsed() < Duration::from_secs(1),
            "must short-circuit without a retry budget"
        );
    }

    #[tokio::test]
    async fn responses_provider_without_compaction_strategy_rejects_compaction() {
        let provider = ResponsesProvider::try_new(
            ResponsesProviderConfig {
                label: "responses-test",
                capabilities: ProviderCapabilities {
                    supports_compaction: true,
                    ..ProviderCapabilities::default()
                },
                request: ResponsesProviderRequestConfig {
                    store: None,
                    include_prompt_cache_key: false,
                    include_encrypted_reasoning: false,
                    strict_tools: false,
                    reasoning_summary: None,
                    instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                },
                compact_strategy: None,
                rate_limit_strategy: None,
                resilience_policy: ResiliencePolicy::default(),
                routing: None,
            },
            "test-key",
            "http://127.0.0.1:1",
            &[],
            None,
        )
        .expect("responses provider");

        let error = provider
            .compact(sample_compaction_request(), CancellationToken::new())
            .await
            .expect_err("compaction should fail without a strategy");

        assert!(
            error
                .to_string()
                .contains("responses-test provider does not support compaction")
        );
        assert!(!provider.capabilities().supports_compaction);
    }

    fn sample_compaction_request() -> ProviderCompactionRequest {
        ProviderCompactionRequest {
            session_id: SessionId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("default"),
                provider: ProviderName::from("responses-test"),
                provider_kind: ProviderKind::OpenAi,
                api_kind: ApiKind::OpenAiResponses,
                model: "gpt-5".to_owned(),
                max_input_tokens: Some(200_000),
                max_output_tokens: Some(8_192),
                reasoning: None,
                tokens_per_minute: None,
            },
            compacted_prefix: Vec::new(),
            messages: Vec::new(),
            tools: Vec::new(),
            instructions: "Summarize".to_owned(),
        }
    }

    /// Contract test: the unified `classify` and the resulting
    /// `provider_error_from_openai` must agree with the previous
    /// hand-written `provider_error_from_stream_error` /
    /// `stream_error_is_retryable` pair on the retryability of canonical
    /// errors. Locks AC3.7 so subsequent refactors of the classifier do not
    /// silently regress the field semantics consumers depend on.
    #[test]
    fn provider_error_retryability_matches_classify() {
        use async_openai::error::{ApiError, OpenAIError, StreamError};

        let cases: Vec<(&str, OpenAIError, bool)> = vec![
            (
                "rate-limit api error",
                OpenAIError::ApiError(ApiError {
                    message: "rate limit reached".to_owned(),
                    r#type: Some("tokens".to_owned()),
                    param: None,
                    code: Some("rate_limit_exceeded".to_owned()),
                }),
                true,
            ),
            (
                "synthetic 5xx",
                OpenAIError::ApiError(ApiError {
                    message: "Internal Server Error".to_owned(),
                    r#type: None,
                    param: None,
                    code: Some(crate::openai_error::SYNTHETIC_SERVER_ERROR_CODE.to_owned()),
                }),
                true,
            ),
            (
                "client error",
                OpenAIError::ApiError(ApiError {
                    message: "missing required parameter".to_owned(),
                    r#type: Some("invalid_request".to_owned()),
                    param: None,
                    code: Some("invalid_request_error".to_owned()),
                }),
                false,
            ),
            (
                "stream framing",
                OpenAIError::StreamError(Box::new(StreamError::EventStream("eof".to_owned()))),
                true,
            ),
        ];

        for (label, error, expected_retryable) in cases {
            let retryability = classify(&error);
            let provider_error = provider_error_from_openai(error);
            assert_eq!(
                retryability.is_retryable(),
                expected_retryable,
                "{label}: classify mismatch"
            );
            assert_eq!(
                provider_error.retryable(),
                expected_retryable,
                "{label}: ProviderError retryability disagrees with classify"
            );
            assert!(
                provider_error
                    .message
                    .starts_with("failed to execute provider request:"),
                "{label}: message missing canonical prefix"
            );
        }
    }

    #[test]
    fn provider_error_cancelled_is_distinguishable() {
        let err = ProviderError::cancelled();
        assert!(err.is_cancelled());
        assert!(!err.retryable());
        assert_eq!(err.message, ProviderError::CANCELLED_MESSAGE);
    }

    /// AC3.4: When every attempt fails with a retryable error, the bounded
    /// `RetryPolicy::max_attempts` budget must be honored — the provider
    /// must stop after exactly that many requests, not loop forever, and the
    /// final emitted `ProviderError` must preserve its typed classification
    /// for any downstream policy that decides whether to retry the whole turn.
    #[tokio::test]
    async fn responses_provider_stops_after_retry_budget() {
        let attempts = Arc::new(tokio::sync::Mutex::new(0u32));
        let base_url = spawn_always_failing_stream_server(attempts.clone()).await;

        let max_attempts = 3u32;
        let policy = ResiliencePolicy {
            request_retry: RetryPolicy {
                max_attempts,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(5),
                deadline: Duration::from_secs(60),
                jitter_pct: 0,
            },
            ..ResiliencePolicy::default()
        };
        let provider = ResilientProvider::new(
            "responses-budget",
            ResponsesProvider::try_new(
                ResponsesProviderConfig {
                    label: "responses-budget",
                    capabilities: ProviderCapabilities::default(),
                    request: ResponsesProviderRequestConfig {
                        store: Some(false),
                        include_prompt_cache_key: false,
                        include_encrypted_reasoning: false,
                        strict_tools: false,
                        reasoning_summary: None,
                        instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                    },
                    compact_strategy: None,
                    rate_limit_strategy: None,
                    resilience_policy: policy,
                    routing: None,
                },
                "test-key",
                base_url,
                &[],
                None,
            )
            .expect("responses provider"),
            policy,
        );

        let mut stream = provider
            .stream(sample_responses_request(), CancellationToken::new())
            .await
            .expect("provider stream");

        let mut errors = Vec::new();
        while let Some(item) = stream.next().await {
            match item {
                Ok(_) => {}
                Err(error) => errors.push(error),
            }
        }

        let final_error = errors
            .pop()
            .expect("provider should surface a final error after exhausting budget");
        assert_eq!(final_error.kind, ProviderErrorKind::RateLimited);
        assert!(final_error.retryable());
        assert!(
            final_error
                .message
                .starts_with("failed to execute provider request:"),
            "final error message missing canonical prefix: {final_error:?}"
        );

        let attempts = *attempts.lock().await;
        assert_eq!(
            attempts, max_attempts,
            "expected exactly {max_attempts} requests, observed {attempts}"
        );
    }

    fn sample_responses_request() -> ProviderRequest {
        ProviderRequest {
            session_id: SessionId::new(),
            turn_id: TurnId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("default"),
                provider: ProviderName::from("responses-budget"),
                provider_kind: ProviderKind::OpenAi,
                api_kind: ApiKind::OpenAiResponses,
                model: "gpt-5".to_owned(),
                max_input_tokens: Some(200_000),
                max_output_tokens: Some(8_192),
                reasoning: None,
                tokens_per_minute: None,
            },
            prompt: AssembledPrompt {
                segments: Vec::new(),
                transcript: Vec::new(),
                ordered_segments: Vec::new(),
                prefix_cache_key: "cache-key".to_owned(),
                rendered_prefix: String::new(),
                rendered_transcript: String::new(),
                rendered: String::new(),
                cache_breakpoints: halter_protocol::CacheBreakpoints::default(),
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

    /// Test fixture: HTTP server that answers every connection with the same
    /// `status` and body, counting requests. Accepts up to 16 connections so
    /// a misconfigured (unbounded) retry would eventually trip an assertion
    /// rather than hang the test.
    async fn spawn_fixed_response_server(
        attempts: Arc<tokio::sync::Mutex<u32>>,
        status: &'static str,
        content_type: &'static str,
        body: String,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            for _ in 0..16 {
                let Ok((mut socket, _)) = listener.accept().await else {
                    return;
                };
                if read_http_request(&mut socket).await.is_err() {
                    return;
                }
                *attempts.lock().await += 1;
                let response = format!(
                    "HTTP/1.1 {status}\r\ncontent-type: {content_type}\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                let _ = socket.write_all(response.as_bytes()).await;
            }
        });

        format!("http://{address}")
    }

    /// Test fixture: an in-stream rate-limit error on every connection, the
    /// worst case for the retry budget.
    async fn spawn_always_failing_stream_server(attempts: Arc<tokio::sync::Mutex<u32>>) -> String {
        let error = json!({
            "type": "error",
            "error": {
                "type": "tokens",
                "code": "rate_limit_exceeded",
                "message": "Rate limit reached. Please try again in 0.01s.",
                "param": null
            },
            "sequence_number": 0
        });
        spawn_fixed_response_server(
            attempts,
            "200 OK",
            "text/event-stream",
            format!("data: {error}\n\ndata: [DONE]\n\n"),
        )
        .await
    }

    fn resilient_responses_provider(base_url: String) -> ResilientProvider<ResponsesProvider> {
        let policy = ResiliencePolicy {
            request_retry: RetryPolicy {
                max_attempts: 3,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(5),
                deadline: Duration::from_secs(60),
                jitter_pct: 0,
            },
            ..ResiliencePolicy::default()
        };
        ResilientProvider::new(
            "responses-refusal",
            ResponsesProvider::try_new(
                sample_config("responses-refusal", policy),
                "test-key",
                base_url,
                &[],
                None,
            )
            .expect("responses provider"),
            policy,
        )
    }

    /// A policy block reported as an error (HTTP body, in-stream `error`
    /// frame, or `response.failed`) ends the message as a refusal on the
    /// first attempt: it is neither retried nor surfaced as a failure. An
    /// ordinary request error still is one.
    #[tokio::test]
    async fn responses_provider_reports_policy_errors_as_refusals() {
        let failed = json!({
            "type": "response.failed",
            "sequence_number": 1,
            "response": {
                "id": "resp_1", "created_at": 0, "model": "gpt-5", "object": "response",
                "output": [], "status": "failed",
                "error": {"code": "bio_policy", "message": "Flagged by the bio policy."}
            }
        });
        let stream_error = json!({
            "type": "error",
            "error": {"code": "content_policy_violation", "message": "Blocked."},
            "sequence_number": 0
        });
        let cases = [
            (
                "HTTP content policy violation",
                "400 Bad Request",
                "application/json",
                json!({"error": {
                    "type": "invalid_request_error",
                    "code": "content_policy_violation",
                    "message": "Your request was rejected by the safety system."
                }})
                .to_string(),
                Ok(Refusal {
                    category: Some("content_policy_violation".to_owned()),
                    explanation: Some(
                        "Your request was rejected by the safety system.".to_owned(),
                    ),
                }),
            ),
            (
                "OpenRouter moderation",
                "403 Forbidden",
                "application/json",
                json!({"error": {
                    "code": 403,
                    "message": "openai/gpt-5 requires moderation on OpenAI. Your input was flagged for \"violence\".",
                    "metadata": {
                        "reasons": ["violence"],
                        "flagged_input": "...",
                        "provider_name": "OpenAI",
                        "model_slug": "openai/gpt-5"
                    }
                }})
                .to_string(),
                Ok(Refusal {
                    category: Some("moderation".to_owned()),
                    explanation: Some(
                        "openai/gpt-5 requires moderation on OpenAI. Your input was flagged for \"violence\". (OpenAI)".to_owned(),
                    ),
                }),
            ),
            (
                "in-stream policy error",
                "200 OK",
                "text/event-stream",
                format!("data: {stream_error}\n\ndata: [DONE]\n\n"),
                Ok(Refusal {
                    category: Some("content_policy_violation".to_owned()),
                    explanation: Some("Blocked.".to_owned()),
                }),
            ),
            (
                "response.failed with a policy code",
                "200 OK",
                "text/event-stream",
                format!("data: {failed}\n\ndata: [DONE]\n\n"),
                Ok(Refusal {
                    category: Some("bio_policy".to_owned()),
                    explanation: Some("Flagged by the bio policy.".to_owned()),
                }),
            ),
            (
                "ordinary request error",
                "400 Bad Request",
                "application/json",
                json!({"error": {
                    "type": "invalid_request_error",
                    "code": "invalid_value",
                    "message": "max_output_tokens is too large"
                }})
                .to_string(),
                Err("max_output_tokens is too large"),
            ),
        ];

        for (name, status, content_type, body, expected) in cases {
            let attempts = Arc::new(tokio::sync::Mutex::new(0u32));
            let base_url =
                spawn_fixed_response_server(attempts.clone(), status, content_type, body).await;
            let events = resilient_responses_provider(base_url)
                .stream(sample_responses_request(), CancellationToken::new())
                .await
                .expect(name)
                .collect::<Vec<_>>()
                .await;

            match expected {
                Ok(refusal) => {
                    let ends = events
                        .iter()
                        .map(|event| event.as_ref().expect(name))
                        .filter_map(|event| match event {
                            StreamEvent::MessageEnd { stop_reason, .. } => Some(stop_reason),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(ends, [&StopReason::Refusal(refusal)], "{name}");
                }
                Err(fragment) => {
                    let error = events
                        .iter()
                        .find_map(|event| event.as_ref().err())
                        .unwrap_or_else(|| panic!("{name}: expected an error, got {events:?}"));
                    assert_eq!(error.kind, ProviderErrorKind::Fatal, "{name}");
                    assert!(error.message.contains(fragment), "{name}: {error:?}");
                }
            }
            assert_eq!(*attempts.lock().await, 1, "{name}: never retried");
        }
    }
}
