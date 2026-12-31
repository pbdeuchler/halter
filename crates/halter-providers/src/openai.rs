// pattern: Imperative Shell

use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::BoxStream;
use halter_protocol::{
    ApiKind, ProviderCapabilities, ProviderCompactionRequest, ProviderCompactionResponse,
    ProviderError, ProviderRequest, StreamEvent, ToolCallIdPolicy,
};
use tokio_util::sync::CancellationToken;

use crate::Provider;
use crate::resilience::{ProviderErrorClassifier, ResiliencePolicy, ResilientProvider};
use crate::responses_provider::{
    CompactStrategy, ResponsesOptions, ResponsesProvider, ResponsesProviderConfig,
    ResponsesProviderRequestConfig,
};
use crate::responses_transport::{ResponsesEndpointMode, ResponsesRateLimitStrategy};
use crate::secret::SecretString;

#[derive(Debug, Clone, PartialEq, Eq)]
/// User-supplied OpenAI OAuth credentials.
pub struct OpenAiOAuthCredentials {
    /// Public OAuth client id that issued the token bundle.
    pub client_id: String,
    /// Bearer token sent to OpenAI OAuth provider requests.
    pub access_token: SecretString,
    /// ID token retained with the bundle for caller-managed refresh/exchange flows.
    pub id_token: SecretString,
    /// Refresh token retained with the bundle for caller-managed refresh flows.
    pub refresh_token: SecretString,
}

impl OpenAiOAuthCredentials {
    /// Construct an OpenAI OAuth credential bundle.
    #[must_use]
    pub fn new(
        client_id: impl Into<String>,
        access_token: impl Into<SecretString>,
        id_token: impl Into<SecretString>,
        refresh_token: impl Into<SecretString>,
    ) -> Self {
        Self {
            client_id: client_id.into(),
            access_token: access_token.into(),
            id_token: id_token.into(),
            refresh_token: refresh_token.into(),
        }
    }

    fn validate(&self) -> anyhow::Result<()> {
        validate_non_empty("client_id", &self.client_id)?;
        validate_non_empty("access_token", self.access_token.expose_secret())?;
        validate_non_empty("id_token", self.id_token.expose_secret())?;
        validate_non_empty("refresh_token", self.refresh_token.expose_secret())?;
        Ok(())
    }
}

#[derive(Debug, Clone)]
/// OpenAI Responses API provider.
pub struct OpenAiProvider {
    inner: ResilientProvider<ResponsesProvider>,
}

impl OpenAiProvider {
    /// Construct an OpenAI provider from an API key with default headers and
    /// no temperature override.
    pub fn new(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
    ) -> anyhow::Result<Self> {
        Self::new_with_headers(api_key, base_url, &[], None)
    }

    /// Attach provider-specific top-level JSON fields to streamed Responses
    /// requests, including retries and tool follow-ups. Calling this again
    /// replaces the previous fields. Dedicated compaction is unaffected.
    ///
    /// Returns an error for fields owned by Halter, including optional fields
    /// such as `tools`, `reasoning` and `previous_response_id`.
    pub fn with_extra_body(
        mut self,
        fields: serde_json::Map<String, serde_json::Value>,
    ) -> anyhow::Result<Self> {
        self.inner.inner_mut().set_extra_body(fields)?;
        Ok(self)
    }

    /// Construct an OpenAI provider from an API key with user-configured HTTP header
    /// overrides. Overrides replace any default or hardcoded header
    /// (`Authorization`, `Content-Type`) case-insensitively. When
    /// `temperature` is `Some`, it is forwarded verbatim to every request
    /// body; otherwise request bodies omit temperature.
    pub fn new_with_headers(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
    ) -> anyhow::Result<Self> {
        Self::new_with_headers_and_resilience(
            api_key,
            base_url,
            header_overrides,
            temperature,
            ResponsesOptions::default(),
            ResiliencePolicy::default(),
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
    }

    /// Same as [`OpenAiProvider::new_with_headers`] with explicit Responses
    /// request options, provider-request resilience policy, and error
    /// classifier. The shorter constructors use [`ResponsesOptions::default`].
    pub fn new_with_headers_and_resilience(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
        options: ResponsesOptions,
        resilience_policy: ResiliencePolicy,
        classifier: Arc<dyn ProviderErrorClassifier>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            inner: resilient_responses_provider(
                config(resilience_policy, options),
                api_key,
                base_url,
                header_overrides,
                temperature,
                classifier,
            )?,
        })
    }

    /// Construct an OpenAI provider from OAuth credentials with default
    /// headers and no temperature override.
    ///
    /// OAuth mode routes Responses-prefix and chat completions traffic through
    /// ChatGPT's Codex backend rather than OpenAI's public Platform API. The
    /// rewrite applies to `/v1/responses` and every path below that prefix,
    /// including dedicated compaction. Requests use top-level `instructions`
    /// and `store: false`.
    pub fn new_with_oauth(
        credentials: OpenAiOAuthCredentials,
        base_url: impl Into<String>,
    ) -> anyhow::Result<Self> {
        Self::new_with_oauth_and_headers(credentials, base_url, &[], None)
    }

    /// Construct an OpenAI provider from OAuth credentials with
    /// user-configured HTTP header overrides.
    ///
    /// OAuth mode routes Responses-prefix and chat completions traffic through
    /// ChatGPT's Codex backend rather than OpenAI's public Platform API. The
    /// rewrite applies to `/v1/responses` and every path below that prefix,
    /// including dedicated compaction. Requests use top-level `instructions`
    /// and `store: false`.
    pub fn new_with_oauth_and_headers(
        credentials: OpenAiOAuthCredentials,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
    ) -> anyhow::Result<Self> {
        Self::new_with_oauth_headers_and_resilience(
            credentials,
            base_url,
            header_overrides,
            temperature,
            ResponsesOptions::default(),
            ResiliencePolicy::default(),
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
    }

    /// Same as [`OpenAiProvider::new_with_oauth_and_headers`] with explicit
    /// Responses request options, provider-request resilience policy, and
    /// error classifier.
    pub fn new_with_oauth_headers_and_resilience(
        credentials: OpenAiOAuthCredentials,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
        options: ResponsesOptions,
        resilience_policy: ResiliencePolicy,
        classifier: Arc<dyn ProviderErrorClassifier>,
    ) -> anyhow::Result<Self> {
        credentials.validate()?;
        Ok(Self {
            inner: ResilientProvider::new_with_classifier(
                "openai",
                ResponsesProvider::try_new_with_endpoint_mode(
                    oauth_config(resilience_policy, options),
                    credentials.access_token,
                    base_url,
                    header_overrides,
                    temperature,
                    ResponsesEndpointMode::ChatGptCodexOAuth,
                )?,
                resilience_policy,
                classifier,
            ),
        })
    }
}

fn resilient_responses_provider(
    config: ResponsesProviderConfig,
    api_key: impl Into<SecretString>,
    base_url: impl Into<String>,
    header_overrides: &[(String, String)],
    temperature: Option<f32>,
    classifier: Arc<dyn ProviderErrorClassifier>,
) -> anyhow::Result<ResilientProvider<ResponsesProvider>> {
    let policy = config.resilience_policy;
    Ok(ResilientProvider::new_with_classifier(
        "openai",
        ResponsesProvider::try_new(config, api_key, base_url, header_overrides, temperature)?,
        policy,
        classifier,
    ))
}

#[async_trait]
impl Provider for OpenAiProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    fn resilience_policy(&self) -> Option<crate::ResiliencePolicy> {
        self.inner.resilience_policy()
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        if request.model.api_kind != ApiKind::OpenAiResponses {
            anyhow::bail!(
                "failed to execute provider request: openai provider requires openai_responses api kind"
            );
        }
        self.inner.stream(request, cancel).await
    }

    async fn compact(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        self.inner.compact(request, cancel).await
    }
}

fn config(
    resilience_policy: ResiliencePolicy,
    options: ResponsesOptions,
) -> ResponsesProviderConfig {
    ResponsesProviderConfig {
        label: "openai",
        capabilities: ProviderCapabilities {
            supports_tools: true,
            supports_streaming: true,
            supports_reasoning: true,
            supports_interleaved_reasoning: false,
            supports_images: true,
            supports_documents: true,
            supports_prompt_cache: true,
            supports_compaction: true,
            compaction_strategy: None,
            supports_tool_result_media: false,
            requires_non_empty_assistant_content: false,
            tool_call_id_policy: ToolCallIdPolicy::ProviderSupplied,
            max_input_tokens: 200_000,
            max_output_tokens: 8_192,
        },
        request: ResponsesProviderRequestConfig {
            store: None,
            include_prompt_cache_key: true,
            include_encrypted_reasoning: options.include_encrypted_reasoning,
            strict_tools: options.strict_tools,
            reasoning_summary: Some("auto"),
            instruction_mode: crate::openai_codec::ResponsesInstructionMode::DeveloperMessage,
        },
        compact_strategy: Some(CompactStrategy::DedicatedEndpoint),
        rate_limit_strategy: Some(ResponsesRateLimitStrategy::OpenAiHeaders),
        resilience_policy,
        // Upstream routing is an OpenRouter concept; OpenAI serves its own models.
        routing: None,
    }
}

fn oauth_config(
    resilience_policy: ResiliencePolicy,
    options: ResponsesOptions,
) -> ResponsesProviderConfig {
    let mut config = config(resilience_policy, options);
    // ChatGPT's private Codex endpoint rejects otherwise valid Responses
    // payloads unless `instructions` is a top-level field. Public OpenAI
    // accepts the developer-message shape, so keep this compatibility shim
    // scoped to OAuth routing.
    config.request.instruction_mode =
        crate::openai_codec::ResponsesInstructionMode::TopLevelRequired;
    // The same private endpoint also rejects omitted/true store settings.
    // Force explicit non-storage for OAuth traffic; this disables
    // provider-side response-id chaining and keeps conversation state in
    // Halter's transcript instead.
    config.request.store = Some(false);
    config
}

fn validate_non_empty(name: &str, value: &str) -> anyhow::Result<()> {
    if value.trim().is_empty() {
        anyhow::bail!("invalid OpenAI OAuth credentials: {name} must not be empty");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use futures::StreamExt;
    use halter_protocol::{
        ApiKind, AssembledPrompt, ModelId, ModelRole, ProviderKind, ProviderName, ResolvedModel,
        SessionId, StreamEvent, TurnId,
    };
    use serde_json::json;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    use super::*;
    use crate::test_http::{find_headers_end, read_http_request};
    use crate::{ProviderTimeouts, RetryPolicy};

    #[tokio::test]
    async fn openai_provider_rejects_chat_api_kind() {
        let provider =
            OpenAiProvider::new("test-key", "https://api.openai.com").expect("openai provider");
        let error = match provider
            .stream(
                sample_request(ApiKind::OpenAiChat),
                CancellationToken::new(),
            )
            .await
        {
            Ok(_) => panic!("openai provider should reject chat requests"),
            Err(error) => error,
        };

        assert!(
            error
                .to_string()
                .contains("openai provider requires openai_responses api kind")
        );
    }

    #[tokio::test]
    async fn openai_provider_retries_streamed_token_rate_limits() {
        let request_times = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let base_url = spawn_retrying_stream_server(request_times.clone()).await;
        let provider = OpenAiProvider::new("test-key", base_url).expect("openai provider");
        let mut stream = provider
            .stream(
                sample_request(ApiKind::OpenAiResponses),
                CancellationToken::new(),
            )
            .await
            .expect("provider stream");

        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            let event = item.expect("stream event");
            let done = matches!(event, StreamEvent::MessageEnd { .. });
            events.push(event);
            if done {
                break;
            }
        }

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

        let request_times = request_times.lock().await.clone();
        assert_eq!(request_times.len(), 2);
        let gap = request_times[1].saturating_duration_since(request_times[0]);
        assert!(
            gap >= Duration::from_millis(15),
            "expected retry to honor cooldown, saw gap {gap:?}"
        );
    }

    #[tokio::test]
    async fn openai_provider_does_not_apply_request_timeout_to_active_stream_body() {
        let base_url = spawn_slow_active_stream_server().await;
        let policy = ResiliencePolicy {
            timeouts: ProviderTimeouts {
                connect: Duration::from_secs(1),
                request: Duration::from_millis(20),
                stream_idle: Duration::from_millis(250),
                compact: Duration::from_millis(250),
            },
            request_retry: RetryPolicy {
                max_attempts: 1,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(1),
                deadline: Duration::from_secs(1),
                jitter_pct: 0,
            },
        };
        let provider = OpenAiProvider::new_with_headers_and_resilience(
            "test-key",
            base_url,
            &[],
            None,
            ResponsesOptions::default(),
            policy,
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .expect("openai provider");
        let started = Instant::now();
        let mut stream = provider
            .stream(
                sample_request(ApiKind::OpenAiResponses),
                CancellationToken::new(),
            )
            .await
            .expect("provider stream");

        let mut events = Vec::new();
        while let Some(item) = stream.next().await {
            let event = item.expect("stream should stay healthy past request timeout");
            let done = matches!(event, StreamEvent::MessageEnd { .. });
            events.push(event);
            if done {
                break;
            }
        }

        assert!(started.elapsed() > policy.timeouts.request);
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "slow"
        )));
        assert!(
            events
                .iter()
                .any(|event| matches!(event, StreamEvent::MessageEnd { .. }))
        );
    }

    #[tokio::test]
    async fn responses_extensions_preserve_chained_request_fields() {
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let base_url = spawn_header_capture_server(captured.clone()).await;
        let original = OpenAiProvider::new("test-key", base_url).expect("provider");
        let fields =
            json!({"thinking_budget": 512, "template": {"flag": true}, "temperature": 0.2});
        let provider = original
            .with_extra_body(fields.as_object().expect("JSON object").clone())
            .expect("extensions");
        let mut request = sample_request(ApiKind::OpenAiResponses);
        request.previous_response_id = Some("resp_previous".to_owned());
        let mut stream = provider
            .stream(request, CancellationToken::new())
            .await
            .expect("stream");
        while let Some(event) = stream.next().await {
            event.expect("event");
        }
        let captured = captured.lock().await;
        let start = find_headers_end(&captured).expect("headers") + 4;
        let body: serde_json::Value =
            serde_json::from_slice(&captured[start..]).expect("JSON request");
        assert_eq!(body["thinking_budget"], 512);
        assert_eq!(body["template"], fields["template"]);
        assert_eq!(body["temperature"], 0.2);
        assert_eq!(body["previous_response_id"], "resp_previous");
        assert_eq!(body["max_output_tokens"], 8192);
        assert_eq!(body["model"], "gpt-5");
        assert_eq!(body["stream"], true);
        assert!(!format!("{provider:?}").contains("thinking_budget"));
    }

    #[test]
    fn responses_extensions_reject_owned_fields_before_sending() {
        let provider =
            OpenAiProvider::new_with_headers("key", "https://example.com", &[], Some(0.5))
                .expect("provider");
        for name in [
            "model",
            "tools",
            "input",
            "instructions",
            "stream",
            "store",
            "reasoning",
            "previous_response_id",
            "max_output_tokens",
            "context_management",
            "truncation",
            "temperature",
        ] {
            let fields = [(name.to_owned(), json!(null))].into_iter().collect();
            let err = provider
                .clone()
                .with_extra_body(fields)
                .expect_err("reserved field");
            assert!(err.to_string().contains(name));
        }
    }

    #[tokio::test]
    async fn openai_provider_applies_header_overrides() {
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::<u8>::new()));
        let base_url = spawn_header_capture_server(captured.clone()).await;
        let overrides = vec![
            (
                "authorization".to_owned(),
                "Bearer override-token".to_owned(),
            ),
            ("X-Trace-Id".to_owned(), "trace-1".to_owned()),
        ];
        let provider = OpenAiProvider::new_with_headers("default-key", base_url, &overrides, None)
            .expect("openai provider");

        let mut stream = provider
            .stream(
                sample_request(ApiKind::OpenAiResponses),
                CancellationToken::new(),
            )
            .await
            .expect("provider stream");
        while stream.next().await.is_some() {}

        let captured = captured.lock().await.clone();
        let headers_end = find_headers_end(&captured).expect("headers end");
        let request_text = String::from_utf8_lossy(&captured[..headers_end]);

        let bearer_lines = request_text
            .lines()
            .filter(|line| line.to_ascii_lowercase().starts_with("authorization:"))
            .count();
        assert_eq!(bearer_lines, 1, "authorization should appear once");
        assert!(
            request_text
                .lines()
                .any(|line| line.eq_ignore_ascii_case("authorization: Bearer override-token")),
            "override bearer must replace default, got:\n{request_text}"
        );
        assert!(
            request_text
                .lines()
                .any(|line| line.eq_ignore_ascii_case("x-trace-id: trace-1")),
            "custom header must be forwarded, got:\n{request_text}"
        );
        let content_type_lines = request_text
            .lines()
            .filter(|line| line.to_ascii_lowercase().starts_with("content-type:"))
            .count();
        assert_eq!(content_type_lines, 1, "content-type should not duplicate");
    }

    #[test]
    fn openai_provider_accepts_oauth_credentials() {
        let credentials = OpenAiOAuthCredentials::new(
            "client",
            "oauth-access-token",
            "id-token",
            "refresh-token",
        );
        OpenAiProvider::new_with_oauth(credentials, "https://api.openai.com")
            .expect("openai provider");
    }

    #[test]
    fn openai_provider_oauth_config_uses_codex_instruction_and_store_shape() {
        let config = oauth_config(ResiliencePolicy::default(), ResponsesOptions::default());

        assert_eq!(config.request.store, Some(false));
        assert_eq!(
            config.request.instruction_mode,
            crate::openai_codec::ResponsesInstructionMode::TopLevelRequired
        );
    }

    /// Both OpenAI request shapes take `strict` from the embedder's options.
    /// Kills hardcoding `strict_tools` in `config`, which `oauth_config`
    /// inherits.
    #[test]
    fn openai_provider_configs_carry_responses_options() {
        for (strict_tools, include_encrypted_reasoning) in
            [(false, true), (true, false), (false, false), (true, true)]
        {
            let options = ResponsesOptions {
                strict_tools,
                include_encrypted_reasoning,
            };
            for config in [
                config(ResiliencePolicy::default(), options),
                oauth_config(ResiliencePolicy::default(), options),
            ] {
                assert_eq!(
                    (
                        config.request.strict_tools,
                        config.request.include_encrypted_reasoning
                    ),
                    (strict_tools, include_encrypted_reasoning)
                );
            }
        }
    }

    #[test]
    fn openai_provider_oauth_advertises_compaction_via_responses_prefix_rewrite() {
        let provider = OpenAiProvider::new_with_oauth(
            OpenAiOAuthCredentials::new(
                "client",
                "oauth-access-token",
                "id-token",
                "refresh-token",
            ),
            "https://api.openai.com",
        )
        .expect("openai provider");

        let capabilities = provider.capabilities();

        assert!(capabilities.supports_compaction);
        assert_eq!(
            capabilities.compaction_strategy,
            Some(halter_protocol::ProviderCompactionStrategy::Dedicated)
        );
    }

    #[test]
    fn openai_provider_rejects_empty_oauth_credentials() {
        let cases = [
            (
                "client_id",
                OpenAiOAuthCredentials::new(" ", "access-token", "id-token", "refresh-token"),
            ),
            (
                "access_token",
                OpenAiOAuthCredentials::new("client", " ", "id-token", "refresh-token"),
            ),
            (
                "id_token",
                OpenAiOAuthCredentials::new("client", "access-token", " ", "refresh-token"),
            ),
            (
                "refresh_token",
                OpenAiOAuthCredentials::new("client", "access-token", "id-token", " "),
            ),
        ];

        for (field, credentials) in cases {
            let error = OpenAiProvider::new_with_oauth(credentials, "https://api.openai.com")
                .expect_err("empty OAuth field should fail");

            assert!(
                error
                    .to_string()
                    .contains(&format!("{field} must not be empty")),
                "{field}: unexpected error: {error}"
            );
        }
    }

    async fn spawn_header_capture_server(captured: Arc<tokio::sync::Mutex<Vec<u8>>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept socket");
            let buffer = read_http_request(&mut socket).await.expect("read request");
            *captured.lock().await = buffer;

            let completed = json!({
                "type": "response.completed",
                "sequence_number": 0,
                "response": {
                    "id": "resp_hdr",
                    "created_at": 0,
                    "model": "gpt-5.4",
                    "object": "response",
                    "output": [],
                    "status": "completed",
                    "usage": {
                        "input_tokens": 0,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 0,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 0
                    }
                }
            });
            let body = format!("data: {completed}\n\ndata: [DONE]\n\n");
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response");
        });

        format!("http://{address}")
    }

    fn sample_request(api_kind: ApiKind) -> ProviderRequest {
        ProviderRequest {
            session_id: SessionId::new(),
            turn_id: TurnId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("default"),
                provider: ProviderName::from("openai"),
                provider_kind: ProviderKind::OpenAi,
                api_kind,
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

    async fn spawn_retrying_stream_server(
        request_times: Arc<tokio::sync::Mutex<Vec<Instant>>>,
    ) -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            for attempt in 0..2 {
                let (mut socket, _) = listener.accept().await.expect("accept socket");
                read_http_request(&mut socket).await.expect("read request");
                request_times.lock().await.push(Instant::now());
                let body = if attempt == 0 {
                    let warmup = json!({
                        "type": "response.output_item.added",
                        "sequence_number": 0,
                        "output_index": 0,
                        "item": {
                            "type": "message",
                            "id": "msg_retry",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": []
                        }
                    });
                    let error = json!({
                        "type": "error",
                        "error": {
                            "type": "tokens",
                            "code": "rate_limit_exceeded",
                            "message": "Rate limit reached for gpt-5.4 in organization org_test on tokens per min (TPM): Limit 500000, Used 414695, Requested 94256. Please try again in 0.02s. Visit https://platform.openai.com/account/rate-limits to learn more.",
                            "param": null
                        },
                        "sequence_number": 1
                    });
                    format!("data: {warmup}\n\ndata: {error}\n\ndata: [DONE]\n\n")
                } else {
                    let created = json!({
                        "type": "response.created",
                        "sequence_number": 0,
                        "response": {
                            "id": "resp_success",
                            "created_at": 0,
                            "model": "gpt-5.4",
                            "object": "response",
                            "output": [],
                            "status": "in_progress"
                        }
                    });
                    let added = json!({
                        "type": "response.output_item.added",
                        "sequence_number": 1,
                        "output_index": 0,
                        "item": {
                            "type": "message",
                            "id": "msg_success",
                            "role": "assistant",
                            "status": "in_progress",
                            "content": []
                        }
                    });
                    let delta = json!({
                        "type": "response.output_text.delta",
                        "sequence_number": 2,
                        "item_id": "msg_success",
                        "output_index": 0,
                        "content_index": 0,
                        "delta": "done"
                    });
                    let item_done = json!({
                        "type": "response.output_item.done",
                        "sequence_number": 3,
                        "output_index": 0,
                        "item": {
                            "type": "message",
                            "id": "msg_success",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": "done",
                                    "annotations": []
                                }
                            ]
                        }
                    });
                    let completed = json!({
                        "type": "response.completed",
                        "sequence_number": 4,
                        "response": {
                            "id": "resp_success",
                            "created_at": 0,
                            "model": "gpt-5.4",
                            "object": "response",
                            "output": [],
                            "status": "completed",
                            "usage": {
                                "input_tokens": 12,
                                "input_tokens_details": {
                                    "cached_tokens": 0
                                },
                                "output_tokens": 4,
                                "output_tokens_details": {
                                    "reasoning_tokens": 0
                                },
                                "total_tokens": 16
                            }
                        }
                    });
                    format!(
                        "data: {created}\n\ndata: {added}\n\ndata: {delta}\n\ndata: {item_done}\n\ndata: {completed}\n\ndata: [DONE]\n\n"
                    )
                };
                let response = format!(
                    "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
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

    async fn spawn_slow_active_stream_server() -> String {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind listener");
        let address = listener.local_addr().expect("local addr");

        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept socket");
            read_http_request(&mut socket).await.expect("read request");
            socket
                .write_all(
                    b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n",
                )
                .await
                .expect("write headers");

            let created = json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_slow",
                    "created_at": 0,
                    "model": "gpt-5.4",
                    "object": "response",
                    "output": [],
                    "status": "in_progress"
                }
            });
            let added = json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_slow",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": []
                }
            });
            let delta = json!({
                "type": "response.output_text.delta",
                "sequence_number": 2,
                "item_id": "msg_slow",
                "output_index": 0,
                "content_index": 0,
                "delta": "slow"
            });
            let completed = json!({
                "type": "response.completed",
                "sequence_number": 3,
                "response": {
                    "id": "resp_slow",
                    "created_at": 0,
                    "model": "gpt-5.4",
                    "object": "response",
                    "output": [{
                        "type": "message",
                        "id": "msg_slow",
                        "role": "assistant",
                        "status": "completed",
                        "content": [{
                            "type": "output_text",
                            "text": "slow",
                            "annotations": []
                        }]
                    }],
                    "status": "completed",
                    "usage": {
                        "input_tokens": 1,
                        "input_tokens_details": {"cached_tokens": 0},
                        "output_tokens": 1,
                        "output_tokens_details": {"reasoning_tokens": 0},
                        "total_tokens": 2
                    }
                }
            });
            for event in [created, added, delta, completed] {
                let chunk = format!("data: {event}\n\n");
                socket
                    .write_all(chunk.as_bytes())
                    .await
                    .expect("write stream chunk");
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            socket
                .write_all(b"data: [DONE]\n\n")
                .await
                .expect("write done");
        });

        format!("http://{address}")
    }
}
