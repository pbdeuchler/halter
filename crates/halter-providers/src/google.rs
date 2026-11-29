// pattern: Imperative Shell

use std::sync::Arc;

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use halter_protocol::{
    ApiKind, ProviderCapabilities, ProviderCompactionRequest, ProviderCompactionResponse,
    ProviderCompactionStrategy, ProviderError, ProviderErrorKind, ProviderRequest, StreamEvent,
    ToolCallIdPolicy,
};
use tokio_util::sync::CancellationToken;
use tracing::{debug, info};

use crate::Provider;
use crate::google_codec;
use crate::header_overrides::HeaderOverrides;
use crate::http_client::{JsonHttpClient, JsonRequest, join_url, provider_error_from_anyhow};
use crate::resilience::{ProviderErrorClassifier, ResiliencePolicy, ResilientProvider};
use crate::secret::SecretString;

/// How [`GoogleProvider`] transmits its credential on outbound HTTP requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GoogleAuthMode {
    /// Send `x-goog-api-key: <secret>` (Google AI Studio /
    /// `generativelanguage.googleapis.com`).
    #[default]
    ApiKey,
    /// Send `Authorization: Bearer <secret>` (Vertex AI and proxies that
    /// authenticate with bearer tokens).
    Bearer,
}

/// Optional transport settings for [`GoogleProvider`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GoogleOptions {
    pub auth_mode: GoogleAuthMode,
}

#[derive(Debug, Clone)]
/// Google Gemini native `generateContent` / `streamGenerateContent` provider.
///
/// The transport core is wrapped in a [`ResilientProvider`], matching
/// [`crate::AnthropicProvider`], [`crate::OpenAiProvider`], and
/// [`crate::OpenRouterProvider`], so every constructor gets bounded retries
/// with backoff for transient failures (429/5xx, `RESOURCE_EXHAUSTED`,
/// `UNAVAILABLE`, network faults) on both `stream` and `compact`.
pub struct GoogleProvider {
    inner: ResilientProvider<GoogleGenerateContentProvider>,
}

impl GoogleProvider {
    /// Construct a Google provider using `x-goog-api-key` authentication,
    /// default headers, and no temperature override.
    pub fn new(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
    ) -> anyhow::Result<Self> {
        Self::new_with_headers(api_key, base_url, &[], None)
    }

    /// Same as [`GoogleProvider::new`] with custom header overrides and an
    /// optional temperature override.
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
            GoogleOptions::default(),
            ResiliencePolicy::default(),
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
    }

    /// Same as [`GoogleProvider::new_with_headers`] with explicit Google
    /// transport options (such as [`GoogleAuthMode::Bearer`]), resilience
    /// policy, and error classifier.
    pub fn new_with_headers_and_resilience(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
        options: GoogleOptions,
        resilience_policy: ResiliencePolicy,
        classifier: Arc<dyn ProviderErrorClassifier>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            inner: ResilientProvider::new_with_classifier(
                "google",
                GoogleGenerateContentProvider::try_new(
                    api_key,
                    base_url,
                    header_overrides,
                    temperature,
                    options,
                    resilience_policy,
                )?,
                resilience_policy,
                classifier,
            ),
        })
    }
}

#[async_trait]
impl Provider for GoogleProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        self.inner.capabilities()
    }

    fn resilience_policy(&self) -> Option<ResiliencePolicy> {
        self.inner.resilience_policy()
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        if request.model.api_kind != ApiKind::GoogleGenerateContent {
            anyhow::bail!(
                "failed to execute provider request: google provider requires google_generate_content api kind"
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

#[derive(Debug, Clone)]
struct GoogleGenerateContentProvider {
    api_key: SecretString,
    base_url: String,
    client: JsonHttpClient,
    header_overrides: HeaderOverrides,
    temperature: Option<f32>,
    options: GoogleOptions,
}

impl GoogleGenerateContentProvider {
    fn try_new(
        api_key: impl Into<SecretString>,
        base_url: impl Into<String>,
        header_overrides: &[(String, String)],
        temperature: Option<f32>,
        options: GoogleOptions,
        resilience_policy: ResiliencePolicy,
    ) -> anyhow::Result<Self> {
        let base_url = base_url.into();
        let _ = reqwest::Url::parse(&base_url)
            .map_err(|error| anyhow::anyhow!("invalid google base_url '{base_url}': {error}"))?;
        Ok(Self {
            api_key: api_key.into(),
            base_url,
            client: JsonHttpClient::try_new_with_timeouts(resilience_policy.timeouts)?,
            header_overrides: HeaderOverrides::new(header_overrides)?,
            temperature,
            options,
        })
    }

    fn default_headers(&self) -> Vec<(String, String)> {
        let secret = self.api_key.expose_secret();
        match self.options.auth_mode {
            GoogleAuthMode::ApiKey => vec![("x-goog-api-key".to_owned(), secret.to_owned())],
            GoogleAuthMode::Bearer => {
                vec![("authorization".to_owned(), format!("Bearer {secret}"))]
            }
        }
    }

    fn stream_url(&self, wire_model: &str) -> String {
        join_url(
            &self.base_url,
            &format!("/models/{wire_model}:streamGenerateContent?alt=sse"),
        )
    }

    fn unary_url(&self, wire_model: &str) -> String {
        join_url(
            &self.base_url,
            &format!("/models/{wire_model}:generateContent"),
        )
    }
}

#[async_trait]
impl Provider for GoogleGenerateContentProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            supports_tools: true,
            supports_streaming: true,
            supports_reasoning: true,
            supports_interleaved_reasoning: true,
            supports_images: true,
            supports_documents: true,
            supports_prompt_cache: true,
            supports_compaction: true,
            compaction_strategy: Some(ProviderCompactionStrategy::Inline),
            supports_tool_result_media: false,
            requires_non_empty_assistant_content: true,
            tool_call_id_policy: ToolCallIdPolicy::StableReplayNormalized,
            max_input_tokens: 1_048_576,
            max_output_tokens: 65_536,
        }
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        info!(
            provider = "google",
            session_id = %request.session_id,
            turn_id = %request.turn_id,
            model = %request.model.model,
            message_count = request.messages.len(),
            tool_count = request.tools.len(),
            "starting google request"
        );

        let wire_model = match google_codec::wire_model_name(&request.model.model) {
            Ok(model) => model.to_owned(),
            Err(error) => {
                return Ok(single_error_stream(ProviderError::with_kind(
                    format!("failed to encode google request: {error:#}"),
                    ProviderErrorKind::Fatal,
                )));
            }
        };
        let body = match google_codec::encode_stream_request(&request, self.temperature) {
            Ok(body) => body,
            Err(error) => {
                return Ok(single_error_stream(ProviderError::with_kind(
                    format!("failed to encode google request: {error:#}"),
                    ProviderErrorKind::Fatal,
                )));
            }
        };
        debug!(
            session_id = %request.session_id,
            turn_id = %request.turn_id,
            model = %wire_model,
            prefix_cache_key = %request.prompt.prefix_cache_key,
            tools_hash = %crate::codec_common::request_section_hash(&body["tools"]),
            system_hash = %crate::codec_common::request_section_hash(&body["systemInstruction"]),
            "encoded google request prefix"
        );

        let raw_stream = match self
            .client
            .post_json_event_stream(
                JsonRequest {
                    provider_label: "google",
                    url: self.stream_url(&wire_model),
                    headers: self
                        .header_overrides
                        .merge_string_pairs(self.default_headers()),
                    body,
                },
                cancel,
            )
            .await
        {
            Ok(raw_stream) => raw_stream,
            Err(error) => return Ok(single_error_stream(provider_error_from_anyhow(error))),
        };

        let decoder = google_codec::GoogleStreamDecoder::new(&request);
        let decoded = stream::unfold(
            (raw_stream, decoder, false),
            |(mut raw_stream, mut decoder, eof)| async move {
                if eof {
                    return None;
                }
                match raw_stream.next().await {
                    Some(Ok(event)) => {
                        let items = decoder
                            .decode(&event)
                            .map(|events| {
                                events
                                    .into_iter()
                                    .map(|event| match event {
                                        StreamEvent::Error { error } => Err(error),
                                        event => Ok(event),
                                    })
                                    .collect::<Vec<_>>()
                            })
                            .unwrap_or_else(|error| {
                                vec![Err(ProviderError::with_kind(
                                    format!("failed to decode google stream: {error:#}"),
                                    ProviderErrorKind::Fatal,
                                ))]
                            });
                        Some((items, (raw_stream, decoder, false)))
                    }
                    Some(Err(error)) => Some((
                        vec![Err(ProviderError::with_kind(
                            format!("{error:#}"),
                            ProviderErrorKind::Transient,
                        ))],
                        (raw_stream, decoder, false),
                    )),
                    None => {
                        let tail = decoder.finish();
                        Some((tail, (raw_stream, decoder, true)))
                    }
                }
            },
        )
        .flat_map(stream::iter)
        .boxed();

        Ok(decoded)
    }

    async fn compact(
        &self,
        request: ProviderCompactionRequest,
        cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        if request.model.api_kind != ApiKind::GoogleGenerateContent {
            anyhow::bail!(
                "failed to compact session: google provider requires google_generate_content api kind"
            );
        }
        let wire_model = google_codec::wire_model_name(&request.model.model)?.to_owned();
        info!(
            provider = "google",
            session_id = %request.session_id,
            model = %wire_model,
            compacted_prefix_items = request.compacted_prefix.len(),
            message_count = request.messages.len(),
            "starting google compaction request"
        );

        let body = google_codec::encode_compaction_request(&request, self.temperature)?;
        let response = self
            .client
            .post_json(
                JsonRequest {
                    provider_label: "google",
                    url: self.unary_url(&wire_model),
                    headers: self
                        .header_overrides
                        .merge_string_pairs(self.default_headers()),
                    body,
                },
                cancel,
            )
            .await?;
        google_codec::decode_compaction_response(&response)
    }
}

fn single_error_stream(
    error: ProviderError,
) -> BoxStream<'static, Result<StreamEvent, ProviderError>> {
    stream::iter([Err(error)]).boxed()
}

#[cfg(test)]
mod tests {
    use futures::StreamExt;
    use halter_protocol::{
        AssembledPrompt, CacheBreakpoints, Message, ModelId, ModelRole, ProviderKind, ProviderName,
        ReasoningEffort, ResolvedModel, StopReason, TurnId, UserMessage,
    };
    use serde_json::{Value, json};
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;

    use super::*;
    use crate::test_http::{find_headers_end, read_http_request};

    fn sample_request() -> ProviderRequest {
        ProviderRequest {
            session_id: "sess-1".into(),
            turn_id: TurnId::from("turn-1"),
            model: ResolvedModel {
                role: ModelRole::Default,
                id: ModelId::from("gemini-2.5-pro"),
                provider: ProviderName::from("google"),
                provider_kind: ProviderKind::Google,
                api_kind: ApiKind::GoogleGenerateContent,
                model: "gemini-2.5-pro".to_owned(),
                max_input_tokens: Some(1_048_576),
                max_output_tokens: Some(65_536),
                reasoning: Some(ReasoningEffort::Low),
                tokens_per_minute: None,
            },
            prompt: AssembledPrompt {
                segments: Vec::new(),
                transcript: Vec::new(),
                ordered_segments: Vec::new(),
                prefix_cache_key: String::new(),
                rendered_prefix: "Be concise.".to_owned(),
                rendered_transcript: String::new(),
                rendered: String::new(),
                cache_breakpoints: CacheBreakpoints::default(),
                system_segment_count: 0,
                skill_segment_count: 0,
            },
            compacted_prefix: Vec::new(),
            messages: vec![Message::User(UserMessage::text("ping"))],
            tools: Vec::new(),
            previous_response_id: None,
            new_messages_start: 0,
        }
    }

    async fn spawn_server(response: String, captured: Arc<tokio::sync::Mutex<Vec<u8>>>) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
        let addr = listener.local_addr().expect("local addr");
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.expect("accept");
            let req = read_http_request(&mut socket).await.expect("read request");
            *captured.lock().await = req;
            socket
                .write_all(response.as_bytes())
                .await
                .expect("write response");
        });
        format!("http://{addr}")
    }

    #[test]
    fn google_provider_reports_capabilities() {
        let caps = GoogleProvider::new("key", "https://generativelanguage.googleapis.com/v1beta")
            .expect("provider")
            .capabilities();
        assert!(caps.supports_tools);
        assert!(caps.supports_streaming);
        assert!(caps.supports_reasoning);
        assert!(caps.supports_interleaved_reasoning);
        assert!(caps.supports_images);
        assert!(caps.supports_documents);
        assert!(caps.supports_prompt_cache);
        assert!(caps.supports_compaction);
        assert_eq!(
            caps.compaction_strategy,
            Some(ProviderCompactionStrategy::Inline)
        );
    }

    #[tokio::test]
    async fn google_provider_rejects_wrong_api_kind() {
        let provider =
            GoogleProvider::new("key", "https://generativelanguage.googleapis.com/v1beta")
                .expect("provider");
        let mut req = sample_request();
        req.model.api_kind = ApiKind::OpenAiResponses;
        let err = match provider.stream(req, CancellationToken::new()).await {
            Ok(_) => panic!("wrong api_kind must fail"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("google_generate_content"));
    }

    #[tokio::test]
    async fn google_provider_streams_sse_with_api_key_or_bearer_auth() {
        let sse_body = concat!(
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"pondering\",\"thought\":true}]}}],\"responseId\":\"r1\"}\n\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"pong\"}]}}],\"responseId\":\"r1\"}\n\n",
            "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":12,\"candidatesTokenCount\":3,\"thoughtsTokenCount\":4},\"responseId\":\"r1\"}\n\n",
        );
        let http_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{sse_body}",
            sse_body.len()
        );

        let cases = [
            (
                "api_key",
                GoogleAuthMode::ApiKey,
                "/v1beta",
                "x-goog-api-key: test-secret",
                "authorization:",
            ),
            (
                "bearer",
                GoogleAuthMode::Bearer,
                "/v1/projects/demo/locations/global/publishers/google",
                "authorization: Bearer test-secret",
                "x-goog-api-key:",
            ),
        ];

        for (label, auth_mode, prefix, must_have, must_lack) in cases {
            let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
            let origin = spawn_server(http_resp.clone(), captured.clone()).await;
            let provider = GoogleProvider::new_with_headers_and_resilience(
                "test-secret",
                format!("{origin}{prefix}"),
                &[("X-Custom-Session".into(), "sess-1".into())],
                None,
                GoogleOptions { auth_mode },
                ResiliencePolicy::default(),
                Arc::new(crate::DefaultProviderErrorClassifier),
            )
            .expect("provider");

            let mut stream = provider
                .stream(sample_request(), CancellationToken::new())
                .await
                .expect("stream");
            let mut events = Vec::new();
            while let Some(item) = stream.next().await {
                events.push(item.expect("stream event"));
            }

            assert!(
                events.iter().any(|e| matches!(e, StreamEvent::ThinkingDelta { delta, .. } if delta == "pondering")),
                "{label}"
            );
            assert!(
                events
                    .iter()
                    .any(|e| matches!(e, StreamEvent::TextDelta { delta, .. } if delta == "pong")),
                "{label}"
            );
            assert!(
                events.iter().any(|e| matches!(
                    e,
                    StreamEvent::MessageEnd {
                        stop_reason: StopReason::EndTurn,
                        ..
                    }
                )),
                "{label}"
            );

            let raw = captured.lock().await.clone();
            let head_end = find_headers_end(&raw).expect("headers end");
            let head = String::from_utf8_lossy(&raw[..head_end]);
            assert!(
                head.starts_with(&format!(
                    "POST {prefix}/models/gemini-2.5-pro:streamGenerateContent?alt=sse HTTP/1.1"
                )),
                "{label}: {head}"
            );
            let head_lower = head.to_ascii_lowercase();
            assert!(
                head_lower.contains(&must_have.to_ascii_lowercase()),
                "{label}: {head}"
            );
            assert!(
                !head_lower.contains(&must_lack.to_ascii_lowercase()),
                "{label}: {head}"
            );
            assert!(head_lower.contains("x-custom-session: sess-1"));

            let body: Value = serde_json::from_slice(&raw[head_end + 4..]).expect("json body");
            assert_eq!(
                body["generationConfig"]["thinkingConfig"]["thinkingLevel"],
                "LOW"
            );
        }
    }

    #[tokio::test]
    async fn google_provider_compacts_via_unary_generate_content() {
        let resp_body = json!({
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "Compact summary." }] },
                "finishReason": "STOP"
            }],
            "usageMetadata": { "promptTokenCount": 30, "candidatesTokenCount": 10 }
        })
        .to_string();
        let http_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{resp_body}",
            resp_body.len()
        );
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let origin = spawn_server(http_resp, captured.clone()).await;

        let provider = GoogleProvider::new_with_headers_and_resilience(
            "secret",
            format!("{origin}/v1beta"),
            &[],
            None,
            GoogleOptions {
                auth_mode: GoogleAuthMode::Bearer,
            },
            ResiliencePolicy::default(),
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .expect("provider");

        let compacted = provider
            .compact(
                ProviderCompactionRequest {
                    session_id: "sess-1".into(),
                    model: sample_request().model,
                    instructions: "Summarize.".into(),
                    compacted_prefix: Vec::new(),
                    messages: vec![Message::User(UserMessage::text("hello"))],
                    tools: Vec::new(),
                },
                CancellationToken::new(),
            )
            .await
            .expect("compact");

        assert_eq!(compacted.output.len(), 1);
        assert_eq!(compacted.output[0]["text"], "Compact summary.");
        let raw = captured.lock().await.clone();
        let head = String::from_utf8_lossy(&raw[..find_headers_end(&raw).unwrap()]);
        assert!(head.starts_with("POST /v1beta/models/gemini-2.5-pro:generateContent HTTP/1.1"));
    }

    #[tokio::test]
    async fn google_provider_retries_429_and_does_not_retry_400() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let sse_ok = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"ok\"}]},\"finishReason\":\"STOP\"}],\"responseId\":\"r1\"}\n\n";
        let ok_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{sse_ok}",
            sse_ok.len()
        );
        let rate_body =
            r#"{"error":{"code":429,"message":"Quota exceeded","status":"RESOURCE_EXHAUSTED"}}"#;
        let rate_resp = format!(
            "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 0\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{rate_body}",
            rate_body.len()
        );
        let bad_body =
            r#"{"error":{"code":400,"message":"Bad request","status":"INVALID_ARGUMENT"}}"#;
        let bad_resp = format!(
            "HTTP/1.1 400 Bad Request\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{bad_body}",
            bad_body.len()
        );

        let fast_policy = ResiliencePolicy {
            request_retry: crate::RetryPolicy {
                max_attempts: 3,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(5),
                deadline: Duration::from_secs(5),
                jitter_pct: 0,
            },
            ..ResiliencePolicy::default()
        };

        // Case 1: 429 then 200 succeeds on attempt 2
        let attempts_429 = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts_clone = attempts_429.clone();
        tokio::spawn(async move {
            for resp in [rate_resp, ok_resp] {
                let (mut socket, _) = listener.accept().await.unwrap();
                read_http_request(&mut socket).await.unwrap();
                attempts_clone.fetch_add(1, Ordering::SeqCst);
                socket.write_all(resp.as_bytes()).await.unwrap();
            }
        });
        let provider = GoogleProvider::new_with_headers_and_resilience(
            "secret",
            format!("http://{addr}"),
            &[],
            None,
            GoogleOptions::default(),
            fast_policy,
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .unwrap();
        let mut stream = provider
            .stream(sample_request(), CancellationToken::new())
            .await
            .unwrap();
        let events: Vec<_> = stream.by_ref().collect().await;
        assert_eq!(attempts_429.load(Ordering::SeqCst), 2);
        assert!(events.iter().all(Result::is_ok), "{events:?}");

        // Case 2: 400 INVALID_ARGUMENT fails fast with 1 attempt
        let attempts_400 = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts_clone = attempts_400.clone();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_http_request(&mut socket).await.unwrap();
            attempts_clone.fetch_add(1, Ordering::SeqCst);
            socket.write_all(bad_resp.as_bytes()).await.unwrap();
        });
        let provider = GoogleProvider::new_with_headers_and_resilience(
            "secret",
            format!("http://{addr}"),
            &[],
            None,
            GoogleOptions::default(),
            fast_policy,
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .unwrap();
        let mut stream = provider
            .stream(sample_request(), CancellationToken::new())
            .await
            .unwrap();
        let first = stream.next().await.expect("error item").unwrap_err();
        assert_eq!(first.kind, ProviderErrorKind::Fatal);
        assert_eq!(attempts_400.load(Ordering::SeqCst), 1);
    }

    #[tokio::test]
    async fn google_provider_rejects_truncated_stream_and_blocked_prompt() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::time::Duration;

        let fast_policy = ResiliencePolicy {
            request_retry: crate::RetryPolicy {
                max_attempts: 2,
                base_backoff: Duration::from_millis(1),
                max_backoff: Duration::from_millis(5),
                deadline: Duration::from_secs(5),
                jitter_pct: 0,
            },
            ..ResiliencePolicy::default()
        };

        // Case 1: partial text chunk followed by EOF with no finishReason must
        // end in a provider error, never MessageEnd.
        let truncated_sse = "data: {\"candidates\":[{\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"halfway\"}]}}],\"responseId\":\"r-trunc\"}\n\n";
        let truncated_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{truncated_sse}",
            truncated_sse.len()
        );
        let captured = Arc::new(tokio::sync::Mutex::new(Vec::new()));
        let origin = spawn_server(truncated_resp, captured).await;
        let provider = GoogleProvider::new_with_headers_and_resilience(
            "secret",
            origin,
            &[],
            None,
            GoogleOptions::default(),
            fast_policy,
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .unwrap();
        let items: Vec<_> = provider
            .stream(sample_request(), CancellationToken::new())
            .await
            .unwrap()
            .collect()
            .await;
        assert!(
            !items
                .iter()
                .any(|item| matches!(item, Ok(StreamEvent::MessageEnd { .. }))),
            "truncated stream must not emit MessageEnd: {items:?}"
        );
        let last_err = items
            .last()
            .expect("terminal item")
            .as_ref()
            .expect_err("truncated stream must end in error");
        assert_eq!(last_err.kind, ProviderErrorKind::Transient);
        assert!(last_err.message.contains("finishReason"));

        // Case 2: promptFeedback.blockReason surfaces as Fatal without retrying.
        let blocked_sse = "data: {\"promptFeedback\":{\"blockReason\":\"SAFETY\",\"blockReasonMessage\":\"blocked\"}}\n\n";
        let blocked_resp = format!(
            "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{blocked_sse}",
            blocked_sse.len()
        );
        let attempts = Arc::new(AtomicUsize::new(0));
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let attempts_clone = attempts.clone();
        tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            read_http_request(&mut socket).await.unwrap();
            attempts_clone.fetch_add(1, Ordering::SeqCst);
            socket.write_all(blocked_resp.as_bytes()).await.unwrap();
        });
        let provider = GoogleProvider::new_with_headers_and_resilience(
            "secret",
            format!("http://{addr}"),
            &[],
            None,
            GoogleOptions::default(),
            fast_policy,
            Arc::new(crate::DefaultProviderErrorClassifier),
        )
        .unwrap();
        let items: Vec<_> = provider
            .stream(sample_request(), CancellationToken::new())
            .await
            .unwrap()
            .collect()
            .await;
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
        assert!(matches!(
            &items[..],
            [Err(err)] if err.kind == ProviderErrorKind::Fatal && err.message.contains("SAFETY")
        ));
    }
}
