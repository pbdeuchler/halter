// pattern: Functional Core

use std::collections::HashMap;

use base64::Engine;
use halter_protocol::{
    ApiKind, AssistantPart, BlockId, Message, MessageId, ProviderCompactionRejected,
    ProviderCompactionRequest, ProviderCompactionResponse, ProviderError, ProviderKind,
    ProviderRequest, ReasoningEffort, StopReason, StreamEvent, ToolCallId, ToolName, ToolResult,
    ToolResultMessage, ToolSpec, Usage, UserPart,
};
use serde_json::{Map, Value, json};

use crate::codec_common::{
    canonical_tool_name, compacted_context_item, in_band_messages, leading_system_text,
    normalized_tool_call_id, render_compacted_prefix, render_compaction_messages,
    tool_name_for_provider,
};

/// Prefix for a thoughtSignature captured from a `thought: true` part.
const THOUGHT_SIG_PREFIX: &str = "google:thought:";
/// Prefix for a thoughtSignature attached to a `functionCall` part.
const CALL_SIG_PREFIX: &str = "google:call:";
/// Prefix for a thoughtSignature attached to a non-thought `text` part.
const TEXT_SIG_PREFIX: &str = "google:text:";
/// Google's documented sentinel allowing replay of tool calls that lack a
/// Gemini-issued thoughtSignature (for example after a provider switch or
/// from a transcript recorded under another dialect).
const SKIP_THOUGHT_SIGNATURE: &str = "skip_thought_signature_validator";

/// Validate and normalize the wire model name placed into
/// `/models/{model}:generateContent` and `:streamGenerateContent`.
pub(crate) fn wire_model_name(raw: &str) -> anyhow::Result<&str> {
    let trimmed = raw.trim();
    let bare = trimmed.strip_prefix("models/").unwrap_or(trimmed);
    if bare.is_empty() {
        anyhow::bail!("invalid google model name: model must not be empty");
    }
    if bare.chars().any(|ch| {
        ch.is_whitespace() || ch.is_control() || matches!(ch, '/' | ':' | '?' | '#' | '\\')
    }) {
        anyhow::bail!(
            "invalid google model name '{raw}': must be a single path segment without ':', '/', '?', '#', or whitespace"
        );
    }
    Ok(bare)
}

pub(crate) fn encode_stream_request(
    request: &ProviderRequest,
    temperature: Option<f32>,
) -> anyhow::Result<Value> {
    encode_request(request, temperature)
}

pub(crate) fn encode_request(
    request: &ProviderRequest,
    temperature: Option<f32>,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::GoogleGenerateContent {
        anyhow::bail!(
            "failed to encode google request: unsupported api kind '{}'",
            request.model.api_kind as u8
        );
    }
    let wire_model = wire_model_name(&request.model.model)?;

    let mut body = Map::new();
    if let Some(system) = encode_system_instruction(request) {
        body.insert("systemInstruction".to_owned(), system);
    }
    body.insert(
        "contents".to_owned(),
        Value::Array(encode_contents(request, wire_model)?),
    );
    if !request.tools.is_empty() {
        body.insert("tools".to_owned(), encode_tools(request));
        body.insert(
            "toolConfig".to_owned(),
            json!({
                "functionCallingConfig": {
                    "mode": "AUTO",
                }
            }),
        );
    }
    if let Some(generation_config) = encode_generation_config(
        request.model.max_output_tokens,
        temperature,
        request.model.reasoning,
    ) {
        body.insert("generationConfig".to_owned(), generation_config);
    }

    Ok(Value::Object(body))
}

pub(crate) fn encode_compaction_request(
    request: &ProviderCompactionRequest,
    temperature: Option<f32>,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::GoogleGenerateContent {
        anyhow::bail!("failed to encode google compaction request: unsupported api kind");
    }
    wire_model_name(&request.model.model)?;

    let mut system_sections = vec![request.instructions.trim().to_owned()];
    if let Some(compacted) = render_compacted_prefix(&request.compacted_prefix) {
        system_sections.push(compacted);
    }
    let system = system_sections
        .into_iter()
        .filter(|section| !section.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");

    let mut body = Map::new();
    if !system.is_empty() {
        body.insert(
            "systemInstruction".to_owned(),
            json!({ "parts": [{ "text": system }] }),
        );
    }
    body.insert(
        "contents".to_owned(),
        json!([
            {
                "role": "user",
                "parts": [
                    {
                        "text": render_compaction_messages(&request.messages),
                    }
                ],
            }
        ]),
    );
    if let Some(generation_config) = encode_generation_config(
        Some(request.model.max_output_tokens.unwrap_or(4096)),
        temperature,
        None,
    ) {
        body.insert("generationConfig".to_owned(), generation_config);
    }

    Ok(Value::Object(body))
}

pub(crate) fn decode_compaction_response(
    response: &Value,
) -> anyhow::Result<ProviderCompactionResponse> {
    let usage = response
        .get("usageMetadata")
        .map(decode_usage)
        .unwrap_or_default();
    if let Some(blocked) = prompt_block_reason(response) {
        return Err(ProviderCompactionRejected {
            reason: format!(
                "failed to decode google compaction response: prompt blocked ({blocked})"
            ),
            text: String::new(),
            usage,
        }
        .into());
    }
    let candidate = response.pointer("/candidates/0");
    let finish_reason = candidate
        .and_then(|c| c.get("finishReason"))
        .and_then(Value::as_str);
    let text = candidate
        .and_then(|c| c.pointer("/content/parts"))
        .and_then(Value::as_array)
        .map(|parts| {
            parts
                .iter()
                .filter(|part| part.get("thought").and_then(Value::as_bool) != Some(true))
                .filter_map(|part| part.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("")
        })
        .unwrap_or_default();

    if finish_reason != Some("STOP") {
        return Err(ProviderCompactionRejected {
            reason: format!(
                "failed to decode google compaction response: finishReason {}",
                finish_reason.unwrap_or("missing")
            ),
            text,
            usage,
        }
        .into());
    }
    if text.trim().is_empty() {
        return Ok(ProviderCompactionResponse {
            output: Vec::new(),
            usage,
        });
    }

    Ok(ProviderCompactionResponse {
        output: vec![compacted_context_item(text)],
        usage,
    })
}

fn prompt_block_reason(payload: &Value) -> Option<String> {
    let reason = payload
        .pointer("/promptFeedback/blockReason")
        .and_then(Value::as_str)
        .filter(|r| !r.is_empty() && *r != "BLOCK_REASON_UNSPECIFIED")?;
    let detail = payload
        .pointer("/promptFeedback/blockReasonMessage")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty());
    Some(match detail {
        Some(message) => format!("{reason}: {message}"),
        None => reason.to_owned(),
    })
}

fn encode_system_instruction(request: &ProviderRequest) -> Option<Value> {
    let sections = [
        Some(request.prompt.rendered_prefix.trim().to_owned()),
        render_compacted_prefix(&request.compacted_prefix),
    ]
    .into_iter()
    .flatten()
    .chain(leading_system_text(&request.messages).map(str::to_owned))
    .filter(|text| !text.is_empty())
    .collect::<Vec<_>>();
    (!sections.is_empty()).then(|| {
        json!({
            "parts": [{ "text": sections.join("\n\n") }]
        })
    })
}

fn encode_contents(request: &ProviderRequest, wire_model: &str) -> anyhow::Result<Vec<Value>> {
    // Gemini's `functionResponse` requires the tool's wire name; recover it
    // from the matching `ToolCall` in the transcript.
    let mut call_names: HashMap<String, String> = HashMap::new();
    for message in &request.messages {
        if let Message::Assistant(assistant) = message {
            for part in &assistant.parts {
                if let AssistantPart::ToolCall(call) = part {
                    call_names.insert(
                        normalized_tool_call_id(&call.id),
                        tool_name_for_provider(
                            &call.name,
                            &request.tools,
                            request.model.provider_kind,
                        ),
                    );
                }
            }
        }
    }

    let mut encoded = Vec::new();
    let mut pending_tool_results = Vec::new();

    for message in in_band_messages(&request.messages, 0) {
        match message {
            Message::System(system) => {
                flush_tool_results(&mut encoded, &mut pending_tool_results);
                encoded.push(json!({
                    "role": "user",
                    "parts": [{
                        "text": format!("<system-reminder>\n{}\n</system-reminder>", system.text),
                    }],
                }));
            }
            Message::User(user) => {
                let parts = encode_user_parts(&user.parts);
                if !parts.is_empty() {
                    flush_tool_results(&mut encoded, &mut pending_tool_results);
                    encoded.push(json!({
                        "role": "user",
                        "parts": parts,
                    }));
                }
            }
            Message::Assistant(assistant) => {
                flush_tool_results(&mut encoded, &mut pending_tool_results);
                let parts = encode_assistant_parts(request, assistant, wire_model);
                if !parts.is_empty() {
                    encoded.push(json!({
                        "role": "model",
                        "parts": parts,
                    }));
                }
            }
            Message::Tool(tool) => {
                pending_tool_results.push(encode_tool_result(tool, &call_names));
            }
        }
    }

    flush_tool_results(&mut encoded, &mut pending_tool_results);
    Ok(encoded)
}

fn encode_user_parts(parts: &[UserPart]) -> Vec<Value> {
    parts
        .iter()
        .filter(|part| !matches!(part, UserPart::Text { text } if text.is_empty()))
        .map(|part| match part {
            UserPart::Text { text } => json!({ "text": text }),
            UserPart::Image { media_type, data } | UserPart::Document { media_type, data } => {
                json!({
                    "inlineData": {
                        "mimeType": media_type,
                        "data": base64::engine::general_purpose::STANDARD.encode(data),
                    }
                })
            }
        })
        .collect()
}

fn encode_assistant_parts(
    request: &ProviderRequest,
    message: &halter_protocol::AssistantMessage,
    wire_model: &str,
) -> Vec<Value> {
    let same_origin = message.replay_meta.provider_name.as_ref() == Some(&request.model.provider)
        && message
            .replay_meta
            .wire_model
            .as_deref()
            .is_none_or(|recorded| recorded == wire_model);

    let mut parts: Vec<Value> = Vec::new();
    let mut pending_call_sig: Option<String> = None;
    let mut first_call_seen = false;

    for part in &message.parts {
        match part {
            AssistantPart::Text { text } if !text.is_empty() => {
                parts.push(json!({ "text": text }));
            }
            AssistantPart::Text { .. } => {}
            AssistantPart::Thinking(block) if same_origin => {
                if let Some(sig) = block
                    .signature
                    .as_deref()
                    .and_then(|s| s.strip_prefix(CALL_SIG_PREFIX))
                {
                    if !sig.is_empty() {
                        pending_call_sig = Some(sig.to_owned());
                    }
                } else if let Some(sig) = block
                    .signature
                    .as_deref()
                    .and_then(|s| s.strip_prefix(TEXT_SIG_PREFIX))
                {
                    if !sig.is_empty() {
                        // Attach to the immediately preceding non-thought text
                        // part when it has no signature yet; otherwise emit an
                        // empty text carrier matching Gemini's own stream shape.
                        let attached =
                            parts
                                .last_mut()
                                .and_then(Value::as_object_mut)
                                .is_some_and(|last| {
                                    if last.contains_key("text")
                                        && last.get("thought").and_then(Value::as_bool)
                                            != Some(true)
                                        && !last.contains_key("thoughtSignature")
                                    {
                                        last.insert(
                                            "thoughtSignature".to_owned(),
                                            Value::String(sig.to_owned()),
                                        );
                                        true
                                    } else {
                                        false
                                    }
                                });
                        if !attached {
                            parts.push(json!({
                                "text": "",
                                "thoughtSignature": sig,
                            }));
                        }
                    }
                } else if let Some(sig) = block
                    .signature
                    .as_deref()
                    .and_then(|s| s.strip_prefix(THOUGHT_SIG_PREFIX))
                {
                    let mut encoded = Map::new();
                    encoded.insert("text".to_owned(), json!(block.text));
                    encoded.insert("thought".to_owned(), Value::Bool(true));
                    if !sig.is_empty() {
                        encoded
                            .insert("thoughtSignature".to_owned(), Value::String(sig.to_owned()));
                    }
                    parts.push(Value::Object(encoded));
                } else if !block.text.is_empty() && block.signature.is_none() {
                    parts.push(json!({
                        "text": block.text,
                        "thought": true,
                    }));
                }
            }
            AssistantPart::Thinking(_) => {}
            AssistantPart::ToolCall(call) => {
                let mut wire_part = Map::new();
                let args = if call.arguments.is_object() {
                    call.arguments.clone()
                } else {
                    json!({})
                };
                wire_part.insert(
                    "functionCall".to_owned(),
                    json!({
                        "id": normalized_tool_call_id(&call.id),
                        "name": tool_name_for_provider(
                            &call.name,
                            &request.tools,
                            request.model.provider_kind,
                        ),
                        "args": args,
                    }),
                );
                if let Some(sig) = pending_call_sig.take() {
                    wire_part.insert("thoughtSignature".to_owned(), Value::String(sig));
                } else if !first_call_seen {
                    // Thinking-enabled Gemini models reject a turn's first
                    // functionCall if it lacks a thoughtSignature. When
                    // replaying history from another model or dialect,
                    // Google's documented sentinel keeps the turn valid.
                    wire_part.insert(
                        "thoughtSignature".to_owned(),
                        Value::String(SKIP_THOUGHT_SIGNATURE.to_owned()),
                    );
                }
                first_call_seen = true;
                parts.push(Value::Object(wire_part));
            }
        }
    }

    parts
}

fn encode_tool_result(message: &ToolResultMessage, call_names: &HashMap<String, String>) -> Value {
    let call_id = normalized_tool_call_id(&message.call_id);
    let name = call_names
        .get(&call_id)
        .map(String::as_str)
        .unwrap_or("tool");
    let response = if message.error.is_some() {
        let error_text = match (&message.content, &message.error) {
            (ToolResult::Empty, Some(error)) => error.message.as_str().into(),
            _ => message.to_model_string(),
        };
        json!({ "error": error_text })
    } else {
        json!({ "output": message.to_model_string() })
    };
    json!({
        "functionResponse": {
            "id": call_id,
            "name": name,
            "response": response,
        }
    })
}

fn flush_tool_results(encoded: &mut Vec<Value>, pending_tool_results: &mut Vec<Value>) {
    if pending_tool_results.is_empty() {
        return;
    }
    encoded.push(json!({
        "role": "user",
        "parts": std::mem::take(pending_tool_results),
    }));
}

fn encode_tools(request: &ProviderRequest) -> Value {
    let declarations: Vec<Value> = request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "name": tool_name_for_provider(&tool.name, &request.tools, request.model.provider_kind),
                "description": tool.description,
                "parametersJsonSchema": tool.input_schema,
            })
        })
        .collect();
    json!([{ "functionDeclarations": declarations }])
}

fn encode_generation_config(
    max_output_tokens: Option<u32>,
    temperature: Option<f32>,
    reasoning: Option<ReasoningEffort>,
) -> Option<Value> {
    let mut config = Map::new();
    if let Some(max_output_tokens) = max_output_tokens {
        config.insert("maxOutputTokens".to_owned(), json!(max_output_tokens));
    }
    if let Some(temperature) = temperature {
        config.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(thinking_config) = encode_thinking_config(reasoning) {
        config.insert("thinkingConfig".to_owned(), thinking_config);
    }
    (!config.is_empty()).then_some(Value::Object(config))
}

fn encode_thinking_config(reasoning: Option<ReasoningEffort>) -> Option<Value> {
    let level = match reasoning? {
        // Gemini rejects `thinkingLevel: "NONE"` and newer models reject
        // `thinkingBudget: 0`; omitting `thinkingConfig` matches
        // `anthropic_codec`'s `ReasoningEffort::None` handling.
        ReasoningEffort::None => return None,
        ReasoningEffort::Minimal => "MINIMAL",
        ReasoningEffort::Low => "LOW",
        ReasoningEffort::Medium => "MEDIUM",
        ReasoningEffort::High => "HIGH",
        ReasoningEffort::Xhigh => "XHIGH",
        ReasoningEffort::Max => "MAX",
    };
    Some(json!({
        "thinkingLevel": level,
        "includeThoughts": true,
    }))
}

fn has_usage_counts(usage: &Value) -> bool {
    const COUNT_KEYS: [&str; 6] = [
        "promptTokenCount",
        "candidatesTokenCount",
        "thoughtsTokenCount",
        "toolUsePromptTokenCount",
        "cachedContentTokenCount",
        "totalTokenCount",
    ];
    usage
        .as_object()
        .is_some_and(|map| COUNT_KEYS.iter().any(|k| map.contains_key(*k)))
}

fn decode_usage(usage: &Value) -> Usage {
    let field = |name: &str| usage.get(name).and_then(Value::as_u64).unwrap_or_default();
    // Gemini reports `promptTokenCount` including `cachedContentTokenCount`,
    // and reports `thoughtsTokenCount` separately from `candidatesTokenCount`.
    let output_tokens = field("candidatesTokenCount")
        .saturating_add(field("thoughtsTokenCount"))
        .saturating_add(field("toolUsePromptTokenCount"));
    Usage {
        input_tokens: field("promptTokenCount"),
        output_tokens,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: field("cachedContentTokenCount"),
    }
}

fn decode_stop_reason(finish_reason: Option<&str>, saw_tool_call: bool) -> StopReason {
    if saw_tool_call {
        return StopReason::ToolUse;
    }
    match finish_reason {
        Some("MAX_TOKENS") => StopReason::MaxTokens,
        Some(
            "SAFETY"
            | "RECITATION"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "MALFORMED_FUNCTION_CALL"
            | "UNEXPECTED_TOOL_CALL"
            | "TOO_MANY_TOOL_CALLS"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT"
            | "IMAGE_RECITATION",
        ) => StopReason::Error,
        _ => StopReason::EndTurn,
    }
}

#[derive(Debug, Clone)]
enum ActiveBlock {
    Text {
        id: BlockId,
    },
    Thinking {
        id: BlockId,
        signature: Option<String>,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct GoogleStreamDecoder {
    tool_specs: Vec<ToolSpec>,
    provider_kind: ProviderKind,
    message_id: Option<MessageId>,
    response_id: Option<String>,
    active_block: Option<ActiveBlock>,
    saw_tool_call: bool,
    finished: bool,
    last_usage: Option<Usage>,
}

impl GoogleStreamDecoder {
    pub(crate) fn new(request: &ProviderRequest) -> Self {
        Self {
            tool_specs: request.tools.clone(),
            provider_kind: request.model.provider_kind,
            message_id: None,
            response_id: None,
            active_block: None,
            saw_tool_call: false,
            finished: false,
            last_usage: None,
        }
    }

    pub(crate) fn decode(&mut self, event: &Value) -> anyhow::Result<Vec<StreamEvent>> {
        if let Some(error_obj) = event.get("error") {
            let status_code = error_obj
                .get("code")
                .and_then(Value::as_u64)
                .and_then(|c| u16::try_from(c).ok());
            let status_tag = error_obj.get("status").and_then(Value::as_str);
            let message = error_obj
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("google stream error");
            let retryability =
                crate::openai_error::classify_error_payload(status_code, status_tag, message);
            self.finished = true;
            return Ok(vec![StreamEvent::Error {
                error: ProviderError::with_kind(
                    format!("failed to execute provider request: {message}"),
                    retryability.kind,
                )
                .with_backoff_hint(retryability.backoff_hint),
            }]);
        }

        if self.finished {
            return Ok(Vec::new());
        }

        if let Some(blocked) = prompt_block_reason(event) {
            self.finished = true;
            return Ok(vec![StreamEvent::Error {
                error: ProviderError::with_kind(
                    format!(
                        "failed to execute provider request: google prompt blocked ({blocked})"
                    ),
                    halter_protocol::ProviderErrorKind::Fatal,
                ),
            }]);
        }

        let mut events = Vec::new();
        if self.message_id.is_none() {
            let response_id = event
                .get("responseId")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let message_id = response_id
                .as_deref()
                .map(MessageId::from)
                .unwrap_or_default();
            self.response_id = response_id;
            self.message_id = Some(message_id.clone());
            events.push(StreamEvent::MessageStart { id: message_id });
        }

        if let Some(usage_meta) = event.get("usageMetadata")
            && has_usage_counts(usage_meta)
        {
            self.last_usage = Some(decode_usage(usage_meta));
        }

        if let Some(candidate) = event.pointer("/candidates/0") {
            if let Some(parts) = candidate
                .pointer("/content/parts")
                .and_then(Value::as_array)
            {
                for part in parts {
                    self.decode_part(part, &mut events);
                }
            }
            if let Some(reason) = candidate
                .get("finishReason")
                .and_then(Value::as_str)
                .filter(|r| !r.is_empty() && *r != "FINISH_REASON_UNSPECIFIED")
            {
                events.extend(self.finalize(reason));
            }
        }

        Ok(events)
    }

    /// Verify the SSE stream reached a protocol terminal before EOF. An empty
    /// stream or a stream truncated before a candidate `finishReason` surfaces
    /// a transient provider error rather than fabricating `EndTurn`.
    pub(crate) fn finish(&mut self) -> Vec<Result<StreamEvent, ProviderError>> {
        if self.finished {
            return Vec::new();
        }
        self.finished = true;
        let message = if self.message_id.is_none() {
            "google stream ended before emitting any response chunks"
        } else {
            "google stream ended before receiving a terminal finishReason"
        };
        vec![Err(ProviderError::with_kind(
            message,
            halter_protocol::ProviderErrorKind::Transient,
        ))]
    }

    fn decode_part(&mut self, part: &Value, events: &mut Vec<StreamEvent>) {
        let sig = part
            .get("thoughtSignature")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());

        if part.get("thought").and_then(Value::as_bool) == Some(true) {
            if !matches!(self.active_block, Some(ActiveBlock::Thinking { .. })) {
                self.close_active_block(events);
                let id = BlockId::new();
                self.active_block = Some(ActiveBlock::Thinking {
                    id: id.clone(),
                    signature: None,
                });
                events.push(StreamEvent::ThinkingStart { id });
            }
            if let Some(ActiveBlock::Thinking { id, signature }) = &mut self.active_block {
                if let Some(text) = part.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    events.push(StreamEvent::ThinkingDelta {
                        id: id.clone(),
                        delta: text.to_owned(),
                    });
                }
                if let Some(sig) = sig {
                    *signature = Some(format!("{THOUGHT_SIG_PREFIX}{sig}"));
                }
            }
            return;
        }

        if let Some(fc) = part.get("functionCall") {
            self.close_active_block(events);
            self.saw_tool_call = true;
            if let Some(sig) = sig {
                let sig_id = BlockId::new();
                events.push(StreamEvent::ThinkingStart { id: sig_id.clone() });
                events.push(StreamEvent::ThinkingEnd {
                    id: sig_id,
                    signature: Some(format!("{CALL_SIG_PREFIX}{sig}")),
                });
            }
            let block_id = BlockId::new();
            let tool_call_id = fc
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .map(ToolCallId::from)
                .unwrap_or_default();
            let name = fc
                .get("name")
                .and_then(Value::as_str)
                .map(|name| canonical_tool_name(name, &self.tool_specs, self.provider_kind))
                .unwrap_or_else(|| ToolName::from("tool"));
            let args = fc
                .get("args")
                .filter(|v| !v.is_null())
                .cloned()
                .unwrap_or_else(|| json!({}))
                .to_string();
            events.push(StreamEvent::ToolCallStart {
                id: block_id.clone(),
                tool_call_id,
                name,
            });
            events.push(StreamEvent::ToolArgsDelta {
                id: block_id.clone(),
                delta: args,
            });
            events.push(StreamEvent::ToolCallEnd { id: block_id });
            return;
        }

        if let Some(text) = part.get("text").and_then(Value::as_str) {
            if matches!(self.active_block, Some(ActiveBlock::Thinking { .. })) {
                self.close_active_block(events);
            }
            if !text.is_empty() {
                if !matches!(self.active_block, Some(ActiveBlock::Text { .. })) {
                    let id = BlockId::new();
                    self.active_block = Some(ActiveBlock::Text { id: id.clone() });
                    events.push(StreamEvent::TextStart { id });
                }
                if let Some(ActiveBlock::Text { id }) = &self.active_block {
                    events.push(StreamEvent::TextDelta {
                        id: id.clone(),
                        delta: text.to_owned(),
                    });
                }
            }
            if let Some(sig) = sig {
                self.close_active_block(events);
                let sig_id = BlockId::new();
                events.push(StreamEvent::ThinkingStart { id: sig_id.clone() });
                events.push(StreamEvent::ThinkingEnd {
                    id: sig_id,
                    signature: Some(format!("{TEXT_SIG_PREFIX}{sig}")),
                });
            }
        }
    }

    fn close_active_block(&mut self, events: &mut Vec<StreamEvent>) {
        match self.active_block.take() {
            Some(ActiveBlock::Text { id }) => events.push(StreamEvent::TextEnd { id }),
            Some(ActiveBlock::Thinking { id, signature }) => {
                events.push(StreamEvent::ThinkingEnd { id, signature });
            }
            None => {}
        }
    }

    fn finalize(&mut self, finish_reason: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.close_active_block(&mut events);
        if let Some(usage) = self.last_usage.take() {
            events.push(StreamEvent::UsageUpdate { usage });
        }
        let message_id = self.message_id.clone().unwrap_or_default();
        events.push(StreamEvent::MessageEnd {
            id: message_id,
            stop_reason: decode_stop_reason(Some(finish_reason), self.saw_tool_call),
            response_id: self.response_id.clone(),
        });
        self.finished = true;
        events
    }
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use chrono::Utc;
    use halter_protocol::{
        AssembledPrompt, AssistantMessage, CacheBreakpoints, ModelId, ModelRole, ProviderErrorKind,
        ProviderName, ReplayMeta, ResolvedModel, SystemMessage, ThinkingBlock, ToolAlias, ToolCall,
        ToolCapabilities, ToolConcurrency, ToolError, TurnId, UserMessage,
    };
    use indexmap::IndexMap;

    use super::*;

    fn sample_request() -> ProviderRequest {
        let mut provider_aliases = IndexMap::new();
        provider_aliases.insert(ProviderKind::Google, ToolAlias::from("fs_read"));
        ProviderRequest {
            session_id: "sess-1".into(),
            turn_id: TurnId::from("turn-1"),
            model: ResolvedModel {
                role: ModelRole::Default,
                id: ModelId::from("google:gemini-2.5-pro"),
                provider: ProviderName::from("google"),
                provider_kind: ProviderKind::Google,
                api_kind: ApiKind::GoogleGenerateContent,
                model: "gemini-2.5-pro".to_owned(),
                max_input_tokens: Some(1_048_576),
                max_output_tokens: Some(65_536),
                reasoning: Some(ReasoningEffort::Medium),
                tokens_per_minute: None,
            },
            prompt: AssembledPrompt {
                segments: Vec::new(),
                transcript: Vec::new(),
                ordered_segments: Vec::new(),
                prefix_cache_key: "prefix-1".to_owned(),
                rendered_prefix: "You are helpful.".to_owned(),
                rendered_transcript: String::new(),
                rendered: String::new(),
                cache_breakpoints: CacheBreakpoints::default(),
                system_segment_count: 0,
                skill_segment_count: 0,
            },
            compacted_prefix: Vec::new(),
            messages: vec![Message::User(UserMessage::text("hello"))],
            tools: vec![ToolSpec {
                name: ToolName::from("read_file"),
                provider_aliases,
                description: "Read a file".to_owned(),
                input_schema: json!({
                    "$schema": "http://json-schema.org/draft-07/schema#",
                    "type": "object",
                    "properties": { "path": { "type": "string" } },
                    "required": ["path"],
                    "additionalProperties": false,
                }),
                capabilities: ToolCapabilities::default(),
                concurrency: ToolConcurrency::ReadOnly,
            }],
            previous_response_id: None,
            new_messages_start: 0,
        }
    }

    #[test]
    fn wire_model_name_accepts_valid_and_rejects_malformed() {
        let cases: &[(&str, Result<&str, &str>)] = &[
            ("gemini-2.5-pro", Ok("gemini-2.5-pro")),
            ("models/gemini-2.5-flash", Ok("gemini-2.5-flash")),
            ("  gemini-2.5-flash-lite  ", Ok("gemini-2.5-flash-lite")),
            ("", Err("must not be empty")),
            ("models/", Err("must not be empty")),
            ("google:gemini-2.5-pro", Err("single path segment")),
            ("../etc/passwd", Err("single path segment")),
            ("gemini?alt=sse", Err("single path segment")),
            ("gemini#frag", Err("single path segment")),
            ("gemini 2.5", Err("single path segment")),
        ];
        for (input, want) in cases {
            let got = wire_model_name(input);
            match want {
                Ok(expected) => assert_eq!(got.as_deref().unwrap(), *expected, "input={input}"),
                Err(needle) => {
                    let msg = got.unwrap_err().to_string();
                    assert!(
                        msg.contains(needle),
                        "input={input}: '{msg}' lacks '{needle}'"
                    );
                }
            }
        }
    }

    #[test]
    fn encode_request_maps_system_tools_media_and_thinking_levels() {
        let cases: &[(Option<ReasoningEffort>, Option<&str>)] = &[
            (None, None),
            (Some(ReasoningEffort::None), None),
            (Some(ReasoningEffort::Minimal), Some("MINIMAL")),
            (Some(ReasoningEffort::Low), Some("LOW")),
            (Some(ReasoningEffort::Medium), Some("MEDIUM")),
            (Some(ReasoningEffort::High), Some("HIGH")),
            (Some(ReasoningEffort::Xhigh), Some("XHIGH")),
            (Some(ReasoningEffort::Max), Some("MAX")),
        ];
        for (effort, expected_level) in cases {
            let mut req = sample_request();
            req.model.reasoning = *effort;
            let body = encode_request(&req, Some(0.25)).expect("encode");
            assert_eq!(
                body["systemInstruction"]["parts"][0]["text"],
                "You are helpful."
            );
            assert_eq!(body["generationConfig"]["maxOutputTokens"], 65_536);
            assert_eq!(body["generationConfig"]["temperature"], 0.25);
            assert_eq!(
                body["tools"][0]["functionDeclarations"][0]["name"],
                "fs_read"
            );
            assert_eq!(
                body["tools"][0]["functionDeclarations"][0]["parametersJsonSchema"]["additionalProperties"],
                false
            );
            assert_eq!(body["toolConfig"]["functionCallingConfig"]["mode"], "AUTO");
            match expected_level {
                Some(level) => {
                    assert_eq!(
                        body["generationConfig"]["thinkingConfig"],
                        json!({ "thinkingLevel": level, "includeThoughts": true }),
                        "effort={effort:?}"
                    );
                }
                None => {
                    assert!(
                        body["generationConfig"].get("thinkingConfig").is_none(),
                        "effort={effort:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn encode_request_handles_multimodal_user_parts_and_compacted_prefix() {
        let mut req = sample_request();
        req.compacted_prefix = vec![compacted_context_item("Earlier summary.".into())];
        req.messages = vec![
            Message::System(SystemMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                text: "Leading rule.".into(),
            }),
            Message::User(UserMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![
                    UserPart::Text {
                        text: "Inspect these.".into(),
                    },
                    UserPart::Image {
                        media_type: "image/png".into(),
                        data: Bytes::from_static(b"\x89PNG"),
                    },
                    UserPart::Document {
                        media_type: "application/pdf".into(),
                        data: Bytes::from_static(b"%PDF"),
                    },
                ],
            }),
        ];

        let body = encode_request(&req, None).expect("encode");
        let sys = body["systemInstruction"]["parts"][0]["text"]
            .as_str()
            .unwrap();
        assert!(sys.contains("You are helpful."));
        assert!(sys.contains("<compacted_context>\nEarlier summary.\n</compacted_context>"));
        assert!(sys.contains("Leading rule."));

        let parts = body["contents"][0]["parts"].as_array().unwrap();
        assert_eq!(parts.len(), 3);
        assert_eq!(parts[0], json!({ "text": "Inspect these." }));
        assert_eq!(parts[1]["inlineData"]["mimeType"], "image/png");
        assert_eq!(parts[2]["inlineData"]["mimeType"], "application/pdf");
    }

    #[test]
    fn encode_request_replays_thought_signatures_and_falls_back_on_foreign_calls() {
        let mut req = sample_request();
        req.messages = vec![
            Message::User(UserMessage::text("run two calls")),
            // Same-origin model turn with thought, text+sig, and parallel tool calls
            Message::Assistant(AssistantMessage {
                id: MessageId::from("m1"),
                created_at: Utc::now(),
                parts: vec![
                    AssistantPart::Thinking(ThinkingBlock {
                        text: "thinking...".into(),
                        signature: Some("google:thought:sig-t1".into()),
                    }),
                    AssistantPart::Text {
                        text: "calling tools".into(),
                    },
                    AssistantPart::Thinking(ThinkingBlock {
                        text: String::new(),
                        signature: Some("google:call:sig-c1".into()),
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: ToolCallId::from("call_1"),
                        name: ToolName::from("read_file"),
                        arguments: json!({ "path": "a.txt" }),
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: ToolCallId::from("call_2"),
                        name: ToolName::from("read_file"),
                        arguments: json!({ "path": "b.txt" }),
                    }),
                ],
                stop_reason: Some(StopReason::ToolUse),
                usage: None,
                replay_meta: ReplayMeta {
                    provider_name: Some(ProviderName::from("google")),
                    model: Some(ModelId::from("google:gemini-2.5-pro")),
                    wire_model: Some("gemini-2.5-pro".into()),
                },
            }),
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("call_1"),
                content: ToolResult::Text {
                    text: "contents-a".into(),
                },
                error: None,
                created_at: Utc::now(),
            }),
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("call_2"),
                content: ToolResult::Empty,
                error: Some(ToolError::new("not found")),
                created_at: Utc::now(),
            }),
            // Foreign-origin turn: its signature must be ignored and its first
            // functionCall must carry the skip sentinel.
            Message::Assistant(AssistantMessage {
                id: MessageId::from("m2"),
                created_at: Utc::now(),
                parts: vec![
                    AssistantPart::Thinking(ThinkingBlock {
                        text: "foreign".into(),
                        signature: Some("anthropic-sig".into()),
                    }),
                    AssistantPart::ToolCall(ToolCall {
                        id: ToolCallId::from("call_3"),
                        name: ToolName::from("read_file"),
                        arguments: json!({ "path": "c.txt" }),
                    }),
                ],
                stop_reason: Some(StopReason::ToolUse),
                usage: None,
                replay_meta: ReplayMeta {
                    provider_name: Some(ProviderName::from("anthropic")),
                    model: Some(ModelId::from("claude-sonnet-4-5")),
                    wire_model: Some("claude-sonnet-4-5".into()),
                },
            }),
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("call_3"),
                content: ToolResult::Text { text: "ok".into() },
                error: None,
                created_at: Utc::now(),
            }),
        ];

        let body = encode_request(&req, None).expect("encode");
        let contents = body["contents"].as_array().unwrap();
        assert_eq!(contents.len(), 5);

        // Turn 1 model parts
        let m1_parts = contents[1]["parts"].as_array().unwrap();
        assert_eq!(
            m1_parts[0],
            json!({ "text": "thinking...", "thought": true, "thoughtSignature": "sig-t1" })
        );
        assert_eq!(m1_parts[1], json!({ "text": "calling tools" }));
        assert_eq!(m1_parts[2]["functionCall"]["name"], "fs_read");
        assert_eq!(m1_parts[2]["functionCall"]["id"], "call_1");
        assert_eq!(m1_parts[2]["thoughtSignature"], "sig-c1");
        // Second parallel call in the same turn needs no signature
        assert_eq!(m1_parts[3]["functionCall"]["id"], "call_2");
        assert!(m1_parts[3].get("thoughtSignature").is_none());

        // Turn 1 batched tool responses
        let t1_parts = contents[2]["parts"].as_array().unwrap();
        assert_eq!(contents[2]["role"], "user");
        assert_eq!(t1_parts.len(), 2);
        assert_eq!(
            t1_parts[0],
            json!({
                "functionResponse": {
                    "id": "call_1",
                    "name": "fs_read",
                    "response": { "output": "contents-a" }
                }
            })
        );
        assert_eq!(
            t1_parts[1],
            json!({
                "functionResponse": {
                    "id": "call_2",
                    "name": "fs_read",
                    "response": { "error": "not found" }
                }
            })
        );

        // Foreign turn skips foreign thinking and stamps skip sentinel on call_3
        let m2_parts = contents[3]["parts"].as_array().unwrap();
        assert_eq!(m2_parts.len(), 1);
        assert_eq!(m2_parts[0]["thoughtSignature"], SKIP_THOUGHT_SIGNATURE);
    }

    #[test]
    fn stream_decoder_decodes_thoughts_text_parallel_calls_and_usage() {
        let req = sample_request();
        let mut decoder = GoogleStreamDecoder::new(&req);
        let chunks = vec![
            json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "step 1", "thought": true }] }
                }],
                "usageMetadata": { "trafficType": "ON_DEMAND" },
                "responseId": "resp-1"
            }),
            json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "answer" }] }
                }],
                "responseId": "resp-1"
            }),
            json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [
                            {
                                "functionCall": { "name": "fs_read", "args": { "path": "a.rs" }, "id": "call_a" },
                                "thoughtSignature": "sig-call-a"
                            },
                            {
                                "functionCall": { "name": "fs_read", "args": { "path": "b.rs" }, "id": "call_b" }
                            }
                        ]
                    }
                }],
                "responseId": "resp-1"
            }),
            json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "" }] },
                    "finishReason": "STOP"
                }],
                "usageMetadata": {
                    "promptTokenCount": 110,
                    "candidatesTokenCount": 20,
                    "thoughtsTokenCount": 40,
                    "cachedContentTokenCount": 50,
                    "totalTokenCount": 170
                },
                "responseId": "resp-1"
            }),
        ];

        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(decoder.decode(&chunk).expect("decode chunk"));
        }
        assert!(decoder.finish().is_empty(), "already finalized on STOP");

        assert!(matches!(&events[0], StreamEvent::MessageStart { id } if id.0 == "resp-1"));
        assert!(
            events.iter().any(
                |e| matches!(e, StreamEvent::ThinkingDelta { delta, .. } if delta == "step 1")
            )
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, StreamEvent::TextDelta { delta, .. } if delta == "answer"))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::ThinkingEnd { signature: Some(sig), .. } if sig == "google:call:sig-call-a"
        )));
        let tool_starts: Vec<_> = events
            .iter()
            .filter_map(|e| match e {
                StreamEvent::ToolCallStart {
                    tool_call_id, name, ..
                } => Some((tool_call_id.0.as_str(), name.0.as_str())),
                _ => None,
            })
            .collect();
        assert_eq!(
            tool_starts,
            vec![("call_a", "read_file"), ("call_b", "read_file")]
        );
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::UsageUpdate { usage }
            if usage.input_tokens == 110
                && usage.output_tokens == 60
                && usage.cache_read_input_tokens == 50
        )));
        assert!(matches!(
            events.last(),
            Some(StreamEvent::MessageEnd {
                id,
                stop_reason: StopReason::ToolUse,
                response_id: Some(resp),
            }) if id.0 == "resp-1" && resp == "resp-1"
        ));
    }

    #[test]
    fn stream_decoder_classifies_in_band_errors_and_empty_eof() {
        let req = sample_request();
        let cases: &[(Value, ProviderErrorKind)] = &[
            (
                json!({"error": {"code": 429, "message": "Quota", "status": "RESOURCE_EXHAUSTED"}}),
                ProviderErrorKind::RateLimited,
            ),
            (
                json!({"error": {"code": 503, "message": "Overloaded", "status": "UNAVAILABLE"}}),
                ProviderErrorKind::Transient,
            ),
            (
                json!({"error": {"code": 400, "message": "Bad arg", "status": "INVALID_ARGUMENT"}}),
                ProviderErrorKind::Fatal,
            ),
        ];
        for (payload, expected_kind) in cases {
            let mut decoder = GoogleStreamDecoder::new(&req);
            let events = decoder.decode(payload).expect("decode error");
            assert!(
                matches!(&events[..], [StreamEvent::Error { error }] if error.kind == *expected_kind),
                "payload={payload}: got {events:?}"
            );
        }

        let mut empty_decoder = GoogleStreamDecoder::new(&req);
        let tail = empty_decoder.finish();
        assert!(matches!(
            &tail[..],
            [Err(error)] if error.kind == ProviderErrorKind::Transient
        ));

        // Partial stream truncated before a terminal finishReason must error
        // rather than fabricating EndTurn.
        let mut truncated_decoder = GoogleStreamDecoder::new(&req);
        let chunk_events = truncated_decoder
            .decode(&json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "partial answer" }] },
                    "finishReason": "FINISH_REASON_UNSPECIFIED"
                }],
                "responseId": "r-trunc"
            }))
            .expect("decode partial chunk");
        assert!(
            !chunk_events
                .iter()
                .any(|e| matches!(e, StreamEvent::MessageEnd { .. }))
        );
        let eof_events = truncated_decoder.finish();
        assert!(
            matches!(
                &eof_events[..],
                [Err(error)]
                    if error.kind == ProviderErrorKind::Transient
                        && error.message.contains("finishReason")
            ),
            "truncated stream must fail with transient error: {eof_events:?}"
        );
        assert!(truncated_decoder.finish().is_empty());

        // promptFeedback.blockReason must surface as a Fatal provider error
        // without emitting MessageStart.
        for (payload, needle) in [
            (
                json!({
                    "promptFeedback": {
                        "blockReason": "SAFETY",
                        "blockReasonMessage": "Blocked by safety filter"
                    }
                }),
                "SAFETY: Blocked by safety filter",
            ),
            (
                json!({
                    "promptFeedback": {
                        "blockReason": "PROHIBITED_CONTENT"
                    }
                }),
                "PROHIBITED_CONTENT",
            ),
        ] {
            let mut blocked_decoder = GoogleStreamDecoder::new(&req);
            let events = blocked_decoder.decode(&payload).expect("decode blocked");
            assert!(
                matches!(
                    &events[..],
                    [StreamEvent::Error { error }]
                        if error.kind == ProviderErrorKind::Fatal
                            && error.message.contains(needle)
                ),
                "payload={payload}: got {events:?}"
            );
            assert!(blocked_decoder.finish().is_empty());
        }

        // BLOCK_REASON_UNSPECIFIED is not a block.
        let mut unblocked_decoder = GoogleStreamDecoder::new(&req);
        let events = unblocked_decoder
            .decode(&json!({
                "promptFeedback": { "blockReason": "BLOCK_REASON_UNSPECIFIED" },
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "ok" }] },
                    "finishReason": "STOP"
                }]
            }))
            .expect("decode unblocked");
        assert!(events.iter().any(|e| matches!(
            e,
            StreamEvent::MessageEnd {
                stop_reason: StopReason::EndTurn,
                ..
            }
        )));
    }

    #[test]
    fn compaction_round_trip_and_rejection() {
        let req = ProviderCompactionRequest {
            session_id: "sess-1".into(),
            model: sample_request().model,
            instructions: "Summarize.".into(),
            compacted_prefix: Vec::new(),
            messages: vec![Message::User(UserMessage::text("Remember MANGO."))],
            tools: Vec::new(),
        };
        let encoded = encode_compaction_request(&req, None).expect("encode compaction");
        assert_eq!(
            encoded["systemInstruction"]["parts"][0]["text"],
            "Summarize."
        );
        assert!(
            encoded["contents"][0]["parts"][0]["text"]
                .as_str()
                .unwrap()
                .contains("MANGO")
        );

        let ok = decode_compaction_response(&json!({
            "candidates": [{
                "content": {
                    "role": "model",
                    "parts": [
                        { "text": "internal thought", "thought": true },
                        { "text": "User asked to remember MANGO." }
                    ]
                },
                "finishReason": "STOP"
            }],
            "usageMetadata": {
                "promptTokenCount": 40,
                "candidatesTokenCount": 12,
                "thoughtsTokenCount": 8
            }
        }))
        .expect("decode compaction");
        assert_eq!(ok.output.len(), 1);
        assert_eq!(ok.output[0]["text"], "User asked to remember MANGO.");
        assert_eq!(ok.usage.input_tokens, 40);
        assert_eq!(ok.usage.output_tokens, 20);

        let truncated = decode_compaction_response(&json!({
            "candidates": [{
                "content": { "role": "model", "parts": [{ "text": "partial" }] },
                "finishReason": "MAX_TOKENS"
            }]
        }))
        .expect_err("truncated compaction must fail");
        assert!(
            truncated
                .downcast_ref::<ProviderCompactionRejected>()
                .is_some()
        );

        let blocked = decode_compaction_response(&json!({
            "promptFeedback": {
                "blockReason": "SAFETY",
                "blockReasonMessage": "unsafe"
            },
            "usageMetadata": { "promptTokenCount": 12 }
        }))
        .expect_err("blocked compaction must fail");
        let rejected = blocked
            .downcast_ref::<ProviderCompactionRejected>()
            .expect("compaction rejection");
        assert!(rejected.reason.contains("SAFETY: unsafe"));
        assert_eq!(rejected.usage.input_tokens, 12);
    }

    #[test]
    fn trailing_empty_text_signature_round_trips_into_replay() {
        let mut req = sample_request();
        let mut decoder = GoogleStreamDecoder::new(&req);
        let mut events = Vec::new();
        for chunk in [
            json!({
                "candidates": [{
                    "content": { "role": "model", "parts": [{ "text": "done" }] }
                }],
                "responseId": "r2"
            }),
            json!({
                "candidates": [{
                    "content": {
                        "role": "model",
                        "parts": [{ "text": "", "thoughtSignature": "sig-text-tail" }]
                    },
                    "finishReason": "STOP"
                }],
                "responseId": "r2"
            }),
        ] {
            events.extend(decoder.decode(&chunk).expect("decode"));
        }

        let sig = events
            .iter()
            .find_map(|e| match e {
                StreamEvent::ThinkingEnd { signature, .. } => signature.clone(),
                _ => None,
            })
            .expect("text thought signature");
        assert_eq!(sig, "google:text:sig-text-tail");

        req.messages = vec![
            Message::User(UserMessage::text("first")),
            Message::Assistant(AssistantMessage {
                id: MessageId::from("r2"),
                created_at: Utc::now(),
                parts: vec![
                    AssistantPart::Text {
                        text: "done".into(),
                    },
                    AssistantPart::Thinking(ThinkingBlock {
                        text: String::new(),
                        signature: Some(sig),
                    }),
                ],
                stop_reason: Some(StopReason::EndTurn),
                usage: None,
                replay_meta: ReplayMeta {
                    provider_name: Some(ProviderName::from("google")),
                    model: Some(ModelId::from("google:gemini-2.5-pro")),
                    wire_model: Some("gemini-2.5-pro".into()),
                },
            }),
            Message::User(UserMessage::text("second")),
        ];
        let body = encode_request(&req, None).expect("encode replay");
        assert_eq!(
            body["contents"][1]["parts"],
            json!([{ "text": "done", "thoughtSignature": "sig-text-tail" }])
        );
    }
}
