// pattern: Functional Core

use std::collections::BTreeMap;

use base64::Engine;
use halter_protocol::{
    ApiKind, AssistantPart, BlockId, Message, MessageId, PromptSegment, ProviderCompactionRejected,
    ProviderCompactionRequest, ProviderCompactionResponse, ProviderKind, ProviderRequest,
    ReasoningEffort, Refusal, StopReason, StreamEvent, ToolCallId, ToolName, ToolResult,
    ToolResultMessage, ToolSpec, Usage, UserPart,
};
use serde_json::{Map, Value, json};

use crate::codec_common::{
    canonical_tool_name, in_band_messages, leading_system_text, normalized_tool_call_id,
    tool_name_for_provider,
};

const CACHE_CONTROL_EPHEMERAL: &str = "ephemeral";
const COMPACTED_CONTEXT_TYPE: &str = "halter_compacted_context";
const COMPACTED_CONTEXT_OPEN: &str = "<compacted_context>";
const COMPACTED_CONTEXT_CLOSE: &str = "</compacted_context>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ThinkingMode {
    Adaptive,
    DeprecatedBudget,
}

impl ThinkingMode {
    pub(crate) fn from_deprecated_budget_env(value: Option<&str>) -> Self {
        match value
            .map(|value| value.trim().to_ascii_lowercase())
            .as_deref()
        {
            Some("1" | "true" | "yes" | "on") => Self::DeprecatedBudget,
            _ => Self::Adaptive,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct AnthropicRequestOptions {
    stream: bool,
    thinking_mode: ThinkingMode,
}

#[cfg(test)]
pub(crate) fn encode_request(
    request: &ProviderRequest,
    temperature: Option<f32>,
) -> anyhow::Result<Value> {
    encode_request_with_options(
        request,
        temperature,
        AnthropicRequestOptions {
            stream: false,
            thinking_mode: ThinkingMode::Adaptive,
        },
    )
}

pub(crate) fn encode_stream_request(
    request: &ProviderRequest,
    temperature: Option<f32>,
    thinking_mode: ThinkingMode,
) -> anyhow::Result<Value> {
    encode_request_with_options(
        request,
        temperature,
        AnthropicRequestOptions {
            stream: true,
            thinking_mode,
        },
    )
}

/// Checkpoints of the encoded conversation at 1, 2, 4, ... messages, plus
/// its end. Comparing matching counts detects changes to retained history
/// without logging contents or a hash per message in a long session.
/// Moving cache breakpoints are excluded; tool arguments remain untouched.
pub(crate) fn message_prefix_hashes(body: &Value) -> Vec<(usize, String)> {
    use sha2::{Digest, Sha256};

    let Some(messages) = body["messages"].as_array() else {
        return Vec::new();
    };
    let mut hasher = Sha256::new();
    let mut hashes = Vec::new();
    for (index, message) in messages.iter().enumerate() {
        let mut message = message.clone();
        if let Some(content) = message["content"].as_array_mut() {
            for block in content {
                if let Some(block) = block.as_object_mut() {
                    block.remove("cache_control");
                }
            }
        }
        hasher.update(message.to_string().as_bytes());
        hasher.update(b"\n");
        let count = index + 1;
        if count.is_power_of_two() || count == messages.len() {
            hashes.push((count, format!("{:x}", hasher.clone().finalize())));
        }
    }
    hashes
}

fn encode_request_with_options(
    request: &ProviderRequest,
    temperature: Option<f32>,
    options: AnthropicRequestOptions,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::AnthropicMessages {
        anyhow::bail!(
            "failed to encode anthropic request: unsupported api kind '{}'",
            request.model.api_kind as u8
        );
    }

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(request.model.model.clone()),
    );
    body.insert(
        "max_tokens".to_owned(),
        json!(request.model.max_output_tokens.unwrap_or(4096)),
    );
    if let Some(temperature) = temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    body.insert(
        "messages".to_owned(),
        Value::Array(encode_messages(request)?),
    );
    if options.stream {
        body.insert("stream".to_owned(), Value::Bool(true));
    }

    if let Some(system) = encode_system_blocks(request) {
        body.insert("system".to_owned(), system);
    }
    if !request.tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(encode_tools(request)));
    }
    if let Some(thinking) = encode_thinking(
        request.model.reasoning,
        request.model.max_output_tokens,
        options.thinking_mode,
    ) {
        if let Some(output_config) = thinking.output_config {
            body.insert("output_config".to_owned(), output_config);
        }
        body.insert("thinking".to_owned(), thinking.thinking);
    }

    Ok(Value::Object(body))
}

pub(crate) fn encode_compaction_request(
    request: &ProviderCompactionRequest,
    temperature: Option<f32>,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::AnthropicMessages {
        anyhow::bail!("failed to encode anthropic compaction request: unsupported api kind");
    }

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
    body.insert(
        "model".to_owned(),
        Value::String(request.model.model.clone()),
    );
    body.insert(
        "max_tokens".to_owned(),
        json!(request.model.max_output_tokens.unwrap_or(4096)),
    );
    if let Some(temperature) = temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    body.insert("system".to_owned(), Value::String(system));
    body.insert(
        "messages".to_owned(),
        json!([
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": render_compaction_messages(&request.messages),
                    }
                ],
            }
        ]),
    );

    Ok(Value::Object(body))
}

pub(crate) fn decode_compaction_response(
    response: &Value,
) -> anyhow::Result<ProviderCompactionResponse> {
    // Only a summary the model finished is a summary: a refusal or a
    // `max_tokens` cut still carries text, and applying it would replace the
    // session's history with a fragment. It was billed all the same.
    let stop_reason = response.get("stop_reason").and_then(Value::as_str);
    let text = response_text(response);
    if !matches!(stop_reason, Some("end_turn" | "stop_sequence")) {
        let category = response
            .pointer("/stop_details/category")
            .and_then(Value::as_str)
            .map(|category| format!(" ({category})"))
            .unwrap_or_default();
        return Err(ProviderCompactionRejected {
            reason: format!(
                "failed to decode anthropic compaction response: stop_reason {}{category}",
                stop_reason.unwrap_or("missing")
            ),
            text,
            usage: decode_usage(response),
        }
        .into());
    }
    if text.trim().is_empty() {
        return Ok(ProviderCompactionResponse {
            output: Vec::new(),
            usage: decode_usage(response),
        });
    }

    Ok(ProviderCompactionResponse {
        output: vec![compacted_context_item(text)],
        usage: decode_usage(response),
    })
}

/// Encode the system field as either a flat string (when no breakpoints
/// land in this section) or an array of text blocks with `cache_control`
/// attached to the last block of each section the runtime asked us to
/// pin. Anthropic supports a maximum of four cache breakpoints per
/// request, which is exactly the shape the assembler emits.
fn encode_system_blocks(request: &ProviderRequest) -> Option<Value> {
    let breakpoints = request.prompt.cache_breakpoints;
    let want_blocks = breakpoints.after_system || breakpoints.after_skills;
    if !want_blocks {
        // Fast path: hand the provider one flat system string, identical
        // to the legacy behavior so callers that bypass the assembler
        // (and thus omit section metadata) keep working.
        // `rendered_prefix` excludes the compacted prefix; render it here as
        // the block path's system tail does.
        let sections = [
            Some(request.prompt.rendered_prefix.trim().to_owned()),
            render_compacted_prefix(&request.compacted_prefix),
        ]
        .into_iter()
        .flatten()
        .chain(leading_system_text(&request.messages).map(str::to_owned))
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
        return (!sections.is_empty()).then(|| Value::String(sections.join("\n\n")));
    }

    let system_blob = render_segments(request.prompt.system_segments());
    let skill_blob = render_segments(request.prompt.skill_segments());
    let tail_blob = render_system_tail(request);

    let mut blocks: Vec<Value> = Vec::new();
    if let Some(text) = system_blob {
        blocks.push(text_block(text, breakpoints.after_system));
    }
    if let Some(text) = skill_blob {
        blocks.push(text_block(text, breakpoints.after_skills));
    }
    if let Some(text) = tail_blob {
        blocks.push(text_block(text, false));
    }
    if blocks.is_empty() {
        None
    } else {
        Some(Value::Array(blocks))
    }
}

fn render_segments(segments: &[PromptSegment]) -> Option<String> {
    let combined = segments
        .iter()
        .map(|seg| seg.text.as_str().trim_end())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if combined.is_empty() {
        None
    } else {
        Some(combined)
    }
}

/// Everything the assembler placed in `rendered_prefix` that does NOT
/// belong to the system or skills sections — append segments, summaries,
/// in-band compacted prefix items, and the leading `Message::System` payloads.
fn render_system_tail(request: &ProviderRequest) -> Option<String> {
    let mut sections = Vec::new();
    if let Some(text) = render_segments(request.prompt.append_segments()) {
        sections.push(text);
    }
    if let Some(text) = render_compacted_prefix(&request.compacted_prefix) {
        sections.push(text);
    }
    sections.extend(leading_system_text(&request.messages).map(str::to_owned));
    if sections.is_empty() {
        None
    } else {
        Some(sections.join("\n\n"))
    }
}

fn text_block(text: String, cache_breakpoint: bool) -> Value {
    let mut block = Map::new();
    block.insert("type".to_owned(), Value::String("text".to_owned()));
    block.insert("text".to_owned(), Value::String(text));
    if cache_breakpoint {
        block.insert(
            "cache_control".to_owned(),
            json!({ "type": CACHE_CONTROL_EPHEMERAL }),
        );
    }
    Value::Object(block)
}

#[cfg(test)]
pub(crate) fn decode_response(
    request: &ProviderRequest,
    response: &Value,
) -> anyhow::Result<Vec<StreamEvent>> {
    let message_id = response
        .get("id")
        .and_then(Value::as_str)
        .map(|id| MessageId::from(id.to_owned()))
        .unwrap_or_default();
    let mut events = vec![StreamEvent::MessageStart {
        id: message_id.clone(),
    }];

    if let Some(content) = response.get("content").and_then(Value::as_array) {
        for block in content {
            match block
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or_default()
            {
                "text" => {
                    if let Some(text) = block.get("text").and_then(Value::as_str) {
                        let block_id = BlockId::new();
                        events.push(StreamEvent::TextStart {
                            id: block_id.clone(),
                        });
                        events.push(StreamEvent::TextDelta {
                            id: block_id.clone(),
                            delta: text.to_owned(),
                        });
                        events.push(StreamEvent::TextEnd { id: block_id });
                    }
                }
                "thinking" => {
                    if let Some(text) = block
                        .get("thinking")
                        .and_then(Value::as_str)
                        .or_else(|| block.get("text").and_then(Value::as_str))
                    {
                        let block_id = BlockId::new();
                        events.push(StreamEvent::ThinkingStart {
                            id: block_id.clone(),
                        });
                        events.push(StreamEvent::ThinkingDelta {
                            id: block_id.clone(),
                            delta: text.to_owned(),
                        });
                        events.push(StreamEvent::ThinkingEnd {
                            id: block_id,
                            signature: block
                                .get("signature")
                                .and_then(Value::as_str)
                                .map(str::to_owned),
                        });
                    }
                }
                "tool_use" => {
                    let block_id = BlockId::new();
                    let tool_call_id = block
                        .get("id")
                        .and_then(Value::as_str)
                        .map(|id| id.into())
                        .unwrap_or_default();
                    let tool_name = block
                        .get("name")
                        .and_then(Value::as_str)
                        .map(|name| {
                            crate::codec_common::canonical_tool_name(
                                name,
                                &request.tools,
                                request.model.provider_kind,
                            )
                        })
                        .unwrap_or_else(|| "tool".into());
                    let arguments = block
                        .get("input")
                        .cloned()
                        .unwrap_or_else(|| json!({}))
                        .to_string();
                    events.push(StreamEvent::ToolCallStart {
                        id: block_id.clone(),
                        tool_call_id,
                        name: tool_name,
                    });
                    events.push(StreamEvent::ToolArgsDelta {
                        id: block_id.clone(),
                        delta: arguments,
                    });
                    events.push(StreamEvent::ToolCallEnd { id: block_id });
                }
                _ => {}
            }
        }
    }

    let usage = decode_usage(response);
    events.push(StreamEvent::UsageUpdate { usage });
    events.push(StreamEvent::MessageEnd {
        id: message_id,
        stop_reason: decode_stop_reason(response),
        response_id: None,
    });
    Ok(events)
}

fn encode_messages(request: &ProviderRequest) -> anyhow::Result<Vec<Value>> {
    let mut encoded = Vec::new();
    let mut pending_tool_results = Vec::new();

    for message in in_band_messages(&request.messages, 0) {
        match message {
            // Messages take only user and assistant turns, so a later system
            // message is a user turn, tagged so the model can tell it apart.
            Message::System(system) => {
                flush_tool_results(&mut encoded, &mut pending_tool_results);
                encoded.push(json!({
                    "role": "user",
                    "content": [{
                        "type": "text",
                        "text": format!("<system-reminder>\n{}\n</system-reminder>", system.text),
                    }],
                }));
            }
            Message::User(user) => {
                let content = encode_user_parts(&user.parts);
                if !content.is_empty() {
                    flush_tool_results(&mut encoded, &mut pending_tool_results);
                    encoded.push(json!({
                        "role": "user",
                        "content": content,
                    }));
                }
            }
            Message::Assistant(assistant) => {
                flush_tool_results(&mut encoded, &mut pending_tool_results);
                let content = encode_assistant_parts(request, assistant)?;
                if !content.is_empty() {
                    encoded.push(json!({
                        "role": "assistant",
                        "content": content,
                    }));
                }
            }
            Message::Tool(tool) => pending_tool_results.push(encode_tool_result(tool)),
        }
    }

    flush_tool_results(&mut encoded, &mut pending_tool_results);

    if request.prompt.cache_breakpoints.after_user_prompt {
        attach_cache_breakpoint_to_last_user_message(&mut encoded);
    }
    Ok(encoded)
}

/// Find the most recent user-role message in the encoded payload and put
/// `cache_control: ephemeral` on its last content block. The Anthropic
/// docs are explicit: cache_control belongs on the last block of the
/// section you want pinned, not on the message envelope.
fn attach_cache_breakpoint_to_last_user_message(messages: &mut [Value]) {
    let Some(message) = messages.iter_mut().rev().find(|message| {
        message
            .get("role")
            .and_then(Value::as_str)
            .is_some_and(|role| role == "user")
    }) else {
        return;
    };
    let Some(content) = message.get_mut("content").and_then(Value::as_array_mut) else {
        return;
    };
    let Some(last_block) = content.last_mut() else {
        return;
    };
    if let Value::Object(map) = last_block {
        map.insert(
            "cache_control".to_owned(),
            json!({ "type": CACHE_CONTROL_EPHEMERAL }),
        );
    }
}

/// Encodes a user message's parts. Anthropic rejects an empty text block, so
/// empty text parts are dropped; a message left with no blocks is dropped by
/// [`encode_messages`].
fn encode_user_parts(parts: &[UserPart]) -> Vec<Value> {
    parts
        .iter()
        .filter(|part| !matches!(part, UserPart::Text { text } if text.is_empty()))
        .map(|part| match part {
            UserPart::Text { text } => json!({
                "type": "text",
                "text": text,
            }),
            UserPart::Image { media_type, data } => json!({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64::engine::general_purpose::STANDARD.encode(data),
                }
            }),
            UserPart::Document { media_type, data } => json!({
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": base64::engine::general_purpose::STANDARD.encode(data),
                }
            }),
        })
        .collect()
}

fn encode_assistant_parts(
    request: &ProviderRequest,
    message: &halter_protocol::AssistantMessage,
) -> anyhow::Result<Vec<Value>> {
    let mut content = Vec::new();

    for part in &message.parts {
        match part {
            AssistantPart::Text { text } if !text.is_empty() => content.push(json!({
                "type": "text",
                "text": text,
            })),
            // A thinking block, signed or not, is replayed only to the
            // provider that produced it: another provider's signature (or a
            // Responses reasoning item) fails Anthropic's check, and its
            // unsigned reasoning is not Claude's. Claude itself drops blocks
            // from another Claude model, so the model is not compared.
            AssistantPart::Thinking(block)
                if message.replay_meta.provider_name.as_ref() == Some(&request.model.provider) =>
            {
                let mut encoded = Map::new();
                encoded.insert("type".to_owned(), json!("thinking"));
                encoded.insert("thinking".to_owned(), json!(block.text));
                if let Some(signature) = &block.signature {
                    encoded.insert("signature".to_owned(), json!(signature));
                }
                content.push(Value::Object(encoded));
            }
            AssistantPart::Text { .. } | AssistantPart::Thinking(_) => {}
            AssistantPart::ToolCall(call) => {
                content.push(json!({
                    "type": "tool_use",
                    "id": normalized_tool_call_id(&call.id),
                    "name": tool_name_for_provider(
                        &call.name,
                        &request.tools,
                        request.model.provider_kind,
                    ),
                    // Anthropic takes only an object. Arguments kept as text because
                    // they were not JSON replay as the empty object.
                    "input": if call.arguments.is_object() {
                        call.arguments.clone()
                    } else {
                        json!({})
                    },
                }));
            }
        }
    }

    Ok(content)
}

fn encode_tool_result(message: &ToolResultMessage) -> Value {
    json!({
        "type": "tool_result",
        "tool_use_id": normalized_tool_call_id(&message.call_id),
        // `is_error` marks a failure here, so a bare error stays unprefixed.
        "content": match (&message.content, &message.error) {
            (ToolResult::Empty, Some(error)) => error.message.as_str().into(),
            _ => message.to_model_string(),
        },
        "is_error": message.error.is_some(),
    })
}

fn flush_tool_results(encoded: &mut Vec<Value>, pending_tool_results: &mut Vec<Value>) {
    if pending_tool_results.is_empty() {
        return;
    }

    encoded.push(json!({
        "role": "user",
        "content": std::mem::take(pending_tool_results),
    }));
}

fn encode_tools(request: &ProviderRequest) -> Vec<Value> {
    let last_index = request.tools.len().saturating_sub(1);
    let pin_last = request.prompt.cache_breakpoints.after_tools;
    request
        .tools
        .iter()
        .enumerate()
        .map(|(index, tool)| {
            let mut spec = json!({
                "name": tool_name_for_provider(&tool.name, &request.tools, request.model.provider_kind),
                "description": tool.description,
                "input_schema": tool.input_schema,
            });
            if pin_last && index == last_index && let Value::Object(map) = &mut spec {
                map.insert(
                    "cache_control".to_owned(),
                    json!({ "type": CACHE_CONTROL_EPHEMERAL }),
                );
            }
            spec
        })
        .collect()
}

#[derive(Debug, Clone)]
struct EncodedThinking {
    thinking: Value,
    output_config: Option<Value>,
}

fn encode_thinking(
    reasoning: Option<ReasoningEffort>,
    max_output_tokens: Option<u32>,
    thinking_mode: ThinkingMode,
) -> Option<EncodedThinking> {
    let reasoning = reasoning?;
    if reasoning == ReasoningEffort::None {
        return None;
    }
    if thinking_mode == ThinkingMode::Adaptive {
        let mut output_config = Map::new();
        output_config.insert("effort".to_owned(), json!(adaptive_effort(reasoning)));
        return Some(EncodedThinking {
            thinking: json!({
                "type": "adaptive",
                "display": "summarized",
            }),
            output_config: Some(Value::Object(output_config)),
        });
    }

    let Some(max_output_tokens) = max_output_tokens else {
        tracing::warn!(
            ?reasoning,
            "reasoning requested but max_output_tokens is unset; anthropic thinking block dropped silently. Set max_output_tokens or remove reasoning effort."
        );
        return None;
    };
    if max_output_tokens <= 1_024 {
        return None;
    }

    let desired_budget = match reasoning {
        ReasoningEffort::None => return None,
        ReasoningEffort::Minimal | ReasoningEffort::Low => 1_024,
        ReasoningEffort::Medium => 4_096,
        ReasoningEffort::High => 8_192,
        ReasoningEffort::Xhigh | ReasoningEffort::Max => 8_192,
    };
    let budget_tokens = desired_budget.min(max_output_tokens.saturating_sub(1));
    if budget_tokens < 1_024 {
        return None;
    }

    Some(EncodedThinking {
        thinking: json!({
            "type": "enabled",
            "budget_tokens": budget_tokens,
        }),
        output_config: None,
    })
}

fn adaptive_effort(reasoning: ReasoningEffort) -> &'static str {
    match reasoning {
        // `None` is removed before adaptive encoding. Keep this arm total so
        // the wire mapping remains a plain, auditable function.
        ReasoningEffort::None => "low",
        ReasoningEffort::Minimal | ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::Xhigh => "xhigh",
        ReasoningEffort::Max => "max",
    }
}

#[cfg(test)]
fn decode_stop_reason(response: &Value) -> StopReason {
    decode_stop_reason_value(
        response
            .get("stop_reason")
            .and_then(Value::as_str)
            .unwrap_or("end_turn"),
        response.get("stop_details"),
    )
}

/// Anthropic reports `input_tokens` *excluding* cache traffic, with cache
/// reads and writes as separate sibling counters. [`Usage::input_tokens`] is
/// defined as the total including cache traffic (OpenAI's convention), so
/// fold the cache counters in here and keep them as breakdown fields. Without
/// this, a mostly-cached prompt reports a tiny `input_tokens` and context
/// budgeting badly under-counts the live context.
fn decode_usage(response: &Value) -> Usage {
    let field = |name: &str| {
        response
            .pointer(&format!("/usage/{name}"))
            .and_then(Value::as_u64)
            .unwrap_or_default()
    };
    let cache_creation_input_tokens = field("cache_creation_input_tokens");
    let cache_read_input_tokens = field("cache_read_input_tokens");

    Usage {
        input_tokens: field("input_tokens")
            .saturating_add(cache_creation_input_tokens)
            .saturating_add(cache_read_input_tokens),
        output_tokens: field("output_tokens"),
        cache_creation_input_tokens,
        cache_read_input_tokens,
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AnthropicStreamDecoder {
    tool_specs: Vec<ToolSpec>,
    provider_kind: ProviderKind,
    message_id: Option<MessageId>,
    stop_reason: StopReason,
    usage: Usage,
    // Keep the raw counter so partial cumulative updates can be normalized
    // again without subtracting cache traffic from a saturated total.
    uncached_input_tokens: u64,
    blocks: BTreeMap<usize, AnthropicStreamBlock>,
}

#[derive(Debug, Clone)]
enum AnthropicStreamBlock {
    Text {
        id: BlockId,
    },
    Thinking {
        id: BlockId,
        signature: Option<String>,
    },
    ToolUse {
        id: BlockId,
    },
}

impl AnthropicStreamDecoder {
    pub(crate) fn new(request: &ProviderRequest) -> Self {
        Self {
            tool_specs: request.tools.clone(),
            provider_kind: request.model.provider_kind,
            message_id: None,
            stop_reason: StopReason::EndTurn,
            usage: Usage::default(),
            uncached_input_tokens: 0,
            blocks: BTreeMap::new(),
        }
    }

    pub(crate) fn decode(&mut self, event: &Value) -> anyhow::Result<Vec<StreamEvent>> {
        let event_type = event
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default();
        match event_type {
            "message_start" => Ok(self.decode_message_start(event)),
            "content_block_start" => self.decode_content_block_start(event),
            "content_block_delta" => self.decode_content_block_delta(event),
            "content_block_stop" => self.decode_content_block_stop(event),
            "message_delta" => Ok(self.decode_message_delta(event)),
            "message_stop" => Ok(self.decode_message_stop()),
            "ping" => Ok(Vec::new()),
            "error" => {
                let message = event
                    .pointer("/error/message")
                    .and_then(Value::as_str)
                    .unwrap_or("anthropic stream error");
                // Route in-band errors through the shared classifier so
                // rate-limit/overloaded events are retryable with backoff
                // hints, matching the OpenAI-family treatment (H6).
                let retryability = crate::openai_error::classify_error_payload(
                    None,
                    event.pointer("/error/type").and_then(Value::as_str),
                    message,
                );
                Ok(vec![StreamEvent::Error {
                    error: halter_protocol::ProviderError::with_kind(
                        format!("failed to execute provider request: {message}"),
                        retryability.kind,
                    )
                    .with_backoff_hint(retryability.backoff_hint),
                }])
            }
            _ => Ok(Vec::new()),
        }
    }

    fn decode_message_start(&mut self, event: &Value) -> Vec<StreamEvent> {
        let message_id = event
            .pointer("/message/id")
            .and_then(Value::as_str)
            .map(|id| MessageId::from(id.to_owned()))
            .unwrap_or_default();
        self.message_id = Some(message_id.clone());
        let message = event.pointer("/message").unwrap_or(event);
        self.uncached_input_tokens = message
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default();
        self.usage = decode_usage(message);
        vec![StreamEvent::MessageStart { id: message_id }]
    }

    fn decode_content_block_start(&mut self, event: &Value) -> anyhow::Result<Vec<StreamEvent>> {
        let index = event_index(event)?;
        let content_block = event.get("content_block").unwrap_or(event);
        match content_block
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "text" => {
                let id = BlockId::new();
                self.blocks
                    .insert(index, AnthropicStreamBlock::Text { id: id.clone() });
                let mut events = vec![StreamEvent::TextStart { id: id.clone() }];
                if let Some(text) = content_block.get("text").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    events.push(StreamEvent::TextDelta {
                        id,
                        delta: text.to_owned(),
                    });
                }
                Ok(events)
            }
            "thinking" => {
                let id = BlockId::new();
                let signature = content_block
                    .get("signature")
                    .and_then(Value::as_str)
                    .filter(|signature| !signature.is_empty())
                    .map(str::to_owned);
                self.blocks.insert(
                    index,
                    AnthropicStreamBlock::Thinking {
                        id: id.clone(),
                        signature,
                    },
                );
                let mut events = vec![StreamEvent::ThinkingStart { id: id.clone() }];
                if let Some(text) = content_block.get("thinking").and_then(Value::as_str)
                    && !text.is_empty()
                {
                    events.push(StreamEvent::ThinkingDelta {
                        id,
                        delta: text.to_owned(),
                    });
                }
                Ok(events)
            }
            "tool_use" => {
                let id = BlockId::new();
                let tool_call_id = content_block
                    .get("id")
                    .and_then(Value::as_str)
                    .map(ToolCallId::from)
                    .unwrap_or_default();
                let name = content_block
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|name| canonical_tool_name(name, &self.tool_specs, self.provider_kind))
                    .unwrap_or_else(|| ToolName::from("tool"));
                self.blocks
                    .insert(index, AnthropicStreamBlock::ToolUse { id: id.clone() });
                let mut events = vec![StreamEvent::ToolCallStart {
                    id: id.clone(),
                    tool_call_id,
                    name,
                }];
                if let Some(input) = content_block.get("input")
                    && input.as_object().is_some_and(|object| !object.is_empty())
                {
                    events.push(StreamEvent::ToolArgsDelta {
                        id,
                        delta: input.to_string(),
                    });
                }
                Ok(events)
            }
            _ => Ok(Vec::new()),
        }
    }

    fn decode_content_block_delta(&mut self, event: &Value) -> anyhow::Result<Vec<StreamEvent>> {
        let index = event_index(event)?;
        let Some(block) = self.blocks.get_mut(&index) else {
            return Ok(Vec::new());
        };
        let delta = event.get("delta").unwrap_or(event);
        match delta
            .get("type")
            .and_then(Value::as_str)
            .unwrap_or_default()
        {
            "text_delta" => match block {
                AnthropicStreamBlock::Text { id } => Ok(delta
                    .get("text")
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                    .map(|text| {
                        vec![StreamEvent::TextDelta {
                            id: id.clone(),
                            delta: text.to_owned(),
                        }]
                    })
                    .unwrap_or_default()),
                AnthropicStreamBlock::Thinking { .. } | AnthropicStreamBlock::ToolUse { .. } => {
                    Ok(Vec::new())
                }
            },
            "thinking_delta" => match block {
                AnthropicStreamBlock::Thinking { id, .. } => Ok(delta
                    .get("thinking")
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                    .map(|text| {
                        vec![StreamEvent::ThinkingDelta {
                            id: id.clone(),
                            delta: text.to_owned(),
                        }]
                    })
                    .unwrap_or_default()),
                AnthropicStreamBlock::Text { .. } | AnthropicStreamBlock::ToolUse { .. } => {
                    Ok(Vec::new())
                }
            },
            "signature_delta" => {
                if let AnthropicStreamBlock::Thinking { signature, .. } = block {
                    *signature = delta
                        .get("signature")
                        .and_then(Value::as_str)
                        .map(str::to_owned);
                }
                Ok(Vec::new())
            }
            "input_json_delta" => match block {
                AnthropicStreamBlock::ToolUse { id } => Ok(delta
                    .get("partial_json")
                    .and_then(Value::as_str)
                    .filter(|text| !text.is_empty())
                    .map(|text| {
                        vec![StreamEvent::ToolArgsDelta {
                            id: id.clone(),
                            delta: text.to_owned(),
                        }]
                    })
                    .unwrap_or_default()),
                AnthropicStreamBlock::Text { .. } | AnthropicStreamBlock::Thinking { .. } => {
                    Ok(Vec::new())
                }
            },
            _ => Ok(Vec::new()),
        }
    }

    fn decode_content_block_stop(&mut self, event: &Value) -> anyhow::Result<Vec<StreamEvent>> {
        let index = event_index(event)?;
        let Some(block) = self.blocks.remove(&index) else {
            return Ok(Vec::new());
        };
        Ok(match block {
            AnthropicStreamBlock::Text { id } => vec![StreamEvent::TextEnd { id }],
            AnthropicStreamBlock::Thinking { id, signature } => {
                vec![StreamEvent::ThinkingEnd { id, signature }]
            }
            AnthropicStreamBlock::ToolUse { id } => vec![StreamEvent::ToolCallEnd { id }],
        })
    }

    fn decode_message_delta(&mut self, event: &Value) -> Vec<StreamEvent> {
        if let Some(stop_reason) = event.pointer("/delta/stop_reason").and_then(Value::as_str) {
            // Docs place `stop_details` on `message_delta` "alongside
            // stop_reason"; accept it at the event level too.
            let stop_details = event
                .pointer("/delta/stop_details")
                .or_else(|| event.get("stop_details"));
            self.stop_reason = decode_stop_reason_value(stop_reason, stop_details);
        }
        if let Some(usage) = event.get("usage") {
            // Delta usage is cumulative, and may finalize input/cache counts
            // as well as output. Missing fields retain the start/last report;
            // present fields replace it, including explicit zeroes.
            self.uncached_input_tokens = usage
                .get("input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.uncached_input_tokens);
            self.usage.cache_creation_input_tokens = usage
                .get("cache_creation_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.cache_creation_input_tokens);
            self.usage.cache_read_input_tokens = usage
                .get("cache_read_input_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.cache_read_input_tokens);
            self.usage.input_tokens = self
                .uncached_input_tokens
                .saturating_add(self.usage.cache_creation_input_tokens)
                .saturating_add(self.usage.cache_read_input_tokens);
            self.usage.output_tokens = usage
                .get("output_tokens")
                .and_then(Value::as_u64)
                .unwrap_or(self.usage.output_tokens);
        }
        vec![StreamEvent::UsageUpdate {
            usage: self.usage.clone(),
        }]
    }

    fn decode_message_stop(&mut self) -> Vec<StreamEvent> {
        vec![StreamEvent::MessageEnd {
            id: self.message_id.clone().unwrap_or_default(),
            stop_reason: self.stop_reason.clone(),
            response_id: None,
        }]
    }
}

fn event_index(event: &Value) -> anyhow::Result<usize> {
    event
        .get("index")
        .and_then(Value::as_u64)
        .map(|index| index as usize)
        .ok_or_else(|| anyhow::anyhow!("failed to decode anthropic stream event: missing index"))
}

/// `stop_details` (`{type: "refusal", category, explanation}`, either field
/// nullable) only accompanies `"refusal"`; categories pass through verbatim.
fn decode_stop_reason_value(value: &str, stop_details: Option<&Value>) -> StopReason {
    match value {
        "tool_use" => StopReason::ToolUse,
        "max_tokens" => StopReason::MaxTokens,
        "pause_turn" => StopReason::Interrupted,
        "refusal" => {
            let detail = |name: &str| {
                stop_details
                    .and_then(|details| details.get(name))
                    .and_then(Value::as_str)
                    .map(str::to_owned)
            };
            StopReason::Refusal(Refusal {
                category: detail("category"),
                explanation: detail("explanation"),
            })
        }
        _ => StopReason::EndTurn,
    }
}

fn response_text(response: &Value) -> String {
    response
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|block| match block.get("type").and_then(Value::as_str) {
            Some("text") => block.get("text").and_then(Value::as_str),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn compacted_context_item(text: String) -> Value {
    json!({
        "type": COMPACTED_CONTEXT_TYPE,
        "text": text,
    })
}

fn render_compacted_prefix(items: &[Value]) -> Option<String> {
    if items.is_empty() {
        return None;
    }
    let rendered = items
        .iter()
        .map(render_compacted_prefix_item)
        .filter(|text| !text.trim().is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if rendered.trim().is_empty() {
        None
    } else {
        Some(format!(
            "{COMPACTED_CONTEXT_OPEN}\n{rendered}\n{COMPACTED_CONTEXT_CLOSE}"
        ))
    }
}

fn render_compacted_prefix_item(item: &Value) -> String {
    if item.get("type").and_then(Value::as_str) == Some(COMPACTED_CONTEXT_TYPE)
        && let Some(text) = item.get("text").and_then(Value::as_str)
    {
        return text.to_owned();
    }
    item.to_string()
}

fn render_compaction_messages(messages: &[Message]) -> String {
    if messages.is_empty() {
        return "No prior messages are eligible for compaction.".to_owned();
    }
    messages
        .iter()
        .map(render_compaction_message)
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn render_compaction_message(message: &Message) -> String {
    match message {
        Message::System(system) => format!("system:\n{}", system.text),
        Message::User(user) => format!("user:\n{}", render_user_parts(&user.parts)),
        Message::Assistant(assistant) => {
            // Thinking stays out: quoting it back as text is what the API
            // refuses as reasoning extraction, and the summary needs what
            // was said and done, not how it was reasoned.
            let parts = assistant
                .parts
                .iter()
                .filter_map(|part| match part {
                    AssistantPart::Text { text } => Some(text.clone()),
                    AssistantPart::Thinking(_) => None,
                    AssistantPart::ToolCall(call) => {
                        Some(format!("[tool_call {}]\n{}", call.name, call.arguments))
                    }
                })
                .collect::<Vec<_>>()
                .join("\n");
            format!("assistant:\n{parts}")
        }
        Message::Tool(tool) => format!("tool_result {}:\n{}", tool.call_id, tool.to_model_string()),
    }
}

fn render_user_parts(parts: &[UserPart]) -> String {
    parts
        .iter()
        .map(|part| match part {
            UserPart::Text { text } => text.clone(),
            UserPart::Image { media_type, .. } => format!("[image: {media_type}]"),
            UserPart::Document { media_type, .. } => format!("[document: {media_type}]"),
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use bytes::Bytes;
    use chrono::Utc;
    use halter_protocol::{
        ApiKind, AssembledPrompt, AssistantMessage, AssistantPart, CacheBreakpoints, CacheScope,
        Message, MessageId, ModelId, ModelRole, PromptSegment, PromptSegmentId, PromptSegmentKind,
        ProviderCompactionRequest, ProviderKind, ProviderName, ProviderRequest, ReasoningEffort,
        ResolvedModel, ToolAlias, ToolCall, ToolCallId, ToolCapabilities, ToolConcurrency,
        ToolResult, ToolSpec, TurnId, UserMessage, Volatility,
    };
    use indexmap::IndexMap;
    use serde_json::json;

    use super::*;

    #[test]
    fn message_prefix_fingerprints_distinguish_history_edits_from_cache_marker_moves() {
        let messages: Vec<Value> = (0..65)
            .map(|index| {
                json!({
                    "role": "user",
                    "content": [{"type": "text", "text": format!("message {index}")}]
                })
            })
            .collect();
        let extended = json!({"messages": messages});
        let extended_hashes = message_prefix_hashes(&extended);

        // Each shorter request puts its marker at a different place. Its
        // retained content checkpoints must agree with the extended request.
        for length in 1..=65 {
            let mut earlier = json!({"messages": &messages[..length]});
            earlier["messages"][length - 1]["content"][0]["cache_control"] =
                json!({"type": "ephemeral"});
            for (count, hash) in message_prefix_hashes(&earlier) {
                if let Some((_, extended_hash)) = extended_hashes
                    .iter()
                    .find(|(checkpoint, _)| *checkpoint == count)
                {
                    assert_eq!(&hash, extended_hash, "retained prefix of {count} messages");
                }
            }
        }
        assert_eq!(
            extended_hashes
                .iter()
                .map(|(count, _)| *count)
                .collect::<Vec<_>>(),
            [1, 2, 4, 8, 16, 32, 64, 65]
        );

        let mut changed = extended.clone();
        changed["messages"][0]["content"][0]["text"] = json!("rewritten first message");
        for ((_, original), (_, rewritten)) in
            extended_hashes.iter().zip(message_prefix_hashes(&changed))
        {
            assert_ne!(original, &rewritten);
        }

        // A similarly named field inside actual tool arguments is content,
        // not breakpoint metadata, and must affect the fingerprints.
        let tool = json!({"messages": [{"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_test", "name": "echo", "input": {"cache_control": "first"}}]}]});
        let mut changed_tool = tool.clone();
        changed_tool["messages"][0]["content"][0]["input"]["cache_control"] = json!("second");
        assert_ne!(
            message_prefix_hashes(&tool),
            message_prefix_hashes(&changed_tool)
        );
    }

    #[test]
    fn adaptive_reasoning_efforts_preserve_disable_and_provider_extremes() {
        let cases = [
            (ReasoningEffort::None, None),
            (ReasoningEffort::Minimal, Some("low")),
            (ReasoningEffort::Low, Some("low")),
            (ReasoningEffort::Medium, Some("medium")),
            (ReasoningEffort::High, Some("high")),
            (ReasoningEffort::Xhigh, Some("xhigh")),
            (ReasoningEffort::Max, Some("max")),
        ];
        for (effort, expected) in cases {
            let encoded = encode_thinking(Some(effort), Some(16_384), ThinkingMode::Adaptive);
            assert_eq!(
                encoded
                    .as_ref()
                    .and_then(|thinking| thinking.output_config.as_ref())
                    .and_then(|config| config.get("effort"))
                    .and_then(Value::as_str),
                expected,
                "effort: {effort:?}"
            );
        }
        assert!(encode_thinking(None, Some(16_384), ThinkingMode::Adaptive).is_none());
    }

    #[test]
    fn legacy_reasoning_efforts_bound_minimal_and_maximum_budgets() {
        let cases = [
            (ReasoningEffort::Minimal, 1_024),
            (ReasoningEffort::Max, 8_192),
        ];
        for (effort, expected) in cases {
            let encoded =
                encode_thinking(Some(effort), Some(16_384), ThinkingMode::DeprecatedBudget)
                    .expect("thinking");
            assert_eq!(encoded.thinking["budget_tokens"], expected);
            assert_eq!(encoded.output_config, None);
        }
    }

    #[test]
    fn request_hoists_system_and_groups_tool_results() {
        let request = sample_request(vec![
            Message::User(UserMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![
                    UserPart::Text {
                        text: "look".to_owned(),
                    },
                    UserPart::Document {
                        media_type: "application/pdf".to_owned(),
                        data: Bytes::from_static(b"pdf"),
                    },
                ],
            }),
            Message::Assistant(AssistantMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: ToolCallId::from("call with spaces"),
                    name: "read".into(),
                    arguments: json!({"path": "README.md"}),
                })],
                stop_reason: None,
                usage: None,
                replay_meta: Default::default(),
            }),
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("call with spaces"),
                content: halter_protocol::ToolResult::Text {
                    text: "done".to_owned(),
                },
                error: None,
                created_at: Utc::now(),
            }),
        ]);

        let body = encode_request(&request, None).expect("encode request");

        assert_eq!(
            body.get("system").and_then(Value::as_str),
            Some("follow plan")
        );
        assert_eq!(body["messages"].as_array().expect("messages").len(), 3);
        assert_eq!(body["messages"][1]["content"][0]["name"], "fs_read");
        assert_eq!(
            body["messages"][2]["content"][0]["tool_use_id"],
            "call_with_spaces"
        );
        assert!(body.get("temperature").is_none());
    }

    #[test]
    fn anthropic_request_forwards_configured_temperature_override() {
        let request = sample_request(Vec::new());
        let body = encode_request(&request, Some(0.25)).expect("encode request");

        assert_eq!(body["temperature"], json!(0.25_f32));
    }

    #[test]
    fn stream_request_enables_sse_and_renders_compacted_prefix_after_cache_boundaries() {
        let mut request = sample_request(Vec::new());
        request.prompt.ordered_segments = request.prompt.segments.clone();
        request.prompt.system_segment_count = 1;
        request.prompt.cache_breakpoints.after_system = true;
        request.compacted_prefix = vec![json!({
            "type": COMPACTED_CONTEXT_TYPE,
            "text": "older decisions are summarized",
        })];

        let body = encode_stream_request(&request, None, ThinkingMode::Adaptive).expect("encode");

        assert_eq!(body["stream"], true);
        let system = body["system"].as_array().expect("system blocks");
        assert_eq!(system[0]["cache_control"]["type"], CACHE_CONTROL_EPHEMERAL);
        assert!(
            system
                .last()
                .and_then(|block| block.get("text"))
                .and_then(Value::as_str)
                .is_some_and(|text| text.contains("older decisions are summarized"))
        );
    }

    /// The assembler keeps compacted items out of `rendered_prefix`, so the
    /// legacy single-string system field renders them itself, once, after the
    /// prefix. Kills dropping the legacy `render_compacted_prefix` call.
    #[test]
    fn legacy_system_text_renders_compacted_prefix_once() {
        let mut request = sample_request(Vec::new());
        request.compacted_prefix = vec![json!({
            "type": COMPACTED_CONTEXT_TYPE,
            "text": "older decisions are summarized",
        })];

        let body = encode_request(&request, None).expect("encode");

        assert_eq!(
            body["system"],
            format!(
                "follow plan\n\n{COMPACTED_CONTEXT_OPEN}\nolder decisions are summarized\n{COMPACTED_CONTEXT_CLOSE}"
            )
        );
    }

    /// An assistant message recorded by `provider` / `model` with `parts`.
    fn assistant_from(provider: Option<&str>, model: &str, parts: Vec<AssistantPart>) -> Message {
        Message::Assistant(AssistantMessage {
            id: MessageId::new(),
            created_at: Utc::now(),
            parts,
            stop_reason: None,
            usage: None,
            replay_meta: halter_protocol::ReplayMeta {
                provider_name: provider.map(ProviderName::from),
                model: Some(ModelId::from(model)),
                wire_model: Some(model.to_owned()),
            },
        })
    }

    fn thinking(signature: Option<&str>) -> AssistantPart {
        AssistantPart::Thinking(halter_protocol::ThinkingBlock {
            text: "reasoned".to_owned(),
            signature: signature.map(str::to_owned),
        })
    }

    /// Which thinking blocks an assistant message replays, by origin. Each
    /// row names the mutation it kills.
    #[test]
    fn request_replays_thinking_blocks_only_to_their_provider() {
        let call = || {
            AssistantPart::ToolCall(ToolCall {
                id: ToolCallId::from("toolu_1"),
                name: "read".into(),
                arguments: json!({"path": "README.md"}),
            })
        };
        let text = || AssistantPart::Text {
            text: "answer".to_owned(),
        };
        let responses_item = r#"{"type":"reasoning","id":"rs_1","encrypted_content":"enc"}"#;
        let cases = [
            // Kills dropping the replay, or adding a model check: Claude
            // drops blocks another Claude model cannot read.
            (
                "same provider, other claude model",
                assistant_from(
                    Some("anthropic"),
                    "claude-opus-4-1",
                    vec![thinking(Some("sig-123")), text()],
                ),
                json!([
                    {"type": "thinking", "thinking": "reasoned", "signature": "sig-123"},
                    {"type": "text", "text": "answer"},
                ]),
            ),
            // An unsigned block from the same provider (GLM behind an
            // Anthropic-dialect proxy) still replays, before its tool_use.
            (
                "same provider, unsigned, before tool_use",
                assistant_from(
                    Some("anthropic"),
                    "claude-sonnet-4-5",
                    vec![thinking(None), call()],
                ),
                json!([
                    {"type": "thinking", "thinking": "reasoned"},
                    {"type": "tool_use", "id": "toolu_1", "name": "fs_read", "input": {"path": "README.md"}},
                ]),
            ),
            // Kills dropping the provider guard: a Responses reasoning item
            // is not an Anthropic signature.
            (
                "openai responses item",
                assistant_from(
                    Some("openai"),
                    "gpt-5",
                    vec![thinking(Some(responses_item)), call()],
                ),
                json!([
                    {"type": "tool_use", "id": "toolu_1", "name": "fs_read", "input": {"path": "README.md"}},
                ]),
            ),
            // The same guard, for another provider's unsigned reasoning.
            (
                "openrouter unsigned reasoning",
                assistant_from(Some("openrouter"), "glm-5", vec![thinking(None), text()]),
                json!([{"type": "text", "text": "answer"}]),
            ),
            // Kills treating an unrecorded provider as a match.
            (
                "no recorded provider",
                assistant_from(
                    None,
                    "claude-sonnet-4-5",
                    vec![thinking(Some("sig-123")), text()],
                ),
                json!([{"type": "text", "text": "answer"}]),
            ),
            // A message left with only a foreign thinking block is dropped
            // rather than sent with empty content.
            (
                "only foreign thinking",
                assistant_from(
                    Some("openai"),
                    "gpt-5",
                    vec![thinking(Some(responses_item))],
                ),
                Value::Null,
            ),
        ];

        for (name, assistant, want) in cases {
            let request = sample_request(vec![Message::User(UserMessage::text("hi")), assistant]);
            let body = encode_request(&request, None).expect("encode");
            assert_eq!(body["messages"][1]["content"], want, "{name}");
        }
    }

    /// Empty user text parts never reach the wire; a user message left empty
    /// is dropped without splitting the tool results around it. Each row names
    /// the mutation it kills.
    #[test]
    fn request_drops_empty_user_text_parts() {
        let user = |parts: Vec<UserPart>| {
            Message::User(UserMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts,
            })
        };
        let text = |text: &str| UserPart::Text {
            text: text.to_owned(),
        };
        let tool_result = |id: &str| {
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from(id),
                content: ToolResult::Text {
                    text: "ok".to_owned(),
                },
                error: None,
                created_at: Utc::now(),
            })
        };
        let result_block = |id: &str| json!({"type": "tool_result", "tool_use_id": id, "content": "ok", "is_error": false});
        let cases = [
            // Kills dropping the filter.
            (
                "empty part next to text",
                vec![user(vec![text(""), text("hi")])],
                json!([{"role": "user", "content": [{"type": "text", "text": "hi"}]}]),
            ),
            // Kills dropping the empty-message check.
            ("only an empty part", vec![user(vec![text("")])], json!([])),
            // Kills filtering on `trim().is_empty()` or dropping non-text parts.
            (
                "whitespace and media are kept",
                vec![user(vec![
                    text(" "),
                    UserPart::Image {
                        media_type: "image/png".to_owned(),
                        data: Bytes::from_static(b"png"),
                    },
                ])],
                json!([{"role": "user", "content": [
                    {"type": "text", "text": " "},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "cG5n"}},
                ]}]),
            ),
            // Kills flushing before the emptiness check: an empty message
            // between results would split them into two user messages.
            (
                "empty message between tool results",
                vec![
                    tool_result("toolu_1"),
                    user(vec![text("")]),
                    tool_result("toolu_2"),
                ],
                json!([{"role": "user", "content": [result_block("toolu_1"), result_block("toolu_2")]}]),
            ),
        ];

        for (name, messages, want) in cases {
            let body = encode_request(&sample_request(messages), None).expect("encode");
            assert_eq!(body["messages"], want, "{name}");
        }
    }

    /// Prompt caching needs each request's messages to be a prefix of the
    /// next one's. The origin check and the empty-part filter depend only on
    /// the message itself, so appending a turn (a foreign-provider message and
    /// an empty user part included) leaves earlier messages unchanged. Kills
    /// any guard that reads a message's position, such as replaying foreign
    /// thinking only in the latest assistant message.
    #[test]
    fn request_messages_stay_a_prefix_as_the_transcript_grows() {
        let first = vec![
            Message::User(UserMessage::text("hi")),
            assistant_from(
                Some("openai"),
                "gpt-5",
                vec![
                    thinking(None),
                    AssistantPart::Text {
                        text: "a".to_owned(),
                    },
                ],
            ),
            Message::User(UserMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![
                    UserPart::Text {
                        text: String::new(),
                    },
                    UserPart::Text {
                        text: "b".to_owned(),
                    },
                ],
            }),
            assistant_from(
                Some("anthropic"),
                "claude-sonnet-4-5",
                vec![
                    thinking(Some("sig")),
                    AssistantPart::Text {
                        text: "c".to_owned(),
                    },
                ],
            ),
        ];
        let second = first
            .iter()
            .cloned()
            .chain([Message::User(UserMessage::text("next"))])
            .collect();
        let first = encode_request(&sample_request(first), None).expect("encode");
        let second = encode_request(&sample_request(second), None).expect("encode");
        let first = first["messages"].as_array().expect("messages");
        let second = second["messages"].as_array().expect("messages");

        assert_eq!(first[1]["content"], json!([{"type": "text", "text": "a"}]));
        assert_eq!(second[..first.len()], first[..]);
    }

    #[test]
    fn adaptive_xhigh_transmits_verbatim_regardless_of_model() {
        // Regression: xhigh used to clamp to "high" for every model except
        // claude-opus-4-7. The adaptive effort ladder is model-independent.
        for model in ["claude-opus-4-7-latest", "claude-fable-5", "custom-model"] {
            let mut request = sample_request(Vec::new());
            request.model.model = model.to_owned();
            request.model.reasoning = Some(ReasoningEffort::Xhigh);

            let body =
                encode_stream_request(&request, None, ThinkingMode::Adaptive).expect("encode");

            assert_eq!(body["thinking"]["type"], "adaptive", "{model}");
            assert_eq!(body["thinking"]["display"], "summarized", "{model}");
            assert_eq!(body["output_config"]["effort"], "xhigh", "{model}");
        }
    }

    #[test]
    fn thinking_mode_controls_wire_shape_for_every_model() {
        for model in [
            "claude-opus-4-7-latest",
            "claude-sonnet-4-6",
            "claude-mythos",
            "claude-haiku-4-5",
            "claude-legacy",
            "custom-model",
        ] {
            for (mode, expected) in [
                (
                    ThinkingMode::Adaptive,
                    json!({"type": "adaptive", "display": "summarized"}),
                ),
                (
                    ThinkingMode::DeprecatedBudget,
                    json!({"type": "enabled", "budget_tokens": 8192}),
                ),
            ] {
                let mut request = sample_request(Vec::new());
                request.model.model = model.to_owned();
                request.model.reasoning = Some(ReasoningEffort::Max);
                request.model.max_output_tokens = Some(16_384);
                let body = encode_stream_request(&request, None, mode).expect("encode");
                assert_eq!(body["thinking"], expected, "{model}: {mode:?}");
                if mode == ThinkingMode::Adaptive {
                    assert_eq!(body["output_config"], json!({"effort": "max"}));
                } else {
                    assert!(body.get("output_config").is_none());
                }
            }
        }
    }

    #[test]
    fn only_deprecated_thinking_depends_on_an_explicit_token_budget() {
        for (limit, expected_budget) in [
            (None, None),
            (Some(0), None),
            (Some(1024), None),
            (Some(1025), Some(1024)),
            (Some(4096), Some(4095)),
            (Some(u32::MAX), Some(8192)),
        ] {
            for mode in [ThinkingMode::Adaptive, ThinkingMode::DeprecatedBudget] {
                let mut request = sample_request(Vec::new());
                request.model.reasoning = Some(ReasoningEffort::High);
                request.model.max_output_tokens = limit;
                let body = encode_stream_request(&request, None, mode).expect("encode");
                match mode {
                    ThinkingMode::Adaptive => {
                        assert_eq!(body["thinking"]["type"], "adaptive");
                        assert!(body["thinking"].get("budget_tokens").is_none());
                    }
                    ThinkingMode::DeprecatedBudget => match expected_budget {
                        Some(budget) => assert_eq!(body["thinking"]["budget_tokens"], budget),
                        None => assert!(body.get("thinking").is_none()),
                    },
                }
                for reasoning in [None, Some(ReasoningEffort::None)] {
                    request.model.reasoning = reasoning;
                    let body = encode_stream_request(&request, None, mode).expect("encode");
                    assert!(body.get("thinking").is_none());
                    assert!(body.get("output_config").is_none());
                }
            }
        }
    }

    #[test]
    fn response_maps_text_and_tool_use_blocks() {
        let request = sample_request(Vec::new());
        let response = json!({
            "id": "msg_123",
            "stop_reason": "tool_use",
            "usage": {
                "input_tokens": 11,
                "output_tokens": 7,
            },
            "content": [
                { "type": "text", "text": "working" },
                { "type": "tool_use", "id": "toolu_123", "name": "fs_read", "input": { "path": "README.md" } }
            ]
        });

        let events = decode_response(&request, &response).expect("decode response");

        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "working"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::MessageEnd {
                stop_reason: StopReason::ToolUse,
                ..
            }
        )));
    }

    #[test]
    fn stream_decoder_maps_text_thinking_tool_use_usage_and_stop_reason() {
        let request = sample_request(Vec::new());
        let mut decoder = AnthropicStreamDecoder::new(&request);
        let mut events = Vec::new();
        for event in [
            json!({
                "type": "message_start",
                "message": {
                    "id": "msg_123",
                    "usage": {
                        "input_tokens": 11,
                        "output_tokens": 1,
                        "cache_creation_input_tokens": 2,
                        "cache_read_input_tokens": 3,
                    }
                }
            }),
            json!({"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "done"}}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({"type": "content_block_start", "index": 1, "content_block": {"type": "thinking", "thinking": ""}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "thinking_delta", "thinking": "think"}}),
            json!({"type": "content_block_delta", "index": 1, "delta": {"type": "signature_delta", "signature": "sig-123"}}),
            json!({"type": "content_block_stop", "index": 1}),
            json!({"type": "content_block_start", "index": 2, "content_block": {"type": "tool_use", "id": "toolu_123", "name": "fs_read", "input": {}}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": "{\"path\""}}),
            json!({"type": "content_block_delta", "index": 2, "delta": {"type": "input_json_delta", "partial_json": ":\"README.md\"}"}}),
            json!({"type": "content_block_stop", "index": 2}),
            json!({"type": "message_delta", "delta": {"stop_reason": "tool_use"}, "usage": {"output_tokens": 7}}),
            json!({"type": "message_stop"}),
        ] {
            events.extend(decoder.decode(&event).expect("decode event"));
        }

        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::MessageStart { id } if id.0 == "msg_123"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ThinkingDelta { delta, .. } if delta == "think"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ThinkingEnd { signature, .. } if signature.as_deref() == Some("sig-123")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolArgsDelta { delta, .. } if delta.contains("README.md")
        )));
        // input_tokens folds in cache traffic: 11 uncached + 2 written + 3 read.
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::UsageUpdate { usage }
                if usage.input_tokens == 16
                    && usage.output_tokens == 7
                    && usage.cache_creation_input_tokens == 2
                    && usage.cache_read_input_tokens == 3
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::MessageEnd { stop_reason, .. } if *stop_reason == StopReason::ToolUse
        )));
    }

    #[test]
    fn stream_decoder_merges_cumulative_input_and_cache_usage_from_deltas() {
        let cases = [
            (
                "final input and cache counts replace provisional counts",
                json!({"input_tokens": 10, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 30}),
                vec![
                    json!({"input_tokens": 100, "cache_creation_input_tokens": 200, "cache_read_input_tokens": 80_000, "output_tokens": 500}),
                ],
                Usage {
                    input_tokens: 80_300,
                    output_tokens: 500,
                    cache_creation_input_tokens: 200,
                    cache_read_input_tokens: 80_000,
                },
            ),
            (
                "output-only deltas retain input counters",
                json!({"input_tokens": 10, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 80_000}),
                vec![json!({"output_tokens": 500}), json!({"output_tokens": 600})],
                Usage {
                    input_tokens: 80_030,
                    output_tokens: 600,
                    cache_creation_input_tokens: 20,
                    cache_read_input_tokens: 80_000,
                },
            ),
            (
                "partial and repeated deltas do not double count cache tokens",
                json!({"input_tokens": 10, "cache_creation_input_tokens": 20, "cache_read_input_tokens": 30}),
                vec![
                    json!({"cache_read_input_tokens": 80_000}),
                    json!({"cache_read_input_tokens": 80_000}),
                    json!({"input_tokens": 0, "cache_creation_input_tokens": 0, "output_tokens": 600}),
                ],
                Usage {
                    input_tokens: 80_000,
                    output_tokens: 600,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 80_000,
                },
            ),
            (
                "raw input survives saturation when cache counters change",
                json!({"input_tokens": u64::MAX, "cache_read_input_tokens": 20}),
                vec![json!({"cache_read_input_tokens": 0, "output_tokens": 600})],
                Usage {
                    input_tokens: u64::MAX,
                    output_tokens: 600,
                    cache_creation_input_tokens: 0,
                    cache_read_input_tokens: 0,
                },
            ),
        ];
        for (name, initial, updates, expected) in cases {
            let mut decoder = AnthropicStreamDecoder::new(&sample_request(Vec::new()));
            decoder.decode(&json!({"type": "message_start", "message": {"id": "msg_test", "usage": initial}})).expect(name);
            for usage in updates {
                let events = decoder
                    .decode(&json!({"type": "message_delta", "usage": usage}))
                    .expect(name);
                assert!(
                    matches!(events.as_slice(), [StreamEvent::UsageUpdate { .. }]),
                    "{name}"
                );
            }
            assert_eq!(decoder.usage, expected, "{name}");
            let mut ledger = halter_protocol::TokenLedger::default();
            let message = halter_protocol::AssistantMessage {
                id: MessageId::new(),
                created_at: chrono::Utc::now(),
                parts: vec![AssistantPart::Text {
                    text: "done".to_owned(),
                }],
                usage: Some(decoder.usage),
                stop_reason: Some(StopReason::EndTurn),
                replay_meta: Default::default(),
            };
            ledger.record(&Message::Assistant(message));
            assert!(
                ledger.effective_tokens() >= 80_000,
                "{name}: compaction must see the full context"
            );
        }
    }

    /// In-band `error` events must carry the shared retryability
    /// classification: rate-limit/overload retryable (previously every
    /// in-band error was hardcoded non-retryable), request errors fatal.
    #[test]
    fn stream_decoder_classifies_in_band_error_events() {
        use halter_protocol::ProviderErrorKind;

        let cases: &[(&str, &str, ProviderErrorKind, bool)] = &[
            (
                "rate_limit_error",
                "Number of requests exceeded your rate limit",
                ProviderErrorKind::RateLimited,
                false,
            ),
            (
                "overloaded_error",
                "Overloaded",
                ProviderErrorKind::Transient,
                true,
            ),
            (
                "api_error",
                "internal server error",
                ProviderErrorKind::Transient,
                false,
            ),
            (
                "invalid_request_error",
                "max_tokens too large",
                ProviderErrorKind::Fatal,
                false,
            ),
        ];

        let request = sample_request(Vec::new());
        for (error_type, message, want_kind, want_hint) in cases {
            let mut decoder = AnthropicStreamDecoder::new(&request);
            let events = decoder
                .decode(&json!({
                    "type": "error",
                    "error": { "type": error_type, "message": message }
                }))
                .expect("decode error event");

            let [StreamEvent::Error { error }] = events.as_slice() else {
                panic!("{error_type}: expected a single error event, got {events:?}");
            };
            assert_eq!(error.kind, *want_kind, "{error_type}");
            assert_eq!(error.backoff_hint.is_some(), *want_hint, "{error_type}");
            assert!(error.message.contains(message), "{error_type}");
        }
    }

    fn refusal(category: Option<&str>, explanation: Option<&str>) -> StopReason {
        StopReason::Refusal(Refusal {
            category: category.map(str::to_owned),
            explanation: explanation.map(str::to_owned),
        })
    }

    /// Every `stop_reason`, and every documented `stop_details` shape, as the
    /// stream delivers them: details on `delta` alongside `stop_reason`, at
    /// the event level, null, partial, missing, or with a category the docs
    /// do not list yet. A refusal is never `Error` and never `EndTurn`.
    #[test]
    fn stream_decoder_maps_stop_reasons_and_refusal_details() {
        let details = json!({
            "type": "refusal",
            "category": "cyber",
            "explanation": "This request was flagged by the cyber classifier.",
            "recommended_model": "claude-opus-4-1",
        });
        let cases = [
            (
                "end turn",
                json!({"delta": {"stop_reason": "end_turn"}}),
                StopReason::EndTurn,
            ),
            (
                "stop sequence",
                json!({"delta": {"stop_reason": "stop_sequence"}}),
                StopReason::EndTurn,
            ),
            (
                "tool use",
                json!({"delta": {"stop_reason": "tool_use"}}),
                StopReason::ToolUse,
            ),
            (
                "max tokens",
                json!({"delta": {"stop_reason": "max_tokens"}}),
                StopReason::MaxTokens,
            ),
            (
                "pause turn",
                json!({"delta": {"stop_reason": "pause_turn"}}),
                StopReason::Interrupted,
            ),
            (
                "refusal with details on delta",
                json!({"delta": {"stop_reason": "refusal", "stop_details": details}}),
                refusal(
                    Some("cyber"),
                    Some("This request was flagged by the cyber classifier."),
                ),
            ),
            (
                "refusal with details on the event",
                json!({"delta": {"stop_reason": "refusal"}, "stop_details": details}),
                refusal(
                    Some("cyber"),
                    Some("This request was flagged by the cyber classifier."),
                ),
            ),
            (
                "refusal with null details",
                json!({"delta": {"stop_reason": "refusal", "stop_details": {
                    "type": "refusal", "category": null, "explanation": null
                }}}),
                refusal(None, None),
            ),
            (
                "refusal without details",
                json!({"delta": {"stop_reason": "refusal"}}),
                refusal(None, None),
            ),
            (
                "refusal with an unknown category",
                json!({"delta": {"stop_reason": "refusal", "stop_details": {
                    "type": "refusal", "category": "some_future_category"
                }}}),
                refusal(Some("some_future_category"), None),
            ),
            (
                "details ignored for other stop reasons",
                json!({"delta": {"stop_reason": "end_turn", "stop_details": details}}),
                StopReason::EndTurn,
            ),
        ];
        let request = sample_request(Vec::new());
        for (name, delta, expected) in cases {
            let mut decoder = AnthropicStreamDecoder::new(&request);
            decoder
                .decode(&json!({"type": "message_start", "message": {"id": "msg_test"}}))
                .expect(name);
            let mut delta = delta;
            delta["type"] = json!("message_delta");
            decoder.decode(&delta).expect(name);
            let events = decoder
                .decode(&json!({"type": "message_stop"}))
                .expect(name);
            let [StreamEvent::MessageEnd { stop_reason, .. }] = events.as_slice() else {
                panic!("{name}: expected MessageEnd, got {events:?}");
            };
            assert_eq!(stop_reason, &expected, "{name}");
        }
    }

    /// The non-streaming body carries `stop_details` at the top level.
    #[test]
    fn decode_stop_reason_reads_top_level_refusal_details() {
        let cases = [
            (json!({}), StopReason::EndTurn),
            (json!({"stop_reason": "tool_use"}), StopReason::ToolUse),
            (
                json!({"stop_reason": "refusal", "stop_details": {
                    "type": "refusal", "category": "bio", "explanation": "no"
                }}),
                refusal(Some("bio"), Some("no")),
            ),
            (json!({"stop_reason": "refusal"}), refusal(None, None)),
        ];
        for (response, expected) in cases {
            assert_eq!(decode_stop_reason(&response), expected, "{response}");
        }
    }

    #[test]
    fn stream_decoder_defaults_malformed_error_events_to_fatal() {
        let request = sample_request(Vec::new());
        let mut decoder = AnthropicStreamDecoder::new(&request);
        let events = decoder
            .decode(&json!({"type": "error"}))
            .expect("decode error event");

        let [StreamEvent::Error { error }] = events.as_slice() else {
            panic!("expected a single error event, got {events:?}");
        };
        assert_eq!(error.kind, halter_protocol::ProviderErrorKind::Fatal);
        assert!(error.message.contains("anthropic stream error"));
    }

    #[test]
    fn compaction_request_and_response_use_anthropic_inline_summary_shape() {
        let request = sample_compaction_request();
        let body = encode_compaction_request(&request, None).expect("encode compaction");

        assert_eq!(body["model"], "claude-sonnet-4-5");
        assert!(body.get("temperature").is_none());
        assert!(
            body["messages"][0]["content"][0]["text"]
                .as_str()
                .is_some_and(|text| text.contains("assistant:"))
        );

        let response = json!({
            "id": "msg_summary",
            "content": [
                {"type": "text", "text": "Summary of the compacted turn"}
            ],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": 30,
                "output_tokens": 9,
            }
        });
        let decoded = decode_compaction_response(&response).expect("decode compaction");

        assert_eq!(decoded.usage.input_tokens, 30);
        assert_eq!(decoded.output[0]["type"], COMPACTED_CONTEXT_TYPE);
        assert_eq!(decoded.output[0]["text"], "Summary of the compacted turn");
    }

    #[test]
    fn compaction_response_applies_only_a_finished_summary() {
        // (case, stop fields, Ok(output items) or Err(message fragment))
        let cases: [(&str, Value, Result<usize, &str>); 6] = [
            ("end_turn", json!({"stop_reason": "end_turn"}), Ok(1)),
            (
                "stop_sequence",
                json!({"stop_reason": "stop_sequence"}),
                Ok(1),
            ),
            (
                // The eval's truncated summary: text present, cut mid-list.
                "refusal with partial text",
                json!({
                    "stop_reason": "refusal",
                    "stop_details": {"category": "reasoning_extraction"},
                }),
                Err("stop_reason refusal (reasoning_extraction)"),
            ),
            (
                "max_tokens",
                json!({"stop_reason": "max_tokens"}),
                Err("stop_reason max_tokens"),
            ),
            ("missing", json!({}), Err("stop_reason missing")),
            (
                "null",
                json!({"stop_reason": null}),
                Err("stop_reason missing"),
            ),
        ];
        for (case, stop, expected) in cases {
            let mut response = json!({
                "content": [{"type": "text", "text": "Summary so far:\n  -"}],
                "usage": {"input_tokens": 30, "output_tokens": 9},
            });
            response
                .as_object_mut()
                .expect("object")
                .extend(stop.as_object().expect("object").clone());
            match (decode_compaction_response(&response), expected) {
                (Ok(decoded), Ok(items)) => assert_eq!(decoded.output.len(), items, "{case}"),
                // A rejection still carries what was billed and said.
                (Err(error), Err(fragment)) => {
                    let rejected = error
                        .downcast_ref::<ProviderCompactionRejected>()
                        .unwrap_or_else(|| panic!("{case}: untyped {error}"));
                    assert!(rejected.reason.contains(fragment), "{case}: {error}");
                    assert_eq!(rejected.text, "Summary so far:\n  -", "{case}");
                    assert_eq!(
                        (rejected.usage.input_tokens, rejected.usage.output_tokens),
                        (30, 9),
                        "{case}"
                    );
                }
                (got, want) => panic!("{case}: got {got:?}, want {want:?}"),
            }
        }
    }

    #[test]
    fn compaction_transcript_omits_thinking() {
        let mut request = sample_compaction_request();
        request.messages = vec![Message::Assistant(AssistantMessage {
            id: MessageId::new(),
            created_at: Utc::now(),
            parts: vec![
                AssistantPart::Thinking(halter_protocol::ThinkingBlock {
                    text: "private reasoning".into(),
                    signature: Some("sig-123".to_owned()),
                }),
                AssistantPart::Text {
                    text: "visible answer".to_owned(),
                },
            ],
            stop_reason: None,
            usage: None,
            replay_meta: Default::default(),
        })];
        let body = encode_compaction_request(&request, None).expect("encode compaction");
        let transcript = body["messages"][0]["content"][0]["text"]
            .as_str()
            .expect("transcript text");

        assert!(transcript.contains("visible answer"), "{transcript}");
        assert!(!transcript.contains("private reasoning"), "{transcript}");
        assert!(!transcript.contains("[thinking]"), "{transcript}");
    }

    fn sample_request(messages: Vec<Message>) -> ProviderRequest {
        let mut provider_aliases = IndexMap::new();
        provider_aliases.insert(ProviderKind::Anthropic, ToolAlias::from("fs_read"));
        ProviderRequest {
            session_id: Default::default(),
            turn_id: TurnId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("claude_default"),
                provider: ProviderName::from("anthropic"),
                provider_kind: ProviderKind::Anthropic,
                api_kind: ApiKind::AnthropicMessages,
                model: "claude-sonnet-4-5".to_owned(),
                max_input_tokens: Some(200_000),
                max_output_tokens: Some(8_192),
                reasoning: None,
                tokens_per_minute: None,
            },
            prompt: AssembledPrompt {
                segments: vec![PromptSegment {
                    id: PromptSegmentId::new(),
                    text: "follow plan".to_owned(),
                    volatility: Volatility::Static,
                    cache_scope: CacheScope::PrefixCacheable,
                    content_hash: "hash".to_owned(),
                    kind: PromptSegmentKind::System,
                }],
                transcript: messages.clone(),
                ordered_segments: Vec::new(),
                prefix_cache_key: "cache-key".to_owned(),
                rendered_prefix: "follow plan".to_owned(),
                rendered_transcript: String::new(),
                rendered: String::new(),
                cache_breakpoints: CacheBreakpoints::default(),
                system_segment_count: 0,
                skill_segment_count: 0,
            },
            compacted_prefix: Vec::new(),
            messages,
            tools: vec![ToolSpec {
                name: "read".into(),
                description: "Read a file".to_owned(),
                input_schema: json!({"type": "object"}),
                concurrency: ToolConcurrency::ReadOnly,
                capabilities: ToolCapabilities::default(),
                provider_aliases,
            }],
            previous_response_id: None,
            new_messages_start: 0,
        }
    }

    fn sample_compaction_request() -> ProviderCompactionRequest {
        let request = sample_request(vec![
            Message::User(UserMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![UserPart::Text {
                    text: "inspect README".to_owned(),
                }],
            }),
            Message::Assistant(AssistantMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![AssistantPart::Text {
                    text: "I inspected it.".to_owned(),
                }],
                stop_reason: None,
                usage: None,
                replay_meta: Default::default(),
            }),
            Message::Tool(ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("toolu_123"),
                content: ToolResult::Text {
                    text: "README contents".to_owned(),
                },
                error: None,
                created_at: Utc::now(),
            }),
        ]);

        ProviderCompactionRequest {
            session_id: Default::default(),
            model: request.model,
            compacted_prefix: vec![json!({
                "type": COMPACTED_CONTEXT_TYPE,
                "text": "Earlier summary",
            })],
            messages: request.messages,
            tools: request.tools,
            instructions: "Summarize the session".to_owned(),
        }
    }

    #[test]
    fn tool_results_flag_failures_and_keep_successes_unchanged() {
        let error = Some(halter_protocol::ToolError::new("boom"));
        let text = |text: &str| ToolResult::Text {
            text: text.to_owned(),
        };
        for (content, error, expected) in [
            (ToolResult::Empty, error.clone(), json!(["boom", true])),
            (
                text("partial"),
                error,
                json!(["partial\n\nerror: boom", true]),
            ),
            (text("done"), None, json!(["done", false])),
        ] {
            let encoded = encode_tool_result(&ToolResultMessage {
                id: MessageId::new(),
                call_id: ToolCallId::from("call"),
                content,
                error,
                created_at: Utc::now(),
            });
            assert_eq!(json!([encoded["content"], encoded["is_error"]]), expected);
        }
    }

    #[test]
    fn tool_call_arguments_that_are_not_an_object_replay_as_an_empty_object() {
        for (arguments, expected) in [
            (json!({"path": "README.md"}), json!({"path": "README.md"})),
            (json!(r#"{"path":"#), json!({})),
        ] {
            let request = sample_request(vec![Message::Assistant(AssistantMessage {
                id: MessageId::new(),
                created_at: Utc::now(),
                parts: vec![AssistantPart::ToolCall(ToolCall {
                    id: ToolCallId::from("call"),
                    name: "read".into(),
                    arguments,
                })],
                stop_reason: None,
                usage: None,
                replay_meta: Default::default(),
            })]);
            let body = encode_request(&request, None).expect("encode request");
            assert_eq!(body["messages"][0]["content"][0]["input"], expected);
        }
    }
}
