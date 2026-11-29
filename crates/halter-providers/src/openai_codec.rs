// pattern: Functional Core

use std::collections::{BTreeMap, BTreeSet};

use anyhow::Context;
use async_openai::types::responses::{
    FunctionToolCall, OutputItem, OutputMessage, OutputMessageContent, ReasoningItem, Response,
    ResponseStreamEvent, SummaryPart,
};
use halter_protocol::{
    ApiKind, AssistantPart, BlockId, Message, MessageId, OpenRouterRouting,
    ProviderCompactionRejected, ProviderCompactionRequest, ProviderCompactionResponse,
    ProviderKind, ProviderRequest, ReasoningEffort, Refusal, StopReason, StreamEvent, Usage,
    UserPart,
};
use serde_json::{Map, Value, json};
use tracing::warn;

use crate::openai_error::is_refusal_reason;

use crate::codec_common::{
    assistant_text, bounded_provider_id, bounded_provider_id_with_prefix, canonical_tool_name,
    collect_system_text, data_url, document_filename, has_user_media, in_band_messages,
    tool_name_for_provider, user_text,
};

// Alias the consolidated PROVIDER_ID_MAX_LEN from codec_common (finding L14).
// Kept as a named alias because the local sites read more clearly with the
// responses-item-specific identifier at the callsite.
const RESPONSES_ITEM_ID_MAX_LEN: usize = crate::codec_common::PROVIDER_ID_MAX_LEN;
/// Tag pair that wraps an in-band (non-dedicated) compaction summary so
/// the model can clearly distinguish lossy summarized history from
/// authoritative system content. The runtime relies on these literal
/// markers when computing eligibility windows, so changing them requires
/// a coordinated update.
pub(crate) const COMPACTION_OPEN_TAG: &str = "<compaction>\n";
pub(crate) const COMPACTION_CLOSE_TAG: &str = "\n</compaction>";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponsesInstructionMode {
    DeveloperMessage,
    TopLevelRequired,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ResponsesRequestOptions<'a> {
    pub stream: bool,
    pub store: Option<bool>,
    pub prompt_cache_key: Option<&'a str>,
    pub include_encrypted_reasoning: bool,
    /// Value of every function tool's `strict` field. Always sent, because
    /// the Responses API defaults an omitted `strict` to `true`.
    pub strict_tools: bool,
    pub reasoning_summary: Option<&'a str>,
    pub instruction_mode: ResponsesInstructionMode,
    /// Sampling temperature forwarded to the Responses API when configured.
    pub temperature: Option<f32>,
    /// OpenRouter upstream routing preference forwarded as the `provider`
    /// object when configured.
    pub routing: Option<&'a OpenRouterRouting>,
}

pub(crate) fn encode_responses_request(
    request: &ProviderRequest,
    options: ResponsesRequestOptions<'_>,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::OpenAiResponses {
        anyhow::bail!("failed to encode openai responses request: unsupported api kind");
    }

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(request.model.model.clone()),
    );

    let system_text = collect_system_text(request);
    if options.instruction_mode == ResponsesInstructionMode::TopLevelRequired {
        let instructions = system_text.as_deref().ok_or_else(|| {
            anyhow::anyhow!(
                "failed to encode openai responses request: top-level instructions are required"
            )
        })?;
        body.insert(
            "instructions".to_owned(),
            Value::String(instructions.to_owned()),
        );
    }

    // When chaining via previous_response_id, only send new messages.
    // The server retains the prior conversation state.
    if let Some(ref prev_id) = request.previous_response_id {
        body.insert(
            "previous_response_id".to_owned(),
            Value::String(prev_id.clone()),
        );
        if request.new_messages_start > request.messages.len() {
            anyhow::bail!(
                "failed to encode openai responses request: new_messages_start {} exceeds message count {}",
                request.new_messages_start,
                request.messages.len()
            );
        }
        let input = encode_responses_input_slice(
            in_band_messages(&request.messages, request.new_messages_start),
            request,
        )?;
        validate_responses_input_item_ids(&input)?;
        body.insert("input".to_owned(), Value::Array(input));
    } else {
        let developer_message = (options.instruction_mode
            == ResponsesInstructionMode::DeveloperMessage)
            .then_some(system_text.as_deref())
            .flatten();
        let replay = if options.store == Some(false)
            && request.model.provider_kind != ProviderKind::OpenRouter
        {
            ReasoningReplay::Encrypted
        } else {
            ReasoningReplay::All
        };
        let input = encode_responses_input(request, developer_message, replay)?;
        validate_responses_input_item_ids(&input)?;
        body.insert("input".to_owned(), Value::Array(input));
    }

    body.insert("stream".to_owned(), Value::Bool(options.stream));
    if let Some(temperature) = options.temperature {
        body.insert("temperature".to_owned(), json!(temperature));
    }
    if let Some(routing) = options.routing {
        body.insert("provider".to_owned(), encode_openrouter_routing(routing)?);
    }

    if let Some(max_output_tokens) = request.model.max_output_tokens {
        body.insert("max_output_tokens".to_owned(), json!(max_output_tokens));
    }
    if let Some(store) = options.store {
        body.insert("store".to_owned(), Value::Bool(store));
    }
    if let Some(prompt_cache_key) = options.prompt_cache_key {
        body.insert(
            "prompt_cache_key".to_owned(),
            Value::String(prompt_cache_key.to_owned()),
        );
    }
    if let Some(reasoning) =
        encode_openai_reasoning(request.model.reasoning, options.reasoning_summary)
    {
        body.insert("reasoning".to_owned(), reasoning);
        if options.include_encrypted_reasoning {
            body.insert("include".to_owned(), json!(["reasoning.encrypted_content"]));
        }
    }
    if !request.tools.is_empty() {
        body.insert(
            "tools".to_owned(),
            Value::Array(encode_responses_tools(request, options.strict_tools)),
        );
    }

    Ok(Value::Object(body))
}

pub(crate) fn encode_responses_compact_request(
    request: &ProviderCompactionRequest,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::OpenAiResponses {
        anyhow::bail!("failed to encode openai compaction request: unsupported api kind");
    }

    let input = encode_responses_compact_input(request)?;
    validate_responses_input_item_ids(&input)?;
    Ok(json!({
        "model": request.model.model,
        "input": input,
        "instructions": request.instructions,
    }))
}

pub(crate) fn encode_openrouter_compact_request(
    request: &ProviderCompactionRequest,
    routing: Option<&OpenRouterRouting>,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::OpenAiResponses {
        anyhow::bail!("failed to encode openrouter compaction request: unsupported api kind");
    }

    // The ask rides as the last user turn, as a model-summary request's does:
    // behind a transcript that ends on the assistant, top-level
    // `instructions` read as a system prompt and the model continues the
    // conversation instead of summarizing it.
    let mut input = encode_responses_compact_input(request)?;
    input.push(encode_responses_user_message(
        &halter_protocol::UserMessage::text(request.instructions.clone()),
    )?);
    validate_responses_input_item_ids(&input)?;
    let mut body = json!({
        "model": request.model.model.clone(),
        "input": input,
        "stream": false,
        "store": false,
    });
    if let Some(routing) = routing {
        body["provider"] = encode_openrouter_routing(routing)?;
    }
    Ok(body)
}

/// Render an upstream routing preference as OpenRouter's `provider` request
/// object. The preference's serde form is that object, so this is a
/// re-serialization rather than a second encoding of the same shape.
fn encode_openrouter_routing(routing: &OpenRouterRouting) -> anyhow::Result<Value> {
    serde_json::to_value(routing)
        .context("failed to encode openrouter request: unserializable provider routing")
}

pub(crate) fn decode_responses_compact_response(
    response: &Value,
) -> anyhow::Result<ProviderCompactionResponse> {
    let output = response
        .get("output")
        .and_then(Value::as_array)
        .cloned()
        .ok_or_else(|| {
            anyhow::anyhow!("failed to decode openai compaction response: missing output array")
        })?;

    Ok(ProviderCompactionResponse {
        output,
        usage: decode_openai_usage(response),
    })
}

pub(crate) fn decode_openrouter_compact_response(
    response: &Value,
) -> anyhow::Result<ProviderCompactionResponse> {
    // An incomplete response still carries the text produced before the cut;
    // only a completed one is a summary.
    if let Some(status) = response
        .get("status")
        .and_then(Value::as_str)
        .filter(|status| *status != "completed")
    {
        let reason = response
            .pointer("/incomplete_details/reason")
            .and_then(Value::as_str)
            .map(|reason| format!(" ({reason})"))
            .unwrap_or_default();
        let text = response
            .get("output")
            .and_then(Value::as_array)
            .map(|output| openrouter_compaction_output_text(output))
            .unwrap_or_default();
        return Err(ProviderCompactionRejected {
            reason: format!(
                "failed to decode openrouter compaction response: status {status}{reason}"
            ),
            text,
            usage: decode_openai_usage(response),
        }
        .into());
    }
    let output = response
        .get("output")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            anyhow::anyhow!("failed to decode openrouter compaction response: missing output array")
        })?;
    let compacted_text = openrouter_compaction_output_text(output);
    let output = if compacted_text.is_empty() {
        Vec::new()
    } else {
        vec![encode_responses_developer_message(&format!(
            "{COMPACTION_OPEN_TAG}{compacted_text}{COMPACTION_CLOSE_TAG}"
        ))]
    };

    Ok(ProviderCompactionResponse {
        output,
        usage: decode_openai_usage(response),
    })
}

fn encode_responses_compact_input(
    request: &ProviderCompactionRequest,
) -> anyhow::Result<Vec<Value>> {
    let mut input = request.compacted_prefix.clone();
    for message in in_band_messages(&request.messages, 0) {
        match message {
            Message::System(system) => input.push(encode_responses_developer_message(&system.text)),
            Message::User(user) => input.push(encode_responses_user_message(user)?),
            Message::Assistant(assistant) => {
                if let Some(message) = encode_responses_assistant_message(assistant) {
                    input.push(message);
                }
                for part in &assistant.parts {
                    if let AssistantPart::ToolCall(call) = part {
                        input.push(json!({
                            "type": "function_call",
                            "id": responses_function_call_item_id(&call.id),
                            "call_id": call.id,
                            "name": tool_name_for_provider(
                                &call.name,
                                &request.tools,
                                request.model.provider_kind,
                            ),
                            "arguments": call.arguments.to_string(),
                            "status": "completed",
                        }));
                    }
                }
            }
            Message::Tool(tool) => input.push(encode_responses_tool_output(tool)),
        }
    }

    Ok(input)
}

#[cfg(test)]
pub(crate) fn decode_responses_response(
    request: &ProviderRequest,
    response: &Value,
) -> anyhow::Result<Vec<StreamEvent>> {
    let message_id = response_output_message_id(response).unwrap_or_default();
    let mut events = vec![StreamEvent::MessageStart {
        id: message_id.clone(),
    }];
    let mut saw_tool_call = false;
    let mut refusal_text: Option<&str> = None;

    for item in response
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        match item.get("type").and_then(Value::as_str).unwrap_or_default() {
            "message" => {
                if let Some(content) = item.get("content").and_then(Value::as_array) {
                    for block in content {
                        if block.get("type").and_then(Value::as_str) == Some("refusal") {
                            refusal_text = block.get("refusal").and_then(Value::as_str);
                            continue;
                        }
                        if let Some(text) = block
                            .get("text")
                            .and_then(Value::as_str)
                            .or_else(|| block.get("output_text").and_then(Value::as_str))
                        {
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
                }
            }
            "reasoning" => {
                let text = reasoning_text(item);
                if !text.is_empty() {
                    let block_id = BlockId::new();
                    events.push(StreamEvent::ThinkingStart {
                        id: block_id.clone(),
                    });
                    events.push(StreamEvent::ThinkingDelta {
                        id: block_id.clone(),
                        delta: text,
                    });
                    events.push(StreamEvent::ThinkingEnd {
                        id: block_id,
                        signature: Some(item.to_string()),
                    });
                }
            }
            "function_call" => {
                let block_id = BlockId::new();
                saw_tool_call = true;
                let tool_call_id = item
                    .get("call_id")
                    .and_then(Value::as_str)
                    .or_else(|| item.get("id").and_then(Value::as_str))
                    .map(|value| value.into())
                    .unwrap_or_default();
                let tool_name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .map(|name| {
                        canonical_tool_name(name, &request.tools, request.model.provider_kind)
                    })
                    .unwrap_or_else(|| "tool".into());
                let arguments = item
                    .get("arguments")
                    .map(openai_arguments_string)
                    .unwrap_or_else(|| "{}".to_owned());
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

    events.push(StreamEvent::UsageUpdate {
        usage: decode_openai_usage(response),
    });
    events.push(StreamEvent::MessageEnd {
        id: message_id,
        stop_reason: responses_stop_reason(
            response
                .pointer("/incomplete_details/reason")
                .and_then(Value::as_str),
            response.get("error").and_then(|error| {
                Some((
                    error.get("code")?.as_str()?,
                    error.get("message").and_then(Value::as_str).unwrap_or(""),
                ))
            }),
            refusal_text,
            saw_tool_call,
        ),
        response_id: response_output_response_id(response),
    });
    Ok(events)
}

#[derive(Debug, Clone)]
pub(crate) struct ResponsesStreamDecoder {
    tool_specs: Vec<halter_protocol::ToolSpec>,
    provider_kind: halter_protocol::ProviderKind,
    track_response_id: bool,
    response_id: Option<String>,
    message_id: Option<MessageId>,
    started: bool,
    saw_tool_call: bool,
    /// Refusal text from `response.refusal.*` events or a `refusal` content
    /// part. Kept out of the message text: it decides the stop reason.
    refusal: Option<String>,
    active_text: Option<PendingTextBlock>,
    active_reasoning: Option<PendingReasoningBlock>,
    active_tool_calls: BTreeMap<String, PendingToolCallBlock>,
    completed_tool_calls: BTreeSet<String>,
}

#[derive(Debug, Clone)]
struct PendingTextBlock {
    id: BlockId,
    text: String,
}

#[derive(Debug, Clone)]
struct PendingReasoningBlock {
    id: BlockId,
    text: String,
    mode: Option<ReasoningStreamMode>,
    summary_parts: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningStreamMode {
    Summary,
    Text,
}

#[derive(Debug, Clone)]
struct PendingToolCallBlock {
    id: BlockId,
    arguments: String,
}

impl ResponsesStreamDecoder {
    #[must_use]
    pub(crate) fn new(request: &ProviderRequest, track_response_id: bool) -> Self {
        Self {
            tool_specs: request.tools.clone(),
            provider_kind: request.model.provider_kind,
            track_response_id,
            response_id: None,
            message_id: None,
            started: false,
            saw_tool_call: false,
            refusal: None,
            active_text: None,
            active_reasoning: None,
            active_tool_calls: BTreeMap::new(),
            completed_tool_calls: BTreeSet::new(),
        }
    }

    pub(crate) fn decode(
        &mut self,
        event: ResponseStreamEvent,
    ) -> anyhow::Result<Vec<StreamEvent>> {
        let mut events = Vec::new();
        match event {
            ResponseStreamEvent::ResponseCreated(event) => {
                self.remember_response_id(&event.response.id);
            }
            ResponseStreamEvent::ResponseOutputItemAdded(event) => match event.item {
                OutputItem::Message(message) => {
                    self.ensure_message_started(Some(&message.id), &mut events);
                    self.open_text_block(&mut events);
                    let initial_text = output_message_text(&message);
                    self.push_text_delta(&initial_text, &mut events);
                }
                OutputItem::Reasoning(reasoning) => {
                    self.ensure_message_started(None, &mut events);
                    self.open_reasoning_block(&mut events);
                    let initial_text = reasoning_item_text(&reasoning);
                    if !initial_text.is_empty() {
                        let mode = if reasoning.summary.is_empty() {
                            ReasoningStreamMode::Text
                        } else {
                            ReasoningStreamMode::Summary
                        };
                        self.push_reasoning_delta(&initial_text, mode, &mut events);
                    }
                }
                OutputItem::FunctionCall(call) => {
                    self.ensure_message_started(None, &mut events);
                    self.start_tool_call(
                        tool_item_key(call.id.as_deref(), event.output_index),
                        &call,
                        &mut events,
                    );
                }
                _ => {}
            },
            ResponseStreamEvent::ResponseOutputTextDelta(event) => {
                self.push_text_delta(&event.delta, &mut events);
            }
            ResponseStreamEvent::ResponseOutputTextDone(event) => {
                self.finish_text_block(Some(&event.text), &mut events);
            }
            ResponseStreamEvent::ResponseRefusalDelta(event) => {
                self.refusal
                    .get_or_insert_with(String::new)
                    .push_str(&event.delta);
            }
            ResponseStreamEvent::ResponseRefusalDone(event) => {
                self.refusal = Some(event.refusal);
            }
            ResponseStreamEvent::ResponseReasoningSummaryPartAdded(_) => {
                self.start_reasoning_summary_part(&mut events);
            }
            ResponseStreamEvent::ResponseReasoningSummaryTextDelta(event) => {
                self.push_reasoning_delta(&event.delta, ReasoningStreamMode::Summary, &mut events);
            }
            ResponseStreamEvent::ResponseReasoningSummaryTextDone(event) => {
                self.finish_reasoning_text_fragment(
                    &event.text,
                    ReasoningStreamMode::Summary,
                    &mut events,
                );
            }
            ResponseStreamEvent::ResponseReasoningTextDelta(event) => {
                self.push_reasoning_delta(&event.delta, ReasoningStreamMode::Text, &mut events);
            }
            ResponseStreamEvent::ResponseReasoningTextDone(event) => {
                self.finish_reasoning_text_fragment(
                    &event.text,
                    ReasoningStreamMode::Text,
                    &mut events,
                );
            }
            ResponseStreamEvent::ResponseFunctionCallArgumentsDelta(event) => {
                self.push_tool_args_delta(&event.item_id, &event.delta, &mut events)?;
            }
            ResponseStreamEvent::ResponseFunctionCallArgumentsDone(event) => {
                self.finish_tool_call(
                    &event.item_id,
                    Some(&event.arguments),
                    None,
                    None,
                    &mut events,
                )?;
            }
            ResponseStreamEvent::ResponseOutputItemDone(event) => match event.item {
                OutputItem::Message(message) => {
                    self.finish_text_block(Some(&output_message_text(&message)), &mut events);
                    if let Some(refusal) = message.content.iter().find_map(|part| match part {
                        OutputMessageContent::Refusal(part) => Some(part.refusal.clone()),
                        OutputMessageContent::OutputText(_) => None,
                    }) {
                        self.refusal = Some(refusal);
                    }
                }
                OutputItem::Reasoning(reasoning) => {
                    let text = reasoning_item_text(&reasoning);
                    // The whole item is the replay signature, so the next
                    // stateless request can send it back verbatim.
                    let item = serde_json::to_string(&OutputItem::Reasoning(reasoning)).ok();
                    self.finish_reasoning_block(Some(&text), item, &mut events);
                }
                OutputItem::FunctionCall(call) => {
                    self.finish_tool_call(
                        &tool_item_key(call.id.as_deref(), event.output_index),
                        Some(&call.arguments),
                        Some(&call.call_id),
                        Some(&call.name),
                        &mut events,
                    )?;
                }
                _ => {}
            },
            ResponseStreamEvent::ResponseCompleted(event) => {
                self.finish_response(&event.response, &mut events);
            }
            ResponseStreamEvent::ResponseIncomplete(event) => {
                self.finish_response(&event.response, &mut events);
            }
            // A policy block is a refusal, not a transport failure: it ends
            // the message so the runtime can report it as one.
            ResponseStreamEvent::ResponseFailed(event)
                if event
                    .response
                    .error
                    .as_ref()
                    .is_some_and(|error| is_refusal_reason(&error.code)) =>
            {
                self.finish_response(&event.response, &mut events);
            }
            ResponseStreamEvent::ResponseFailed(event) => {
                anyhow::bail!(response_failure_message(&event.response));
            }
            ResponseStreamEvent::ResponseError(event) => match event.code {
                Some(code) if is_refusal_reason(&code) => {
                    events = self.refuse(Refusal {
                        category: Some(code),
                        explanation: Some(event.message),
                    });
                }
                _ => anyhow::bail!("failed to execute provider request: {}", event.message),
            },
            ResponseStreamEvent::ResponseInProgress(_)
            | ResponseStreamEvent::ResponseContentPartAdded(_)
            | ResponseStreamEvent::ResponseContentPartDone(_)
            | ResponseStreamEvent::ResponseQueued(_)
            | ResponseStreamEvent::ResponseReasoningSummaryPartDone(_)
            | ResponseStreamEvent::ResponseFileSearchCallInProgress(_)
            | ResponseStreamEvent::ResponseFileSearchCallSearching(_)
            | ResponseStreamEvent::ResponseFileSearchCallCompleted(_)
            | ResponseStreamEvent::ResponseWebSearchCallInProgress(_)
            | ResponseStreamEvent::ResponseWebSearchCallSearching(_)
            | ResponseStreamEvent::ResponseWebSearchCallCompleted(_)
            | ResponseStreamEvent::ResponseImageGenerationCallCompleted(_)
            | ResponseStreamEvent::ResponseImageGenerationCallGenerating(_)
            | ResponseStreamEvent::ResponseImageGenerationCallInProgress(_)
            | ResponseStreamEvent::ResponseImageGenerationCallPartialImage(_)
            | ResponseStreamEvent::ResponseMCPCallArgumentsDelta(_)
            | ResponseStreamEvent::ResponseMCPCallArgumentsDone(_)
            | ResponseStreamEvent::ResponseMCPCallCompleted(_)
            | ResponseStreamEvent::ResponseMCPCallFailed(_)
            | ResponseStreamEvent::ResponseMCPCallInProgress(_)
            | ResponseStreamEvent::ResponseMCPListToolsCompleted(_)
            | ResponseStreamEvent::ResponseMCPListToolsFailed(_)
            | ResponseStreamEvent::ResponseMCPListToolsInProgress(_)
            | ResponseStreamEvent::ResponseCodeInterpreterCallInProgress(_)
            | ResponseStreamEvent::ResponseCodeInterpreterCallInterpreting(_)
            | ResponseStreamEvent::ResponseCodeInterpreterCallCompleted(_)
            | ResponseStreamEvent::ResponseCodeInterpreterCallCodeDelta(_)
            | ResponseStreamEvent::ResponseCodeInterpreterCallCodeDone(_)
            | ResponseStreamEvent::ResponseOutputTextAnnotationAdded(_)
            | ResponseStreamEvent::ResponseCustomToolCallInputDelta(_)
            | ResponseStreamEvent::ResponseCustomToolCallInputDone(_) => {}
        }

        Ok(events)
    }

    fn ensure_message_started(&mut self, message_id: Option<&str>, events: &mut Vec<StreamEvent>) {
        if self.started {
            return;
        }

        // Use `MessageId::new` explicitly rather than `unwrap_or_default`: the
        // intent here is "mint a fresh unique id", not "fall back to whatever
        // Default happens to produce". Default currently delegates to `new`,
        // but binding us to that would make changing Default (e.g. to `""`) a
        // silent correctness regression. (finding M23)
        #[allow(clippy::unwrap_or_default)]
        let message_id = self.message_id.clone().unwrap_or_else(|| {
            message_id
                .filter(|id| is_responses_message_item_id(id))
                .map(|id| MessageId::from(id.to_owned()))
                .or_else(|| {
                    self.response_id
                        .as_deref()
                        .map(synthesized_responses_message_id)
                })
                .unwrap_or_else(MessageId::new)
        });
        self.message_id = Some(message_id.clone());
        self.started = true;
        events.push(StreamEvent::MessageStart { id: message_id });
    }

    fn open_text_block(&mut self, events: &mut Vec<StreamEvent>) {
        self.finish_text_block(None, events);
        let block = PendingTextBlock {
            id: BlockId::new(),
            text: String::new(),
        };
        events.push(StreamEvent::TextStart {
            id: block.id.clone(),
        });
        self.active_text = Some(block);
    }

    fn push_text_delta(&mut self, delta: &str, events: &mut Vec<StreamEvent>) {
        if delta.is_empty() {
            return;
        }
        if self.active_text.is_none() {
            self.open_text_block(events);
        }
        let block = self.active_text.as_mut().expect("text block initialized");
        block.text.push_str(delta);
        events.push(StreamEvent::TextDelta {
            id: block.id.clone(),
            delta: delta.to_owned(),
        });
    }

    fn finish_text_block(&mut self, full_text: Option<&str>, events: &mut Vec<StreamEvent>) {
        let pending_delta = match (self.active_text.as_ref(), full_text) {
            (Some(block), Some(full_text)) => full_text.strip_prefix(&block.text),
            _ => None,
        };
        if let Some(delta) = pending_delta {
            self.push_text_delta(delta, events);
        }
        if let Some(block) = self.active_text.take() {
            events.push(StreamEvent::TextEnd { id: block.id });
        }
    }

    fn open_reasoning_block(&mut self, events: &mut Vec<StreamEvent>) {
        self.finish_reasoning_block(None, None, events);
        let block = PendingReasoningBlock {
            id: BlockId::new(),
            text: String::new(),
            mode: None,
            summary_parts: 0,
        };
        events.push(StreamEvent::ThinkingStart {
            id: block.id.clone(),
        });
        self.active_reasoning = Some(block);
    }

    fn start_reasoning_summary_part(&mut self, events: &mut Vec<StreamEvent>) {
        if self.active_reasoning.is_none() {
            self.open_reasoning_block(events);
        }
        let needs_separator = {
            let block = self
                .active_reasoning
                .as_ref()
                .expect("reasoning block initialized");
            if matches!(block.mode, Some(ReasoningStreamMode::Text)) {
                return;
            }
            block.summary_parts > 0
        };
        if needs_separator {
            self.push_reasoning_delta("\n\n", ReasoningStreamMode::Summary, events);
        }
        let block = self
            .active_reasoning
            .as_mut()
            .expect("reasoning block initialized");
        block.summary_parts += 1;
        block.mode = Some(ReasoningStreamMode::Summary);
    }

    fn push_reasoning_delta(
        &mut self,
        delta: &str,
        mode: ReasoningStreamMode,
        events: &mut Vec<StreamEvent>,
    ) {
        if delta.is_empty() {
            return;
        }
        if self.active_reasoning.is_none() {
            self.open_reasoning_block(events);
        }
        let block = self
            .active_reasoning
            .as_mut()
            .expect("reasoning block initialized");
        if let Some(existing_mode) = block.mode {
            if existing_mode != mode {
                warn!(
                    reasoning_id = %block.id,
                    existing_mode = ?existing_mode,
                    dropped_mode = ?mode,
                    dropped_chars = delta.chars().count(),
                    "dropping reasoning delta: mode mismatch within a single reasoning block"
                );
                return;
            }
        } else {
            block.mode = Some(mode);
        }
        block.text.push_str(delta);
        events.push(StreamEvent::ThinkingDelta {
            id: block.id.clone(),
            delta: delta.to_owned(),
        });
    }

    fn finish_reasoning_text_fragment(
        &mut self,
        full_text: &str,
        mode: ReasoningStreamMode,
        events: &mut Vec<StreamEvent>,
    ) {
        let Some(block) = self.active_reasoning.as_ref() else {
            return;
        };
        if matches!(block.mode, Some(existing_mode) if existing_mode != mode) {
            return;
        }
        if let Some(delta) = full_text.strip_prefix(&block.text) {
            self.push_reasoning_delta(delta, mode, events);
        }
    }

    fn finish_reasoning_block(
        &mut self,
        full_text: Option<&str>,
        signature: Option<String>,
        events: &mut Vec<StreamEvent>,
    ) {
        let pending = match (self.active_reasoning.as_ref(), full_text) {
            (Some(block), Some(full_text)) => full_text
                .strip_prefix(&block.text)
                .map(|delta| (delta, block.mode.unwrap_or(ReasoningStreamMode::Summary))),
            _ => None,
        };
        if let Some((delta, mode)) = pending {
            self.push_reasoning_delta(delta, mode, events);
        }
        if let Some(block) = self.active_reasoning.take() {
            events.push(StreamEvent::ThinkingEnd {
                id: block.id,
                signature,
            });
        }
    }

    fn start_tool_call(
        &mut self,
        item_key: String,
        call: &FunctionToolCall,
        events: &mut Vec<StreamEvent>,
    ) {
        if self.active_tool_calls.contains_key(&item_key)
            || self.completed_tool_calls.contains(&item_key)
        {
            return;
        }
        let tool_call_id: halter_protocol::ToolCallId = call.call_id.as_str().into();
        let name = canonical_tool_name(&call.name, &self.tool_specs, self.provider_kind);
        let block = PendingToolCallBlock {
            id: BlockId::new(),
            arguments: String::new(),
        };
        events.push(StreamEvent::ToolCallStart {
            id: block.id.clone(),
            tool_call_id,
            name,
        });
        self.active_tool_calls.insert(item_key.clone(), block);
        self.saw_tool_call = true;
        self.push_tool_args_delta(&item_key, &call.arguments, events)
            .expect("tool call inserted");
    }

    fn push_tool_args_delta(
        &mut self,
        item_key: &str,
        delta: &str,
        events: &mut Vec<StreamEvent>,
    ) -> anyhow::Result<()> {
        if delta.is_empty() {
            return Ok(());
        }
        let pending = self.active_tool_calls.get_mut(item_key).with_context(|| {
            format!(
                "failed to decode openai responses stream: missing tool call '{}'",
                item_key
            )
        })?;
        pending.arguments.push_str(delta);
        events.push(StreamEvent::ToolArgsDelta {
            id: pending.id.clone(),
            delta: delta.to_owned(),
        });
        Ok(())
    }

    fn finish_tool_call(
        &mut self,
        item_key: &str,
        full_arguments: Option<&str>,
        call_id: Option<&str>,
        name: Option<&str>,
        events: &mut Vec<StreamEvent>,
    ) -> anyhow::Result<()> {
        let pending_delta = match (self.active_tool_calls.get(item_key), full_arguments) {
            (Some(pending), Some(full_arguments)) => {
                full_arguments.strip_prefix(&pending.arguments)
            }
            _ => None,
        };
        if let Some(delta) = pending_delta {
            self.push_tool_args_delta(item_key, delta, events)?;
        }
        if self.active_tool_calls.contains_key(item_key) {
            let pending = self
                .active_tool_calls
                .remove(item_key)
                .expect("tool call present after lookup");
            self.completed_tool_calls.insert(item_key.to_owned());
            events.push(StreamEvent::ToolCallEnd { id: pending.id });
            return Ok(());
        }

        if self.completed_tool_calls.contains(item_key) {
            return Ok(());
        }

        let Some(call_id) = call_id else {
            return Ok(());
        };
        let Some(name) = name else {
            return Ok(());
        };
        let tool_call_id = call_id.into();
        let tool_name = canonical_tool_name(name, &self.tool_specs, self.provider_kind);
        let block_id = BlockId::new();
        events.push(StreamEvent::ToolCallStart {
            id: block_id.clone(),
            tool_call_id,
            name: tool_name,
        });
        if let Some(full_arguments) = full_arguments
            && !full_arguments.is_empty()
        {
            events.push(StreamEvent::ToolArgsDelta {
                id: block_id.clone(),
                delta: full_arguments.to_owned(),
            });
        }
        self.completed_tool_calls.insert(item_key.to_owned());
        events.push(StreamEvent::ToolCallEnd { id: block_id });
        Ok(())
    }

    fn finish_response(&mut self, response: &Response, events: &mut Vec<StreamEvent>) {
        self.remember_response_id(&response.id);
        self.ensure_message_started(None, events);
        if let Some(usage) = &response.usage {
            events.push(StreamEvent::UsageUpdate {
                usage: decode_responses_usage(usage),
            });
        }
        events.push(StreamEvent::MessageEnd {
            id: self
                .message_id
                .clone()
                .expect("message id initialized before message end"),
            stop_reason: responses_stop_reason(
                response
                    .incomplete_details
                    .as_ref()
                    .map(|details| details.reason.as_str()),
                response
                    .error
                    .as_ref()
                    .map(|error| (error.code.as_str(), error.message.as_str())),
                self.refusal.as_deref(),
                self.saw_tool_call,
            ),
            response_id: self.response_id.clone(),
        });
    }

    /// End the message as refused: for a policy block the provider reports
    /// as an error (an `error` frame or HTTP body) rather than as a response.
    pub(crate) fn refuse(&mut self, refusal: Refusal) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        self.ensure_message_started(None, &mut events);
        events.push(StreamEvent::MessageEnd {
            id: self
                .message_id
                .clone()
                .expect("message id initialized before message end"),
            stop_reason: StopReason::Refusal(refusal),
            response_id: self.response_id.clone(),
        });
        events
    }

    fn remember_response_id(&mut self, response_id: &str) {
        if self.track_response_id && !response_id.is_empty() {
            self.response_id = Some(response_id.to_owned());
        }
    }
}

#[cfg(test)]
pub(crate) fn encode_chat_request(
    request: &ProviderRequest,
    include_reasoning: bool,
) -> anyhow::Result<Value> {
    if request.model.api_kind != ApiKind::OpenAiChat {
        anyhow::bail!("failed to encode openai chat request: unsupported api kind");
    }

    let mut body = Map::new();
    body.insert(
        "model".to_owned(),
        Value::String(request.model.model.clone()),
    );
    body.insert("stream".to_owned(), Value::Bool(false));
    body.insert(
        "messages".to_owned(),
        Value::Array(encode_chat_messages(request)?),
    );

    if let Some(max_output_tokens) = request.model.max_output_tokens {
        body.insert("max_tokens".to_owned(), json!(max_output_tokens));
    }
    if include_reasoning
        && let Some(reasoning) = encode_openai_reasoning(request.model.reasoning, None)
    {
        body.insert("reasoning".to_owned(), reasoning);
    }
    if !request.tools.is_empty() {
        body.insert("tools".to_owned(), Value::Array(encode_chat_tools(request)));
        body.insert("tool_choice".to_owned(), json!("auto"));
    }

    Ok(Value::Object(body))
}

#[cfg(test)]
pub(crate) fn decode_chat_response(
    request: &ProviderRequest,
    response: &Value,
) -> anyhow::Result<Vec<StreamEvent>> {
    let message_id = response
        .get("id")
        .and_then(Value::as_str)
        .map(|id| MessageId::from(id.to_owned()))
        .unwrap_or_default();
    let choice = response
        .pointer("/choices/0")
        .with_context(|| "failed to decode openai chat response: missing first choice")?;
    let message = choice
        .get("message")
        .with_context(|| "failed to decode openai chat response: missing message")?;
    let mut events = vec![StreamEvent::MessageStart {
        id: message_id.clone(),
    }];

    if let Some(text) = chat_content_text(message.get("content")) {
        let block_id = BlockId::new();
        events.push(StreamEvent::TextStart {
            id: block_id.clone(),
        });
        events.push(StreamEvent::TextDelta {
            id: block_id.clone(),
            delta: text,
        });
        events.push(StreamEvent::TextEnd { id: block_id });
    }

    for tool_call in message
        .get("tool_calls")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
    {
        let block_id = BlockId::new();
        let tool_call_id = tool_call
            .get("id")
            .and_then(Value::as_str)
            .map(|value| value.into())
            .unwrap_or_default();
        let function = tool_call.get("function").unwrap_or(tool_call);
        let tool_name = function
            .get("name")
            .and_then(Value::as_str)
            .map(|name| canonical_tool_name(name, &request.tools, request.model.provider_kind))
            .unwrap_or_else(|| "tool".into());
        let arguments = function
            .get("arguments")
            .map(openai_arguments_string)
            .unwrap_or_else(|| "{}".to_owned());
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

    events.push(StreamEvent::UsageUpdate {
        usage: decode_chat_usage(response),
    });
    events.push(StreamEvent::MessageEnd {
        id: message_id,
        stop_reason: decode_chat_stop_reason(choice),
        response_id: None,
    });
    Ok(events)
}

fn encode_responses_input(
    request: &ProviderRequest,
    developer_message: Option<&str>,
    replay: ReasoningReplay,
) -> anyhow::Result<Vec<Value>> {
    let mut input = Vec::new();
    if let Some(system) = developer_message {
        input.push(encode_responses_developer_message(system));
    }
    input.extend(request.compacted_prefix.clone());

    for message in in_band_messages(&request.messages, 0) {
        match message {
            Message::System(system) => input.push(encode_responses_developer_message(&system.text)),
            Message::User(user) => input.push(encode_responses_user_message(user)?),
            Message::Assistant(assistant) => {
                input.extend(encode_responses_assistant_items(assistant, request, replay));
            }
            Message::Tool(tool) => input.push(encode_responses_tool_output(tool)),
        }
    }

    Ok(input)
}

/// Encode only the given messages — used when chaining via `previous_response_id`.
/// Omits the leading developer/system message since the server already has it.
fn encode_responses_input_slice(
    messages: Vec<&Message>,
    request: &ProviderRequest,
) -> anyhow::Result<Vec<Value>> {
    let mut input = Vec::new();
    for message in messages {
        match message {
            Message::System(system) => input.push(encode_responses_developer_message(&system.text)),
            Message::User(user) => input.push(encode_responses_user_message(user)?),
            Message::Assistant(assistant) => {
                // The chained response already holds its reasoning items.
                input.extend(encode_responses_assistant_items(
                    assistant,
                    request,
                    ReasoningReplay::Off,
                ));
            }
            Message::Tool(tool) => input.push(encode_responses_tool_output(tool)),
        }
    }
    Ok(input)
}

fn encode_responses_developer_message(text: &str) -> Value {
    json!({
        "type": "message",
        "role": "developer",
        "content": [
            {
                "type": "input_text",
                "text": text,
            }
        ],
    })
}

fn encode_responses_user_message(message: &halter_protocol::UserMessage) -> anyhow::Result<Value> {
    let mut content = Vec::new();
    if has_user_media(message) {
        for part in &message.parts {
            match part {
                UserPart::Text { text } => content.push(json!({
                    "type": "input_text",
                    "text": text,
                })),
                UserPart::Image { media_type, data } => content.push(json!({
                    "type": "input_image",
                    "image_url": data_url(media_type, data),
                })),
                UserPart::Document { media_type, data } => content.push(json!({
                    "type": "input_file",
                    "filename": document_filename(media_type),
                    "file_data": data_url(media_type, data),
                })),
            }
        }
    } else {
        content.push(json!({
            "type": "input_text",
            "text": user_text(message),
        }));
    }

    Ok(json!({
        "type": "message",
        "role": "user",
        "content": content,
    }))
}

/// Input items for one assistant message: its reasoning items, then its text,
/// then its tool calls. The items depend only on the stored message and the
/// request model, so a transcript prefix encodes to the same bytes on every
/// later request.
///
/// A reasoning item is the output item the stream decoder stored as the
/// thinking block's signature, replayed verbatim. It is sent only when
/// `replay` allows it, the message came from the request's provider and
/// upstream model (`replay_meta.wire_model`, not the alias: another model's
/// encrypted content is rejected upstream), and the message also has text or
/// a tool call (the Responses API rejects a reasoning item without the item
/// that followed it). Signatures that are not a reasoning item, such as an
/// Anthropic signature or a bare `encrypted_content` string stored by an
/// older halter, are skipped.
fn encode_responses_assistant_items(
    message: &halter_protocol::AssistantMessage,
    request: &ProviderRequest,
    replay: ReasoningReplay,
) -> Vec<Value> {
    let following: Vec<Value> = encode_responses_assistant_message(message)
        .into_iter()
        .chain(message.parts.iter().filter_map(|part| match part {
            AssistantPart::ToolCall(call) => Some(encode_responses_tool_call(call, request)),
            AssistantPart::Text { .. } | AssistantPart::Thinking(_) => None,
        }))
        .collect();
    let replayed: &[AssistantPart] = if replay != ReasoningReplay::Off
        && !following.is_empty()
        && message.replay_meta.provider_name.as_ref() == Some(&request.model.provider)
        && message.replay_meta.wire_model.as_deref() == Some(request.model.model.as_str())
    {
        &message.parts
    } else {
        &[]
    };
    replayed
        .iter()
        .filter_map(|part| match part {
            AssistantPart::Thinking(block) => block.signature.as_deref(),
            AssistantPart::Text { .. } | AssistantPart::ToolCall(_) => None,
        })
        .filter_map(|signature| serde_json::from_str::<Value>(signature).ok())
        .filter(|item| {
            item["type"] == "reasoning"
                && (replay == ReasoningReplay::All
                    || item["encrypted_content"]
                        .as_str()
                        .is_some_and(|c| !c.is_empty()))
        })
        .chain(following)
        .collect()
}

/// Which stored reasoning items a request sends back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ReasoningReplay {
    /// None: a `previous_response_id` response already holds them.
    Off,
    /// Only items with `encrypted_content`. OpenAI does not persist items on
    /// a `store: false` request, so an item without it is a reference to an
    /// id the upstream cannot resolve.
    Encrypted,
    /// Every item: OpenAI resolves a stored item by id, and OpenRouter, which
    /// is stateless, reads the item's own content.
    All,
}

fn encode_responses_assistant_message(
    message: &halter_protocol::AssistantMessage,
) -> Option<Value> {
    let text = assistant_text(message);
    if text.is_empty() {
        return None;
    }

    let mut encoded = Map::new();
    encoded.insert("type".to_owned(), json!("message"));
    encoded.insert("role".to_owned(), json!("assistant"));
    encoded.insert("status".to_owned(), json!("completed"));
    encoded.insert(
        "content".to_owned(),
        json!([
            {
                "type": "output_text",
                "text": text,
                "annotations": [],
            }
        ]),
    );
    if let Some(message_id) = encode_responses_message_item_id(&message.id) {
        encoded.insert("id".to_owned(), Value::String(message_id));
    }

    Some(Value::Object(encoded))
}

fn encode_responses_tool_call(
    call: &halter_protocol::ToolCall,
    request: &ProviderRequest,
) -> Value {
    json!({
        "type": "function_call",
        "id": responses_function_call_item_id(&call.id),
        "call_id": call.id,
        "name": tool_name_for_provider(
            &call.name,
            &request.tools,
            request.model.provider_kind,
        ),
        "arguments": call.arguments.to_string(),
        "status": "completed",
    })
}

fn encode_responses_tool_output(message: &halter_protocol::ToolResultMessage) -> Value {
    json!({
        "type": "function_call_output",
        "id": responses_function_call_output_item_id(&message.call_id),
        "call_id": message.call_id,
        "output": message.to_model_string(),
    })
}

fn responses_function_call_item_id(call_id: &halter_protocol::ToolCallId) -> String {
    bounded_provider_id_with_prefix("fc_", &call_id.0, RESPONSES_ITEM_ID_MAX_LEN, "fc")
}

fn responses_function_call_output_item_id(call_id: &halter_protocol::ToolCallId) -> String {
    bounded_provider_id_with_prefix(
        "fc_output_",
        &call_id.0,
        RESPONSES_ITEM_ID_MAX_LEN,
        "fc_output",
    )
}

fn synthesized_responses_message_id(response_id: &str) -> MessageId {
    if is_responses_message_item_id(response_id) {
        return MessageId::from(bounded_provider_id(
            response_id,
            RESPONSES_ITEM_ID_MAX_LEN,
            "msg",
        ));
    }
    MessageId::from(bounded_provider_id_with_prefix(
        "msg_response_",
        response_id,
        RESPONSES_ITEM_ID_MAX_LEN,
        "msg_response",
    ))
}

#[cfg(test)]
fn response_output_message_id(response: &Value) -> Option<MessageId> {
    response
        .get("output")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .find_map(|item| {
            if item.get("type").and_then(Value::as_str) != Some("message") {
                return None;
            }
            item.get("id")
                .and_then(Value::as_str)
                .filter(|id| is_responses_message_item_id(id))
                .map(|id| MessageId::from(id.to_owned()))
        })
        .or_else(|| {
            response
                .get("id")
                .and_then(Value::as_str)
                .filter(|id| !id.is_empty())
                .map(synthesized_responses_message_id)
        })
}

#[cfg(test)]
fn response_output_response_id(response: &Value) -> Option<String> {
    response
        .get("id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .map(|id| id.to_owned())
}

fn encode_responses_message_item_id(message_id: &MessageId) -> Option<String> {
    is_responses_message_item_id(&message_id.0)
        .then(|| bounded_provider_id(&message_id.0, RESPONSES_ITEM_ID_MAX_LEN, "msg"))
}

fn is_responses_message_item_id(id: &str) -> bool {
    let Some(rest) = id.strip_prefix("msg_") else {
        return false;
    };
    !rest.is_empty()
        && rest
            .chars()
            .all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-')
}

fn validate_responses_input_item_ids(input: &[Value]) -> anyhow::Result<()> {
    for (index, item) in input.iter().enumerate() {
        let Some(id) = item.get("id").and_then(Value::as_str) else {
            continue;
        };
        if id.len() > RESPONSES_ITEM_ID_MAX_LEN {
            anyhow::bail!(
                "failed to encode openai responses request: input[{index}].id length {} exceeds {}",
                id.len(),
                RESPONSES_ITEM_ID_MAX_LEN
            );
        }
    }

    Ok(())
}

fn encode_responses_tools(request: &ProviderRequest, strict: bool) -> Vec<Value> {
    request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "name": tool_name_for_provider(&tool.name, &request.tools, request.model.provider_kind),
                "description": tool.description,
                "parameters": tool.input_schema,
                "strict": strict,
            })
        })
        .collect()
}

#[cfg(test)]
fn encode_chat_messages(request: &ProviderRequest) -> anyhow::Result<Vec<Value>> {
    let mut messages = Vec::new();
    if let Some(system) = collect_system_text(request) {
        messages.push(json!({
            "role": "system",
            "content": system,
        }));
    }

    for message in in_band_messages(&request.messages, 0) {
        match message {
            Message::System(system) => messages.push(json!({
                "role": "system",
                "content": system.text,
            })),
            Message::User(user) => messages.push(encode_chat_user_message(user)?),
            Message::Assistant(assistant) => {
                let text = assistant_text(assistant);
                let tool_calls = assistant
                    .parts
                    .iter()
                    .filter_map(|part| match part {
                        AssistantPart::ToolCall(call) => Some(json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": tool_name_for_provider(
                                    &call.name,
                                    &request.tools,
                                    request.model.provider_kind,
                                ),
                                "arguments": call.arguments.to_string(),
                            }
                        })),
                        AssistantPart::Text { .. } | AssistantPart::Thinking(_) => None,
                    })
                    .collect::<Vec<_>>();
                let mut assistant_message = Map::new();
                assistant_message.insert("role".to_owned(), json!("assistant"));
                if !text.is_empty() {
                    assistant_message.insert("content".to_owned(), Value::String(text));
                } else if tool_calls.is_empty() {
                    continue;
                }
                if !tool_calls.is_empty() {
                    assistant_message.insert("tool_calls".to_owned(), Value::Array(tool_calls));
                }
                messages.push(Value::Object(assistant_message));
            }
            Message::Tool(tool) => messages.push(json!({
                "role": "tool",
                "tool_call_id": tool.call_id,
                "content": tool.to_model_string(),
            })),
        }
    }

    Ok(messages)
}

#[cfg(test)]
fn encode_chat_user_message(message: &halter_protocol::UserMessage) -> anyhow::Result<Value> {
    if !has_user_media(message) {
        return Ok(json!({
            "role": "user",
            "content": user_text(message),
        }));
    }

    let mut content = Vec::new();
    for part in &message.parts {
        match part {
            UserPart::Text { text } => content.push(json!({
                "type": "text",
                "text": text,
            })),
            UserPart::Image { media_type, data } => content.push(json!({
                "type": "image_url",
                "image_url": {
                    "url": data_url(media_type, data),
                }
            })),
            UserPart::Document { media_type, .. } => {
                anyhow::bail!(
                    "failed to encode openai chat request: document inputs are not supported by chat completions ({media_type})"
                );
            }
        }
    }

    Ok(json!({
        "role": "user",
        "content": content,
    }))
}

#[cfg(test)]
fn encode_chat_tools(request: &ProviderRequest) -> Vec<Value> {
    request
        .tools
        .iter()
        .map(|tool| {
            json!({
                "type": "function",
                "function": {
                    "name": tool_name_for_provider(&tool.name, &request.tools, request.model.provider_kind),
                    "description": tool.description,
                    "parameters": tool.input_schema,
                }
            })
        })
        .collect()
}

fn encode_openai_reasoning(
    reasoning: Option<ReasoningEffort>,
    summary: Option<&str>,
) -> Option<Value> {
    let effort = match reasoning? {
        ReasoningEffort::None => "none",
        ReasoningEffort::Minimal => "minimal",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::Xhigh => "xhigh",
        ReasoningEffort::Max => "max",
    };
    let mut body = Map::new();
    body.insert("effort".to_owned(), json!(effort));
    if let Some(summary) = summary {
        body.insert("summary".to_owned(), json!(summary));
    }
    Some(Value::Object(body))
}

/// The Responses stop decision, shared by the stream decoder and the JSON
/// decoder. A refusal (refusal text, a policy error code, or a safety
/// `incomplete_details.reason`) outranks tool calls: refused output never
/// runs. The category is the provider's code or reason, verbatim.
fn responses_stop_reason(
    incomplete_reason: Option<&str>,
    error: Option<(&str, &str)>,
    refusal_text: Option<&str>,
    saw_tool_call: bool,
) -> StopReason {
    let policy_error = error.filter(|(code, _)| is_refusal_reason(code));
    let filtered = incomplete_reason.filter(|reason| is_refusal_reason(reason));
    let refusal_text = refusal_text.filter(|text| !text.is_empty());
    if refusal_text.is_some() || policy_error.is_some() || filtered.is_some() {
        return StopReason::Refusal(Refusal {
            category: policy_error
                .map(|(code, _)| code)
                .or(filtered)
                .map(str::to_owned),
            explanation: refusal_text
                .or(policy_error.map(|(_, message)| message))
                .filter(|text| !text.is_empty())
                .map(str::to_owned),
        });
    }
    if saw_tool_call {
        return StopReason::ToolUse;
    }
    match incomplete_reason.unwrap_or_default() {
        "max_output_tokens" | "max_completion_tokens" => StopReason::MaxTokens,
        _ => StopReason::EndTurn,
    }
}

/// OpenRouter reports the upstream reason in `native_finish_reason` (e.g.
/// Gemini `SAFETY`), which is the more specific category; `message.refusal`
/// carries OpenAI's refusal text.
#[cfg(test)]
fn decode_chat_stop_reason(choice: &Value) -> StopReason {
    let finish_reason = choice
        .get("finish_reason")
        .and_then(Value::as_str)
        .unwrap_or("stop");
    let native = choice.get("native_finish_reason").and_then(Value::as_str);
    let refusal_text = choice
        .pointer("/message/refusal")
        .and_then(Value::as_str)
        .filter(|text| !text.is_empty());
    if is_refusal_reason(finish_reason)
        || native.is_some_and(is_refusal_reason)
        || refusal_text.is_some()
    {
        return StopReason::Refusal(Refusal {
            category: native
                .filter(|native| is_refusal_reason(native))
                .or(Some(finish_reason).filter(|reason| is_refusal_reason(reason)))
                .map(str::to_owned),
            explanation: refusal_text.map(str::to_owned),
        });
    }
    match finish_reason {
        "tool_calls" | "function_call" => StopReason::ToolUse,
        "length" => StopReason::MaxTokens,
        _ => StopReason::EndTurn,
    }
}

fn decode_openai_usage(response: &Value) -> Usage {
    Usage {
        input_tokens: response
            .pointer("/usage/input_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        output_tokens: response
            .pointer("/usage/output_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        cache_creation_input_tokens: response
            .pointer("/usage/input_tokens_details/cache_creation_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        cache_read_input_tokens: response
            .pointer("/usage/input_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
    }
}

fn decode_responses_usage(usage: &async_openai::types::responses::ResponseUsage) -> Usage {
    Usage {
        input_tokens: u64::from(usage.input_tokens),
        output_tokens: u64::from(usage.output_tokens),
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: u64::from(usage.input_tokens_details.cached_tokens),
    }
}

#[cfg(test)]
fn decode_chat_usage(response: &Value) -> Usage {
    Usage {
        input_tokens: response
            .pointer("/usage/prompt_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        output_tokens: response
            .pointer("/usage/completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: response
            .pointer("/usage/prompt_tokens_details/cached_tokens")
            .and_then(Value::as_u64)
            .unwrap_or_default(),
    }
}

#[cfg(test)]
fn openai_arguments_string(value: &Value) -> String {
    match value {
        Value::String(text) => text.clone(),
        _ => value.to_string(),
    }
}

#[cfg(test)]
fn reasoning_text(item: &Value) -> String {
    if let Some(summary) = item.get("summary").and_then(Value::as_array) {
        let text = summary
            .iter()
            .filter_map(|entry| {
                entry
                    .get("text")
                    .and_then(Value::as_str)
                    .or_else(|| entry.as_str())
            })
            .collect::<Vec<_>>()
            .join("\n");
        if !text.is_empty() {
            return text;
        }
    }

    item.get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(|entry| entry.get("text").and_then(Value::as_str))
        .collect::<Vec<_>>()
        .join("\n")
}

fn reasoning_item_text(item: &ReasoningItem) -> String {
    let summary = item
        .summary
        .iter()
        .map(summary_part_text)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n");
    if !summary.is_empty() {
        return summary;
    }

    item.content
        .as_ref()
        .into_iter()
        .flatten()
        .map(|entry| entry.text.clone())
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n")
}

fn openrouter_compaction_output_text(output: &[Value]) -> String {
    output
        .iter()
        .filter_map(openrouter_compaction_message_text)
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>()
        .join("\n\n")
}

fn openrouter_compaction_message_text(item: &Value) -> Option<String> {
    if item.get("type").and_then(Value::as_str) != Some("message") {
        return None;
    }

    let text = item
        .get("content")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(openrouter_compaction_content_text)
        .collect::<Vec<_>>()
        .join("");
    if text.is_empty() { None } else { Some(text) }
}

fn openrouter_compaction_content_text(content: &Value) -> Option<&str> {
    content
        .get("text")
        .and_then(Value::as_str)
        .or_else(|| content.get("output_text").and_then(Value::as_str))
}

/// The message's output text. Refusal parts are not text: the decoder reads
/// them into the stop reason instead.
fn output_message_text(message: &OutputMessage) -> String {
    message
        .content
        .iter()
        .filter_map(|content| match content {
            OutputMessageContent::OutputText(text) => Some(text.text.as_str()),
            OutputMessageContent::Refusal(_) => None,
        })
        .collect()
}

fn summary_part_text(part: &SummaryPart) -> String {
    match part {
        SummaryPart::SummaryText(text) => text.text.clone(),
    }
}

fn response_failure_message(response: &Response) -> String {
    if let Some(error) = &response.error {
        return format!("failed to execute provider request: {}", error.message);
    }
    if let Some(details) = &response.incomplete_details {
        return format!(
            "failed to execute provider request: incomplete: {}",
            details.reason
        );
    }
    "failed to execute provider request: openai response failed".to_owned()
}

fn tool_item_key(item_id: Option<&str>, output_index: u32) -> String {
    // The synthesized prefix starts with `__halter_synth__` — a sentinel that
    // OpenAI item ids can never match (real ids are `fc_...`/`msg_...`). This
    // guarantees no collision if a later event arrives with a real id whose
    // string happens to equal `output_index:N`.
    item_id
        .map(str::to_owned)
        .unwrap_or_else(|| format!("__halter_synth__:output_index:{output_index}"))
}

#[cfg(test)]
fn chat_content_text(content: Option<&Value>) -> Option<String> {
    match content {
        Some(Value::String(text)) if !text.is_empty() => Some(text.clone()),
        Some(Value::Array(parts)) => {
            let text = parts
                .iter()
                .filter_map(|part| {
                    part.get("text")
                        .and_then(Value::as_str)
                        .or_else(|| part.as_str())
                })
                .collect::<Vec<_>>()
                .join("\n");
            if text.is_empty() { None } else { Some(text) }
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use chrono::Utc;
    use halter_protocol::{
        ApiKind, AssembledPrompt, AssistantMessage, AssistantPart, CacheBreakpoints, CacheScope,
        Message, MessageId, ModelId, ModelRole, PromptSegment, PromptSegmentId, PromptSegmentKind,
        ProviderKind, ProviderName, ResolvedModel, ToolAlias, ToolCall, ToolCallId,
        ToolCapabilities, ToolConcurrency, ToolResult, ToolResultMessage, ToolSpec, TurnId,
        UserMessage, Volatility,
    };
    use indexmap::IndexMap;
    use serde_json::json;

    use super::*;

    #[test]
    fn reasoning_efforts_preserve_every_openai_wire_value() {
        let cases = [
            (ReasoningEffort::None, "none"),
            (ReasoningEffort::Minimal, "minimal"),
            (ReasoningEffort::Low, "low"),
            (ReasoningEffort::Medium, "medium"),
            (ReasoningEffort::High, "high"),
            (ReasoningEffort::Xhigh, "xhigh"),
            (ReasoningEffort::Max, "max"),
        ];

        for (effort, expected) in cases {
            let encoded = encode_openai_reasoning(Some(effort), None).expect("reasoning");
            assert_eq!(encoded["effort"], expected);
        }
        assert_eq!(encode_openai_reasoning(None, None), None);
    }

    #[test]
    fn is_responses_message_item_id_rejects_cross_provider_shapes() {
        assert!(is_responses_message_item_id("msg_abc123"));
        assert!(is_responses_message_item_id("msg_abcdef0123456789"));
        assert!(is_responses_message_item_id("msg_abc-123_xyz"));

        // Anthropic-style ids contain uppercase letters.
        assert!(!is_responses_message_item_id("msg_01ABC"));
        assert!(!is_responses_message_item_id("msg_01AbCdEf"));

        // Missing prefix or empty body.
        assert!(!is_responses_message_item_id("msg_"));
        assert!(!is_responses_message_item_id("resp_abc"));
        assert!(!is_responses_message_item_id(""));

        // Disallowed punctuation.
        assert!(!is_responses_message_item_id("msg_abc.def"));
    }

    #[test]
    fn openai_responses_request_includes_prompt_cache_key_and_structured_history() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: false,
                store: Some(false),
                prompt_cache_key: Some(request.prompt.prefix_cache_key.as_str()),
                include_encrypted_reasoning: true,
                strict_tools: false,
                reasoning_summary: Some("auto"),
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: Some(0.5),
                routing: None,
            },
        )
        .expect("encode request");

        assert_eq!(body["prompt_cache_key"], "cache-key");
        assert_eq!(body["store"], false);
        assert_eq!(body["stream"], false);
        assert_eq!(body["temperature"], json!(0.5_f32));
        assert_eq!(body["include"], json!(["reasoning.encrypted_content"]));
        assert_eq!(body["reasoning"]["effort"], "medium");
        assert_eq!(body["reasoning"]["summary"], "auto");
        assert!(body.get("instructions").is_none());
        assert!(
            body["input"]
                .as_array()
                .expect("input")
                .iter()
                .any(|item| item["type"] == "function_call_output")
        );
        assert!(body["input"].as_array().expect("input").iter().any(|item| {
            item["type"] == "message"
                && item["role"] == "assistant"
                && item["id"] == "msg_history_1"
                && item["status"] == "completed"
        }));
        assert!(
            body["input"]
                .as_array()
                .expect("input")
                .iter()
                .any(|item| { item["type"] == "message" && item["role"] == "developer" })
        );
        assert!(
            body["tools"]
                .as_array()
                .expect("tools")
                .iter()
                .any(|tool| tool["name"] == "fs_read")
        );
    }

    #[test]
    fn openai_responses_request_top_level_instruction_mode_moves_system_out_of_input() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: true,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::TopLevelRequired,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode request");
        let input = body["input"].as_array().expect("input");

        assert_eq!(body["instructions"], "follow plan");
        assert_eq!(body["store"], false);
        assert!(
            !input
                .iter()
                .any(|item| item["type"] == "message" && item["role"] == "developer"),
            "OAuth-compatible instruction mode must not also send a developer message"
        );
        assert!(input.iter().any(|item| item["role"] == "user"));
    }

    #[test]
    fn openai_responses_request_top_level_instruction_mode_keeps_instructions_when_chained() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        request.previous_response_id = Some("resp_previous".to_owned());
        request.new_messages_start = request.messages.len() - 1;

        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: true,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::TopLevelRequired,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode chained request");
        let input = body["input"].as_array().expect("input");

        assert_eq!(body["previous_response_id"], "resp_previous");
        assert_eq!(body["instructions"], "follow plan");
        assert_eq!(body["store"], false);
        assert!(
            !input
                .iter()
                .any(|item| item["type"] == "message" && item["role"] == "developer"),
            "chained OAuth-compatible requests still use top-level instructions"
        );
    }

    #[test]
    fn openai_responses_request_top_level_instruction_mode_requires_system_text() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        request.prompt.rendered_prefix.clear();

        let error = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: true,
                store: None,
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::TopLevelRequired,
                temperature: None,
                routing: None,
            },
        )
        .expect_err("top-level instructions should require system text");

        assert!(
            error
                .to_string()
                .contains("top-level instructions are required")
        );
    }

    #[test]
    fn openai_responses_request_omits_invalid_assistant_message_ids() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let Message::Assistant(assistant) = &mut request.messages[1] else {
            panic!("expected assistant history");
        };
        assistant.id = MessageId::from("resp_123");

        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: false,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode request");

        let assistant_message = body["input"]
            .as_array()
            .expect("input")
            .iter()
            .find(|item| item["type"] == "message" && item["role"] == "assistant")
            .expect("assistant message");
        assert!(assistant_message.get("id").is_none());
    }

    #[test]
    fn openai_responses_request_rejects_invalid_chained_message_start() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        request.previous_response_id = Some("resp_previous".to_owned());
        request.new_messages_start = request.messages.len() + 1;

        let error = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: false,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: None,
            },
        )
        .expect_err("invalid chained start should fail");

        assert!(error.to_string().contains("new_messages_start"));
    }

    #[test]
    fn openrouter_responses_request_omits_openai_only_fields() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenRouter);
        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: true,
                store: None,
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode request");
        let input = body["input"].as_array().expect("input");

        assert!(body.get("store").is_none());
        assert!(body.get("prompt_cache_key").is_none());
        assert!(body.get("include").is_none());
        assert_eq!(body["reasoning"]["effort"], "medium");
        assert!(body["reasoning"].get("summary").is_none());
        assert!(input.iter().any(|item| {
            item["type"] == "function_call"
                && item["id"] == "fc_call_123"
                && item["call_id"] == "call_123"
        }));
        assert!(input.iter().any(|item| {
            item["type"] == "function_call_output"
                && item["id"] == "fc_output_call_123"
                && item["call_id"] == "call_123"
        }));
        assert!(body.get("temperature").is_none());
    }

    /// `strict` is always on the wire, because the Responses API reads an
    /// omitted `strict` as `true` and then rejects calls that leave optional
    /// properties out. Kills dropping the `"strict"` key from
    /// `encode_responses_tools` (the `false` row) and hardcoding it (both).
    #[test]
    fn responses_tools_always_carry_the_configured_strict_flag() {
        for strict_tools in [false, true] {
            let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenRouter);
            let body = encode_responses_request(
                &request,
                ResponsesRequestOptions {
                    stream: true,
                    store: Some(false),
                    prompt_cache_key: None,
                    include_encrypted_reasoning: false,
                    strict_tools,
                    reasoning_summary: None,
                    instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                    temperature: None,
                    routing: None,
                },
            )
            .expect("encode request");

            let tools = body["tools"].as_array().expect("tools");
            assert!(!tools.is_empty());
            for tool in tools {
                assert_eq!(tool["strict"], json!(strict_tools), "strict={strict_tools}");
            }
        }
    }

    /// Encodes `request`'s input with the given `store` option.
    fn responses_input(request: &ProviderRequest, store: Option<bool>) -> Vec<Value> {
        let body = encode_responses_request(
            request,
            ResponsesRequestOptions {
                stream: true,
                store,
                prompt_cache_key: None,
                include_encrypted_reasoning: true,
                strict_tools: false,
                reasoning_summary: Some("auto"),
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode request");
        body["input"].as_array().expect("input").clone()
    }

    /// An assistant message recorded by `provider`, alias `model` and wire
    /// model `wire` (`sample_request` uses `provider`, `model`, `gpt-5`).
    fn assistant_from(
        id: &str,
        (provider, model, wire): (&str, &str, Option<&str>),
        parts: Vec<AssistantPart>,
    ) -> Message {
        Message::Assistant(AssistantMessage {
            id: MessageId::from(id),
            created_at: Utc::now(),
            parts,
            stop_reason: None,
            usage: None,
            replay_meta: halter_protocol::ReplayMeta {
                provider_name: Some(ProviderName::from(provider)),
                model: Some(ModelId::from(model)),
                wire_model: wire.map(str::to_owned),
            },
        })
    }

    /// The `replay_meta` of a message `sample_request`'s model produced.
    const SAME: (&str, &str, Option<&str>) = ("provider", "model", Some("gpt-5"));

    fn thinking(signature: &str) -> AssistantPart {
        AssistantPart::Thinking(halter_protocol::ThinkingBlock {
            text: "thought".to_owned(),
            signature: Some(signature.to_owned()),
        })
    }

    /// Item shapes taken from the pi and rig captures: OpenAI models return
    /// `encrypted_content` and an empty `content`; GLM on Fireworks returns
    /// `status` and the reasoning as a summary part, with no encrypted content.
    const GPT_REASONING: &str =
        r#"{"type":"reasoning","id":"rs_1","summary":[],"content":[],"encrypted_content":"enc_1"}"#;
    const GLM_REASONING: &str = r#"{"type":"reasoning","id":"rs_2","summary":[{"type":"summary_text","text":"Look first."}],"status":"completed"}"#;

    /// Which reasoning items a history assistant message replays, and where,
    /// per upstream and `store` setting. Each row names the mutation it kills.
    #[test]
    fn responses_input_replays_same_model_reasoning_items_first() {
        let call = || {
            AssistantPart::ToolCall(ToolCall {
                id: ToolCallId::from("call_123"),
                name: "read".into(),
                arguments: json!({"path": "README.md"}),
            })
        };
        let text = || AssistantPart::Text {
            text: "checked".to_owned(),
        };
        let router = (ProviderKind::OpenRouter, Some(false));
        let openai_stateless = (ProviderKind::OpenAi, Some(false));
        let openai_stored = (ProviderKind::OpenAi, None);
        let cases = [
            // Kills dropping the replay, or emitting reasoning after the
            // message or tool call.
            (
                "gpt item before message and call",
                router,
                assistant_from("msg_h", SAME, vec![thinking(GPT_REASONING), text(), call()]),
                vec![GPT_REASONING, "message", "function_call"],
            ),
            // Kills requiring `encrypted_content` on OpenRouter (dropping the
            // `!= OpenRouter` arm); two blocks keep their order.
            (
                "openrouter replays id-only items in part order",
                router,
                assistant_from(
                    "msg_h",
                    SAME,
                    vec![thinking(GLM_REASONING), call(), thinking(GPT_REASONING)],
                ),
                vec![GLM_REASONING, GPT_REASONING, "function_call"],
            ),
            // Kills replaying every item on `store: false` OpenAI (always
            // `ReasoningReplay::All`): OpenAI cannot resolve `rs_2`.
            (
                "openai stateless drops id-only item",
                openai_stateless,
                assistant_from(
                    "msg_h",
                    SAME,
                    vec![thinking(GLM_REASONING), call(), thinking(GPT_REASONING)],
                ),
                vec![GPT_REASONING, "function_call"],
            ),
            // Kills `is_some()` in place of the non-empty check.
            (
                "openai stateless drops empty encrypted content",
                openai_stateless,
                assistant_from(
                    "msg_h",
                    SAME,
                    vec![
                        thinking(r#"{"type":"reasoning","id":"rs_3","encrypted_content":""}"#),
                        call(),
                    ],
                ),
                vec!["function_call"],
            ),
            // Kills gating on the provider kind alone (ignoring `store`):
            // stored items resolve by id.
            (
                "openai stored replays id-only item",
                openai_stored,
                assistant_from("msg_h", SAME, vec![thinking(GLM_REASONING), call()]),
                vec![GLM_REASONING, "function_call"],
            ),
            // Kills comparing the alias instead of the wire model.
            (
                "alias repointed at another model",
                router,
                assistant_from(
                    "msg_h",
                    ("provider", "model", Some("gpt-4.1")),
                    vec![thinking(GPT_REASONING), call()],
                ),
                vec!["function_call"],
            ),
            // Kills keeping the alias check next to the wire-model check.
            (
                "alias renamed, same model",
                router,
                assistant_from(
                    "msg_h",
                    ("provider", "renamed", Some("gpt-5")),
                    vec![thinking(GPT_REASONING), call()],
                ),
                vec![GPT_REASONING, "function_call"],
            ),
            // Kills treating a missing wire model as a match.
            (
                "message recorded without a wire model",
                router,
                assistant_from(
                    "msg_h",
                    ("provider", "model", None),
                    vec![thinking(GPT_REASONING), call()],
                ),
                vec!["function_call"],
            ),
            // Kills dropping the provider check: OpenAI items reaching
            // OpenRouter, and OpenRouter items reaching OpenAI direct.
            (
                "openai items on openrouter",
                router,
                assistant_from(
                    "msg_h",
                    ("openai", "model", Some("gpt-5")),
                    vec![thinking(GPT_REASONING), call()],
                ),
                vec!["function_call"],
            ),
            (
                "openrouter items on openai",
                openai_stored,
                assistant_from(
                    "msg_h",
                    ("openrouter", "model", Some("gpt-5")),
                    vec![thinking(GLM_REASONING), call()],
                ),
                vec!["function_call"],
            ),
            // An Anthropic signature is base64, not JSON, so it never reaches
            // a Responses upstream even under the same provider name.
            (
                "anthropic signature",
                openai_stored,
                assistant_from("msg_h", SAME, vec![thinking("EqQBCkYIBxgCKkA"), call()]),
                vec!["function_call"],
            ),
            // Kills dropping the `type == "reasoning"` filter.
            (
                "non-reasoning JSON signature",
                router,
                assistant_from(
                    "msg_h",
                    SAME,
                    vec![thinking(r#"{"type":"message"}"#), call()],
                ),
                vec!["function_call"],
            ),
            // A bare `encrypted_content` from an older halter is not JSON and
            // is skipped.
            (
                "legacy signature",
                openai_stored,
                assistant_from("msg_h", SAME, vec![thinking("enc_legacy"), call()]),
                vec!["function_call"],
            ),
            // Kills dropping the following-item guard: a lone reasoning item
            // is rejected upstream.
            (
                "thinking only",
                router,
                assistant_from("msg_h", SAME, vec![thinking(GPT_REASONING)]),
                vec![],
            ),
        ];

        for (name, (provider_kind, store), assistant, want) in cases {
            let mut request = sample_request(ApiKind::OpenAiResponses, provider_kind);
            request.messages = vec![Message::User(UserMessage::text("hello")), assistant];
            let input = responses_input(&request, store);
            // Skip the developer and user messages.
            // Reasoning rows compare the whole item, other rows the type.
            let got: Vec<Value> = input[2..]
                .iter()
                .map(|item| match item["type"].as_str() {
                    Some("reasoning") => item.clone(),
                    other => json!(other),
                })
                .collect();
            let want: Vec<Value> = want
                .into_iter()
                .map(|row| serde_json::from_str(row).unwrap_or_else(|_| json!(row)))
                .collect();
            assert_eq!(got, want, "{name}");
        }
    }

    /// A `previous_response_id` request sends only the new slice; the
    /// chained response already holds its reasoning items, so re-sending them
    /// would duplicate ids. Kills passing `true` on the slice path.
    #[test]
    fn chained_responses_input_does_not_replay_reasoning() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        request.messages = vec![assistant_from(
            "msg_h",
            SAME,
            vec![
                thinking(GPT_REASONING),
                AssistantPart::Text {
                    text: "ok".to_owned(),
                },
            ],
        )];
        request.previous_response_id = Some("resp_1".to_owned());
        let input = responses_input(&request, None);

        assert_eq!(input.len(), 1);
        assert_eq!(input[0]["type"], "message");
    }

    /// Prompt caching needs request N's input to be a byte prefix of request
    /// N+1's. A reasoning item replayed on request N must still be there,
    /// unchanged and in place, after the transcript grows. Kills replaying
    /// reasoning only for the latest assistant message, and any encoding that
    /// depends on a message's position in the transcript.
    #[test]
    fn responses_input_with_reasoning_is_a_byte_prefix_of_the_next_request() {
        let first_turn = vec![
            Message::User(UserMessage::text("hello")),
            assistant_from(
                "msg_h1",
                SAME,
                vec![
                    thinking(GPT_REASONING),
                    AssistantPart::ToolCall(ToolCall {
                        id: ToolCallId::from("call_1"),
                        name: "read".into(),
                        arguments: json!({"path": "README.md"}),
                    }),
                ],
            ),
            Message::Tool(ToolResultMessage {
                id: MessageId::from("tool_output_1"),
                call_id: ToolCallId::from("call_1"),
                content: ToolResult::Json {
                    value: json!({"ok": true}),
                },
                error: None,
                created_at: Utc::now(),
            }),
        ];
        let second_turn = first_turn
            .iter()
            .cloned()
            .chain([
                assistant_from(
                    "msg_h2",
                    SAME,
                    vec![
                        thinking(GLM_REASONING),
                        AssistantPart::Text {
                            text: "done".to_owned(),
                        },
                    ],
                ),
                Message::User(UserMessage::text("next")),
            ])
            .collect();
        let mut first = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenRouter);
        first.messages = first_turn;
        let second = ProviderRequest {
            messages: second_turn,
            ..first.clone()
        };

        let serialize = |input: &[Value]| serde_json::to_string(input).expect("serialize input");
        let first_input = responses_input(&first, Some(false));
        let second_input = responses_input(&second, Some(false));
        let first_bytes = serialize(&first_input);
        let second_prefix = serialize(&second_input[..first_input.len()]);

        assert!(first_bytes.contains(r#""encrypted_content":"enc_1""#));
        assert_eq!(second_prefix, first_bytes);
        assert_eq!(
            second_input[first_input.len()],
            serde_json::from_str::<Value>(GLM_REASONING).expect("item")
        );
    }

    /// The dedicated `/v1/responses/compact` endpoint takes the compaction
    /// input shape only. `store` and `stream` belong to the streaming turn
    /// endpoint and must stay absent here, matching the reference Codex
    /// client's compaction payload.
    #[test]
    fn openai_compaction_request_uses_compact_endpoint_shape() {
        let request = sample_compaction_request(ProviderKind::OpenAi);
        let body = encode_responses_compact_request(&request).expect("encode compaction request");
        let input = body["input"].as_array().expect("input");

        assert_eq!(body["model"], "gpt-5");
        assert_eq!(body["instructions"], "Summarize the session");
        assert!(body.get("store").is_none());
        assert!(body.get("stream").is_none());
        // The carried compacted prefix leads the input so successive
        // compactions fold into one another instead of restarting.
        assert_eq!(input[0]["role"], "developer");
        assert!(
            input[0]["content"][0]["text"]
                .as_str()
                .expect("prefix text")
                .contains("Earlier summary")
        );
        assert!(input.iter().any(|item| item["role"] == "user"));
        assert!(input.iter().any(|item| item["type"] == "function_call"));
        assert!(
            input
                .iter()
                .any(|item| item["type"] == "function_call_output")
        );
    }

    #[test]
    fn openai_compaction_request_rejects_non_responses_api_kind() {
        let mut request = sample_compaction_request(ProviderKind::OpenAi);
        request.model.api_kind = ApiKind::OpenAiChat;

        let error =
            encode_responses_compact_request(&request).expect_err("chat api kind must not encode");

        assert!(error.to_string().contains("unsupported api kind"));
    }

    #[test]
    fn openai_compaction_response_decodes_output_items() {
        let response = json!({
            "output": [{"type": "compaction", "id": "cmp_1", "encrypted_content": "opaque"}],
            "usage": {"input_tokens": 120, "output_tokens": 30},
        });

        let decoded = decode_responses_compact_response(&response).expect("decode compaction");

        assert_eq!(decoded.output.len(), 1);
        assert_eq!(decoded.output[0]["type"], "compaction");
        assert_eq!(decoded.usage.input_tokens, 120);
        assert_eq!(decoded.usage.output_tokens, 30);
    }

    #[test]
    fn openai_compaction_response_without_output_array_is_an_error() {
        let error = decode_responses_compact_response(&json!({"usage": {}}))
            .expect_err("missing output must fail");

        assert!(error.to_string().contains("missing output array"));
    }

    #[test]
    fn openrouter_compaction_request_uses_responses_shape() {
        let request = sample_compaction_request(ProviderKind::OpenRouter);
        let body =
            encode_openrouter_compact_request(&request, None).expect("encode compaction request");
        let input = body["input"].as_array().expect("input");

        assert_eq!(body["model"], "gpt-5");
        assert!(body.get("instructions").is_none());
        assert_eq!(body["stream"], false);
        assert_eq!(body["store"], false);
        assert!(body.get("provider").is_none());
        // The ask is the final user turn, after the whole transcript.
        assert_eq!(
            input.last(),
            Some(&json!({
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Summarize the session"}],
            }))
        );
        assert!(input.iter().any(|item| item["role"] == "developer"));
        assert!(input.iter().any(|item| item["role"] == "user"));
        assert!(input.iter().any(|item| item["type"] == "function_call"));
        assert!(
            input
                .iter()
                .any(|item| item["type"] == "function_call_output")
        );
    }

    /// Compaction is a real OpenRouter completion, so a pinned upstream
    /// provider must apply to it as well as to turn streaming — otherwise a
    /// session pinned to one upstream silently summarizes on another.
    #[test]
    fn openrouter_requests_carry_configured_upstream_routing() {
        let routing = OpenRouterRouting {
            order: vec!["anthropic".to_owned(), "google-vertex".to_owned()],
            allow_fallbacks: Some(false),
        };
        let expected = json!({
            "order": ["anthropic", "google-vertex"],
            "allow_fallbacks": false,
        });

        let stream_body = encode_responses_request(
            &sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenRouter),
            ResponsesRequestOptions {
                stream: true,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: Some(&routing),
            },
        )
        .expect("encode request");
        assert_eq!(stream_body["provider"], expected);

        let compact_body = encode_openrouter_compact_request(
            &sample_compaction_request(ProviderKind::OpenRouter),
            Some(&routing),
        )
        .expect("encode compaction request");
        assert_eq!(compact_body["provider"], expected);
    }

    /// An order-only preference must leave `allow_fallbacks` absent rather
    /// than sending `null`: OpenRouter treats the two differently.
    #[test]
    fn openrouter_routing_without_fallback_choice_omits_the_key() {
        let routing = OpenRouterRouting {
            order: vec!["anthropic".to_owned()],
            allow_fallbacks: None,
        };

        let body = encode_responses_request(
            &sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenRouter),
            ResponsesRequestOptions {
                stream: true,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: Some(&routing),
            },
        )
        .expect("encode request");

        assert_eq!(body["provider"], json!({"order": ["anthropic"]}));
        assert!(body["provider"].get("allow_fallbacks").is_none());
    }

    #[test]
    fn openrouter_compaction_response_wraps_summary_in_developer_message() {
        let response = json!({
            "output": [
                {
                    "type": "reasoning",
                    "summary": [{"text": "ignore reasoning"}]
                },
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "## User Intent"
                        },
                        {
                            "type": "output_text",
                            "text": "\n- finish the fix"
                        }
                    ]
                },
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "## Completed Work"
                        }
                    ]
                }
            ],
            "usage": {
                "input_tokens": 17,
                "output_tokens": 9,
                "input_tokens_details": {
                    "cache_creation_tokens": 0,
                    "cached_tokens": 0
                }
            }
        });

        let decoded =
            decode_openrouter_compact_response(&response).expect("decode compaction response");

        assert_eq!(decoded.usage.input_tokens, 17);
        assert_eq!(decoded.usage.output_tokens, 9);
        assert_eq!(
            decoded.output,
            vec![json!({
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "<compaction>\n## User Intent\n- finish the fix\n\n## Completed Work\n</compaction>"
                    }
                ],
            })]
        );
    }

    #[test]
    fn openrouter_compaction_response_applies_only_a_completed_summary() {
        // (case, status fields, Ok(output items) or Err(message fragment))
        let cases: [(&str, Value, Result<usize, &str>); 4] = [
            ("completed", json!({"status": "completed"}), Ok(1)),
            ("status absent", json!({}), Ok(1)),
            (
                "incomplete with partial text",
                json!({
                    "status": "incomplete",
                    "incomplete_details": {"reason": "max_output_tokens"},
                }),
                Err("status incomplete (max_output_tokens)"),
            ),
            ("failed", json!({"status": "failed"}), Err("status failed")),
        ];
        for (case, status, expected) in cases {
            let mut response = json!({
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": "## User Intent\n-"}],
                }],
                "usage": {"input_tokens": 7, "output_tokens": 3},
            });
            response
                .as_object_mut()
                .expect("object")
                .extend(status.as_object().expect("object").clone());
            match (decode_openrouter_compact_response(&response), expected) {
                (Ok(decoded), Ok(items)) => assert_eq!(decoded.output.len(), items, "{case}"),
                // A rejection still carries what was billed and said.
                (Err(error), Err(fragment)) => {
                    let rejected = error
                        .downcast_ref::<ProviderCompactionRejected>()
                        .unwrap_or_else(|| panic!("{case}: untyped {error}"));
                    assert!(rejected.reason.contains(fragment), "{case}: {error}");
                    assert_eq!(rejected.text, "## User Intent\n-", "{case}");
                    assert_eq!(
                        (rejected.usage.input_tokens, rejected.usage.output_tokens),
                        (7, 3),
                        "{case}"
                    );
                }
                (got, want) => panic!("{case}: got {got:?}, want {want:?}"),
            }
        }
    }

    #[test]
    fn openrouter_compaction_response_returns_empty_output_for_empty_text() {
        let response = json!({
            "output": [
                { "type": "reasoning", "summary": [{"text": "ignore"}] },
                { "type": "function_call", "name": "read" }
            ],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 0
            }
        });

        let decoded =
            decode_openrouter_compact_response(&response).expect("decode compaction response");

        assert!(decoded.output.is_empty());
        assert_eq!(decoded.usage.input_tokens, 1);
    }

    #[test]
    fn openai_responses_request_bounds_legacy_message_and_tool_item_ids() {
        let mut request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let long_response_id = "resp_06e44240522f2cae0169ddd62f88908190a4bc4203232681a5";
        let long_call_id = "call_1234567890abcdef1234567890abcdef1234567890abcdef12345".to_owned();
        let legacy_message_id = format!("msg_response_{long_response_id}");

        let Message::Assistant(assistant) = &mut request.messages[1] else {
            panic!("expected assistant history");
        };
        assistant.id = MessageId::from(legacy_message_id.clone());
        let tool_call = assistant
            .parts
            .iter_mut()
            .find_map(|part| match part {
                AssistantPart::ToolCall(call) => Some(call),
                _ => None,
            })
            .expect("assistant tool call");
        tool_call.id = ToolCallId::from(long_call_id.clone());

        let Message::Tool(tool) = &mut request.messages[2] else {
            panic!("expected tool message");
        };
        tool.call_id = ToolCallId::from(long_call_id.clone());

        let body = encode_responses_request(
            &request,
            ResponsesRequestOptions {
                stream: false,
                store: Some(false),
                prompt_cache_key: None,
                include_encrypted_reasoning: false,
                strict_tools: false,
                reasoning_summary: None,
                instruction_mode: ResponsesInstructionMode::DeveloperMessage,
                temperature: None,
                routing: None,
            },
        )
        .expect("encode request");

        let input = body["input"].as_array().expect("input");
        for item in input {
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                assert!(
                    id.len() <= RESPONSES_ITEM_ID_MAX_LEN,
                    "expected bounded input id, got {id}"
                );
            }
        }

        let assistant_message = input
            .iter()
            .find(|item| item["type"] == "message" && item["role"] == "assistant")
            .expect("assistant message");
        let assistant_id = assistant_message["id"]
            .as_str()
            .expect("assistant message id");
        assert!(assistant_id.starts_with("msg_response_"));
        assert!(assistant_id.len() <= RESPONSES_ITEM_ID_MAX_LEN);
        assert_ne!(assistant_id, legacy_message_id);

        let function_call = input
            .iter()
            .find(|item| item["type"] == "function_call")
            .expect("function call");
        assert_eq!(function_call["call_id"], long_call_id);
        assert!(
            function_call["id"]
                .as_str()
                .expect("function call id")
                .starts_with("fc_")
        );
        assert!(
            function_call["id"]
                .as_str()
                .expect("function call id")
                .len()
                <= RESPONSES_ITEM_ID_MAX_LEN
        );

        let function_call_output = input
            .iter()
            .find(|item| item["type"] == "function_call_output")
            .expect("function call output");
        assert_eq!(function_call_output["call_id"], long_call_id);
        assert!(
            function_call_output["id"]
                .as_str()
                .expect("function call output id")
                .starts_with("fc_output_")
        );
        assert!(
            function_call_output["id"]
                .as_str()
                .expect("function call output id")
                .len()
                <= RESPONSES_ITEM_ID_MAX_LEN
        );
    }

    #[test]
    fn synthesized_responses_message_id_stays_within_limit() {
        let response_id = "resp_06e44240522f2cae0169ddd62f88908190a4bc4203232681a5";

        let message_id = synthesized_responses_message_id(response_id);

        assert!(message_id.0.starts_with("msg_response_"));
        assert!(message_id.0.len() <= RESPONSES_ITEM_ID_MAX_LEN);
    }

    #[test]
    fn validate_responses_input_item_ids_rejects_overlong_ids() {
        let overlong_id = "x".repeat(RESPONSES_ITEM_ID_MAX_LEN + 1);

        let error = validate_responses_input_item_ids(&[json!({
            "type": "message",
            "id": overlong_id,
        })])
        .expect_err("expected validation failure");

        assert_eq!(
            error.to_string(),
            "failed to encode openai responses request: input[0].id length 65 exceeds 64"
        );
    }

    #[test]
    fn chat_response_maps_text_and_function_calls() {
        let request = sample_request(ApiKind::OpenAiChat, ProviderKind::OpenRouter);
        let response = json!({
            "id": "chatcmpl_123",
            "choices": [
                {
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "done",
                        "tool_calls": [
                            {
                                "id": "call_123",
                                "type": "function",
                                "function": {
                                    "name": "fs_read",
                                    "arguments": "{\"path\":\"README.md\"}"
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 4,
                "prompt_tokens_details": { "cached_tokens": 3 }
            }
        });

        let events = decode_chat_response(&request, &response).expect("decode response");

        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::UsageUpdate { usage } if usage.cache_read_input_tokens == 3
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::MessageEnd { stop_reason, .. } if *stop_reason == StopReason::ToolUse
        )));
    }

    #[test]
    fn responses_response_maps_text_and_function_calls() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let response = json!({
            "id": "resp_123",
            "output": [
                {
                    "type": "message",
                    "content": [
                        { "type": "output_text", "text": "done" }
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "{\"path\":\"README.md\"}"
                }
            ],
            "usage": {
                "input_tokens": 12,
                "output_tokens": 4,
                "input_tokens_details": { "cached_tokens": 3 }
            }
        });

        let events = decode_responses_response(&request, &response).expect("decode response");

        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::UsageUpdate { usage } if usage.cache_read_input_tokens == 3
        )));
    }

    #[test]
    fn responses_stream_decoder_maps_text_reasoning_tool_calls_and_usage() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let mut decoder = ResponsesStreamDecoder::new(&request, true);
        let stream_events = vec![
            json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_123",
                    "created_at": 0,
                    "model": "gpt-5",
                    "object": "response",
                    "output": [],
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": []
                }
            }),
            json!({
                "type": "response.output_text.delta",
                "sequence_number": 2,
                "item_id": "msg_1",
                "output_index": 0,
                "content_index": 0,
                "delta": "done"
            }),
            json!({
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": {
                    "type": "message",
                    "id": "msg_1",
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
            }),
            json!({
                "type": "response.output_item.added",
                "sequence_number": 4,
                "output_index": 1,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [],
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.reasoning_summary_part.added",
                "sequence_number": 5,
                "item_id": "rs_1",
                "output_index": 1,
                "summary_index": 0,
                "part": {
                    "type": "summary_text",
                    "text": ""
                }
            }),
            json!({
                "type": "response.reasoning_summary_text.delta",
                "sequence_number": 6,
                "item_id": "rs_1",
                "output_index": 1,
                "summary_index": 0,
                "delta": "think"
            }),
            json!({
                "type": "response.output_item.done",
                "sequence_number": 7,
                "output_index": 1,
                "item": {
                    "type": "reasoning",
                    "id": "rs_1",
                    "summary": [
                        {
                            "type": "summary_text",
                            "text": "think"
                        }
                    ],
                    "encrypted_content": "enc_123",
                    "status": "completed"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "sequence_number": 8,
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "",
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 9,
                "item_id": "fc_1",
                "output_index": 2,
                "delta": "{\"path\":"
            }),
            json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 10,
                "item_id": "fc_1",
                "output_index": 2,
                "arguments": "{\"path\":\"README.md\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "sequence_number": 11,
                "output_index": 2,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "{\"path\":\"README.md\"}",
                    "status": "completed"
                }
            }),
            json!({
                "type": "response.completed",
                "sequence_number": 12,
                "response": {
                    "id": "resp_123",
                    "created_at": 0,
                    "model": "gpt-5",
                    "object": "response",
                    "output": [],
                    "status": "completed",
                    "usage": {
                        "input_tokens": 12,
                        "input_tokens_details": {
                            "cached_tokens": 3
                        },
                        "output_tokens": 4,
                        "output_tokens_details": {
                            "reasoning_tokens": 1
                        },
                        "total_tokens": 16
                    }
                }
            }),
        ];

        let decoded = stream_events
            .into_iter()
            .flat_map(|event| {
                let event = serde_json::from_value(event).expect("parse stream event");
                decoder.decode(event).expect("decode stream event")
            })
            .collect::<Vec<_>>();

        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::MessageStart { id } if id.0 == "msg_1"
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::TextDelta { delta, .. } if delta == "done"
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::ThinkingDelta { delta, .. } if delta == "think"
        )));
        // The signature is the whole done item, so it replays verbatim.
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::ThinkingEnd { signature: Some(signature), .. }
                if signature == r#"{"type":"reasoning","id":"rs_1","summary":[{"type":"summary_text","text":"think"}],"encrypted_content":"enc_123","status":"completed"}"#
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::ToolArgsDelta { delta, .. } if delta.contains("README.md")
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::UsageUpdate { usage } if usage.cache_read_input_tokens == 3
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::MessageEnd { stop_reason, .. } if *stop_reason == StopReason::ToolUse
        )));
    }

    #[test]
    fn responses_stream_decoder_does_not_reuse_response_id_for_tool_only_turns() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let mut decoder = ResponsesStreamDecoder::new(&request, true);
        let stream_events = vec![
            json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_123",
                    "created_at": 0,
                    "model": "gpt-5",
                    "object": "response",
                    "output": [],
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "",
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 2,
                "item_id": "fc_1",
                "output_index": 0,
                "arguments": "{\"path\":\"README.md\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "sequence_number": 3,
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "{\"path\":\"README.md\"}",
                    "status": "completed"
                }
            }),
            json!({
                "type": "response.completed",
                "sequence_number": 4,
                "response": {
                    "id": "resp_123",
                    "created_at": 0,
                    "model": "gpt-5",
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
            }),
        ];

        let decoded = stream_events
            .into_iter()
            .flat_map(|event| {
                let event = serde_json::from_value(event).expect("parse stream event");
                decoder.decode(event).expect("decode stream event")
            })
            .collect::<Vec<_>>();

        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::MessageStart { id } if id.0 == "msg_response_resp_123"
        )));
        assert!(decoded.iter().any(|event| matches!(
            event,
            StreamEvent::ToolCallStart { name, .. } if name.0 == "read"
        )));
    }

    #[test]
    fn responses_response_uses_stable_tool_only_message_id() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let response = json!({
            "id": "resp_123",
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "{\"path\":\"README.md\"}"
                }
            ],
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1
            }
        });

        let events = decode_responses_response(&request, &response).expect("decode response");

        assert!(events.iter().any(|event| matches!(
            event,
            StreamEvent::MessageStart { id } if id.0 == "msg_response_resp_123"
        )));
    }

    #[test]
    fn responses_stream_decoder_ignores_duplicate_tool_completion_events() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let mut decoder = ResponsesStreamDecoder::new(&request, true);
        let stream_events = vec![
            json!({
                "type": "response.created",
                "sequence_number": 0,
                "response": {
                    "id": "resp_123",
                    "created_at": 0,
                    "model": "gpt-5",
                    "object": "response",
                    "output": [],
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.output_item.added",
                "sequence_number": 1,
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "",
                    "status": "in_progress"
                }
            }),
            json!({
                "type": "response.function_call_arguments.delta",
                "sequence_number": 2,
                "item_id": "fc_1",
                "output_index": 0,
                "delta": "{\"path\":"
            }),
            json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": 3,
                "item_id": "fc_1",
                "output_index": 0,
                "arguments": "{\"path\":\"README.md\"}"
            }),
            json!({
                "type": "response.output_item.done",
                "sequence_number": 4,
                "output_index": 0,
                "item": {
                    "type": "function_call",
                    "id": "fc_1",
                    "call_id": "call_123",
                    "name": "fs_read",
                    "arguments": "{\"path\":\"README.md\"}",
                    "status": "completed"
                }
            }),
        ];

        let decoded = stream_events
            .into_iter()
            .flat_map(|event| {
                let event = serde_json::from_value(event).expect("parse stream event");
                decoder.decode(event).expect("decode stream event")
            })
            .collect::<Vec<_>>();

        assert_eq!(
            decoded
                .iter()
                .filter(|event| matches!(event, StreamEvent::ToolCallStart { .. }))
                .count(),
            1
        );
        assert_eq!(
            decoded
                .iter()
                .filter(|event| matches!(event, StreamEvent::ToolArgsDelta { .. }))
                .count(),
            2
        );
        assert_eq!(
            decoded
                .iter()
                .filter(|event| matches!(event, StreamEvent::ToolCallEnd { .. }))
                .count(),
            1
        );
    }

    #[test]
    fn chat_request_uses_tool_messages_and_aliases() {
        let request = sample_request(ApiKind::OpenAiChat, ProviderKind::OpenRouter);
        let body = encode_chat_request(&request, false).expect("encode chat");
        let messages = body["messages"].as_array().expect("messages");

        assert_eq!(messages[0]["role"], "system");
        assert!(messages.iter().any(|message| message["role"] == "tool"));
        assert!(
            body["tools"]
                .as_array()
                .expect("tools")
                .iter()
                .any(|tool| tool["function"]["name"] == "fs_read")
        );
    }

    /// Every way a Responses stream reports a policy block ends the message
    /// as a refusal (outranking a tool call) and never leaks refusal text as
    /// assistant text; other failures stay errors.
    #[test]
    fn responses_stream_decoder_maps_refusals() {
        fn response(status: &str, extra: Value) -> Value {
            let mut response = json!({
                "id": "resp_1", "created_at": 0, "model": "gpt-5",
                "object": "response", "output": [], "status": status
            });
            response
                .as_object_mut()
                .expect("object")
                .extend(extra.as_object().expect("object").clone());
            response
        }
        fn end(kind: &str, status: &str, extra: Value) -> Value {
            json!({"type": kind, "sequence_number": 9, "response": response(status, extra)})
        }
        fn refusal(category: Option<&str>, explanation: Option<&str>) -> StopReason {
            StopReason::Refusal(Refusal {
                category: category.map(str::to_owned),
                explanation: explanation.map(str::to_owned),
            })
        }
        let completed = end("response.completed", "completed", json!({}));
        let refusal_delta = |delta: &str| {
            json!({"type": "response.refusal.delta", "sequence_number": 1, "item_id": "msg_1",
                   "output_index": 0, "content_index": 0, "delta": delta})
        };
        let refusal_message = json!({
            "type": "response.output_item.done", "sequence_number": 3, "output_index": 0,
            "item": {"type": "message", "id": "msg_1", "role": "assistant", "status": "completed",
                     "content": [{"type": "refusal", "refusal": "I can't help with that."}]}
        });
        let tool_call_added = json!({
            "type": "response.output_item.added", "sequence_number": 1, "output_index": 1,
            "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                     "name": "fs_read", "arguments": "", "status": "in_progress"}
        });
        let tool_call_done = json!({
            "type": "response.output_item.done", "sequence_number": 2, "output_index": 1,
            "item": {"type": "function_call", "id": "fc_1", "call_id": "call_1",
                     "name": "fs_read", "arguments": "{}", "status": "completed"}
        });
        let text = json!({"type": "response.output_text.delta", "sequence_number": 1,
                          "item_id": "msg_1", "output_index": 0, "content_index": 0,
                          "delta": "hi", "logprobs": []});
        let failed = |code: &str| {
            end(
                "response.failed",
                "failed",
                json!({"error": {"code": code, "message": "blocked"}}),
            )
        };
        let incomplete = |reason: &str| {
            end(
                "response.incomplete",
                "incomplete",
                json!({"incomplete_details": {"reason": reason}}),
            )
        };
        let error = |code: &str| {
            json!({"type": "error", "sequence_number": 1, "code": code,
                   "message": "blocked", "param": null})
        };
        let cases: Vec<(&str, Vec<Value>, Result<StopReason, &str>)> = vec![
            (
                "streamed refusal",
                vec![
                    refusal_delta("I can't "),
                    refusal_delta("help."),
                    json!({"type": "response.refusal.done", "sequence_number": 2, "item_id": "msg_1",
                           "output_index": 0, "content_index": 0, "refusal": "I can't help."}),
                    completed.clone(),
                ],
                Ok(refusal(None, Some("I can't help."))),
            ),
            (
                "refusal content part only",
                vec![refusal_message.clone(), completed.clone()],
                Ok(refusal(None, Some("I can't help with that."))),
            ),
            (
                "refusal outranks a tool call",
                vec![
                    tool_call_added.clone(),
                    tool_call_done.clone(),
                    refusal_message,
                    completed.clone(),
                ],
                Ok(refusal(None, Some("I can't help with that."))),
            ),
            (
                "incomplete content_filter",
                vec![incomplete("content_filter")],
                Ok(refusal(Some("content_filter"), None)),
            ),
            (
                "incomplete Gemini SAFETY via a compatible gateway",
                vec![incomplete("SAFETY")],
                Ok(refusal(Some("SAFETY"), None)),
            ),
            (
                "incomplete max_output_tokens",
                vec![incomplete("max_output_tokens")],
                Ok(StopReason::MaxTokens),
            ),
            (
                "failed bio_policy",
                vec![failed("bio_policy")],
                Ok(refusal(Some("bio_policy"), Some("blocked"))),
            ),
            (
                "failed image_content_policy_violation",
                vec![failed("image_content_policy_violation")],
                Ok(refusal(
                    Some("image_content_policy_violation"),
                    Some("blocked"),
                )),
            ),
            (
                "error frame content_filter",
                vec![error("content_filter")],
                Ok(refusal(Some("content_filter"), Some("blocked"))),
            ),
            (
                "completed text",
                vec![text, completed.clone()],
                Ok(StopReason::EndTurn),
            ),
            (
                "completed tool call",
                vec![tool_call_added, tool_call_done, completed],
                Ok(StopReason::ToolUse),
            ),
            (
                "failed server_error",
                vec![failed("server_error")],
                Err("blocked"),
            ),
            (
                "error frame server_error",
                vec![error("server_error")],
                Err("blocked"),
            ),
        ];

        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        for (name, events, expected) in cases {
            let mut decoder = ResponsesStreamDecoder::new(&request, true);
            let decoded = events
                .into_iter()
                .map(|event| decoder.decode(serde_json::from_value(event).expect(name)))
                .collect::<anyhow::Result<Vec<_>>>()
                .map(|batches| batches.concat());
            match expected {
                Ok(stop) => {
                    let decoded = decoded.expect(name);
                    let ends = decoded
                        .iter()
                        .filter_map(|event| match event {
                            StreamEvent::MessageEnd { stop_reason, .. } => Some(stop_reason),
                            _ => None,
                        })
                        .collect::<Vec<_>>();
                    assert_eq!(ends, [&stop], "{name}");
                    assert!(
                        !decoded.iter().any(|event| matches!(
                            event,
                            StreamEvent::TextDelta { delta, .. } if delta.contains("can't")
                        )),
                        "{name}: refusal text leaked as assistant text"
                    );
                }
                Err(fragment) => {
                    let error = decoded.expect_err(name);
                    assert!(error.to_string().contains(fragment), "{name}: {error}");
                }
            }
        }
    }

    #[test]
    fn responses_response_maps_refusals() {
        let request = sample_request(ApiKind::OpenAiResponses, ProviderKind::OpenAi);
        let refusal = |category: Option<&str>, explanation: Option<&str>| {
            StopReason::Refusal(Refusal {
                category: category.map(str::to_owned),
                explanation: explanation.map(str::to_owned),
            })
        };
        let cases = [
            (
                "refusal content part",
                json!({"id": "resp_1", "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                       "content": [{"type": "refusal", "refusal": "No."}]}]}),
                refusal(None, Some("No.")),
            ),
            (
                "incomplete content_filter",
                json!({"id": "resp_1", "output": [], "incomplete_details": {"reason": "content_filter"}}),
                refusal(Some("content_filter"), None),
            ),
            (
                "policy error",
                json!({"id": "resp_1", "output": [], "error": {"code": "cyber_policy", "message": "Blocked."}}),
                refusal(Some("cyber_policy"), Some("Blocked.")),
            ),
            (
                "non-policy error",
                json!({"id": "resp_1", "output": [], "error": {"code": "server_error", "message": "oops"}}),
                StopReason::EndTurn,
            ),
            (
                "max output tokens",
                json!({"id": "resp_1", "output": [], "incomplete_details": {"reason": "max_output_tokens"}}),
                StopReason::MaxTokens,
            ),
        ];
        for (name, response, expected) in cases {
            let events = decode_responses_response(&request, &response).expect(name);
            assert!(
                events.iter().any(|event| matches!(
                    event,
                    StreamEvent::MessageEnd { stop_reason, .. } if *stop_reason == expected
                )),
                "{name}: {events:?}"
            );
        }
    }

    #[test]
    fn chat_stop_reason_maps_refusals() {
        let refusal = |category: Option<&str>, explanation: Option<&str>| {
            StopReason::Refusal(Refusal {
                category: category.map(str::to_owned),
                explanation: explanation.map(str::to_owned),
            })
        };
        let cases = [
            (
                "content_filter",
                json!({"finish_reason": "content_filter"}),
                refusal(Some("content_filter"), None),
            ),
            (
                "OpenRouter native Gemini SAFETY",
                json!({"finish_reason": "content_filter", "native_finish_reason": "SAFETY"}),
                refusal(Some("SAFETY"), None),
            ),
            (
                "message.refusal text",
                json!({"finish_reason": "stop", "message": {"refusal": "No."}}),
                refusal(None, Some("No.")),
            ),
            (
                "refusal outranks tool calls",
                json!({"finish_reason": "tool_calls", "message": {"refusal": "No."}}),
                refusal(None, Some("No.")),
            ),
            (
                "empty refusal text",
                json!({"finish_reason": "stop", "message": {"refusal": ""}}),
                StopReason::EndTurn,
            ),
            (
                "tool calls",
                json!({"finish_reason": "tool_calls"}),
                StopReason::ToolUse,
            ),
            (
                "length",
                json!({"finish_reason": "length"}),
                StopReason::MaxTokens,
            ),
            ("missing", json!({}), StopReason::EndTurn),
        ];
        for (name, choice, expected) in cases {
            assert_eq!(decode_chat_stop_reason(&choice), expected, "{name}");
        }
    }

    fn sample_request(api_kind: ApiKind, provider_kind: ProviderKind) -> ProviderRequest {
        let mut provider_aliases = IndexMap::new();
        provider_aliases.insert(provider_kind, ToolAlias::from("fs_read"));
        ProviderRequest {
            session_id: Default::default(),
            turn_id: TurnId::new(),
            model: ResolvedModel {
                role: ModelRole::default(),
                id: ModelId::from("model"),
                provider: ProviderName::from("provider"),
                provider_kind,
                api_kind,
                model: "gpt-5".to_owned(),
                max_input_tokens: Some(200_000),
                max_output_tokens: Some(8_192),
                reasoning: Some(ReasoningEffort::Medium),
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
                transcript: Vec::new(),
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
            messages: vec![
                Message::User(UserMessage::text("hello")),
                Message::Assistant(AssistantMessage {
                    id: MessageId::from("msg_history_1"),
                    created_at: Utc::now(),
                    parts: vec![
                        AssistantPart::Text {
                            text: "checked".to_owned(),
                        },
                        AssistantPart::ToolCall(ToolCall {
                            id: ToolCallId::from("call_123"),
                            name: "read".into(),
                            arguments: json!({"path": "README.md"}),
                        }),
                    ],
                    stop_reason: None,
                    usage: None,
                    replay_meta: Default::default(),
                }),
                Message::Tool(ToolResultMessage {
                    id: MessageId::from("tool_output_1"),
                    call_id: ToolCallId::from("call_123"),
                    content: ToolResult::Json {
                        value: json!({"ok": true}),
                    },
                    error: None,
                    created_at: Utc::now(),
                }),
            ],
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

    fn sample_compaction_request(provider_kind: ProviderKind) -> ProviderCompactionRequest {
        let request = sample_request(ApiKind::OpenAiResponses, provider_kind);
        ProviderCompactionRequest {
            session_id: request.session_id,
            model: request.model,
            compacted_prefix: vec![json!({
                "type": "message",
                "role": "developer",
                "content": [
                    {
                        "type": "input_text",
                        "text": "[Compacted context]\n\nEarlier summary"
                    }
                ],
            })],
            messages: request.messages,
            tools: request.tools,
            instructions: "Summarize the session".to_owned(),
        }
    }
}
