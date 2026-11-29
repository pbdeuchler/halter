// pattern: Functional Core

use async_trait::async_trait;
use futures::stream::{self, BoxStream, StreamExt};
use halter_protocol::{
    BlockId, Message, MessageId, ProviderCapabilities, ProviderCompactionRequest,
    ProviderCompactionResponse, ProviderCompactionStrategy, ProviderError, ProviderRequest,
    Refusal, StopReason, StreamEvent, Usage,
};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::Provider;

#[derive(Debug, Clone)]
/// Deterministic local provider used for tests and offline SDK exercises.
pub struct FakeProvider {
    prefix: String,
    refusal: Option<Refusal>,
}

impl Default for FakeProvider {
    fn default() -> Self {
        Self::with_prefix("fake>")
    }
}

impl FakeProvider {
    /// Construct a fake provider with a custom reply prefix.
    #[must_use]
    pub fn with_prefix(prefix: impl Into<String>) -> Self {
        Self {
            prefix: prefix.into(),
            refusal: None,
        }
    }

    /// End every reply with [`StopReason::Refusal`] carrying `refusal`, after
    /// streaming the usual text as the partial output a refusal can follow.
    #[must_use]
    pub fn refusing(self, refusal: Refusal) -> Self {
        Self {
            refusal: Some(refusal),
            ..self
        }
    }

    fn render_reply(&self, request: &ProviderRequest) -> String {
        let latest_user_text = request
            .messages
            .iter()
            .rev()
            .find_map(|message| match message {
                Message::User(user) => Some(user.plain_text()),
                Message::System(_) | Message::Assistant(_) | Message::Tool(_) => None,
            })
            .unwrap_or_else(|| "empty turn".to_owned());

        format!(
            "{} {} [{}]",
            self.prefix, latest_user_text, request.model.model
        )
    }
}

#[async_trait]
impl Provider for FakeProvider {
    fn capabilities(&self) -> ProviderCapabilities {
        ProviderCapabilities {
            supports_compaction: true,
            compaction_strategy: Some(ProviderCompactionStrategy::Dedicated),
            ..ProviderCapabilities::default()
        }
    }

    async fn stream(
        &self,
        request: ProviderRequest,
        _cancel: CancellationToken,
    ) -> anyhow::Result<BoxStream<'static, Result<StreamEvent, ProviderError>>> {
        let message_id = MessageId::new();
        let block_id = BlockId::new();
        let reply = self.render_reply(&request);
        let usage = Usage::default();
        let events = vec![
            Ok(StreamEvent::MessageStart {
                id: message_id.clone(),
            }),
            Ok(StreamEvent::TextStart {
                id: block_id.clone(),
            }),
            Ok(StreamEvent::TextDelta {
                id: block_id.clone(),
                delta: reply.clone(),
            }),
            Ok(StreamEvent::TextEnd {
                id: block_id.clone(),
            }),
            Ok(StreamEvent::UsageUpdate {
                usage: usage.clone(),
            }),
            Ok(StreamEvent::MessageEnd {
                id: message_id,
                stop_reason: self
                    .refusal
                    .clone()
                    .map_or(StopReason::EndTurn, StopReason::Refusal),
                response_id: None,
            }),
        ];
        Ok(stream::iter(events).boxed())
    }

    async fn compact(
        &self,
        request: ProviderCompactionRequest,
        _cancel: CancellationToken,
    ) -> anyhow::Result<ProviderCompactionResponse> {
        let mut items = request
            .compacted_prefix
            .iter()
            .map(render_compaction_input_item)
            .collect::<Vec<_>>();
        items.extend(request.messages.iter().map(render_compaction_message));
        let summary = items
            .into_iter()
            .filter(|item| !item.is_empty())
            .collect::<Vec<_>>()
            .join("\n");
        // Mirror the OpenAI Responses `reasoning`-shaped envelope used for
        // compacted context restoration. The earlier `type: "compaction"`
        // item matched no real provider and would have caused cross-provider
        // assertions to diverge unnecessarily. (finding L18)
        Ok(ProviderCompactionResponse {
            output: vec![json!({
                "type": "reasoning",
                "id": format!("cmp_{}", request.session_id.0),
                "encrypted_content": summary,
            })],
            usage: Usage::default(),
        })
    }
}

fn render_compaction_input_item(item: &Value) -> String {
    match item {
        Value::Object(map) => {
            if let Some(role) = map.get("role").and_then(Value::as_str) {
                return format!("{role}: {}", item);
            }
            if let Some(kind) = map.get("type").and_then(Value::as_str) {
                return format!("{kind}: {}", item);
            }
            item.to_string()
        }
        _ => item.to_string(),
    }
}

fn render_compaction_message(message: &Message) -> String {
    match message {
        Message::System(message) => format!("system: {}", message.text),
        Message::User(message) => format!("user: {}", message.plain_text()),
        Message::Assistant(message) => format!(
            "assistant: {}",
            message
                .parts
                .iter()
                .map(|part| match part {
                    halter_protocol::AssistantPart::Text { text } => text.clone(),
                    halter_protocol::AssistantPart::Thinking(block) => block.text.clone(),
                    halter_protocol::AssistantPart::ToolCall(call) => {
                        format!("tool_call {} {}", call.name, call.arguments)
                    }
                })
                .collect::<Vec<_>>()
                .join("\n")
        ),
        Message::Tool(message) => match &message.content {
            halter_protocol::ToolResult::Empty => "tool: <empty>".to_owned(),
            content => format!("tool: {}", content.to_model_string()),
        },
    }
}
