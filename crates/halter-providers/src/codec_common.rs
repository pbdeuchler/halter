// pattern: Functional Core

use base64::Engine;
use halter_protocol::{
    AssistantMessage, AssistantPart, Message, ProviderKind, ProviderRequest, ToolCallId, ToolName,
    ToolSpec, UserMessage, UserPart,
};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub(crate) const COMPACTED_CONTEXT_TYPE: &str = "halter_compacted_context";
pub(crate) const COMPACTED_CONTEXT_OPEN: &str = "<compacted_context>";
pub(crate) const COMPACTED_CONTEXT_CLOSE: &str = "</compacted_context>";

/// Max byte length shared by all provider-facing identifier aliases (tool
/// call ids, Responses item ids, etc.). Consolidated to `64`.
pub(crate) const PROVIDER_ID_MAX_LEN: usize = 64;

/// Fingerprint an encoded request section without logging prompt contents.
pub(crate) fn request_section_hash(value: &serde_json::Value) -> String {
    format!("{:x}", Sha256::digest(value.to_string().as_bytes()))
}

/// The system prompt: the assembled prefix, then the leading system messages.
pub(crate) fn collect_system_text(request: &ProviderRequest) -> Option<String> {
    let sections = std::iter::once(request.prompt.rendered_prefix.trim())
        .chain(leading_system_text(&request.messages))
        .filter(|text| !text.is_empty())
        .collect::<Vec<_>>();
    (!sections.is_empty()).then(|| sections.join("\n\n"))
}

/// Trimmed text of the system messages before the first other message: the
/// session's leading system content, which belongs in the system prompt.
/// Every later system message stays where it is in the conversation (see
/// [`in_band_messages`]), so appending one never rewrites the cached prefix.
pub(crate) fn leading_system_text(messages: &[Message]) -> impl Iterator<Item = &str> {
    messages
        .iter()
        .map_while(|message| match message {
            Message::System(system) => Some(system.text.trim()),
            _ => None,
        })
        .filter(|text| !text.is_empty())
}

/// `messages[start..]` in the order providers accept, without the leading
/// system messages and without empty system messages. No dialect accepts
/// other content between tool calls and their results, so a system message
/// a hook appends inside a tool batch moves to just after the batch.
pub(crate) fn in_band_messages(messages: &[Message], start: usize) -> Vec<&Message> {
    let mut ordered = Vec::with_capacity(messages.len());
    let mut deferred = Vec::new();
    let mut in_batch = false;
    let in_band = messages
        .iter()
        .enumerate()
        .skip_while(|(_, message)| matches!(message, Message::System(_)));
    for (index, message) in in_band {
        let queue = match message {
            Message::System(system) if system.text.trim().is_empty() => continue,
            Message::System(_) if in_batch => &mut deferred,
            Message::System(_) | Message::Tool(_) => &mut ordered,
            Message::User(_) | Message::Assistant(_) => {
                ordered.append(&mut deferred);
                in_batch = matches!(message, Message::Assistant(assistant)
                    if assistant.parts.iter().any(|part| matches!(part, AssistantPart::ToolCall(_))));
                &mut ordered
            }
        };
        if index >= start {
            queue.push(message);
        }
    }
    ordered.extend(deferred);
    ordered
}

pub(crate) fn assistant_text(message: &AssistantMessage) -> String {
    message
        .parts
        .iter()
        .filter_map(|part| match part {
            AssistantPart::Text { text } if !text.is_empty() => Some(text.as_str()),
            AssistantPart::Text { .. }
            | AssistantPart::Thinking(_)
            | AssistantPart::ToolCall(_) => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn has_user_media(message: &UserMessage) -> bool {
    message
        .parts
        .iter()
        .any(|part| !matches!(part, UserPart::Text { .. }))
}

pub(crate) fn user_text(message: &UserMessage) -> String {
    message
        .parts
        .iter()
        .filter_map(|part| match part {
            UserPart::Text { text } if !text.is_empty() => Some(text.as_str()),
            UserPart::Text { .. } | UserPart::Image { .. } | UserPart::Document { .. } => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn tool_name_for_provider(
    name: &ToolName,
    tool_specs: &[ToolSpec],
    provider_kind: ProviderKind,
) -> String {
    tool_specs
        .iter()
        .find(|spec| spec.name == *name)
        .and_then(|spec| spec.provider_aliases.get(&provider_kind))
        .map(|alias| alias.0.clone())
        .unwrap_or_else(|| name.0.clone())
}

pub(crate) fn canonical_tool_name(
    provided_name: &str,
    tool_specs: &[ToolSpec],
    provider_kind: ProviderKind,
) -> ToolName {
    if let Some(spec) = tool_specs.iter().find(|spec| {
        spec.provider_aliases
            .get(&provider_kind)
            .is_some_and(|alias| alias.0 == provided_name)
    }) {
        return spec.name.clone();
    }

    tool_specs
        .iter()
        .find(|spec| spec.name.0 == provided_name)
        .map(|spec| spec.name.clone())
        .unwrap_or_else(|| ToolName::from(provided_name.to_owned()))
}

pub(crate) fn normalized_tool_call_id(call_id: &ToolCallId) -> String {
    bounded_provider_id_with_prefix("", &call_id.0, PROVIDER_ID_MAX_LEN, "tool")
}

pub(crate) fn bounded_provider_id(value: &str, max_len: usize, empty_prefix: &str) -> String {
    bounded_provider_id_with_prefix("", value, max_len, empty_prefix)
}

pub(crate) fn bounded_provider_id_with_prefix(
    prefix: &str,
    value: &str,
    max_len: usize,
    empty_prefix: &str,
) -> String {
    let sanitized = sanitize_provider_id(value);
    let base = if sanitized.is_empty() {
        format!("{empty_prefix}_{}", short_hash(value))
    } else {
        sanitized
    };
    // `base` is ASCII for any non-empty `value`, because
    // `sanitize_provider_id` maps every non alphanumeric/-/_ rune to `_`.
    // It may contain multi-byte runes only when `value` is empty and
    // `empty_prefix` is not ASCII. Truncation below uses a
    // `floor_char_boundary`-style clamp so the byte slices are
    // char-boundary-safe for any UTF-8 input. The `debug_assert!` on the
    // suffix (always hex / ASCII) remains as a defense-in-depth sentinel,
    // not as the source of release-mode panic safety.
    if prefix.len() + base.len() <= max_len {
        return format!("{prefix}{base}");
    }

    let available = max_len.saturating_sub(prefix.len());
    if available == 0 {
        return short_hash(value).chars().take(max_len).collect();
    }

    let suffix = short_hash(value);
    debug_assert!(suffix.is_ascii(), "provider id suffix must be ASCII");
    if suffix.len() >= available {
        return format!(
            "{prefix}{}",
            &suffix[..floor_char_boundary(&suffix, available)]
        );
    }

    let head_len = available - suffix.len() - 1;
    let head_end = floor_char_boundary(&base, head_len);
    format!("{prefix}{}_{}", &base[..head_end], suffix)
}

pub(crate) fn data_url(media_type: &str, data: &[u8]) -> String {
    let encoded = base64::engine::general_purpose::STANDARD.encode(data);
    format!("data:{media_type};base64,{encoded}")
}

pub(crate) fn document_filename(media_type: &str) -> String {
    match media_type {
        "application/pdf" => "upload.pdf".to_owned(),
        "text/plain" => "upload.txt".to_owned(),
        _ => "upload.bin".to_owned(),
    }
}

pub(crate) fn compacted_context_item(text: String) -> Value {
    json!({
        "type": COMPACTED_CONTEXT_TYPE,
        "text": text,
    })
}

pub(crate) fn render_compacted_prefix(items: &[Value]) -> Option<String> {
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

pub(crate) fn render_compaction_messages(messages: &[Message]) -> String {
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

fn short_hash(value: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(value.as_bytes());
    let digest = hasher.finalize();
    let mut encoded = hex::encode(digest);
    encoded.truncate(8);
    encoded
}

fn sanitize_provider_id(value: &str) -> String {
    value
        .chars()
        .map(|ch| {
            if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
                ch
            } else {
                '_'
            }
        })
        .collect()
}

/// Walks back from `idx` to the nearest UTF-8 char boundary at or before it.
fn floor_char_boundary(s: &str, idx: usize) -> usize {
    let mut boundary = idx.min(s.len());
    while boundary > 0 && !s.is_char_boundary(boundary) {
        boundary -= 1;
    }
    boundary
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn short_ascii_value_with_prefix_fits_unchanged() {
        let value = "hello_world";
        let result = bounded_provider_id_with_prefix("pre_", value, 64, "tool");
        assert!(result.starts_with("pre_hello_world"));
        assert_eq!(result.len(), "pre_hello_world".len());
    }

    #[test]
    fn long_ascii_value_truncated_to_exact_max_len() {
        let max_len = 16;
        let value = "a".repeat(64);
        let result = bounded_provider_id_with_prefix("", &value, max_len, "tool");
        assert_eq!(
            result.len(),
            max_len,
            "result should be exactly {max_len} bytes"
        );
        let expected_head_len = max_len - short_hash(&value).len() - "_".len();
        let expected = format!("{}_{}", "a".repeat(expected_head_len), short_hash(&value));
        assert_eq!(result, expected);
    }

    #[test]
    fn empty_ascii_value_is_truncated_to_max_len() {
        let value = "";
        let max_len = 10;
        let result = bounded_provider_id_with_prefix("", value, max_len, "tool");
        // base "tool_<hash>" is longer than max_len, so it is truncated to
        // {head "t"}_{suffix}, giving exactly max_len bytes.
        assert!(result.starts_with("t_"));
        assert_eq!(result.len(), max_len);
    }

    #[test]
    fn prefix_longer_than_max_len_returns_truncated_hash() {
        let value = "ignored";
        let result = bounded_provider_id_with_prefix("verylongprefix", value, 4, "tool");
        assert_eq!(result.len(), 4);
        // Should be the first 4 chars of the hex hash, all ASCII hex digits.
        assert!(result.chars().all(|c| c.is_ascii_hexdigit()));
    }

    #[test]
    fn sanitize_provider_id_strips_non_ascii_to_underscores() {
        let input = "héllo-世界_";
        let out = sanitize_provider_id(input);
        assert!(out.is_ascii());
        assert_eq!(out, "h_llo-___");
    }

    #[test]
    fn non_ascii_empty_prefix_suffix_path_is_safe() {
        // `empty_prefix` is not sanitized, so empty `value` causes `base` to
        // contain a multi-byte rune. With a small `max_len` we hit the suffix
        // branch and must never slice on a char boundary.
        let empty_prefix = "é";
        let value = "";
        let max_len = 2;
        let result = bounded_provider_id_with_prefix("", value, max_len, empty_prefix);
        assert!(
            std::str::from_utf8(result.as_bytes()).is_ok(),
            "result must be valid UTF-8"
        );
        assert!(result.len() <= max_len, "{} <= {}", result.len(), max_len);
    }

    #[test]
    fn non_ascii_empty_prefix_head_path_is_safe() {
        // Same non-ASCII `empty_prefix`, but with a max_len large enough to
        // reach the {head}_{suffix} branch. The head slice must clamp to a
        // char boundary (the 2-byte "é" would be split otherwise).
        let empty_prefix = "é";
        let value = "";
        let max_len = 10;
        let result = bounded_provider_id_with_prefix("", value, max_len, empty_prefix);
        assert!(result.is_char_boundary(0));
        assert!(result.is_char_boundary(result.len()));
        assert!(result.len() <= max_len);
    }

    #[test]
    fn suffix_truncation_path_is_char_boundary_safe() {
        // Force the suffix branch by making the combined prefix+base exceed
        // max_len while `available` is at most 8 (suffix length).
        let value = "123456789";
        let max_len = 12;
        let prefix = "pre_";
        let result = bounded_provider_id_with_prefix(prefix, value, max_len, "tool");
        assert_eq!(result.len(), max_len);
        assert!(result.is_char_boundary(0));
        assert!(result.is_char_boundary(result.len()));
    }
}
