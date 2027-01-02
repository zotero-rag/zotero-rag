//! A module for interacting with Anthropic's API.

use http::HeaderMap;
use serde::{Deserialize, Serialize};

use super::base::{ChatHistoryItem, ChatRequest};
use super::errors::LLMError;
use crate::clients::anthropic::AnthropicClient;
use crate::constants::DEFAULT_ANTHROPIC_REASONING_BUDGET;
use crate::http_client::HttpClient;
use crate::llm::base::{
    AgenticClient, ApiFlavor, ChatHistoryContent, FrameHash, MessageRole, ModelRef, ProviderTurn,
    RawProviderResponse, ReasoningConfig, ReasoningEffort, ToolCallRequest, ToolCallResponse,
    sanitize_anthropic_tool_id, send_generation_request,
};
use crate::llm::tools::{ANTHROPIC_SCHEMA_KEY, SerializedTool};
use crate::pricing::ModelUsage;
use crate::providers::ProviderId;

/// An Anthropic-specific chat history object. This is pretty much the same as `ChatHistoryItem`,
/// except that `content` is now Anthropic-specific.
#[derive(Clone, Serialize)]
pub(crate) struct AnthropicChatHistoryItem {
    /// Either "user" or "assistant".
    pub role: MessageRole,
    /// The contents of this item.
    pub content: Vec<AnthropicResponseContent>,
}

impl From<ChatHistoryItem> for Vec<AnthropicChatHistoryItem> {
    fn from(value: ChatHistoryItem) -> Self {
        vec![value.into()]
    }
}

impl From<ChatHistoryItem> for AnthropicChatHistoryItem {
    fn from(value: ChatHistoryItem) -> Self {
        let role = value.role;
        Self {
            content: value
                .content
                .into_iter()
                .filter_map(|ct| match ct {
                    ChatHistoryContent::Text(s) => Some(AnthropicResponseContent::Text(
                        AnthropicTextResponseContent {
                            r#type: "text".into(),
                            text: s,
                        },
                    )),
                    ChatHistoryContent::Reasoning(s) => (!s.is_empty()).then_some(
                        AnthropicResponseContent::Text(AnthropicTextResponseContent {
                            r#type: "text".into(),
                            text: s,
                        }),
                    ),
                    ChatHistoryContent::ToolCallRequest(req) => {
                        Some(AnthropicResponseContent::ToolCall(req.into()))
                    }
                    ChatHistoryContent::ToolCallResponse(res) => {
                        Some(AnthropicResponseContent::ToolResult(res.into()))
                    }
                })
                .collect(),
            role,
        }
    }
}

impl From<&ChatHistoryItem> for AnthropicChatHistoryItem {
    fn from(value: &ChatHistoryItem) -> Self {
        value.clone().into()
    }
}

#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicThinkingConfig {
    /// Manual extended thinking with a fixed token budget (older models).
    Enabled {
        /// "summarized" or "omitted"
        display: &'static str,
        /// Token budget for thinking
        budget_tokens: u32,
    },
    /// Adaptive thinking: the model decides when and how deeply to think. This is the only
    /// thinking mode supported by Claude Opus 4.6+ and Claude 5 models; depth is steered via
    /// `output_config.effort` instead of a token budget.
    Adaptive {
        /// "summarized" or "omitted"
        display: &'static str,
    },
    /// Disabled thinking
    Disabled,
    /// The lowest thinking setting on models that reject `Disabled` (Claude Sonnet 5.5): no
    /// thinking before responding, but progress updates between tool calls come back as signed
    /// thinking blocks. Accepts no other fields.
    BetweenTools,
}

/// Output-level request configuration, currently only the reasoning effort.
#[derive(Serialize)]
pub(crate) struct AnthropicOutputConfig {
    /// Effort level ("low", "medium", "high", "xhigh", "max") used to steer adaptive thinking.
    effort: String,
}

/// Parse a Claude model name into its family and version.
///
/// The version can follow the family ("claude-opus-4-5") or precede it ("claude-3-7-sonnet"); a
/// date suffix ("claude-opus-4-5-20251001") is ignored, and a bare major version
/// ("claude-opus-4") has minor version 0.
///
/// # Arguments
///
/// * `model` - The model name (e.g., "claude-opus-4-8")
///
/// # Returns
///
/// The family ("opus", "sonnet", "haiku", or "fable") and the `(major, minor)` version, or `None`
/// if the name has no recognized family or version.
fn parse_model_name(model: &str) -> Option<(&'static str, (u32, u32))> {
    const FAMILIES: [&str; 4] = ["opus", "sonnet", "haiku", "fable"];

    let lower = model.to_lowercase();
    let tokens: Vec<&str> = lower.split('-').collect();
    let (i, family) = tokens
        .iter()
        .enumerate()
        .find_map(|(i, t)| FAMILIES.into_iter().find(|f| f == t).map(|f| (i, f)))?;

    let parse_version_part = |idx: usize| {
        let token = *tokens.get(idx)?;
        // Ignore 8-digit YYYYMMDD date suffixes (e.g. "claude-sonnet-4-20250514").
        if token.len() == 8 {
            return None;
        }
        token.parse::<u32>().ok()
    };
    let version = |a: usize, b: usize| Some((parse_version_part(a)?, parse_version_part(b)?));
    let version = i
        .checked_sub(2)
        .and_then(|j| version(j, j + 1))
        .or_else(|| version(i + 1, i + 2))
        .or_else(|| parse_version_part(i + 1).map(|m| (m, 0)))?;

    Some((family, version))
}

/// Whether the given Claude model supports adaptive thinking (`thinking.type: "adaptive"`)
/// rather than manual extended thinking (`thinking.type: "enabled"`).
///
/// Adaptive thinking is enabled for versions above the per-family threshold (Opus and
/// Sonnet 4.6+, and all 5.x+ models); the thresholds should not need updating as
/// new models are released. Unrecognized model names are assumed to support adaptive thinking.
///
/// # Arguments
///
/// * `model` - The model name (e.g., "claude-opus-4-8")
///
/// # Returns
///
/// `true` if the model supports adaptive thinking.
fn supports_adaptive_thinking(model: &str) -> bool {
    parse_model_name(model).is_none_or(|(_, version)| version >= (4, 6))
}

/// Whether the given Claude model turns thinking off with `thinking.type: "between_tools"`.
/// Claude Sonnet 5.5 rejects `"disabled"` and accepts `"between_tools"`, which no other model
/// accepts.
///
/// # Arguments
///
/// * `model` - The model name (e.g., "claude-sonnet-5-5")
///
/// # Returns
///
/// `true` if requests with reasoning off must send `"between_tools"` to this model.
fn disables_thinking_with_between_tools(model: &str) -> bool {
    parse_model_name(model) == Some(("sonnet", (5, 5)))
}

/// Whether thinking is always on for the given Claude model, so that it rejects both
/// `thinking.type: "disabled"` and `"between_tools"`. This holds for Claude Opus 5.5 and Sonnet
/// 5.6, for later models in those families, and for every Fable and Mythos model.
///
/// # Arguments
///
/// * `model` - The model name (e.g., "claude-opus-5-5")
///
/// # Returns
///
/// `true` if the model cannot turn thinking off.
fn thinking_always_on(model: &str) -> bool {
    model
        .to_lowercase()
        .split('-')
        .any(|t| matches!(t, "fable" | "mythos"))
        || match parse_model_name(model) {
            Some(("opus", version)) => version >= (5, 5),
            Some(("sonnet", version)) => version >= (5, 6),
            _ => false,
        }
}

/// Build the thinking and output configuration for a request. Adaptive-thinking models use
/// `output_config.effort` to steer thinking; older models use a fixed `budget_tokens`.
///
/// # Arguments
///
/// * `model` - The model the request will be sent to
/// * `reasoning` - The reasoning configuration, if thinking is enabled
///
/// # Returns
///
/// The `(thinking, output_config)` pair for the request. Without `reasoning`, `thinking` turns
/// thinking off in the form the model accepts and `output_config` is `None`; models that cannot
/// turn thinking off instead get no `thinking` and `low` effort.
pub(crate) fn make_thinking_config(
    model: &str,
    reasoning: Option<&ReasoningConfig>,
) -> (
    Option<AnthropicThinkingConfig>,
    Option<AnthropicOutputConfig>,
) {
    let reasoning = reasoning.filter(|r| match r.effort.as_deref() {
        Some(effort) => effort != "none",
        None => r.max_tokens != Some(0),
    });
    let Some(mut reasoning) = reasoning.cloned() else {
        if thinking_always_on(model) {
            let effort = ReasoningEffort::Low.to_string();
            return (None, Some(AnthropicOutputConfig { effort }));
        }
        let thinking = if disables_thinking_with_between_tools(model) {
            AnthropicThinkingConfig::BetweenTools
        } else {
            AnthropicThinkingConfig::Disabled
        };
        return (Some(thinking), None);
    };

    reasoning.normalize();
    // Handle invalid values
    match reasoning.effort.as_deref() {
        Some("minimal") => reasoning.effort = Some(ReasoningEffort::Low.to_string()),
        // Claude 4.6 and Mythos Preview models support `max` but not `xhigh`.
        Some("xhigh")
            if parse_model_name(model).is_some_and(|(_, v)| v == (4, 6))
                || model.to_ascii_lowercase().contains("mythos-preview") =>
        {
            reasoning.effort = Some(ReasoningEffort::High.to_string());
        }
        _ => {}
    }

    if supports_adaptive_thinking(model) {
        let output_config = reasoning
            .effort
            .clone()
            .map(|effort| AnthropicOutputConfig { effort });
        (
            Some(AnthropicThinkingConfig::Adaptive {
                display: "summarized",
            }),
            output_config,
        )
    } else {
        (
            Some(AnthropicThinkingConfig::Enabled {
                display: "summarized",
                budget_tokens: reasoning
                    .max_tokens
                    .unwrap_or(DEFAULT_ANTHROPIC_REASONING_BUDGET),
            }),
            None,
        )
    }
}

/// Prompt caching configuration. Sent at the top level of a request, this enables automatic
/// caching: the API places the cache breakpoint on the last cacheable block, so each turn of a
/// conversation reads the prefix cached by the previous one.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicCacheControl {
    /// A cache entry with the default 5-minute TTL.
    Ephemeral,
}

/// How the model may use the tools in a request.
#[derive(Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum AnthropicToolChoice {
    /// The model may not call any tools. Unlike omitting `tools`, this keeps earlier thinking
    /// blocks valid and preserves the tools and system prompt cache (cached messages are still
    /// rewritten).
    None,
}

/// Represents a request to the Anthropic API
#[derive(Serialize)]
pub(crate) struct AnthropicRequest<'a> {
    /// The model to use for the request (e.g., "claude-4-5-sonnet")
    pub(crate) model: &'a str,
    /// The maximum number of tokens that can be generated in the response
    pub(crate) max_tokens: u32,
    /// The conversation history and current message
    pub(crate) messages: &'a [AnthropicChatHistoryItem],
    /// Instructions that guide the model for the entire request
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) system: Option<&'a str>,
    /// Thinking/reasoning configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) thinking: Option<AnthropicThinkingConfig>,
    /// Output configuration (reasoning effort) for adaptive-thinking models
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) output_config: Option<AnthropicOutputConfig>,
    /// The tools passed in
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tools: Option<&'a [SerializedTool<'a>]>,
    /// Restricts tool use; `None` lets the model decide
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_choice: Option<AnthropicToolChoice>,
    /// Automatic prompt caching configuration
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) cache_control: Option<AnthropicCacheControl>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicOutputTokensDetails {
    /// Number of output tokens the model generated as internal reasoning, including the
    /// thinking-block delimiter token
    pub(crate) thinking_tokens: u32,
}

/// Token usage statistics returned by the Anthropic API
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicUsageStats {
    /// Number of tokens in the input prompt
    pub(crate) input_tokens: u32,
    /// Number of input tokens used to create the cache entry
    #[serde(default)]
    pub(crate) cache_creation_input_tokens: u32,
    /// Number of input tokens read from the cache
    #[serde(default)]
    pub(crate) cache_read_input_tokens: u32,
    /// Number of tokens in the generated response
    pub(crate) output_tokens: u32,
    /// Breakdown of output tokens by category
    pub(crate) output_tokens_details: Option<AnthropicOutputTokensDetails>,
}

impl From<AnthropicUsageStats> for ModelUsage {
    fn from(val: AnthropicUsageStats) -> Self {
        ModelUsage {
            input_tokens: val.input_tokens
                + val.cache_creation_input_tokens
                + val.cache_read_input_tokens,
            input_cache_written: val.cache_creation_input_tokens,
            input_cache_read: val.cache_read_input_tokens,
            output_tokens: val.output_tokens,
            reasoning_tokens: val.output_tokens_details.map_or(0, |d| d.thinking_tokens),
        }
    }
}

/// The result of a tool call. This is the Anthropic-specific result format.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicToolUseResult {
    /// The content type. This should always be "tool_result".
    r#type: String,
    /// The ID of the tool call request that this is a result for.
    tool_use_id: String,
    /// The result from the tool call, or the error message if it failed.
    content: String,
    /// Whether the tool call failed. Omitted when `false`.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    is_error: bool,
}

impl From<ToolCallResponse> for AnthropicToolUseResult {
    fn from(value: ToolCallResponse) -> Self {
        let is_error = value.result.is_err();
        let content = value.content_text();

        Self {
            r#type: "tool_result".into(),
            tool_use_id: sanitize_anthropic_tool_id(&value.id),
            content,
            is_error,
        }
    }
}

/// A thinking block returned by models with extended thinking enabled.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicThinkingResponseContent {
    /// The content type. Always "thinking".
    pub(crate) r#type: String,
    /// The thinking content from the model.
    pub(crate) thinking: String,
    /// Opaque signature that Anthropic requires unchanged on continuation. Omitted by
    /// Anthropic-compatible endpoints such as Ollama that do not sign thinking blocks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) signature: Option<String>,
}

/// A redacted thinking block returned by models with extended thinking enabled.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicRedactedThinkingResponseContent {
    /// The content type. Always "redacted_thinking".
    pub(crate) r#type: String,
    /// Opaque redacted thinking data that must be returned unchanged with a tool-use continuation.
    pub(crate) data: String,
}

/// A part of an Anthropic API response denoting some text from the model.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicTextResponseContent {
    /// The content type. Always "text".
    pub(crate) r#type: String,
    /// The text content from the model's response
    pub(crate) text: String,
}

/// A part of an Anthropic API response denoting a tool call (Anthropic uses the term "tool use" or
/// "function call"). This is *not* the struct containing the *result* of that tool: that is
/// `AnthropicToolUseResult`. Note that this struct is also used as part of
/// `AnthropicChatHistoryItem`, as one of the possible content types.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicToolUseResponseContent {
    /// Tool use ID
    pub(crate) id: String,
    /// The content type. Always "tool_use".
    pub(crate) r#type: String,
    /// The tool being called
    pub(crate) name: String,
    /// The input to the tool. Note that all we can guarantee is that the keys are strings
    pub(crate) input: serde_json::Map<String, serde_json::Value>,
}

impl From<ToolCallRequest> for AnthropicToolUseResponseContent {
    fn from(value: ToolCallRequest) -> Self {
        Self {
            id: sanitize_anthropic_tool_id(&value.id),
            r#type: "tool_use".into(),
            name: value.tool_name,
            input: serde_json::Value::as_object(&value.args)
                .cloned()
                .unwrap_or_default(),
        }
    }
}

/// Content block in an Anthropic API response. This is also used in the request as the chat
/// history.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum AnthropicResponseContent {
    /// A plain-text content, which is used in requests and the user parts of chat history.
    PlainText(String),
    /// A text part of a response
    Text(AnthropicTextResponseContent),
    ToolCall(AnthropicToolUseResponseContent),
    /// Only used in the chat history; this can never be in the response from the API.
    ToolResult(AnthropicToolUseResult),
    /// A thinking block from models with extended thinking enabled.
    Thinking(AnthropicThinkingResponseContent),
    /// A redacted thinking block from models with extended thinking enabled.
    RedactedThinking(AnthropicRedactedThinkingResponseContent),
    /// Any verbatim content block replayed from a captured response or unrecognized by the typed
    /// variants above (for example, `server_tool_use` or `compaction`).
    Raw(serde_json::Value),
}

impl From<String> for AnthropicResponseContent {
    fn from(value: String) -> Self {
        Self::Text(AnthropicTextResponseContent {
            r#type: "text".into(),
            text: value,
        })
    }
}

/// Response from the Anthropic API
#[derive(Clone, Debug, Serialize, Deserialize)]
pub(crate) struct AnthropicResponse {
    /// Unique identifier for the response
    pub(crate) id: String,
    /// The model that generated the response
    pub(crate) model: String,
    /// The role of the message (usually "assistant")
    pub(crate) role: MessageRole,
    /// Why the model stopped generating (e.g., "end_turn")
    pub(crate) stop_reason: String,
    /// The stop sequence that caused generation to end, if any
    pub(crate) stop_sequence: Option<String>,
    /// Token usage statistics
    pub(crate) usage: AnthropicUsageStats,
    /// The type of the response (usually "message")
    pub(crate) r#type: String,
    /// The content blocks in the response
    pub(crate) content: Vec<AnthropicResponseContent>,
}

/// Convert Anthropic response content into provider-agnostic `ChatHistoryContent` items.
///
/// Tool results should never appear in Anthropic API responses; if encountered, they are ignored
/// with a warning.
pub(crate) fn map_response_to_chat_contents(
    contents: &[AnthropicResponseContent],
) -> Vec<ChatHistoryContent> {
    let mut out = Vec::new();
    for c in contents {
        match c {
            AnthropicResponseContent::PlainText(s) => out.push(ChatHistoryContent::Text(s.clone())),
            AnthropicResponseContent::Text(t) => out.push(ChatHistoryContent::Text(t.text.clone())),
            AnthropicResponseContent::ToolCall(tc) => {
                out.push(ChatHistoryContent::ToolCallRequest(ToolCallRequest {
                    id: tc.id.clone(),
                    tool_name: tc.name.clone(),
                    args: serde_json::Value::from(tc.input.clone()),
                }));
            }
            AnthropicResponseContent::ToolResult(_) => {
                log::warn!(
                    "Got a tool result from the API response. This is not expected, and will be ignored."
                );
            }
            AnthropicResponseContent::Thinking(t) => {
                if !t.thinking.is_empty() {
                    out.push(ChatHistoryContent::Reasoning(t.thinking.clone()));
                }
            }
            AnthropicResponseContent::RedactedThinking(_) | AnthropicResponseContent::Raw(_) => {}
        }
    }
    out
}

/// Project a raw Anthropic Messages API response body into an assistant history item.
///
/// Replays every block in `response["content"]` verbatim so opaque fields (thinking signatures,
/// redacted thinking data, citations, and future server-tool blocks) survive untouched. When
/// `strip_thinking` is `true`, `thinking` and `redacted_thinking` blocks are omitted.
pub(crate) fn project_anthropic_response(
    response: &serde_json::Value,
    strip_thinking: bool,
) -> Option<AnthropicChatHistoryItem> {
    let blocks = response.get("content")?.as_array()?;
    let content: Vec<AnthropicResponseContent> = blocks
        .iter()
        .filter(|block| {
            !strip_thinking
                || !matches!(
                    block.get("type").and_then(serde_json::Value::as_str),
                    Some("thinking" | "redacted_thinking")
                )
        })
        .cloned()
        .map(AnthropicResponseContent::Raw)
        .collect();

    (!content.is_empty()).then_some(AnthropicChatHistoryItem {
        role: MessageRole::Assistant,
        content,
    })
}

impl<T: HttpClient> AgenticClient for AnthropicClient<T> {
    type HistoryItem = AnthropicChatHistoryItem;
    const SCHEMA_KEY: &'static str = ANTHROPIC_SCHEMA_KEY;
    const API_FLAVOR: ApiFlavor = ApiFlavor::AnthropicMessages;

    fn project_history_item(
        &self,
        item: &ChatHistoryItem,
        current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        if item.role == MessageRole::Assistant
            && let Some(native) = &item.native
            && native.origin.provider == ProviderId::Anthropic
            && native.origin.api == Self::API_FLAVOR
        {
            let strip_thinking = native.frame != *current_frame;
            return project_anthropic_response(&native.response, strip_thinking)
                .into_iter()
                .collect();
        }

        let mapped = AnthropicChatHistoryItem::from(item);
        if mapped.content.is_empty() {
            Vec::new()
        } else {
            vec![mapped]
        }
    }

    fn build_initial_history(
        &self,
        request: &ChatRequest<'_>,
        current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        let mut messages: Vec<AnthropicChatHistoryItem> = request
            .chat_history
            .iter()
            .flat_map(|item| self.project_history_item(item, current_frame))
            .collect();

        messages.push(AnthropicChatHistoryItem {
            role: MessageRole::User,
            content: vec![request.message.clone().into()],
        });

        messages
    }

    async fn send_once(
        &self,
        history: &[Self::HistoryItem],
        system_prompt: Option<&str>,
        tools: Option<&[SerializedTool<'_>]>,
        allow_tool_calls: bool,
        reasoning: Option<&ReasoningConfig>,
        max_tokens: Option<u32>,
    ) -> Result<ProviderTurn, LLMError> {
        let config = &self.config;
        let (thinking, output_config) = make_thinking_config(&config.model, reasoning);
        let request = AnthropicRequest {
            model: &config.model,
            max_tokens: max_tokens.unwrap_or(config.max_tokens),
            messages: history,
            system: system_prompt,
            thinking,
            output_config,
            tools,
            tool_choice: (tools.is_some() && !allow_tool_calls)
                .then_some(AnthropicToolChoice::None),
            // Only a tool loop or an ongoing conversation sends this prefix again; caching a
            // one-shot request (e.g., summarization) would bill a cache write that is never read.
            // NOTE: Maintainers should keep this condition in sync with `OpenRouterClient::send_once`.
            cache_control: (tools.is_some() || history.len() > 1)
                .then_some(AnthropicCacheControl::Ephemeral),
        };

        let mut headers = HeaderMap::new();
        headers.insert("x-api-key", config.api_key.parse()?);
        headers.insert("anthropic-version", "2023-06-01".parse()?);
        headers.insert("content-type", "application/json".parse()?);

        let (response, raw_response): (AnthropicResponse, _) = send_generation_request(
            &self.client,
            &request,
            &headers,
            "https://api.anthropic.com/v1/messages",
            config.max_retries,
        )
        .await?;

        Ok(ProviderTurn {
            raw: Some(RawProviderResponse {
                origin: ModelRef::from_turn(
                    ProviderId::Anthropic,
                    Self::API_FLAVOR,
                    &config.model,
                    response.model,
                ),
                body: raw_response,
            }),
            contents: map_response_to_chat_contents(&response.content),
            usage: vec![response.usage.into()],
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use dotenv::dotenv;
    use zqa_macros::{test_eq, test_ok};

    use super::{
        AnthropicClient, AnthropicRedactedThinkingResponseContent, AnthropicResponse,
        AnthropicResponseContent, AnthropicThinkingResponseContent,
        AnthropicToolUseResponseContent, AnthropicUsageStats, make_thinking_config,
        parse_model_name, supports_adaptive_thinking,
    };
    use crate::config::AnthropicConfig;
    use crate::constants::{DEFAULT_ANTHROPIC_MODEL, DEFAULT_MAX_RETRIES};
    use crate::events::AgentEvent;
    use crate::http_client::{RecordingSequentialMockHttpClient, ReqwestClient};
    use crate::llm::anthropic::{AnthropicOutputTokensDetails, AnthropicTextResponseContent};
    use crate::llm::base::{
        AgenticClient, ChatHistoryContent, ChatHistoryItem, ChatRequest, ContentType, MessageRole,
        ReasoningConfig, ToolCallResponse,
    };
    use crate::llm::tools::test_utils::MockTool;

    fn mock_response(
        id: &str,
        stop_reason: &str,
        input_tokens: u32,
        output_tokens: u32,
        content: Vec<AnthropicResponseContent>,
    ) -> AnthropicResponse {
        AnthropicResponse {
            id: id.into(),
            model: DEFAULT_ANTHROPIC_MODEL.into(),
            role: MessageRole::Assistant,
            stop_reason: stop_reason.into(),
            stop_sequence: None,
            usage: AnthropicUsageStats {
                input_tokens,
                output_tokens,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens_details: Some(AnthropicOutputTokensDetails { thinking_tokens: 0 }),
            },
            r#type: "message".into(),
            content,
        }
    }

    fn assert_thinking_config(request: &serde_json::Value) {
        test_eq!(request["thinking"]["type"].as_str(), Some("adaptive"));
        assert!(request["thinking"].get("budget_tokens").is_none());
    }

    #[test]
    fn test_supports_adaptive_thinking() {
        for model in [
            "claude-opus-4-6",
            "claude-opus-4-7",
            "claude-opus-4-8",
            "claude-sonnet-4-6",
            "claude-opus-5",
            "claude-sonnet-5",
            // Future and dated models work without changes to this function.
            "claude-opus-4-9-20260101",
            "claude-5-7-opus",
            "claude-haiku-5",
            "Claude-Opus-6",
            // Unrecognized names are assumed to support adaptive thinking.
            "claude-mythos-preview",
        ] {
            assert!(supports_adaptive_thinking(model), "{model}");
        }
        for model in [
            "claude-opus-4-5",
            "claude-sonnet-4-5",
            "claude-opus-4-1",
            "claude-opus-4",
            "claude-sonnet-4",
            "claude-sonnet-4-20250514",
            "claude-opus-4-20250514",
            "claude-haiku-4-5",
            "claude-3-7-sonnet",
        ] {
            assert!(!supports_adaptive_thinking(model), "{model}");
        }
        test_eq!(
            parse_model_name("claude-sonnet-4-20250514"),
            Some(("sonnet", (4, 0)))
        );
        test_eq!(
            parse_model_name("claude-opus-5-20260724"),
            Some(("opus", (5, 0)))
        );
    }

    #[test]
    fn test_thinking_config_extended_only_model_uses_budget() {
        let reasoning = ReasoningConfig {
            max_tokens: Some(1024),
            effort: Some("high".into()),
            summary: None,
        };
        let (thinking, output_config) = make_thinking_config("claude-opus-4-5", Some(&reasoning));
        let thinking = serde_json::to_value(thinking).unwrap();
        test_eq!(thinking["type"].as_str(), Some("enabled"));
        test_eq!(thinking["budget_tokens"].as_u64(), Some(1024));
        test_eq!(thinking["display"].as_str(), Some("summarized"));
        assert!(output_config.is_none());
    }

    #[test]
    fn test_thinking_config_adaptive_model_uses_effort() {
        let reasoning = ReasoningConfig {
            max_tokens: Some(1024),
            effort: Some("low".into()),
            summary: None,
        };
        let (thinking, output_config) = make_thinking_config("claude-opus-4-8", Some(&reasoning));
        let thinking = serde_json::to_value(thinking).unwrap();
        test_eq!(thinking["type"].as_str(), Some("adaptive"));
        assert!(thinking.get("budget_tokens").is_none());
        let output_config = serde_json::to_value(output_config).unwrap();
        test_eq!(output_config["effort"].as_str(), Some("low"));

        // Claude 4.6 and Mythos Preview models do not support `xhigh`, so map it to `high` while
        // preserving `max`.
        for (model, effort, max_tokens, expected) in [
            ("claude-opus-4-6", Some("xhigh"), None, "high"),
            ("claude-sonnet-4-6", Some("xhigh"), None, "high"),
            ("claude-opus-4-6", None, Some(20_000), "high"),
            ("claude-opus-4-6", Some("max"), None, "max"),
            ("claude-mythos-preview", Some("xhigh"), None, "high"),
            ("claude-mythos-preview", Some("max"), None, "max"),
            ("claude-mythos-5-2", Some("xhigh"), None, "xhigh"),
            ("claude-opus-4-7", Some("xhigh"), None, "xhigh"),
        ] {
            let reasoning = ReasoningConfig {
                max_tokens,
                effort: effort.map(str::to_owned),
                summary: None,
            };
            let (_, output_config) = make_thinking_config(model, Some(&reasoning));
            let output_config = serde_json::to_value(output_config).unwrap();
            test_eq!(output_config["effort"].as_str(), Some(expected));
        }
    }

    #[test]
    fn test_thinking_config_extended_only_model_derives_budget_from_effort() {
        let reasoning = ReasoningConfig {
            max_tokens: None,
            effort: Some("low".into()),
            summary: None,
        };
        let (thinking, output_config) = make_thinking_config("claude-opus-4-5", Some(&reasoning));
        let thinking = serde_json::to_value(thinking).unwrap();
        test_eq!(thinking["budget_tokens"].as_u64(), Some(4096));
        assert!(output_config.is_none());
    }

    #[test]
    fn test_thinking_config_adaptive_model_derives_effort_from_budget() {
        let reasoning = ReasoningConfig {
            max_tokens: Some(1024),
            effort: None,
            summary: None,
        };
        let (thinking, output_config) = make_thinking_config("claude-sonnet-5", Some(&reasoning));
        assert!(thinking.is_some());
        let output_config = serde_json::to_value(output_config).unwrap();
        test_eq!(output_config["effort"].as_str(), Some("low"));
    }

    #[test]
    fn test_thinking_config_adaptive_model_without_effort_omits_output_config() {
        let reasoning = ReasoningConfig {
            max_tokens: None,
            effort: None,
            summary: None,
        };
        let (thinking, output_config) = make_thinking_config("claude-sonnet-5", Some(&reasoning));
        assert!(thinking.is_some());
        assert!(output_config.is_none());

        let (thinking, output_config) = make_thinking_config("claude-sonnet-5", None);
        let thinking = serde_json::to_value(thinking).unwrap();
        test_eq!(thinking["type"].as_str(), Some("disabled"));
        assert!(output_config.is_none());

        // Sonnet 5.5 rejects "disabled" and accepts no other field beside "between_tools".
        let (thinking, output_config) = make_thinking_config("claude-sonnet-5-5", None);
        let thinking = serde_json::to_value(thinking).unwrap();
        test_eq!(thinking, serde_json::json!({ "type": "between_tools" }));
        assert!(output_config.is_none());

        // Models that cannot turn thinking off run adaptive thinking at low effort instead.
        for model in [
            "claude-opus-5-5",
            "claude-sonnet-5-6",
            "claude-fable-5-1",
            "claude-mythos-preview",
        ] {
            let (thinking, output_config) = make_thinking_config(model, None);
            assert!(thinking.is_none(), "{model}");
            let output_config = serde_json::to_value(output_config).unwrap();
            test_eq!(output_config["effort"].as_str(), Some("low"));
        }
        for model in ["claude-opus-5", "claude-opus-5-20260724"] {
            let (thinking, _) = make_thinking_config(model, None);
            let thinking = serde_json::to_value(thinking).unwrap();
            test_eq!(thinking["type"].as_str(), Some("disabled"));
        }

        // Explicit `"none"` effort and zero token budgets follow the same disabled path.
        let effort_none = ReasoningConfig {
            max_tokens: None,
            effort: Some("none".into()),
            summary: None,
        };
        let budget_zero = ReasoningConfig {
            max_tokens: Some(0),
            effort: None,
            summary: None,
        };
        for (model, cfg) in [
            ("claude-opus-5", &effort_none),
            ("claude-opus-5", &budget_zero),
            ("claude-haiku-4-5", &budget_zero),
        ] {
            let (thinking, output_config) = make_thinking_config(model, Some(cfg));
            let thinking = serde_json::to_value(thinking).unwrap();
            test_eq!(thinking["type"].as_str(), Some("disabled"));
            assert!(output_config.is_none());
        }
        let (thinking, output_config) =
            make_thinking_config("claude-sonnet-5-5", Some(&effort_none));
        test_eq!(
            serde_json::to_value(thinking).unwrap(),
            serde_json::json!({ "type": "between_tools" })
        );
        assert!(output_config.is_none());
        let (thinking, output_config) =
            make_thinking_config("claude-sonnet-5-6", Some(&effort_none));
        assert!(thinking.is_none());
        let output_config = serde_json::to_value(output_config).unwrap();
        test_eq!(output_config["effort"].as_str(), Some("low"));
    }

    fn content_block<'a>(
        content: &'a [serde_json::Value],
        content_type: &str,
    ) -> &'a serde_json::Value {
        content
            .iter()
            .find(|block| block["type"].as_str() == Some(content_type))
            .unwrap()
    }

    fn assert_thinking_continuation(request: &serde_json::Value) {
        assert_thinking_config(request);
        let messages = request["messages"].as_array().unwrap();
        let assistant_content = messages
            .iter()
            .find(|message| message["role"].as_str() == Some("assistant"))
            .unwrap()["content"]
            .as_array()
            .unwrap();
        let thinking = content_block(assistant_content, "thinking");
        assert_eq!(
            thinking["thinking"].as_str(),
            Some("I need the tool result.")
        );
        assert_eq!(thinking["signature"].as_str(), Some("thinking-signature"));
        assert_eq!(
            content_block(assistant_content, "redacted_thinking")["data"].as_str(),
            Some("redacted-thinking-data")
        );

        let tool_result = messages
            .iter()
            .filter_map(|message| message["content"].as_array())
            .flat_map(|content| content.iter())
            .find(|block| block["type"].as_str() == Some("tool_result"))
            .unwrap();
        assert_eq!(tool_result["content"].as_str(), Some("Hello, Alice!"));
    }

    #[tokio::test]
    async fn test_request_works() {
        dotenv().ok();

        let client =
            AnthropicClient::<ReqwestClient>::with_config(crate::config::test_env::anthropic());
        let request = ChatRequest {
            chat_history: Vec::new(),
            max_tokens: Some(1024),
            message: "Hello!".to_owned(),
            system_prompt: None,
            reasoning: None,
            tools: None,
            on_event: None,
            tool_iteration_limit: None,
        };

        let res = client.send_message(&request).await;

        test_ok!(res);
    }

    #[tokio::test]
    async fn test_request_with_mock() {
        // Load environment variables from .env file
        dotenv().ok();

        // Create a proper AnthropicResponse that matches the structure we expect to deserialize
        let mock_response = AnthropicResponse {
            id: "mock-id".to_string(),
            model: DEFAULT_ANTHROPIC_MODEL.to_string(),
            role: MessageRole::Assistant,
            stop_reason: "end_turn".to_string(),
            stop_sequence: None,
            usage: AnthropicUsageStats {
                input_tokens: 9,
                output_tokens: 13,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens_details: Some(AnthropicOutputTokensDetails { thinking_tokens: 0 }),
            },
            r#type: "message".to_string(),
            content: vec![AnthropicResponseContent::Text(
                AnthropicTextResponseContent {
                    r#type: "text".into(),
                    text: "Hi there! How can I help you today?".into(),
                },
            )],
        };

        let mock_http_client = RecordingSequentialMockHttpClient::new([mock_response]);
        let mock_client = AnthropicClient {
            client: mock_http_client.clone(),
            config: crate::config::AnthropicConfig::default(),
        };

        let request = ChatRequest {
            chat_history: Vec::new(),
            max_tokens: Some(1024),
            message: "Hello!".to_owned(),
            system_prompt: None,
            reasoning: None,
            tools: None,
            on_event: None,
            tool_iteration_limit: None,
        };

        let res = mock_client.send_message(&request).await;

        test_ok!(res);

        let res = res.unwrap();
        test_eq!(res.total_usage().input_tokens, 9);
        test_eq!(res.total_usage().output_tokens, 13);

        // A one-shot request is never resent, so it is not cached.
        assert!(
            mock_http_client.requests()[0]
                .get("cache_control")
                .is_none()
        );

        let content = &res.content[0];
        if let ContentType::Text(text) = content {
            test_eq!(text, "Hi there! How can I help you today?");
        } else {
            panic!("Expected Text content type");
        }
    }

    #[tokio::test]
    async fn test_request_with_tool_works() {
        dotenv().ok();

        let client =
            AnthropicClient::<ReqwestClient>::with_config(crate::config::test_env::anthropic());
        let call_count = Arc::new(Mutex::new(0));
        let tool = MockTool {
            call_count: Arc::clone(&call_count),
        };
        let request = ChatRequest {
            chat_history: Vec::new(),
            max_tokens: Some(1024),
            message: "This is a test. Call the `mock_tool`, passing in a `name`, and ensure it returns a greeting".into(),
            system_prompt: None,
            reasoning: None,
            tools: Some(&[Box::new(tool)]),
            on_event: None,
            tool_iteration_limit: None,
        };
        let res = client.send_message(&request).await;

        test_ok!(res);
        assert!(call_count.lock().unwrap().eq(&1_usize));
    }

    #[tokio::test]
    async fn test_callbacks_fire() {
        dotenv().ok();

        let tool_call_response = AnthropicResponse {
            id: "msg-1".into(),
            model: DEFAULT_ANTHROPIC_MODEL.into(),
            role: MessageRole::Assistant,
            stop_reason: "tool_use".into(),
            stop_sequence: None,
            usage: AnthropicUsageStats {
                input_tokens: 10,
                output_tokens: 5,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens_details: Some(AnthropicOutputTokensDetails { thinking_tokens: 0 }),
            },
            r#type: "message".into(),
            content: vec![AnthropicResponseContent::ToolCall(
                AnthropicToolUseResponseContent {
                    id: "tool-1".into(),
                    r#type: "tool_use".into(),
                    name: "mock_tool".into(),
                    input: serde_json::json!({"name": "Alice"})
                        .as_object()
                        .unwrap()
                        .clone(),
                },
            )],
        };
        let text_response = AnthropicResponse {
            id: "msg-2".into(),
            model: DEFAULT_ANTHROPIC_MODEL.into(),
            role: MessageRole::Assistant,
            stop_reason: "end_turn".into(),
            stop_sequence: None,
            usage: AnthropicUsageStats {
                input_tokens: 20,
                output_tokens: 8,
                cache_creation_input_tokens: 0,
                cache_read_input_tokens: 0,
                output_tokens_details: Some(AnthropicOutputTokensDetails { thinking_tokens: 0 }),
            },
            r#type: "message".into(),
            content: vec![AnthropicResponseContent::Text(
                AnthropicTextResponseContent {
                    r#type: "text".into(),
                    text: "Done!".into(),
                },
            )],
        };

        let call_count = Arc::new(Mutex::new(0_usize));
        let tool = MockTool {
            call_count: Arc::clone(&call_count),
        };

        let tool_call_count = Arc::new(Mutex::new(0_usize));
        let tool_call_count_cb = Arc::clone(&tool_call_count);
        let text_segments: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let text_segments_cb = Arc::clone(&text_segments);

        let request = ChatRequest {
            chat_history: Vec::new(),
            max_tokens: Some(1024),
            message: "Test".into(),
            system_prompt: Some("Follow the system instructions.".into()),
            reasoning: None,
            tools: Some(&[Box::new(tool)]),
            on_event: Some(Arc::new(move |event| match event {
                AgentEvent::ToolCall { .. } => *tool_call_count_cb.lock().unwrap() += 1,
                AgentEvent::Text(s) => text_segments_cb.lock().unwrap().push(s.clone()),
                _ => {}
            })),
            tool_iteration_limit: None,
        };

        let http_client =
            RecordingSequentialMockHttpClient::new([tool_call_response, text_response]);
        let mock_client = AnthropicClient {
            client: http_client.clone(),
            config: crate::config::AnthropicConfig::default(),
        };
        let res = mock_client.send_message(&request).await;
        test_ok!(res);

        test_eq!(*tool_call_count.lock().unwrap(), 1_usize);
        let texts = text_segments.lock().unwrap();
        test_eq!(texts.len(), 1);
        test_eq!(texts[0].as_str(), "Done!");
        for request in http_client.requests() {
            test_eq!(request["system"], "Follow the system instructions.");
            test_eq!(request["cache_control"]["type"], "ephemeral");
        }
    }

    #[test]
    fn test_thinking_blocks_round_trip() {
        let expected = serde_json::json!([
            {
                "type": "thinking",
                "thinking": "I need the tool result.",
                "signature": "thinking-signature"
            },
            {
                "type": "thinking",
                "thinking": "Unsigned Ollama thinking block."
            },
            {
                "type": "redacted_thinking",
                "data": "redacted-thinking-data"
            }
        ]);
        let content: Vec<AnthropicResponseContent> =
            serde_json::from_value(expected.clone()).unwrap();

        assert_eq!(serde_json::to_value(content).unwrap(), expected);
    }

    #[tokio::test]
    async fn test_thinking_blocks_are_replayed_after_tool_call() {
        let tool_call_response = mock_response(
            "msg-1",
            "tool_use",
            10,
            5,
            vec![
                AnthropicResponseContent::Thinking(AnthropicThinkingResponseContent {
                    r#type: "thinking".into(),
                    thinking: "I need the tool result.".into(),
                    signature: Some("thinking-signature".into()),
                }),
                AnthropicResponseContent::RedactedThinking(
                    AnthropicRedactedThinkingResponseContent {
                        r#type: "redacted_thinking".into(),
                        data: "redacted-thinking-data".into(),
                    },
                ),
                AnthropicResponseContent::ToolCall(AnthropicToolUseResponseContent {
                    id: "tool-1".into(),
                    r#type: "tool_use".into(),
                    name: "mock_tool".into(),
                    input: serde_json::json!({"name": "Alice"})
                        .as_object()
                        .unwrap()
                        .clone(),
                }),
            ],
        );
        let text_response = mock_response(
            "msg-2",
            "end_turn",
            20,
            8,
            vec![AnthropicResponseContent::Text(
                AnthropicTextResponseContent {
                    r#type: "text".into(),
                    text: "Done!".into(),
                },
            )],
        );
        let call_count = Arc::new(Mutex::new(0_usize));
        let tool = MockTool {
            call_count: Arc::clone(&call_count),
        };
        let http_client =
            RecordingSequentialMockHttpClient::new([tool_call_response, text_response]);
        let client = AnthropicClient {
            client: http_client.clone(),
            config: AnthropicConfig {
                api_key: "test".into(),
                model: DEFAULT_ANTHROPIC_MODEL.into(),
                max_tokens: 2048,
                reasoning_budget: None,
                reasoning_effort: None,
                max_retries: DEFAULT_MAX_RETRIES,
            },
        };
        let request = ChatRequest {
            chat_history: Vec::new(),
            max_tokens: Some(2048),
            message: "Test".into(),
            system_prompt: None,
            reasoning: Some(ReasoningConfig {
                max_tokens: Some(1024),
                effort: None,
                summary: None,
            }),
            tools: Some(&[Box::new(tool)]),
            on_event: None,
            // The second request is the last turn, which forbids tool calls.
            tool_iteration_limit: Some(2),
        };

        let response = client.send_message(&request).await;
        test_ok!(response);
        test_eq!(*call_count.lock().unwrap(), 1_usize);

        let requests = http_client.requests();
        assert_eq!(requests.len(), 2);
        assert_thinking_config(&requests[0]);
        assert_thinking_continuation(&requests[1]);

        // Removing `tools` would invalidate the replayed thinking blocks, so the last turn keeps
        // them and forbids calls through `tool_choice` instead.
        assert!(requests[0].get("tool_choice").is_none());
        test_eq!(requests[1]["tools"], requests[0]["tools"]);
        test_eq!(requests[1]["tool_choice"]["type"], "none");
    }

    #[test]
    fn test_tool_result_object_content_is_serialized_as_string() {
        // A JSON-object result must be serialized as a JSON string so the Anthropic API
        // receives `"content": "{...}"` rather than `"content": {...}`.
        let content = AnthropicResponseContent::ToolResult(
            ToolCallResponse {
                id: "tool-1".into(),
                tool_name: "mock_tool".into(),
                result: Ok(serde_json::json!({"answer": 42})),
            }
            .into(),
        );
        let json = serde_json::to_value(&content).unwrap();
        assert!(
            json["content"].is_string(),
            "content should be a JSON string, got: {}",
            json["content"]
        );
    }

    #[test]
    fn test_tool_result_string_content_passes_through() {
        let content = AnthropicResponseContent::ToolResult(
            ToolCallResponse {
                id: "tool-2".into(),
                tool_name: "mock_tool".into(),
                result: Ok(serde_json::json!("plain text")),
            }
            .into(),
        );
        let json = serde_json::to_value(&content).unwrap();
        test_eq!(json["content"].as_str().unwrap(), "plain text");
        assert!(json.get("is_error").is_none());

        let failed = AnthropicResponseContent::ToolResult(
            ToolCallResponse {
                id: "tool-3".into(),
                tool_name: "mock_tool".into(),
                result: Err("Tool 'mock_tool' failed.".into()),
            }
            .into(),
        );
        let json = serde_json::to_value(&failed).unwrap();
        test_eq!(
            json["content"].as_str().unwrap(),
            "Tool 'mock_tool' failed."
        );
        test_eq!(json["is_error"].as_bool(), Some(true));
    }

    #[tokio::test]
    async fn test_followup_queries_work() {
        dotenv().ok();

        let client =
            AnthropicClient::<ReqwestClient>::with_config(crate::config::test_env::anthropic());
        let first_message = ChatRequest {
            message: "What is self-attention?".into(),
            ..ChatRequest::default()
        };

        let response = client.send_message(&first_message).await;
        test_ok!(response);

        let response = response.unwrap();
        let mut chat_history = vec![ChatHistoryItem {
            role: MessageRole::User,
            content: vec![ChatHistoryContent::Text(first_message.message.clone())],
            native: None,
        }];
        chat_history.extend(response.history_additions);

        let second_message = ChatRequest {
            chat_history,
            message: "What are the Q, K, and V matrices?".into(),
            ..ChatRequest::default()
        };

        let response = client.send_message(&second_message).await;
        test_ok!(response);
    }

    #[tokio::test]
    async fn test_prompt_caching_works() {
        dotenv().ok();

        // The prefix must exceed the model's minimum cacheable length (up to 4096 tokens).
        let system_prompt = (0..1000)
            .map(|i| format!("Fact {i}: the number {i} squared is {}.", i * i))
            .collect::<Vec<_>>()
            .join("\n");
        let client =
            AnthropicClient::<ReqwestClient>::with_config(crate::config::test_env::anthropic());
        // Requests without tools or history are not cached, so start mid-conversation.
        let opening_history = vec![
            ChatHistoryItem {
                role: MessageRole::User,
                content: vec![ChatHistoryContent::Text("What is 11 squared?".into())],
                native: None,
            },
            ChatHistoryItem {
                role: MessageRole::Assistant,
                content: vec![ChatHistoryContent::Text("121".into())],
                native: None,
            },
        ];
        let first_message = ChatRequest {
            chat_history: opening_history.clone(),
            message: "What is 12 squared? Answer with only the number.".into(),
            system_prompt: Some(system_prompt.clone()),
            max_tokens: Some(1024),
            ..ChatRequest::default()
        };

        let response = client.send_message(&first_message).await;
        test_ok!(response);

        // A rerun within the TTL reads the entry instead of writing it.
        let response = response.unwrap();
        assert!(
            response.total_usage().input_cache_written + response.total_usage().input_cache_read
                > 0
        );

        let mut chat_history = opening_history;
        chat_history.push(ChatHistoryItem {
            role: MessageRole::User,
            content: vec![ChatHistoryContent::Text(first_message.message.clone())],
            native: None,
        });
        chat_history.extend(response.history_additions);

        let second_message = ChatRequest {
            chat_history,
            message: "What is 13 squared? Answer with only the number.".into(),
            system_prompt: Some(system_prompt),
            max_tokens: Some(1024),
            ..ChatRequest::default()
        };

        let response = client.send_message(&second_message).await;
        test_ok!(response);
        assert!(response.unwrap().total_usage().input_cache_read > 0);
    }

    #[tokio::test]
    async fn native_payload_replays_across_reload_and_strips_on_frame_change() {
        let turn1 = serde_json::json!({
            "id": "msg-1", "type": "message", "role": "assistant", "model": DEFAULT_ANTHROPIC_MODEL,
            "stop_reason": "tool_use", "stop_sequence": null,
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "content": [
                {"type": "thinking", "thinking": "Plan.", "signature": "sig-1"},
                {"type": "thinking", "thinking": "", "signature": "sig-empty"},
                {"type": "redacted_thinking", "data": "redacted-1"},
                {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"q": "rag"}},
                {"type": "tool_use", "id": "tool-1", "name": "mock_tool", "input": {"name": "Alice"}}
            ]
        });
        let turn2 = serde_json::json!({
            "id": "msg-2", "type": "message", "role": "assistant", "model": DEFAULT_ANTHROPIC_MODEL,
            "stop_reason": "end_turn", "stop_sequence": null,
            "usage": {"input_tokens": 20, "output_tokens": 8},
            "content": [{"type": "text", "text": "Done!"}]
        });
        let http = RecordingSequentialMockHttpClient::new([turn1, turn2.clone()]);
        let make_client = |client, model: &str| AnthropicClient {
            client,
            config: AnthropicConfig {
                api_key: "test".into(),
                model: model.into(),
                max_tokens: 1024,
                ..AnthropicConfig::default()
            },
        };
        let tool: Vec<Box<dyn crate::llm::tools::Tool>> = vec![Box::new(MockTool {
            call_count: Arc::default(),
        })];
        let res = make_client(http.clone(), DEFAULT_ANTHROPIC_MODEL)
            .send_message(&ChatRequest {
                message: "First".into(),
                system_prompt: Some("Prompt A".into()),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let in_loop_assistant = http.requests()[1]["messages"][1]["content"].clone();

        // Simulate disk save/reload through JSON.
        let reloaded: Vec<ChatHistoryItem> =
            serde_json::from_str(&serde_json::to_string(&res.history_additions).unwrap()).unwrap();
        let mut history = vec![ChatHistoryItem {
            role: MessageRole::User,
            content: vec![ChatHistoryContent::Text("First".into())],
            native: None,
        }];
        history.extend(reloaded);

        // Same frame on a different Claude model still replays native blocks verbatim.
        let http_reload = RecordingSequentialMockHttpClient::new([turn2.clone()]);
        make_client(http_reload.clone(), "claude-opus-5-5")
            .send_message(&ChatRequest {
                chat_history: history.clone(),
                message: "Follow-up".into(),
                system_prompt: Some("Prompt A".into()),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        test_eq!(
            http_reload.requests()[0]["messages"][1]["content"],
            in_loop_assistant
        );

        // Changed frame strips thinking and redacted_thinking while preserving other blocks.
        let http_changed = RecordingSequentialMockHttpClient::new([turn2]);
        make_client(http_changed.clone(), DEFAULT_ANTHROPIC_MODEL)
            .send_message(&ChatRequest {
                chat_history: history,
                message: "Follow-up".into(),
                system_prompt: Some("Prompt B".into()),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let changed_reqs = http_changed.requests();
        let block_types: Vec<_> = changed_reqs[0]["messages"][1]["content"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|b| b["type"].as_str())
            .collect();
        test_eq!(block_types, vec!["server_tool_use", "tool_use"]);
    }
}
