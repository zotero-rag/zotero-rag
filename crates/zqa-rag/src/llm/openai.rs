//! OpenAI client implementation.
//!
//! This module implements an OpenAI client using the Responses API, including
//! support for tool calls and token usage reporting. It also implements the
//! LanceDB `EmbeddingFunction` by delegating to the shared OpenAI embeddings
//! implementation used across providers in this project.

use std::borrow::Cow;
use std::fmt::Debug;
use std::sync::Arc;

use http::HeaderMap;
use lancedb::arrow::arrow_schema::DataType;
use lancedb::embeddings::EmbeddingFunction;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::base::{ChatHistoryItem, ChatRequest};
use super::errors::LLMError;
use crate::clients::openai::OpenAIClient;
use crate::constants::DEFAULT_OPENAI_REASONING_EFFORT;
use crate::http_client::HttpClient;
use crate::llm::base::{
    AgenticClient, ApiFlavor, ChatHistoryContent, FrameHash, MessageRole, ModelRef, ProviderTurn,
    RawProviderResponse, ReasoningConfig, ReasoningEffort, ToolCallRequest,
    send_generation_request,
};
use crate::llm::tools::{OPENAI_SCHEMA_KEY, SerializedTool};
use crate::pricing::ModelUsage;
use crate::providers::ProviderId;

/// OpenAI-specific tool wrapper that adds the `type` and `strict` fields
/// required by OpenAI's API.
#[derive(Clone)]
pub(crate) struct OpenAITool<'a>(pub SerializedTool<'a>);

impl Serialize for OpenAITool<'_> {
    fn serialize<S>(&self, serializer: S) -> Result<S::Ok, S::Error>
    where
        S: serde::Serializer,
    {
        use serde::ser::SerializeMap;

        // Construct a map with OpenAI-specific fields
        let mut obj = Map::new();
        obj.insert("name".into(), Value::String(self.0.tool.name()));
        obj.insert(
            "description".into(),
            Value::String(self.0.tool.description()),
        );
        obj.insert("type".into(), Value::String("function".into()));
        obj.insert("strict".into(), Value::Bool(false));

        // Add the schema with the provider-specific key
        obj.insert(self.0.schema_key.into(), self.0.tool.parameters().into());

        // Serialize the map
        let mut map = serializer.serialize_map(Some(obj.len()))?;
        for (k, v) in &obj {
            map.serialize_entry(k, v)?;
        }
        map.end()
    }
}

/// Convert serialized tools into OpenAI-specific wrappers.
fn wrap_tools_for_openai<'a>(tools: &[SerializedTool<'a>]) -> Vec<OpenAITool<'a>> {
    tools.iter().cloned().map(OpenAITool).collect()
}

/// A tool call input item for the Responses API.
///
/// We add tool call requests as items in the flattened input list when
/// constructing a request body for the Responses API.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct OpenAIRequestToolCallInputItem {
    /// The unique tool call ID.
    call_id: String,
    /// Always "function_call".
    r#type: String,
    /// The name of the function to call.
    name: String,
    /// The arguments to the tool call, JSON-encoded as required by the Responses API.
    arguments: String,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct OpenAIRequestToolResultInputItem {
    /// Always "function_call_output".
    r#type: String,
    /// The tool call ID this is a result for.
    call_id: String,
    /// The tool output value, JSON-encoded as a string per the Responses API spec.
    output: String,
}

#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub(crate) enum OpenAIRequestInputItem {
    /// A plain-text item.
    Text(String),
}

#[derive(Clone, Serialize)]
pub(crate) struct OpenAIChatHistoryItem {
    /// Either USER_ROLE or "assistant".
    pub role: MessageRole,
    /// The content item for this role.
    pub content: OpenAIRequestInputItem,
    /// Always "message".
    pub r#type: String,
}

#[derive(Clone, Serialize)]
#[serde(untagged)]
pub(crate) enum OpenAIRequestInput {
    Message(OpenAIChatHistoryItem),
    FunctionCall(OpenAIRequestToolCallInputItem),
    ToolResult(OpenAIRequestToolResultInputItem),
    /// Verbatim output item projected from a captured Responses API payload.
    Raw(serde_json::Value),
}

impl From<ChatHistoryItem> for Vec<OpenAIRequestInput> {
    fn from(value: ChatHistoryItem) -> Self {
        let role = value.role;

        value
            .content
            .into_iter()
            .filter_map(|content| match content {
                ChatHistoryContent::Text(text) => {
                    Some(OpenAIRequestInput::Message(OpenAIChatHistoryItem {
                        role,
                        r#type: "message".into(),
                        content: OpenAIRequestInputItem::Text(text),
                    }))
                }
                ChatHistoryContent::Reasoning(text) => (!text.is_empty()).then_some(
                    OpenAIRequestInput::Message(OpenAIChatHistoryItem {
                        role,
                        r#type: "message".into(),
                        content: OpenAIRequestInputItem::Text(text),
                    }),
                ),
                ChatHistoryContent::ToolCallRequest(request) => Some(
                    OpenAIRequestInput::FunctionCall(OpenAIRequestToolCallInputItem {
                        call_id: request.id,
                        r#type: "function_call".into(),
                        name: request.tool_name,
                        arguments: stringify_function_arguments(&request.args),
                    }),
                ),
                ChatHistoryContent::ToolCallResponse(response) => Some(
                    OpenAIRequestInput::ToolResult(OpenAIRequestToolResultInputItem {
                        output: response.content_text(),
                        call_id: response.id,
                        r#type: "function_call_output".into(),
                    }),
                ),
            })
            .collect()
    }
}

#[derive(Serialize)]
pub(crate) struct OpenAIReasoning {
    /// Explicit reasoning effort or a model-supported level derived from the token budget.
    effort: String,
    /// One of "auto", "concise", "detailed".
    #[serde(skip_serializing_if = "Option::is_none")]
    summary: Option<String>,
}

impl OpenAIReasoning {
    // TODO: We might want something more intricate here in the future, such as we do for Anthropic
    // (or even something like Gemini); for example, ZOT-185 might eventually benefit from
    // [Persistent Reasoning](https://developers.openai.com/api/docs/guides/persistent-reasoning).
    /// Preserve explicit effort settings except `"none"` on models that reject it, and adapt
    /// budget-derived levels to `model`.
    fn from_config(model: &str, config: &ReasoningConfig) -> Self {
        let effort = match (config.effort.as_deref(), config.max_tokens) {
            (Some("none"), _) => adapt_effort(model, ReasoningEffort::None).to_string(),
            (Some(effort), _) => effort.to_owned(),
            (None, Some(budget)) => {
                adapt_effort(model, ReasoningEffort::from_budget(budget)).to_string()
            }
            (None, None) => DEFAULT_OPENAI_REASONING_EFFORT.into(),
        };

        Self {
            effort,
            summary: Some(config.summary.clone().unwrap_or_else(|| "auto".into())),
        }
    }
}

/// Adapt a reasoning effort to the range `model` accepts. For unknown families, stick to `low`
/// through `high`. See the effort ranges for
/// [GPT-5](https://developers.openai.com/api/docs/models/gpt-5),
/// [GPT-5.1](https://developers.openai.com/api/docs/models/gpt-5.1),
/// [GPT-5.2](https://developers.openai.com/api/docs/models/gpt-5.2) and
/// [GPT-6](https://developers.openai.com/api/docs/guides/reasoning#reasoning-effort).
fn adapt_effort(model: &str, effort: ReasoningEffort) -> ReasoningEffort {
    let lower = model.to_ascii_lowercase();

    // Fine-tuned model IDs embed the base model in `ft:<model>:<organization>:...`.
    let model = lower
        .strip_prefix("ft:")
        .and_then(|rest| rest.split(':').next())
        .unwrap_or(&lower);

    let gpt5 = model == "gpt-5" || model.starts_with("gpt-5-");
    let pro = model.starts_with("gpt-") && model.contains("-pro");
    let minor = model
        .strip_prefix("gpt-5.")
        .and_then(|s| s.split('-').next()?.parse::<u32>().ok());
    let gpt6 = model.starts_with("gpt-6");
    let gpt6_supports_none = gpt6
        && (model.starts_with("gpt-6-sol") || model.contains("-luna") || model.contains("-terra"));
    let supports_xhigh = gpt6 || minor.is_some_and(|v| v >= 2);

    match effort {
        // GPT-5 Pro accepts only `high`, even for small budgets.
        _ if gpt5 && pro => ReasoningEffort::High,

        // GPT-5 and 5.1 cap at `high`, later 5.x models at `xhigh`. GPT-6 accepts `max`.
        ReasoningEffort::Max | ReasoningEffort::Xhigh if !supports_xhigh => ReasoningEffort::High,
        ReasoningEffort::Max if !gpt6 => ReasoningEffort::Xhigh,

        // Later Pro models start at `medium`: https://developers.openai.com/api/docs/models/gpt-5.2-pro
        ReasoningEffort::None | ReasoningEffort::Minimal | ReasoningEffort::Low if pro => {
            ReasoningEffort::Medium
        }

        // GPT-5 starts at `minimal`. Non-Codex GPT-5.1+, GPT-6 Sol, and GPT-6 Luna/Terra allow
        // `none` but skip `minimal`, so the smallest positive budget gets `low`. Codex, other
        // GPT-6 (e.g. 6.1/6.2 Sol and Astra), and o-series models reject `none` and start at
        // `low`.
        ReasoningEffort::None | ReasoningEffort::Minimal if gpt5 => ReasoningEffort::Minimal,
        ReasoningEffort::None
            if (minor.is_some() && !model.contains("-codex")) || gpt6_supports_none =>
        {
            ReasoningEffort::None
        }
        ReasoningEffort::None | ReasoningEffort::Minimal => ReasoningEffort::Low,
        effort => effort,
    }
}

/// Whether the given OpenAI model accepts `include: ["reasoning.encrypted_content"]`.
///
/// Reasoning models (o-series, GPT-5 and later, and Codex models) can return `rs_...` items even
/// without an explicit `reasoning` parameter, so under `store: false` they need encrypted
/// reasoning requested unconditionally. Non-reasoning models such as `gpt-4o`, `gpt-4.1`, and
/// `*-chat*` aliases reject `reasoning.encrypted_content` with HTTP 400.
///
/// # Arguments
///
/// * `model` - The OpenAI model name (for example, `"gpt-5"`, `"o4-mini"`, or `"gpt-4o"`).
///
/// # Returns
///
/// `true` if requests to `model` should include `reasoning.encrypted_content`.
fn supports_encrypted_reasoning(model: &str) -> bool {
    let lower = model.to_lowercase();
    let base = lower
        .strip_prefix("ft:")
        .and_then(|rest| rest.split(':').next())
        .unwrap_or(&lower);

    if base.contains("-chat") {
        return false;
    }

    let bytes = base.as_bytes();
    if bytes.first() == Some(&b'o') && bytes.get(1).is_some_and(u8::is_ascii_digit) {
        return true;
    }

    if base == "codex" || base.starts_with("codex-") {
        return true;
    }

    if let Some(rest) = base.strip_prefix("gpt-") {
        let major: String = rest.chars().take_while(char::is_ascii_digit).collect();
        return major.parse::<u32>().is_ok_and(|version| version >= 5);
    }

    false
}

#[derive(Serialize)]
pub(crate) struct OpenAIRequest<'a> {
    /// The model to use for the request (e.g., "gpt-5.2").
    model: &'a str,

    /// The flattened chat history and current message.
    input: &'a [OpenAIRequestInput],

    /// Instructions that guide the model for the entire request.
    #[serde(skip_serializing_if = "Option::is_none")]
    instructions: Option<&'a str>,

    #[serde(skip_serializing_if = "Option::is_none")]
    reasoning: Option<OpenAIReasoning>,

    /// Maximum tokens to generate in the response.
    max_output_tokens: u32,

    /// The tools passed in
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<&'a [OpenAITool<'a>]>,

    /// Set to "none" to forbid tool calls while still sending the tools
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,

    /// Whether OpenAI stores the response object server-side. Disabled so replay relies on
    /// client-held encrypted reasoning instead of expiring server-side state.
    store: bool,

    /// Extra response fields to return, such as `reasoning.encrypted_content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    include: Option<&'static [&'static str]>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
struct OpenAIInputTokensDetails {
    /// The number of input tokens that were written to the cache.
    #[serde(default)]
    cache_write_tokens: u32,
    /// The number of tokens that were retrieved from the cache.
    cached_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
struct OpenAIOutputTokensDetails {
    /// The number of reasoning tokens
    reasoning_tokens: u32,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy)]
#[allow(clippy::struct_field_names)]
struct OpenAIUsage {
    /// Number of tokens in the input prompt.
    input_tokens: u32,
    /// Breakdown of the input tokens.
    input_tokens_details: Option<OpenAIInputTokensDetails>,
    /// Number of tokens in the generated response.
    output_tokens: u32,
    /// Breakdown of the output tokens.
    output_tokens_details: Option<OpenAIOutputTokensDetails>,
    /// Total token usage.
    total_tokens: u32,
}

impl From<OpenAIUsage> for ModelUsage {
    fn from(val: OpenAIUsage) -> Self {
        ModelUsage {
            input_tokens: val.input_tokens,
            input_cache_written: val.input_tokens_details.map_or(0, |c| c.cache_write_tokens),
            input_cache_read: val.input_tokens_details.map_or(0, |c| c.cached_tokens),
            output_tokens: val.output_tokens,
            reasoning_tokens: val.output_tokens_details.map_or(0, |c| c.reasoning_tokens),
        }
    }
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct OpenAIContent {
    /// The content type key.
    /// `summary_text` for the `summary` field of reasoning blocks
    /// `reasoning_text` for the `content` field of reasoning blocks
    /// `output_text` for output messages
    r#type: String,
    #[serde(default)]
    /// Message text, when present.
    text: Option<String>,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(tag = "type", rename_all = "lowercase")]
enum OpenAIOutput {
    /// A reasoning block with an optional summary.
    #[serde(rename = "reasoning")]
    Reasoning {
        id: String,
        summary: Vec<OpenAIContent>,
        #[serde(skip_serializing_if = "Option::is_none")]
        content: Option<Vec<OpenAIContent>>,
        /// Encrypted reasoning content that must be replayed unchanged.
        #[serde(skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
    },
    /// A standard assistant message with text content.
    #[serde(rename = "message")]
    Message {
        id: String,
        status: String,
        content: Vec<OpenAIContent>,
        role: MessageRole,
    },
    /// A function call request to invoke a tool.
    #[serde(rename = "function_call")]
    FunctionCall {
        call_id: String,
        name: String,
        arguments: serde_json::Value,
    },
    /// Any output item type we do not parse into canonical content (for example, `compaction`).
    #[serde(other)]
    Unsupported,
}

#[derive(Debug, Serialize, Deserialize, Clone)]
struct OpenAIResponse {
    /// Unique identifier for the response.
    id: String,
    /// Timestamp the response was created.
    created_at: u64,
    /// The model that generated the response.
    model: String,
    /// Token usage details.
    usage: OpenAIUsage,
    /// The content parts produced by the model.
    output: Vec<OpenAIOutput>,
}

/// Normalize an OpenAI function call's arguments for generic tool dispatch.
fn parse_function_arguments(arguments: &Value) -> Value {
    match arguments {
        Value::String(arguments) => {
            serde_json::from_str(arguments).unwrap_or_else(|_| Value::String(arguments.clone()))
        }
        arguments => arguments.clone(),
    }
}

/// Return function arguments as the JSON string required by the Responses API.
fn stringify_function_arguments(arguments: &Value) -> String {
    match arguments {
        Value::String(arguments) => arguments.clone(),
        arguments => arguments.to_string(),
    }
}

/// Convert an OpenAI message's first text content item to provider-agnostic content.
fn map_message_to_chat_content(content: &[OpenAIContent]) -> Option<ChatHistoryContent> {
    content
        .first()
        .map(|content| ChatHistoryContent::Text(content.text.clone().unwrap_or_default()))
}

/// Convert OpenAI output into provider-agnostic content for tool dispatch and presentation.
fn map_response_to_chat_contents(response: &OpenAIResponse) -> Vec<ChatHistoryContent> {
    response
        .output
        .iter()
        .filter_map(|output| match output {
            OpenAIOutput::Reasoning { summary, .. } => {
                let summary = summary
                    .iter()
                    .filter_map(|summary| summary.text.as_deref())
                    .collect::<Vec<_>>()
                    .join("\n");

                if summary.is_empty() {
                    None
                } else {
                    Some(ChatHistoryContent::Reasoning(summary))
                }
            }
            OpenAIOutput::Message { content, .. } => map_message_to_chat_content(content),
            OpenAIOutput::FunctionCall {
                call_id,
                name,
                arguments,
            } => Some(ChatHistoryContent::ToolCallRequest(ToolCallRequest {
                id: call_id.clone(),
                tool_name: name.clone(),
                args: parse_function_arguments(arguments),
            })),
            OpenAIOutput::Unsupported => None,
        })
        .collect()
}

/// Project a raw OpenAI Responses API body into request input items.
///
/// Replays every item in `response["output"]` verbatim while stripping known output-only metadata
/// such as `created_by`.
fn project_openai_response(response: &serde_json::Value) -> Vec<OpenAIRequestInput> {
    response
        .get("output")
        .and_then(serde_json::Value::as_array)
        .map(|items| {
            items
                .iter()
                .cloned()
                .map(|mut item| {
                    if let Some(obj) = item.as_object_mut() {
                        obj.remove("created_by");
                    }
                    OpenAIRequestInput::Raw(item)
                })
                .collect()
        })
        .unwrap_or_default()
}

impl<T: HttpClient> AgenticClient for OpenAIClient<T> {
    type HistoryItem = OpenAIRequestInput;
    const SCHEMA_KEY: &'static str = OPENAI_SCHEMA_KEY;
    const API_FLAVOR: ApiFlavor = ApiFlavor::OpenAIResponses;

    fn project_history_item(
        &self,
        item: &ChatHistoryItem,
        _current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        if item.role == MessageRole::Assistant
            && let Some(native) = &item.native
            && native.origin.provider == ProviderId::OpenAI
            && native.origin.api == Self::API_FLAVOR
        {
            return project_openai_response(&native.response);
        }

        item.clone().into()
    }

    fn build_initial_history(
        &self,
        request: &ChatRequest<'_>,
        current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        let mut input: Vec<OpenAIRequestInput> = request
            .chat_history
            .iter()
            .flat_map(|item| self.project_history_item(item, current_frame))
            .collect();

        input.push(OpenAIRequestInput::Message(OpenAIChatHistoryItem {
            role: MessageRole::User,
            r#type: "message".into(),
            content: OpenAIRequestInputItem::Text(request.message.clone()),
        }));

        input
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
        let wrapped_tools = tools.map(wrap_tools_for_openai);
        let request_body = OpenAIRequest {
            model: &config.model,
            input: history,
            instructions: system_prompt,
            reasoning: reasoning.map(|r| OpenAIReasoning::from_config(&config.model, r)),
            max_output_tokens: max_tokens.unwrap_or(config.max_tokens),
            tools: wrapped_tools.as_deref(),
            tool_choice: (tools.is_some() && !allow_tool_calls).then_some("none"),
            store: false,
            include: supports_encrypted_reasoning(&config.model)
                .then_some(&["reasoning.encrypted_content"]),
        };

        let mut headers = HeaderMap::new();
        headers.insert(
            "Authorization",
            format!("Bearer {}", config.api_key).parse()?,
        );
        headers.insert("content-type", "application/json".parse()?);

        let (response, raw_response): (OpenAIResponse, _) = send_generation_request(
            &self.client,
            &request_body,
            &headers,
            "https://api.openai.com/v1/responses",
            config.max_retries,
        )
        .await?;

        let contents = map_response_to_chat_contents(&response);

        Ok(ProviderTurn {
            raw: Some(RawProviderResponse {
                origin: ModelRef::from_turn(
                    ProviderId::OpenAI,
                    Self::API_FLAVOR,
                    &config.model,
                    response.model,
                ),
                body: raw_response,
            }),
            contents,
            usage: vec![response.usage.into()],
        })
    }
}

/// Implements the LanceDB EmbeddingFunction trait for OpenAI client.
impl<T: HttpClient + Default + Debug> EmbeddingFunction for OpenAIClient<T> {
    fn name(&self) -> &'static str {
        "OpenAI"
    }

    fn source_type(&self) -> Result<Cow<'_, DataType>, lancedb::Error> {
        Ok(Cow::Owned(DataType::Utf8))
    }

    fn dest_type(&self) -> Result<Cow<'_, DataType>, lancedb::Error> {
        Ok(Cow::Owned(DataType::FixedSizeList(
            Arc::new(lancedb::arrow::arrow_schema::Field::new(
                "item",
                DataType::Float32,
                true,
            )),
            self.config.embedding_dims as i32,
        )))
    }

    fn compute_source_embeddings(
        &self,
        source: Arc<dyn arrow_array::Array>,
    ) -> Result<Arc<dyn arrow_array::Array>, lancedb::Error> {
        // Call our internal implementation and map LLMError to lancedb::Error
        match self.compute_embeddings_internal(source) {
            Ok(result) => Ok(result),
            Err(e) => Err(lancedb::Error::Other {
                message: e.to_string(),
                source: None,
            }),
        }
    }

    fn compute_query_embeddings(
        &self,
        input: Arc<dyn arrow_array::Array>,
    ) -> Result<Arc<dyn arrow_array::Array>, lancedb::Error> {
        // For queries, we don't need concurrency since it's typically a single query
        // Just reuse the same implementation with the expectation it's usually for one item
        match self.compute_embeddings_internal(input) {
            Ok(result) => Ok(result),
            Err(e) => Err(lancedb::Error::Other {
                message: e.to_string(),
                source: None,
            }),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};

    use arrow_array::Array;
    use dotenv::dotenv;
    use lancedb::embeddings::EmbeddingFunction;
    use zqa_macros::{test_eq, test_ok};

    use super::{
        OpenAIClient, OpenAIContent, OpenAIOutput, OpenAIReasoning, OpenAIRequest,
        OpenAIRequestInput, OpenAIResponse, OpenAIUsage, supports_encrypted_reasoning,
    };
    use crate::config::OpenAIConfig;
    use crate::constants::{DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_MAX_TOKENS};
    use crate::events::AgentEvent;
    use crate::http_client::{MockHttpClient, RecordingSequentialMockHttpClient, ReqwestClient};
    use crate::llm::base::{
        AgenticClient, ChatHistoryContent, ChatHistoryItem, ChatRequest, ContentType, MessageRole,
        ReasoningConfig, ToolCallRequest,
    };
    use crate::llm::openai::{OpenAIInputTokensDetails, OpenAIOutputTokensDetails};
    use crate::llm::tools::test_utils::MockTool;

    #[test]
    fn test_openai_reasoning_effort() {
        for (model, effort, max_tokens, expected) in [
            ("gpt-5.1", Some("none"), Some(4096), "none"),
            ("gpt-5.1", None, Some(4096), "low"),
            ("gpt-5.1", None, Some(32_000), "high"),
            (
                "ft:gpt-5.1-2025-11-13:org:custom:1",
                None,
                Some(32_001),
                "high",
            ),
            ("gpt-5.1-codex-max", None, Some(32_000), "high"),
            ("gpt-5.2", None, Some(32_001), "xhigh"),
            ("o4-mini", None, Some(32_000), "high"),
            ("gpt-custom", None, Some(32_000), "high"),
            ("gpt-5-pro", None, Some(4096), "high"),
            ("gpt-5.2-pro", None, Some(4096), "medium"),
            ("gpt-5", None, Some(0), "minimal"),
            ("gpt-5.1", None, Some(0), "none"),
            ("gpt-5.1", None, Some(2048), "low"),
            ("gpt-6.2-sol", None, Some(0), "low"),
            ("gpt-6.2-sol", Some("none"), None, "low"),
            ("gpt-6.1-sol", Some("none"), None, "low"),
            ("gpt-6-sol", Some("none"), None, "none"),
            ("gpt-6-luna", Some("none"), None, "none"),
            ("gpt-6-luna", None, Some(0), "none"),
            ("gpt-6.1-terra", Some("none"), None, "none"),
            ("gpt-5", Some("none"), None, "minimal"),
            ("gpt-5.2-pro", Some("none"), None, "medium"),
            ("gpt-5.3-codex", Some("none"), None, "low"),
            ("o4-mini", Some("none"), None, "low"),
            ("gpt-6.2-sol", None, Some(32_000), "xhigh"),
            ("gpt-6.2-sol", None, Some(32_001), "max"),
            ("gpt-5.1", None, None, "high"),
        ] {
            let config = ReasoningConfig {
                effort: effort.map(str::to_owned),
                max_tokens,
                summary: None,
            };
            test_eq!(
                OpenAIReasoning::from_config(model, &config).effort,
                expected
            );
        }
    }

    #[tokio::test]
    async fn test_request_works() {
        dotenv().ok();

        let client = OpenAIClient::<ReqwestClient>::with_config(crate::config::test_env::openai());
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

        // Create a proper OpenAIResponse that matches the structure we expect to deserialize
        #[allow(clippy::unreadable_literal)]
        let mock_response = OpenAIResponse {
            id: "mock-id".to_string(),
            created_at: 1234567890,
            model: "gpt-5.2-2025-12-11".to_string(),
            usage: OpenAIUsage {
                input_tokens: 5,
                output_tokens: 10,
                total_tokens: 15,
                input_tokens_details: Some(OpenAIInputTokensDetails {
                    cache_write_tokens: 0,
                    cached_tokens: 0,
                }),
                output_tokens_details: Some(OpenAIOutputTokensDetails {
                    reasoning_tokens: 0,
                }),
            },
            output: vec![OpenAIOutput::Message {
                id: "msg_id".into(),
                status: "completed".into(),
                role: MessageRole::Assistant,
                content: vec![OpenAIContent {
                    r#type: "output_text".into(),
                    text: Some("Hi there!".into()),
                }],
            }],
        };

        let mock_http_client = MockHttpClient::new(mock_response);
        let mock_client = OpenAIClient {
            client: mock_http_client,
            config: crate::config::OpenAIConfig::default(),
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
        test_eq!(res.content.len(), 1);
        if let ContentType::Text(text) = &res.content[0] {
            test_eq!(text, "Hi there!");
        } else {
            panic!("Expected Text content type");
        }
        test_eq!(res.total_usage().input_tokens, 5);
        test_eq!(res.total_usage().output_tokens, 10);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn test_compute_embeddings() {
        dotenv().ok();

        let array = arrow_array::StringArray::from(vec![
            "Hello, World!",
            "A second string",
            "A third string",
            "A fourth string",
            "A fifth string",
            "A sixth string",
        ]);

        let client = OpenAIClient::<ReqwestClient>::with_config(crate::config::test_env::openai());
        let embeddings = client.compute_source_embeddings(Arc::new(array));

        test_ok!(embeddings);

        let embeddings = embeddings.unwrap();
        let vector = arrow_array::cast::as_fixed_size_list_array(&embeddings);

        test_eq!(vector.len(), 6);
        test_eq!(vector.value_length(), DEFAULT_OPENAI_EMBEDDING_DIM as i32);
    }

    #[tokio::test]
    async fn test_request_with_tool_works() {
        dotenv().ok();

        let client = OpenAIClient::<ReqwestClient>::with_config(crate::config::test_env::openai());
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

    fn mock_response(
        id: &str,
        input_tokens: u32,
        output_tokens: u32,
        output: Vec<OpenAIOutput>,
    ) -> OpenAIResponse {
        OpenAIResponse {
            id: id.into(),
            created_at: 0,
            model: "gpt-5".into(),
            usage: OpenAIUsage {
                input_tokens,
                output_tokens,
                total_tokens: input_tokens + output_tokens,
                input_tokens_details: Some(OpenAIInputTokensDetails {
                    cache_write_tokens: 0,
                    cached_tokens: 0,
                }),
                output_tokens_details: Some(OpenAIOutputTokensDetails {
                    reasoning_tokens: 0,
                }),
            },
            output,
        }
    }

    fn reasoning_output(id: &str, summary: &str, encrypted_content: Option<&str>) -> OpenAIOutput {
        OpenAIOutput::Reasoning {
            id: id.into(),
            summary: vec![OpenAIContent {
                r#type: "summary_text".into(),
                text: Some(summary.into()),
            }],
            content: None,
            encrypted_content: encrypted_content.map(str::to_owned),
        }
    }

    fn text_output(text: &str) -> OpenAIOutput {
        OpenAIOutput::Message {
            id: "msg-1".into(),
            status: "completed".into(),
            role: MessageRole::Assistant,
            content: vec![OpenAIContent {
                r#type: "output_text".into(),
                text: Some(text.into()),
            }],
        }
    }

    fn assert_request_configuration(request: &serde_json::Value) {
        assert_eq!(request["reasoning"]["effort"].as_str(), Some("high"));
        assert_eq!(request["reasoning"]["summary"].as_str(), Some("detailed"));
        assert_eq!(request["tools"][0]["type"].as_str(), Some("function"));
        assert_eq!(request["max_output_tokens"].as_u64(), Some(1024));
        assert_eq!(request["store"].as_bool(), Some(false));
        assert_eq!(
            request["include"],
            serde_json::json!(["reasoning.encrypted_content"])
        );
    }

    #[test]
    fn request_serializes_system_prompt_as_instructions() {
        let input = Vec::new();
        let request = OpenAIRequest {
            model: "gpt-5",
            input: &input,
            instructions: Some("Follow the system instructions."),
            reasoning: None,
            max_output_tokens: DEFAULT_OPENAI_MAX_TOKENS,
            tools: None,
            tool_choice: None,
            store: false,
            include: None,
        };

        let serialized = serde_json::to_value(request).unwrap();

        test_eq!(
            serialized["instructions"],
            "Follow the system instructions."
        );
        assert!(serialized.get("include").is_none());
    }

    #[tokio::test]
    async fn encrypted_reasoning_include_is_gated_by_model_family() {
        for model in [
            "gpt-5",
            "gpt-5-mini",
            "gpt-5.2",
            "gpt-6.1-sol",
            "o1",
            "o3-mini",
            "o4-mini",
            "codex-mini-latest",
            "ft:o4-mini:org:custom:1",
        ] {
            assert!(supports_encrypted_reasoning(model), "{model}");
        }

        for model in [
            "gpt-4o",
            "gpt-4o-mini",
            "gpt-4.1",
            "gpt-4.1-mini",
            "gpt-4.5-preview",
            "chatgpt-4o-latest",
            "gpt-3.5-turbo",
            "gpt-5-chat-latest",
            "ft:gpt-4o:org:custom:1",
        ] {
            assert!(!supports_encrypted_reasoning(model), "{model}");
        }

        let http_client = RecordingSequentialMockHttpClient::new([mock_response(
            "resp-1",
            10,
            5,
            vec![text_output("Hello!")],
        )]);
        let client = OpenAIClient {
            client: http_client.clone(),
            config: OpenAIConfig {
                api_key: "test".into(),
                model: "gpt-4o".into(),
                ..OpenAIConfig::default()
            },
        };

        test_ok!(
            client
                .send_message(&ChatRequest {
                    message: "Hi".into(),
                    ..ChatRequest::default()
                })
                .await
        );

        let requests = http_client.requests();
        test_eq!(requests.len(), 1);
        test_eq!(requests[0]["store"].as_bool(), Some(false));
        assert!(requests[0].get("include").is_none());
    }

    #[test]
    fn generic_tool_call_arguments_serialize_as_json_string() {
        let input: Vec<OpenAIRequestInput> = ChatHistoryItem {
            role: MessageRole::Assistant,
            content: vec![ChatHistoryContent::ToolCallRequest(ToolCallRequest {
                id: "call-1".into(),
                tool_name: "mock_tool".into(),
                args: serde_json::json!({"name": "Alice"}),
            })],
            native: None,
        }
        .into();

        let serialized = serde_json::to_value(input).unwrap();
        let arguments = serialized[0]["arguments"].as_str().unwrap();
        let arguments: serde_json::Value = serde_json::from_str(arguments).unwrap();

        test_eq!(arguments, serde_json::json!({"name": "Alice"}));
    }

    fn input_item<'a>(input: &'a [serde_json::Value], item_type: &str) -> &'a serde_json::Value {
        input
            .iter()
            .find(|item| item["type"].as_str() == Some(item_type))
            .unwrap()
    }

    /// Extract the text from a reasoning content part, for assertions.
    fn as_reasoning_text(content: &ContentType) -> Option<&str> {
        if let ContentType::Reasoning(s) = content {
            Some(s.as_str())
        } else {
            None
        }
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "one end-to-end scenario: two mocked turns, then checks on the events, usage, and both requests"
    )]
    async fn test_callbacks_fire_and_reasoning_is_replayed() {
        let tool_call_response = mock_response(
            "resp-1",
            10,
            5,
            vec![
                reasoning_output(
                    "rs-1",
                    "I need the tool result first.",
                    Some("opaque-reasoning"),
                ),
                OpenAIOutput::FunctionCall {
                    call_id: "call-1".into(),
                    name: "mock_tool".into(),
                    arguments: serde_json::Value::String(r#"{"name":"Alice"}"#.into()),
                },
            ],
        );
        let text_response = mock_response(
            "resp-2",
            20,
            8,
            vec![
                reasoning_output("rs-2", "I can now answer.", None),
                text_output("Done!"),
            ],
        );

        let call_count = Arc::new(Mutex::new(0_usize));
        let tool = MockTool {
            call_count: Arc::clone(&call_count),
        };

        let tool_call_count = Arc::new(Mutex::new(0_usize));
        let text_segments = Arc::new(Mutex::new(Vec::new()));

        let request = ChatRequest {
            message: "Test".into(),
            reasoning: Some(ReasoningConfig {
                max_tokens: None,
                effort: Some("high".into()),
                summary: Some("detailed".into()),
            }),
            tools: Some(&[Box::new(tool)]),
            on_event: Some(Arc::new({
                let tool_call_count = Arc::clone(&tool_call_count);
                let text_segments = Arc::clone(&text_segments);
                move |event| match event {
                    AgentEvent::ToolCall { .. } => *tool_call_count.lock().unwrap() += 1,
                    AgentEvent::Text(text) => text_segments.lock().unwrap().push(text.clone()),
                    _ => {}
                }
            })),
            // The second request is the last turn, which forbids tool calls.
            tool_iteration_limit: Some(2),
            ..ChatRequest::default()
        };

        let http_client =
            RecordingSequentialMockHttpClient::new([tool_call_response, text_response]);
        let mock_client = OpenAIClient {
            client: http_client.clone(),
            config: OpenAIConfig {
                api_key: "test".into(),
                model: "gpt-5".into(),
                max_tokens: 1024,
                ..OpenAIConfig::default()
            },
        };

        let res = mock_client.send_message(&request).await;
        test_ok!(res);
        let res = res.unwrap();

        test_eq!(res.total_usage().input_tokens, 30);
        test_eq!(res.total_usage().output_tokens, 13);
        test_eq!(*call_count.lock().unwrap(), 1_usize);
        test_eq!(*tool_call_count.lock().unwrap(), 1_usize);
        assert_eq!(*text_segments.lock().unwrap(), ["Done!"]);

        let reasoning: Vec<_> = res.content.iter().filter_map(as_reasoning_text).collect();
        assert_eq!(
            reasoning,
            ["I need the tool result first.", "I can now answer."]
        );

        let requests = http_client.requests();
        test_eq!(requests.len(), 2);
        requests.iter().for_each(assert_request_configuration);
        assert!(requests[0].get("tool_choice").is_none());
        test_eq!(requests[1]["tools"], requests[0]["tools"]);
        test_eq!(requests[1]["tool_choice"], "none");

        let second_input = requests[1]["input"].as_array().unwrap();
        let reasoning = input_item(second_input, "reasoning");
        assert_eq!(reasoning["id"].as_str(), Some("rs-1"));
        assert_eq!(
            reasoning["summary"][0]["text"].as_str(),
            Some("I need the tool result first.")
        );
        assert_eq!(
            reasoning["encrypted_content"].as_str(),
            Some("opaque-reasoning")
        );
        assert_eq!(
            input_item(second_input, "function_call")["arguments"].as_str(),
            Some(r#"{"name":"Alice"}"#)
        );
        assert_eq!(
            input_item(second_input, "function_call_output")["output"].as_str(),
            Some("Hello, Alice!")
        );
    }

    #[tokio::test]
    async fn test_followup_queries_work() {
        dotenv().ok();

        let client = OpenAIClient::<ReqwestClient>::with_config(crate::config::test_env::openai());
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
    async fn native_payload_replays_across_reload_and_strips_output_only_fields() {
        let turn1 = serde_json::json!({
            "id": "resp-1", "created_at": 0, "model": "gpt-5",
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
            "output": [
                {
                    "type": "reasoning", "id": "rs-1", "created_by": "internal",
                    "summary": [{"type": "summary_text", "text": "Plan."}],
                    "encrypted_content": "enc-1"
                },
                {"type": "compaction", "encrypted_content": "cmp-1"},
                {
                    "type": "message", "id": "msg-1", "status": "completed", "role": "assistant",
                    "phase": "commentary", "annotations": [{"type": "url_citation"}],
                    "content": [{"type": "output_text", "text": "Calling tool."}]
                },
                {
                    "type": "function_call", "call_id": "call-1", "name": "mock_tool",
                    "arguments": "{\"name\":\"Alice\"}"
                }
            ]
        });
        let turn2 = serde_json::json!({
            "id": "resp-2", "created_at": 0, "model": "gpt-5",
            "usage": {"input_tokens": 20, "output_tokens": 8, "total_tokens": 28},
            "output": [{
                "type": "message", "id": "msg-2", "status": "completed", "role": "assistant",
                "content": [{"type": "output_text", "text": "Done!"}]
            }]
        });
        let make_client = |client, model: &str| OpenAIClient {
            client,
            config: OpenAIConfig {
                api_key: "test".into(),
                model: model.into(),
                ..OpenAIConfig::default()
            },
        };
        let tool: Vec<Box<dyn crate::llm::tools::Tool>> = vec![Box::new(MockTool {
            call_count: Arc::default(),
        })];
        let http = RecordingSequentialMockHttpClient::new([turn1, turn2.clone()]);
        let res = make_client(http.clone(), "gpt-5")
            .send_message(&ChatRequest {
                message: "First".into(),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let in_loop_prefix = http.requests()[1]["input"].as_array().unwrap().clone();

        let reloaded: Vec<ChatHistoryItem> =
            serde_json::from_str(&serde_json::to_string(&res.history_additions).unwrap()).unwrap();
        let mut history = vec![ChatHistoryItem {
            role: MessageRole::User,
            content: vec![ChatHistoryContent::Text("First".into())],
            native: None,
        }];
        history.extend(reloaded);

        let http_reload = RecordingSequentialMockHttpClient::new([turn2]);
        make_client(http_reload.clone(), "gpt-6.1-sol")
            .send_message(&ChatRequest {
                chat_history: history,
                message: "Follow-up".into(),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let replayed = http_reload.requests()[0]["input"]
            .as_array()
            .unwrap()
            .clone();

        test_eq!(&replayed[..in_loop_prefix.len()], &in_loop_prefix[..]);
        assert!(replayed[1].get("created_by").is_none());
        test_eq!(replayed[1]["encrypted_content"], "enc-1");
        test_eq!(replayed[2]["type"], "compaction");
        test_eq!(replayed[3]["phase"], "commentary");
    }
}
