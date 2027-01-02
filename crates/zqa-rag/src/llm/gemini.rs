//! Functions, structs, and trait implementations for interacting with the Gemini API. This module
//! includes support for both text generation and embedding, and tool calling is supported. Text
//! generation uses the stateless mode of the Interactions API: see
//! <https://ai.google.dev/gemini-api/docs/interactions>.

use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};

use super::base::ChatRequest;
use super::errors::LLMError;
use crate::clients::gemini::GeminiClient;
use crate::constants::DEFAULT_GEMINI_REASONING_EFFORT;
use crate::http_client::HttpClient;
use crate::llm::base::{
    AgenticClient, ApiFlavor, ChatHistoryContent, ChatHistoryItem, FrameHash, MessageRole,
    ModelRef, ProviderTurn, RawProviderResponse, ReasoningConfig, ReasoningEffort, ToolCallRequest,
    send_generation_request,
};
use crate::llm::tools::{GEMINI_SCHEMA_KEY, SerializedTool};
use crate::pricing::ModelUsage;
use crate::providers::ProviderId;
use crate::requests::exponential_backoff_delay;

/// A content item inside a step. Only text is requested from or sent to the API.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum GeminiContentItem {
    Text {
        text: String,
    },
    /// Content types we do not request, such as images. These are dropped.
    #[serde(other)]
    Unsupported,
}

/// One step of an interaction. The conversation history is sent as a list of steps, and the
/// response returns the steps the model generated, which must be replayed unchanged (including
/// `thought` signatures) on later turns.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub(crate) enum GeminiStep {
    UserInput {
        content: Vec<GeminiContentItem>,
    },
    ModelOutput {
        #[serde(default)]
        content: Vec<GeminiContentItem>,
    },
    Thought {
        /// Opaque representation of the model's reasoning state.
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        /// Thought summaries, present when `thinking_summaries` is enabled.
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        summary: Vec<GeminiContentItem>,
    },
    FunctionCall {
        /// A unique ID for the function call
        id: String,
        /// The name of the tool (function) to call
        name: String,
        /// The function parameters
        arguments: serde_json::Value,
        #[serde(skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    FunctionResult {
        /// The ID of the corresponding function call
        call_id: String,
        /// The name of the function
        name: String,
        /// The function response in JSON format
        result: serde_json::Value,
    },
    /// Step types we do not request, such as built-in tool calls. These are dropped.
    #[serde(other)]
    Unsupported,
}

/// One step in a Gemini Interactions request input: either a typed canonical step or a verbatim
/// raw step projected from a captured response.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum GeminiHistoryStep {
    Step(GeminiStep),
    Raw(serde_json::Value),
}

impl From<ChatHistoryItem> for Vec<GeminiStep> {
    fn from(value: ChatHistoryItem) -> Self {
        value
            .content
            .into_iter()
            .filter_map(|c| match c {
                ChatHistoryContent::Text(text) => {
                    let content = vec![GeminiContentItem::Text { text }];
                    Some(match value.role {
                        MessageRole::User | MessageRole::Tool => GeminiStep::UserInput { content },
                        MessageRole::Assistant => GeminiStep::ModelOutput { content },
                    })
                }
                ChatHistoryContent::Reasoning(text) => {
                    (!text.is_empty()).then_some(GeminiStep::ModelOutput {
                        content: vec![GeminiContentItem::Text { text }],
                    })
                }
                ChatHistoryContent::ToolCallRequest(tool_call) => Some(GeminiStep::FunctionCall {
                    id: tool_call.id,
                    name: tool_call.tool_name,
                    arguments: tool_call.args,
                    signature: None,
                }),
                ChatHistoryContent::ToolCallResponse(tool_res) => {
                    // Wrap the result in an object with a "result" field if it's not already an
                    // object. Gemini reads a failure from an "error" field.
                    let result = match tool_res.result {
                        Ok(result) if result.is_object() => result,
                        Ok(result) => serde_json::json!({ "result": result }),
                        Err(error) => serde_json::json!({ "error": error }),
                    };

                    Some(GeminiStep::FunctionResult {
                        call_id: tool_res.id,
                        name: tool_res.tool_name,
                        result,
                    })
                }
            })
            .collect()
    }
}

/// Map a reasoning effort to a Gemini `thinking_level` (`low`, `medium`, `high`, or `xhigh`). `xhigh` and
/// `max` are mapped down to `high` for models before the Gemini 4 series (and Helium), since Google's
/// highest documented level for those is `high`, and `minimal` is mapped up to `low`, since only some
/// Flash models support it. For models that support `xhigh`, only `max` is remapped down.
///
/// An explicit effort takes precedence over the token budget. If neither is set, Gemini uses
/// [`DEFAULT_GEMINI_REASONING_EFFORT`].
/// An unrecognized effort leaves the level up to the model.
///
/// # Arguments
///
/// * `model` - The model string.
/// * `reasoning` - The provider-neutral reasoning config.
///
/// # Returns
///
/// The Gemini thinking level, or `None` to use the model's default.
fn gemini_thinking_level(model: &str, reasoning: &ReasoningConfig) -> Option<&'static str> {
    let budget_effort = reasoning
        .effort
        .is_none()
        .then_some(reasoning.max_tokens)
        .flatten()
        .map(|b| ReasoningEffort::from_budget(b).to_string());

    // Maintainers: for reference, here's Google's docs on the supported levels per model:
    // https://aistudio.google.com/docs/thinking#thinking-levels
    match reasoning.effort.as_deref().or(budget_effort.as_deref()) {
        None => Some(DEFAULT_GEMINI_REASONING_EFFORT),
        Some("none") => {
            log::warn!(
                "Gemini does not consistently support disabled thinking; using low effort instead."
            );
            Some("low")
        }
        // NOTE: Technically, Gemini Helium and some older models such as Gemini 3.6 Flash and
        // Gemini 3.5 Flash Lite support "minimal", but in general, there's no real reason for a
        // user to use those models (or minimal on Helium).
        Some("minimal" | "low") => Some("low"),
        Some("medium") => Some("medium"),
        Some("high") => Some("high"),
        Some("xhigh" | "max") => {
            // For now, only the Gemini 4+ models support `xhigh`. We can't always rely on there
            // being a "version" number, since Helium for some reason uses `gemini-helium`; since
            // there are only three such models, we'll use hard-coded values for now.
            // TODO: Based on future model strings, update this.
            if ["helium", "hydrogen", "neon"]
                .into_iter()
                .any(|m| model.contains(m))
            {
                Some("xhigh")
            } else {
                Some("high")
            }
        }
        _ => None,
    }
}

/// Optional text generation configuration
#[derive(Serialize, Clone)]
struct GeminiGenerationConfig {
    #[serde(skip_serializing_if = "Option::is_none")]
    max_output_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_level: Option<&'static str>,
    /// `"auto"` to return thought summaries, which are only requested when reasoning is configured.
    #[serde(skip_serializing_if = "Option::is_none")]
    thinking_summaries: Option<&'static str>,
    /// `"none"` on the last turn of a tool loop, so the tools stay in the request (keeping the
    /// prompt cache) but cannot be called.
    #[serde(skip_serializing_if = "Option::is_none")]
    tool_choice: Option<&'static str>,
}

/// A function declaration in the format the Interactions API expects.
#[derive(Serialize, Clone)]
struct GeminiTool<'a> {
    r#type: &'static str,
    #[serde(flatten)]
    tool: SerializedTool<'a>,
}

/// The request body for text generation
#[derive(Serialize, Clone)]
struct GeminiRequestBody<'a> {
    model: &'a str,
    input: &'a [GeminiHistoryStep],
    #[serde(skip_serializing_if = "Option::is_none")]
    system_instruction: Option<&'a str>,
    generation_config: GeminiGenerationConfig,
    #[serde(skip_serializing_if = "Option::is_none")]
    tools: Option<Vec<GeminiTool<'a>>>,
    /// The full history is sent on every turn, so the interaction is not stored server-side.
    store: bool,
}

/// Usage received from the Gemini Interactions API.
#[derive(Default, Serialize, Deserialize, Clone)]
#[serde(default)]
struct GeminiUsage {
    #[serde(rename = "total_input_tokens")]
    input: u32,
    #[serde(rename = "total_cached_tokens")]
    cached: u32,
    #[serde(rename = "total_output_tokens")]
    output: u32,
    #[serde(rename = "total_thought_tokens")]
    thought: u32,
}

impl From<GeminiUsage> for ModelUsage {
    fn from(val: GeminiUsage) -> Self {
        ModelUsage {
            input_tokens: val.input,
            input_cache_read: val.cached,
            // The Gemini API doesn't distinguish between cache reads and writes, and only gives
            // us one number.
            input_cache_written: 0,
            // Gemini reports thought tokens separately from output tokens, but bills them at the
            // output rate. Other providers already include reasoning in their output count.
            output_tokens: val.output + val.thought,
            reasoning_tokens: val.thought,
        }
    }
}

/// Interaction response from the Gemini API.
#[derive(Serialize, Deserialize, Clone)]
struct GeminiResponseBody {
    #[serde(default)]
    model: Option<String>,
    status: String,
    #[serde(default)]
    steps: Vec<GeminiStep>,
    #[serde(default)]
    usage: GeminiUsage,
}

/// Convert Gemini response steps into provider-agnostic `ChatHistoryContent` items.
///
/// Tool results and user input should never appear in API responses; if encountered, they are
/// ignored with a warning.
fn map_response_to_chat_contents(steps: &[GeminiStep]) -> Vec<ChatHistoryContent> {
    fn texts(content: &[GeminiContentItem]) -> impl Iterator<Item = String> + '_ {
        content.iter().filter_map(|item| match item {
            GeminiContentItem::Text { text } => Some(text.clone()),
            GeminiContentItem::Unsupported => None,
        })
    }

    steps
        .iter()
        .flat_map(|step| match step {
            GeminiStep::ModelOutput { content } => {
                texts(content).map(ChatHistoryContent::Text).collect()
            }
            GeminiStep::Thought { summary, .. } => texts(summary)
                .filter(|text| !text.is_empty())
                .map(ChatHistoryContent::Reasoning)
                .collect(),
            GeminiStep::FunctionCall {
                id,
                name,
                arguments,
                ..
            } => vec![ChatHistoryContent::ToolCallRequest(ToolCallRequest {
                id: id.clone(),
                tool_name: name.clone(),
                args: arguments.clone(),
            })],
            GeminiStep::UserInput { .. } | GeminiStep::FunctionResult { .. } => {
                log::warn!(
                    "Got a user input or tool result step from the API response. This is not expected, and will be ignored."
                );

                Vec::new()
            }
            GeminiStep::Unsupported => {
                log::warn!("Got an unsupported step type from the API response; ignoring it.");

                Vec::new()
            }
        })
        .collect()
}

/// Whether an error response body says the model generated a tool call that could not be parsed.
/// The Interactions API reports this as an HTTP error rather than a `failed` interaction, so it
/// needs its own check to be retried. A new attempt usually produces a valid call.
///
/// # Arguments
///
/// * `body` - The error response body.
///
/// # Returns
///
/// `true` if the body is a JSON error with the code `malformed_tool_call`.
fn is_malformed_tool_call(body: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(body)
        .is_ok_and(|value| value["error"]["code"] == "malformed_tool_call")
}

/// Retain only text items inside a `content` or `summary` array on a raw Gemini step.
fn retain_supported_content_items(
    step: &mut serde_json::Map<String, serde_json::Value>,
    key: &str,
) {
    if let Some(items) = step.get_mut(key).and_then(serde_json::Value::as_array_mut) {
        items.retain(|item| item.get("type").and_then(serde_json::Value::as_str) == Some("text"));
    }
}

/// Project a raw Gemini Interactions API response body into replayable input steps.
///
/// Preserves `thought`, `model_output`, and `function_call` steps verbatim (including opaque
/// `signature` fields on both `thought` and `function_call`) while dropping unsupported step types
/// and non-text content items.
fn project_gemini_response(response: &serde_json::Value) -> Vec<GeminiHistoryStep> {
    let Some(steps) = response.get("steps").and_then(serde_json::Value::as_array) else {
        return Vec::new();
    };

    steps
        .iter()
        .filter_map(|step| {
            let mut obj = step.as_object()?.clone();
            match obj.get("type").and_then(serde_json::Value::as_str)? {
                "model_output" => {
                    retain_supported_content_items(&mut obj, "content");
                    Some(GeminiHistoryStep::Raw(serde_json::Value::Object(obj)))
                }
                "thought" => {
                    retain_supported_content_items(&mut obj, "summary");
                    Some(GeminiHistoryStep::Raw(serde_json::Value::Object(obj)))
                }
                "function_call" => Some(GeminiHistoryStep::Raw(serde_json::Value::Object(obj))),
                _ => None,
            }
        })
        .collect()
}

impl<T: HttpClient> AgenticClient for GeminiClient<T> {
    type HistoryItem = GeminiHistoryStep;
    const SCHEMA_KEY: &'static str = GEMINI_SCHEMA_KEY;
    const API_FLAVOR: ApiFlavor = ApiFlavor::GeminiInteractions;

    fn project_history_item(
        &self,
        item: &ChatHistoryItem,
        _current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        if item.role == MessageRole::Assistant
            && let Some(native) = &item.native
            && native.origin.provider == ProviderId::Gemini
            && native.origin.api == Self::API_FLAVOR
            && native.origin.matches_model_with(&self.config.model, |m| {
                m.strip_prefix("models/").unwrap_or(m)
            })
        {
            return project_gemini_response(&native.response);
        }

        Vec::<GeminiStep>::from(item.clone())
            .into_iter()
            .map(GeminiHistoryStep::Step)
            .collect()
    }

    fn build_initial_history(
        &self,
        request: &ChatRequest<'_>,
        current_frame: &FrameHash,
    ) -> Vec<Self::HistoryItem> {
        let mut steps: Vec<GeminiHistoryStep> = request
            .chat_history
            .iter()
            .flat_map(|item| self.project_history_item(item, current_frame))
            .collect();

        steps.push(GeminiHistoryStep::Step(GeminiStep::UserInput {
            content: vec![GeminiContentItem::Text {
                text: request.message.clone(),
            }],
        }));

        steps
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
        let max_retries = config.max_retries;

        let mut headers = HeaderMap::new();
        headers.insert("content-type", "application/json".parse()?);
        headers.insert("x-goog-api-key", config.api_key.parse()?);

        let request = GeminiRequestBody {
            model: &config.model,
            input: history,
            system_instruction: system_prompt,
            generation_config: GeminiGenerationConfig {
                max_output_tokens: max_tokens,
                thinking_level: reasoning.and_then(|r| gemini_thinking_level(&config.model, r)),
                thinking_summaries: reasoning.map(|_| "auto"),
                tool_choice: (tools.is_some() && !allow_tool_calls).then_some("none"),
            },
            tools: tools.map(|tools| {
                tools
                    .iter()
                    .map(|tool| GeminiTool {
                        r#type: "function",
                        tool: tool.clone(),
                    })
                    .collect()
            }),
            store: false,
        };

        let url = "https://generativelanguage.googleapis.com/v1beta/interactions";
        let mut usage = Vec::new();
        let mut attempt = 0;
        loop {
            let (response, raw_response): (GeminiResponseBody, _) =
                match send_generation_request(&self.client, &request, &headers, url, max_retries)
                    .await
                {
                    Err(LLMError::HttpStatusError(body))
                        if attempt < max_retries && is_malformed_tool_call(&body) =>
                    {
                        log::warn!("Gemini generated a malformed tool call; retrying generation");
                        tokio::time::sleep(exponential_backoff_delay(attempt)).await;
                        attempt += 1;
                        continue;
                    }
                    result => result?,
                };
            usage.push(response.usage.into());

            let status = response.status;
            if status == "failed" && attempt < max_retries {
                log::warn!("Gemini interaction failed; retrying generation");
                // Retry this turn before executing tools or modifying the conversation history.
                tokio::time::sleep(exponential_backoff_delay(attempt)).await;
                attempt += 1;
                continue;
            }

            // Skip unsupported steps before mapping; `texts()` already ignores unsupported items.
            let mut steps = response.steps;
            steps.retain(|step| *step != GeminiStep::Unsupported);

            let contents = map_response_to_chat_contents(&steps);
            let has_output = contents.iter().any(|content| match content {
                ChatHistoryContent::Text(text) => !text.is_empty(),
                ChatHistoryContent::ToolCallRequest(_) => true,
                ChatHistoryContent::Reasoning(_) | ChatHistoryContent::ToolCallResponse(_) => false,
            });
            if status == "completed" && !has_output && attempt < max_retries {
                // The model sometimes finishes a turn without any output; a new attempt usually
                // produces one. Truncated or cancelled turns are not retried, since a retry under
                // the same limits would likely end the same way.
                log::warn!("Gemini completed without any output; retrying generation");
                tokio::time::sleep(exponential_backoff_delay(attempt)).await;
                attempt += 1;
                continue;
            }

            // `incomplete` means the output was cut off, e.g. by `max_output_tokens`.
            if !matches!(
                status.as_str(),
                "completed" | "requires_action" | "incomplete"
            ) || !has_output
            {
                return Err(LLMError::GenerationError {
                    provider: "Gemini",
                    finish_reason: status,
                });
            }

            let served_model = response.model.unwrap_or_else(|| config.model.clone());

            return Ok(ProviderTurn {
                raw: Some(RawProviderResponse {
                    origin: ModelRef::from_turn(
                        ProviderId::Gemini,
                        Self::API_FLAVOR,
                        &config.model,
                        served_model,
                    ),
                    body: raw_response,
                }),
                contents,
                usage,
            });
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

    use super::*;
    use crate::clients::gemini::GeminiClient;
    use crate::config::GeminiConfig;
    use crate::constants::DEFAULT_GEMINI_EMBEDDING_DIM;
    use crate::events::AgentEvent;
    use crate::http_client::{MockHttpClient, RecordingSequentialMockHttpClient, ReqwestClient};
    use crate::llm::base::{AgenticClient, ChatHistoryItem, ChatRequest, ContentType};
    use crate::llm::tools::test_utils::MockTool;

    /// Empty thoughts produce no display block, while other text retains its content and order.
    #[test]
    fn empty_thoughts_are_omitted_from_display() {
        let steps: Vec<GeminiStep> = serde_json::from_value(serde_json::json!([
            {"type": "thought", "signature": "opaque"},
            {"type": "thought", "summary": [{"type": "text", "text": "Check the sources.\nThey agree."}]},
            {"type": "model_output", "content": [
                {"type": "text", "text": "The answer."},
                {"type": "text", "text": "More detail."}
            ]},
            {"type": "model_output", "content": [
                {"type": "text", "text": ""},
                {"type": "image", "data": "opaque", "mime_type": "image/png"}
            ]},
            {"type": "google_search_call", "arguments": {}}
        ]))
        .unwrap();

        assert_eq!(
            map_response_to_chat_contents(&steps[..1]),
            [] as [ChatHistoryContent; 0]
        );
        assert_eq!(
            map_response_to_chat_contents(&steps),
            [
                ChatHistoryContent::Reasoning("Check the sources.\nThey agree.".into()),
                ChatHistoryContent::Text("The answer.".into()),
                ChatHistoryContent::Text("More detail.".into()),
                ChatHistoryContent::Text(String::new()),
            ]
        );
        test_eq!(steps[4], GeminiStep::Unsupported);
    }

    #[test]
    fn test_gemini_thinking_level() {
        for (model, effort, budget, expected) in [
            // Gemini 3.1 Pro does not support `minimal`.
            ("gemini-3.1-pro-preview", Some("minimal"), None, Some("low")),
            (
                "gemini-3.1-pro-preview",
                Some("high"),
                Some(4096),
                Some("high"),
            ),
            // Gemini 3.1 Pro caps effort at `high`.
            ("gemini-3.1-pro-preview", Some("xhigh"), None, Some("high")),
            ("gemini-3.1-pro-preview", Some("max"), None, Some("high")),
            // Gemini does not consistently support disabled thinking, so use low effort instead.
            ("gemini-3.1-pro-preview", Some("none"), None, Some("low")),
            ("gemini-3.1-pro-preview", Some("bogus"), None, None),
            ("gemini-3.1-pro-preview", None, Some(4096), Some("low")),
            ("gemini-3.1-pro-preview", None, None, Some("high")),
            // Gemini 4 Carbon does not support xhigh...
            ("gemini-4-carbon", Some("xhigh"), None, Some("high")),
            // ...but Neon, Hydrogen, and Helium do!
            ("gemini-4-neon", Some("xhigh"), None, Some("xhigh")),
            ("gemini-4-hydrogen", Some("xhigh"), None, Some("xhigh")),
            ("gemini-helium", Some("xhigh"), None, Some("xhigh")),
            ("gemini-helium", None, Some(32_001), Some("xhigh")),
        ] {
            let reasoning = ReasoningConfig {
                max_tokens: budget,
                effort: effort.map(str::to_owned),
                summary: None,
            };
            test_eq!(gemini_thinking_level(model, &reasoning), expected);
        }
    }

    #[tokio::test]
    async fn test_send_message_with_mock() {
        dotenv().ok();

        let mock_response: GeminiResponseBody = serde_json::from_value(serde_json::json!({
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Hello from Gemini!"}]}],
            "usage": {"total_input_tokens": 7, "total_output_tokens": 11, "total_thought_tokens": 22, "total_tokens": 40}
        }))
        .unwrap();

        let mock_http = MockHttpClient::new(mock_response);
        let client = GeminiClient {
            client: mock_http,
            config: crate::config::GeminiConfig::default(),
        };

        let request = ChatRequest {
            message: "foo".into(),
            chat_history: vec![ChatHistoryItem {
                role: MessageRole::Assistant,
                content: vec![ChatHistoryContent::Text("Prior".into())],
                native: None,
            }],
            max_tokens: Some(256),
            system_prompt: None,
            reasoning: None,
            tools: None,
            on_event: None,
            tool_iteration_limit: None,
        };
        let res = client.send_message(&request).await;
        test_ok!(res);
        let res = res.unwrap();
        test_eq!(res.content.len(), 1);
        if let ContentType::Text(text) = &res.content[0] {
            test_eq!(text, "Hello from Gemini!");
        } else {
            panic!("Expected Text content type");
        }
        test_eq!(res.total_usage().input_tokens, 7);
        test_eq!(res.total_usage().output_tokens, 11 + 22);
        test_eq!(res.total_usage().reasoning_tokens, 22);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn test_compute_embeddings_mock() {
        for (model, expected_values) in [
            ("gemini-embedding-2", [3.0, 4.0, 4.0, 3.0]),
            ("gemini-embedding-001", [0.6, 0.8, 0.8, 0.6]),
        ] {
            let config = GeminiConfig {
                api_key: "configured-key".into(),
                embedding_model: model.into(),
                embedding_dims: 768,
                ..GeminiConfig::default()
            };

            let mut first = vec![0.0; config.embedding_dims];
            first[..2].copy_from_slice(&[3.0, 4.0]);

            let mut second = vec![0.0; config.embedding_dims];
            second[..2].copy_from_slice(&[4.0, 3.0]);

            let first = serde_json::json!({"embedding": {"values": first}});
            let second = serde_json::json!({"embedding": {"values": second}});

            let http_client = RecordingSequentialMockHttpClient::new([
                first.clone(),
                second.clone(),
                first,
                second,
                serde_json::json!({"embedding": {"values": [1.0, 0.0, -1.0]}}),
            ]);

            let client = GeminiClient {
                client: http_client.clone(),
                config,
            };
            let dest_type = client.dest_type().unwrap();

            for is_query in [false, true] {
                let input = Arc::new(arrow_array::StringArray::from(vec!["A", "B"]));

                let embeddings = if is_query {
                    client.compute_query_embeddings(input)
                } else {
                    client.compute_source_embeddings(input)
                }
                .unwrap();

                let vector = arrow_array::cast::as_fixed_size_list_array(&embeddings);
                test_eq!(vector.len(), 2);
                test_eq!(vector.value_length(), 768);
                test_eq!(embeddings.data_type(), dest_type.as_ref());

                let values = arrow_array::cast::as_primitive_array::<arrow_array::types::Float32Type>(
                    vector.values(),
                );

                for (index, expected) in [0, 1, 768, 769].into_iter().zip(expected_values) {
                    assert!((values.value(index) - expected).abs() < f32::EPSILON);
                }
            }

            let empty = client
                .compute_source_embeddings(Arc::new(arrow_array::StringArray::from(
                    Vec::<&str>::new(),
                )))
                .unwrap();

            test_eq!(empty.len(), 0);
            test_eq!(empty.data_type(), dest_type.as_ref());

            let requests = http_client.requests();
            test_eq!(requests.len(), 4);

            let expected_model = format!("models/{model}");

            for (request, text) in requests.iter().zip(["A", "B", "A", "B"]) {
                test_eq!(request["model"], expected_model);
                test_eq!(request["content"]["parts"][0]["text"], text);

                if model == "gemini-embedding-001" {
                    test_eq!(request["outputDimensionality"], 768);
                    test_eq!(request.get("embedContentConfig"), None);
                } else {
                    test_eq!(request["embedContentConfig"]["outputDimensionality"], 768);
                    test_eq!(request.get("outputDimensionality"), None);
                }
            }

            let malformed =
                client.compute_query_embeddings(Arc::new(arrow_array::StringArray::from(vec![
                    "wrong width",
                ])));

            assert!(malformed.is_err());
            test_eq!(http_client.requests().len(), 5);
        }
    }

    #[tokio::test]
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

        let client = GeminiClient::<ReqwestClient>::with_config(crate::config::test_env::gemini());
        let embeddings = client.compute_embeddings_async(Arc::new(array)).await;

        test_ok!(embeddings);

        let embeddings = embeddings.unwrap().embeddings;
        let vector = arrow_array::cast::as_fixed_size_list_array(&embeddings);

        test_eq!(vector.len(), 6);
        test_eq!(vector.value_length(), DEFAULT_GEMINI_EMBEDDING_DIM as i32);
    }

    #[tokio::test]
    async fn test_request_works() {
        dotenv().ok();

        let client = GeminiClient::<ReqwestClient>::with_config(crate::config::test_env::gemini());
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
    async fn test_request_works_with_tools() {
        dotenv().ok();

        let client = GeminiClient::<ReqwestClient>::with_config(crate::config::test_env::gemini());
        let tool = MockTool {
            call_count: Arc::new(Mutex::new(0)),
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
    }

    const FAILED_RESPONSE: &str = r#"{
        "id": "v1_failed",
        "model": "gemini-3.1-pro-preview",
        "object": "interaction",
        "status": "failed",
        "steps": [],
        "usage": {
            "input_tokens_by_modality": [{"modality": "text", "tokens": 121}],
            "total_input_tokens": 121,
            "total_thought_tokens": 103,
            "total_tokens": 224
        }
    }"#;

    #[tokio::test(start_paused = true)]
    async fn test_generation_retry_exhaustion() {
        dotenv().ok();

        {
            let response: serde_json::Value = serde_json::from_str(FAILED_RESPONSE).unwrap();
            let max_retries = 1;
            let http_client = RecordingSequentialMockHttpClient::new(std::iter::repeat_n(
                response,
                max_retries + 1,
            ));
            let client = GeminiClient {
                client: http_client.clone(),
                config: GeminiConfig {
                    max_retries,
                    ..GeminiConfig::default()
                },
            };

            let result = client.send_message(&ChatRequest::default()).await;

            assert!(matches!(
                result,
                Err(LLMError::GenerationError { provider: "Gemini", finish_reason: reason })
                    if reason == "failed"
            ));
            let requests = http_client.requests();
            test_eq!(requests.len(), max_retries + 1);
            assert!(requests.iter().all(|request| request == &requests[0]));
        }

        // Rate-limited requests are retried up to the configured limit too, not the default.
        let max_retries = 1;
        let http_client = RecordingSequentialMockHttpClient::from_status_bodies(
            std::iter::repeat_n((429, String::from("{}")), max_retries + 1),
        );
        let client = GeminiClient {
            client: http_client.clone(),
            config: GeminiConfig {
                max_retries,
                ..GeminiConfig::default()
            },
        };

        let result = client.send_message(&ChatRequest::default()).await;

        assert!(matches!(result, Err(LLMError::HttpStatusError(_))));
        test_eq!(http_client.requests().len(), max_retries + 1);

        // A malformed tool call comes back as an HTTP error, not a `failed` interaction, and is
        // retried too. CI logs show the body but not the status, so 400 is an assumption.
        let malformed = r#"{"error":{"message":"Model generated invalid JSON syntax and the output could not be parsed.","code":"malformed_tool_call"}}"#;
        let http_client = RecordingSequentialMockHttpClient::from_status_bodies(
            std::iter::repeat_n((400, String::from(malformed)), max_retries + 1),
        );
        let client = GeminiClient {
            client: http_client.clone(),
            config: GeminiConfig {
                max_retries,
                ..GeminiConfig::default()
            },
        };

        let result = client.send_message(&ChatRequest::default()).await;

        assert!(matches!(result, Err(LLMError::HttpStatusError(_))));
        test_eq!(http_client.requests().len(), max_retries + 1);

        // A turn that completes without any output is retried, and is still an error once the
        // retries run out.
        for steps in [
            serde_json::json!([]),
            serde_json::json!([{"type": "model_output", "content": []}]),
            serde_json::json!([{"type": "model_output", "content": [{"type": "text", "text": ""}]}]),
            serde_json::json!([
                {"type": "thought", "summary": [{"type": "text", "text": "Thinking..."}]}
            ]),
        ] {
            let mut response: serde_json::Value = serde_json::from_str(FAILED_RESPONSE).unwrap();
            response["status"] = "completed".into();
            response["steps"] = steps;
            let http_client = RecordingSequentialMockHttpClient::new(std::iter::repeat_n(
                response,
                max_retries + 1,
            ));
            let client = GeminiClient {
                client: http_client.clone(),
                config: GeminiConfig {
                    max_retries,
                    ..GeminiConfig::default()
                },
            };

            let result = client.send_message(&ChatRequest::default()).await;

            assert!(matches!(
                result,
                Err(LLMError::GenerationError { provider: "Gemini", finish_reason: reason })
                    if reason == "completed"
            ));
            test_eq!(http_client.requests().len(), max_retries + 1);
        }
    }

    #[tokio::test]
    async fn test_empty_generation_is_not_success_or_retried() {
        dotenv().ok();

        for (finish_reason, steps) in [
            ("cancelled", None),
            ("incomplete", None),
            (
                "incomplete",
                Some(serde_json::json!([{"type": "model_output", "content": []}])),
            ),
            (
                "incomplete",
                Some(serde_json::json!([
                    {"type": "thought", "summary": [{"type": "text", "text": "Thinking..."}]}
                ])),
            ),
        ] {
            let mut response: serde_json::Value = serde_json::from_str(FAILED_RESPONSE).unwrap();
            response["status"] = finish_reason.into();
            match steps {
                Some(steps) => response["steps"] = steps,
                None => _ = response.as_object_mut().unwrap().remove("steps"),
            }
            let http_client = RecordingSequentialMockHttpClient::new([response]);
            let client = GeminiClient {
                client: http_client.clone(),
                config: crate::config::GeminiConfig::default(),
            };

            let result = client.send_message(&ChatRequest::default()).await;

            assert!(matches!(
                result,
                Err(LLMError::GenerationError { provider: "Gemini", finish_reason: reason })
                    if reason == finish_reason
            ));
            test_eq!(http_client.requests().len(), 1);
        }
    }

    #[tokio::test]
    async fn test_callbacks_fire_once_across_generation_retries() {
        dotenv().ok();

        let tool_call_response = serde_json::json!({
            "status": "requires_action",
            "steps": [
                {"type": "thought", "signature": "test-signature"},
                {"type": "function_call", "id": "call_1", "name": "mock_tool", "arguments": {"name": "Alice"}}
            ],
            "usage": {"total_input_tokens": 10, "total_output_tokens": 5, "total_tokens": 15}
        });
        let text_response = serde_json::json!({
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Done!"}]}],
            "usage": {"total_input_tokens": 20, "total_output_tokens": 8, "total_tokens": 28}
        });

        let call_count = Arc::new(Mutex::new(0_usize));
        let tool = MockTool {
            call_count: Arc::clone(&call_count),
        };

        let tool_call_count = Arc::new(Mutex::new(0_usize));
        let tool_call_count_cb = Arc::clone(&tool_call_count);
        let text_segments: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let text_segments_cb = Arc::clone(&text_segments);

        let request = ChatRequest {
            max_tokens: Some(1024),
            message: "Test".into(),
            system_prompt: Some("Follow the system instructions.".into()),
            tools: Some(&[Box::new(tool)]),
            on_event: Some(Arc::new(move |event| match event {
                AgentEvent::ToolCall { .. } => *tool_call_count_cb.lock().unwrap() += 1,
                AgentEvent::Text(s) => text_segments_cb.lock().unwrap().push(s.clone()),
                _ => {}
            })),
            // The second turn is the last, which forbids tool calls.
            tool_iteration_limit: Some(2),
            ..ChatRequest::default()
        };

        let failed_response: serde_json::Value = serde_json::from_str(FAILED_RESPONSE).unwrap();
        // A turn that completes without answer text or tool calls (even with a thought summary)
        // is retried like a failed one.
        let mut empty_response = failed_response.clone();
        empty_response["status"] = "completed".into();
        empty_response["steps"] = serde_json::json!([
            {"type": "thought", "summary": [{"type": "text", "text": "Abandoned thought."}]}
        ]);
        let http_client = RecordingSequentialMockHttpClient::new([
            failed_response,
            tool_call_response,
            empty_response,
            text_response,
        ]);
        let mock_client = GeminiClient {
            client: http_client.clone(),
            config: crate::config::GeminiConfig::default(),
        };
        let res = mock_client.send_message(&request).await;
        test_ok!(res);

        // Retried requests keep their own usage entries, since each one is priced on its own.
        let response = res.unwrap();
        let input_tokens: Vec<u32> = response.usage.iter().map(|u| u.input_tokens).collect();
        test_eq!(input_tokens, vec![121, 10, 121, 20]);

        let usage = response.total_usage();
        test_eq!(usage.input_tokens, 10 + 20 + 2 * 121);
        test_eq!(usage.output_tokens, 5 + 8 + 2 * 103);
        test_eq!(usage.reasoning_tokens, 2 * 103);
        test_eq!(*call_count.lock().unwrap(), 1_usize);
        let requests = http_client.requests();
        test_eq!(requests.len(), 4);
        test_eq!(&requests[0], &requests[1]);
        test_eq!(&requests[2], &requests[3]);
        assert!(
            requests[0]["generation_config"]
                .get("tool_choice")
                .is_none()
        );
        test_eq!(requests[2]["generation_config"]["tool_choice"], "none");
        test_eq!(
            &requests[2]["input"],
            &serde_json::json!([
                {"type": "user_input", "content": [{"type": "text", "text": "Test"}]},
                {"type": "thought", "signature": "test-signature"},
                {
                    "type": "function_call",
                    "id": "call_1", "name": "mock_tool", "arguments": {"name": "Alice"}
                },
                {
                    "type": "function_result",
                    "call_id": "call_1", "name": "mock_tool", "result": {"result": "Hello, Alice!"}
                }
            ])
        );

        test_eq!(*tool_call_count.lock().unwrap(), 1_usize);
        let texts = text_segments.lock().unwrap();
        test_eq!(texts.len(), 1);
        test_eq!(texts[0].as_str(), "Done!");
        for request in http_client.requests() {
            test_eq!(
                request["system_instruction"],
                "Follow the system instructions."
            );
            test_eq!(request["store"], false);
            test_eq!(request["tools"][0]["type"], "function");
            test_eq!(request["tools"][0]["name"], "mock_tool");
            test_eq!(request["tools"][0]["parameters"]["type"], "object");
        }
    }

    #[tokio::test]
    async fn test_followup_queries_work() {
        dotenv().ok();

        let client = GeminiClient::<ReqwestClient>::with_config(crate::config::test_env::gemini());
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
    async fn native_payload_replays_across_reload_and_falls_back_on_model_switch() {
        let turn1 = serde_json::json!({
            "model": "models/gemini-3.1-pro-preview",
            "status": "requires_action",
            "steps": [
                {
                    "type": "thought", "signature": "sig-thought",
                    "summary": [
                        {"type": "text", "text": "Need tool."},
                        {"type": "image", "data": "ignored"}
                    ]
                },
                {"type": "google_search_call", "arguments": {}},
                {
                    "type": "function_call", "id": "call_1", "name": "mock_tool",
                    "arguments": {"name": "Alice"}, "signature": "sig-call"
                }
            ],
            "usage": {"total_input_tokens": 10, "total_output_tokens": 5}
        });
        let turn2 = serde_json::json!({
            "model": "gemini-3.1-pro-preview",
            "status": "completed",
            "steps": [{"type": "model_output", "content": [{"type": "text", "text": "Done!"}]}],
            "usage": {"total_input_tokens": 20, "total_output_tokens": 8}
        });
        let make_client = |client, model: &str| GeminiClient {
            client,
            config: GeminiConfig {
                api_key: "test".into(),
                model: model.into(),
                ..GeminiConfig::default()
            },
        };
        let tool: Vec<Box<dyn crate::llm::tools::Tool>> = vec![Box::new(MockTool {
            call_count: Arc::default(),
        })];
        let http = RecordingSequentialMockHttpClient::new([turn1, turn2.clone()]);
        let res = make_client(http.clone(), "gemini-3.1-pro-preview")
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

        // Same model replays signed thought + function_call verbatim without unsupported steps.
        let http_same = RecordingSequentialMockHttpClient::new([turn2.clone()]);
        make_client(http_same.clone(), "gemini-3.1-pro-preview")
            .send_message(&ChatRequest {
                chat_history: history.clone(),
                message: "Follow-up".into(),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let same_input = http_same.requests()[0]["input"].as_array().unwrap().clone();
        test_eq!(&same_input[..in_loop_prefix.len()], &in_loop_prefix[..]);
        test_eq!(same_input[1]["signature"], "sig-thought");
        test_eq!(same_input[1]["summary"].as_array().unwrap().len(), 1);
        test_eq!(same_input[2]["signature"], "sig-call");

        // Different Gemini model falls back to canonical (reasoning as text, no signatures).
        let http_other = RecordingSequentialMockHttpClient::new([turn2]);
        make_client(http_other.clone(), "gemini-3.5-flash")
            .send_message(&ChatRequest {
                chat_history: history,
                message: "Follow-up".into(),
                tools: Some(&tool),
                ..ChatRequest::default()
            })
            .await
            .unwrap();
        let other_reqs = http_other.requests();
        let other_input = other_reqs[0]["input"].as_array().unwrap();
        test_eq!(other_input[1]["type"], "model_output");
        test_eq!(other_input[1]["content"][0]["text"], "Need tool.");
        test_eq!(other_input[2]["type"], "function_call");
        assert!(other_input[2].get("signature").is_none());
    }
}
