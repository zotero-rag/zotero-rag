use std::collections::HashSet;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use schemars::{JsonSchema, schema_for};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc::UnboundedSender;
use tokio::task::JoinSet;
use zqa_rag::llm::base::ChatRequest;
use zqa_rag::llm::factory::LLMClient;
use zqa_rag::llm::tools::Tool;

use crate::cli::prompts::{get_extraction_prompt, get_extraction_system_prompt};
use crate::state::UsageMetadata;
use crate::store::common::ZoteroStore;
use crate::tools::retrieval::RETRIEVAL_TOOL_NAME;
use crate::utils::library::ZoteroItem;

pub(crate) const SUMMARIZATION_TOOL_NAME: &str = "summarization_tool";

/// A tool to summarize Zotero papers with a specified ID.
#[derive(Debug, Clone)]
pub(crate) struct SummarizationTool<T: ZoteroStore> {
    pub(crate) llm_client: LLMClient,
    /// Backend for searching stored Zotero papers.
    pub(crate) store: Arc<T>,
    /// Channel to send priced usage stats over.
    pub(crate) cost_tx: UnboundedSender<UsageMetadata>,
}

impl<T> SummarizationTool<T>
where
    T: ZoteroStore,
{
    /// Create a new [`SummarizationTool`] instance, given an LLM client and a backend.
    pub fn new(
        llm_client: LLMClient,
        store: Arc<T>,
        cost_tx: UnboundedSender<UsageMetadata>,
    ) -> Self {
        Self {
            llm_client,
            store,
            cost_tx,
        }
    }
}

/// The input to `SummarizationTool`.
#[derive(Debug, Deserialize, JsonSchema)]
pub(crate) struct SummarizationToolInput {
    /// The query to choose relevant passages from the papers.
    query: String,
    /// The set of IDs of papers to summarize.
    ids: Vec<String>,
}

impl<T> Tool for SummarizationTool<T>
where
    T: ZoteroStore + 'static,
{
    fn name(&self) -> String {
        SUMMARIZATION_TOOL_NAME.into()
    }

    fn description(&self) -> String {
        format!(
            "Given paper IDs from `{RETRIEVAL_TOOL_NAME}` and a query, returns passages from each \
             paper most relevant to the query. Call after `{RETRIEVAL_TOOL_NAME}` and pass all \
             promising IDs in one call; papers are processed in parallel."
        )
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(SummarizationToolInput)
    }

    /// Executes the summarization tool by fetching passages for the given paper IDs
    /// and summarizing each one in parallel using the configured LLM client.
    ///
    /// # Arguments
    ///
    /// * `args` - A JSON value deserializable into [`SummarizationToolInput`], containing
    ///   a query string and a list of Zotero item IDs to summarize.
    ///
    /// # Returns
    ///
    /// A JSON object with a `"summaries"` key mapping to a list of summary strings,
    /// one per successfully processed paper, and an `"errors"` key mapping to a list
    /// of error messages for papers that were not found, had no extractable text, or
    /// failed to summarize. PDFs with no text, such as scans, are reported in `"errors"`
    /// without calling the LLM.
    fn call(
        &self,
        args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + '_>> {
        let store = Arc::clone(&self.store);
        let llm_client = self.llm_client.clone();
        Box::pin(async move {
            let input: SummarizationToolInput =
                serde_json::from_value(args).map_err(|e| format!("Invalid arguments: {e}"))?;

            let results: Vec<ZoteroItem> = store
                .get_items_by_keys(&input.ids)
                .await
                .map_err(|e| format!("Search failed: {e}"))?;
            log::debug!(
                "Summarization retrieval: requested_ids={}, found_papers={}",
                input.ids.len(),
                results.len()
            );

            let mut errors = Vec::new();
            {
                let found_keys: HashSet<&str> = results
                    .iter()
                    .map(|item| item.metadata.library_key.as_str())
                    .collect();
                let mut reported_missing: HashSet<&str> = HashSet::new();
                for id in &input.ids {
                    if !found_keys.contains(id.as_str()) && reported_missing.insert(id.as_str()) {
                        errors.push(format!(
                            "No paper with item ID {id} was found in the library"
                        ));
                    }
                }
            }

            let mut set = JoinSet::new();

            for item in results {
                let text = item.text;
                let metadata = item.metadata;

                if text.trim().is_empty() {
                    errors.push(format!(
                        "The PDF with item ID {} has no extractable text",
                        metadata.library_key
                    ));
                    continue;
                }

                let client = llm_client.clone();
                let query_cloned = input.query.clone();

                set.spawn(async move {
                    let request = ChatRequest {
                        chat_history: Vec::new(),
                        max_tokens: None,
                        message: get_extraction_prompt(&query_cloned, &text, &metadata),
                        system_prompt: Some(get_extraction_system_prompt().to_owned()),
                        reasoning: client.get_reasoning_config(),
                        tools: None, // We ARE the tool :3
                        on_event: None,
                        tool_iteration_limit: None,
                    };

                    let result = client.send_message(&request).await;
                    (metadata.library_key, result)
                });
            }

            let mut summaries = Vec::new();

            while let Some(task_result) = set.join_next().await {
                match task_result {
                    Ok((_, Ok(response))) => {
                        summaries.push(response.text());

                        let _ = self.cost_tx.send(
                            UsageMetadata::from_rag_usage(
                                &response.usage,
                                self.llm_client.get_provider(),
                                self.llm_client.get_model_name(),
                            )
                            .await,
                        );
                    }
                    Ok((library_key, Err(e))) => {
                        log::warn!(
                            "Summarization failed for {library_key}: {}",
                            zqa_rag::logging::preview(&e)
                        );
                        errors.push(format!("Failed to summarize item ID {library_key}: {e}"));
                    }
                    Err(e) => {
                        log::warn!(
                            "Summarization task failed: {}",
                            zqa_rag::logging::preview(&e)
                        );
                        errors.push(format!("Summarization task failed: {e}"));
                    }
                }
            }

            log::debug!(
                "Summarization completed: successes={}, failures={}",
                summaries.len(),
                errors.len()
            );
            Ok(json!({
                "summaries": summaries,
                "errors": errors
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::pin::pin;
    use std::sync::Arc;
    use std::time::Duration;

    use async_trait::async_trait;
    use serde_json::json;
    use serial_test::serial;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::{Mutex, oneshot};
    use zqa_macros::{test_contains, test_eq, test_ok};
    use zqa_rag::config::{LLMClientConfig, OllamaConfig};
    use zqa_rag::providers::registry::provider_registry;
    use zqa_rag::reranking::common::RerankProviderConfig;

    use super::*;
    use crate::cli::errors::CLIError;
    use crate::common::test_support::{TestPaths, get_config, make_zotero_item};
    use crate::config::MockConfig;
    use crate::store::common::{PaperMatch, VectorSearchStats};
    use crate::store::lance::LanceZoteroStore;
    use crate::utils::library::ZoteroItemMetadata;

    fn make_tool(llm_responses: Vec<String>) -> SummarizationTool<LanceZoteroStore> {
        // These tests don't check usage, so the receiver is dropped and sends are discarded.
        let (cost_tx, _) = tokio::sync::mpsc::unbounded_channel();
        make_tool_with_uri(llm_responses, None, cost_tx)
    }

    /// Like [`make_tool`], but optionally pins the store to an explicit database URI. Tests that
    /// actually query the store must pass `Some(uri)` so they read their own isolated database
    /// rather than the process-global `LANCEDB_URI` — that's what keeps them safe to run in
    /// parallel. Tests that never touch the store can use [`make_tool`].
    fn make_tool_with_uri(
        llm_responses: Vec<String>,
        db_uri: Option<&str>,
        cost_tx: UnboundedSender<UsageMetadata>,
    ) -> SummarizationTool<LanceZoteroStore> {
        let config = get_config(MockConfig {
            responses: llm_responses,
        });
        let client = provider_registry()
            .create_llm(&config.get_generation_config().unwrap())
            .unwrap();
        let embedding_config = config.get_embedding_config().unwrap();
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("library_key", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("pdf_text", arrow_schema::DataType::Utf8, false),
        ]));
        let mut store = LanceZoteroStore::from_schema(embedding_config, schema);
        if let Some(uri) = db_uri {
            store = store.with_uri(uri);
        }
        SummarizationTool::new(client, Arc::new(store), cost_tx)
    }

    #[test]
    fn test_name() {
        let tool = make_tool(vec![]);
        test_eq!(tool.name(), SUMMARIZATION_TOOL_NAME);
    }

    #[test]
    fn test_description() {
        let tool = make_tool(vec![]);
        test_eq!(
            tool.description(),
            format!(
                "Given paper IDs from `{RETRIEVAL_TOOL_NAME}` and a query, returns passages from each \
                 paper most relevant to the query. Call after `{RETRIEVAL_TOOL_NAME}` and pass all \
                 promising IDs in one call; papers are processed in parallel."
            )
        );
    }

    #[test]
    fn test_parameters_schema() {
        let tool = make_tool(vec![]);
        let schema = tool.parameters();

        // The schema should be a valid JSON schema for SummarizationToolInput
        let schema_json = serde_json::to_value(&schema).unwrap();

        // Check that required fields are present in the schema
        if let Some(properties) = schema_json.get("properties").and_then(|p| p.as_object()) {
            assert!(properties.contains_key("query"));
            assert!(properties.contains_key("ids"));
        } else {
            panic!("Schema should have properties object");
        }
    }

    #[test]
    fn test_input_deserialization() {
        // Test valid input
        let valid_json = json!({
            "query": "What is the main contribution?",
            "ids": ["id1", "id2", "id3"]
        });

        let input: Result<SummarizationToolInput, _> = serde_json::from_value(valid_json);
        assert!(input.is_ok());
        let input = input.unwrap();
        test_eq!(input.query, "What is the main contribution?");
        test_eq!(input.ids, vec!["id1", "id2", "id3"]);

        // Test missing query field
        let invalid_json = json!({
            "ids": ["id1", "id2"]
        });
        let input: Result<SummarizationToolInput, _> = serde_json::from_value(invalid_json);
        assert!(input.is_err());

        // Test missing ids field
        let invalid_json = json!({
            "query": "test query"
        });
        let input: Result<SummarizationToolInput, _> = serde_json::from_value(invalid_json);
        assert!(input.is_err());

        // Test empty ids array (should be valid)
        let valid_json = json!({
            "query": "test query",
            "ids": []
        });
        let input: Result<SummarizationToolInput, _> = serde_json::from_value(valid_json);
        test_ok!(input);
        test_eq!(input.unwrap().ids, Vec::<String>::new());
    }

    #[tokio::test]
    async fn test_call_invalid_args() {
        let tool = make_tool(vec![]);

        // Test with invalid JSON
        let invalid_args = json!({
            "invalid_field": "value"
        });

        let result = tool.call(invalid_args).await;
        assert!(result.is_err());
        test_contains!(result.unwrap_err(), "Invalid arguments");
    }

    #[tokio::test]
    async fn test_call_with_empty_ids() {
        let tool = make_tool(vec![]);

        // Test with empty IDs array
        let args = json!({
            "query": "test query",
            "ids": []
        });

        let result = tool.call(args).await;
        // This should succeed and return empty results
        test_ok!(result);

        let response = result.unwrap();
        let summaries = response.get("summaries").unwrap().as_array().unwrap();
        let errors = response.get("errors").unwrap().as_array().unwrap();

        // Should have no summaries since no papers were provided
        test_eq!(summaries.len(), 0);
        // Should have no errors since the operation succeeded
        test_eq!(errors.len(), 0);
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_call_successful_summarization() {
        // Set up an isolated test database with the toy library's data.
        let paths = TestPaths::new();
        let mut setup_ctx = paths.context(vec![]);

        let setup_result = paths.process(None, &mut setup_ctx).await;
        assert!(setup_result.is_ok(), "Failed to set up test database");

        let blank = make_zotero_item("BLANK", "BLANK", " \n ");
        setup_ctx.store.upsert_items(vec![blank]).await.unwrap();

        let (cost_tx, mut cost_rx) = tokio::sync::mpsc::unbounded_channel();
        let tool = make_tool_with_uri(
            vec![
                r"<title>Some title</title>
            <authors>Last, Name</authors>
            <reference>Some reference</reference>
            <excerpt>foobar</excerpt>
            "
                .into(),
            ],
            Some(&paths.db_uri),
            cost_tx,
        );

        let args = json!({
            "query": "What is the main contribution of this paper?",
            "ids": ["5KWS383N", "BLANK"]  // The first is a known working test ID
        });
        let result = tool.call(args).await;
        test_ok!(result);

        let response = result.unwrap();
        assert!(
            response.get("summaries").is_some(),
            "Response should contain 'summaries' field"
        );
        assert!(
            response.get("errors").is_some(),
            "Response should contain 'errors' field"
        );

        let summaries = response.get("summaries").unwrap().as_array().unwrap();
        let errors = response.get("errors").unwrap().as_array().unwrap();

        // Only the PDF with text is summarized; the blank one is reported.
        test_eq!(summaries.len(), 1);
        test_eq!(errors.len(), 1);
        test_contains!(errors[0].as_str().unwrap(), "BLANK");

        // The mock client reports no tokens, so only the number of updates is checked.
        let usage_updates = std::iter::from_fn(|| cost_rx.try_recv().ok()).count();
        assert_eq!(
            usage_updates,
            summaries.len(),
            "Expected one usage update per summary"
        );

        // Verify summary content
        let summary = summaries[0].as_str().unwrap();
        assert!(
            summary.contains("<title>"),
            "Summary should contain title tag"
        );
        assert!(summary.len() > 50, "Summary should be substantial");
        dbg!(&summary[..100.min(summary.len())]);
    }

    struct InMemoryStore {
        items: Vec<ZoteroItem>,
    }

    #[async_trait]
    impl ZoteroStore for InMemoryStore {
        type StoreError = CLIError;
        type Metadata = ();

        async fn exists(&self) -> bool {
            true
        }

        async fn get_metadata(&self) -> Result<(), CLIError> {
            Ok(())
        }

        async fn update_item_metadata(&self, _: &[ZoteroItemMetadata]) -> Result<(), CLIError> {
            unreachable!()
        }

        async fn existing_item_metadata(&self) -> Result<Vec<ZoteroItemMetadata>, CLIError> {
            unreachable!()
        }

        async fn library_keys(&self) -> Result<Vec<String>, CLIError> {
            unreachable!()
        }

        async fn vector_search(
            &self,
            _: String,
            _: usize,
            _: Option<&RerankProviderConfig>,
        ) -> Result<(Vec<PaperMatch>, VectorSearchStats), CLIError> {
            unreachable!()
        }

        async fn upsert_items(&self, _: Vec<ZoteroItem>) -> Result<(), CLIError> {
            unreachable!()
        }

        async fn vector_search_raw(
            &self,
            _: &str,
            _: usize,
        ) -> Result<(Vec<ZoteroItem>, Option<u32>), CLIError> {
            unreachable!()
        }

        async fn get_items_by_keys(&self, keys: &[String]) -> Result<Vec<ZoteroItem>, CLIError> {
            Ok(self
                .items
                .iter()
                .filter(|item| keys.contains(&item.metadata.library_key))
                .cloned()
                .collect())
        }

        async fn delete_by_library_keys(&self, _: &[String]) -> Result<(), CLIError> {
            unreachable!()
        }

        async fn dedup_by_title(&self) -> Result<usize, CLIError> {
            unreachable!()
        }
    }

    async fn read_http_request_body(stream: &mut tokio::net::TcpStream) -> String {
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 1024];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF before HTTP headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };

        let headers = std::str::from_utf8(&buf[..header_end]).unwrap();
        let content_length: usize = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .unwrap_or(0);

        while buf.len() - header_end < content_length {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF before HTTP body");
            buf.extend_from_slice(&tmp[..n]);
        }

        String::from_utf8(buf[header_end..header_end + content_length].to_vec()).unwrap()
    }

    #[serial]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_call_reports_missing_ids_failed_key_and_streams_costs() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let (release_slow_tx, release_slow_rx) = oneshot::channel::<()>();
        let release_slow_rx = Arc::new(Mutex::new(Some(release_slow_rx)));

        let server_rx = Arc::clone(&release_slow_rx);
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let slow_rx = Arc::clone(&server_rx);
                tokio::spawn(async move {
                    let body = read_http_request_body(&mut stream).await;
                    let (status, response_body) = if body.contains("Paper FAIL") {
                        (
                            "500 Internal Server Error",
                            r#"{"error":{"type":"api_error","message":"provider failure"}}"#,
                        )
                    } else if body.contains("Paper SLOW") {
                        let rx = slow_rx.lock().await.take();
                        if let Some(rx) = rx {
                            let _ = rx.await;
                        }
                        (
                            "200 OK",
                            r#"{"id":"s1","type":"message","role":"assistant","model":"test-model","stop_reason":"end_turn","stop_sequence":null,"content":[{"type":"text","text":"Slow summary"}],"usage":{"input_tokens":30,"output_tokens":10}}"#,
                        )
                    } else {
                        (
                            "200 OK",
                            r#"{"id":"g1","type":"message","role":"assistant","model":"test-model","stop_reason":"end_turn","stop_sequence":null,"content":[{"type":"text","text":"Good summary"}],"usage":{"input_tokens":15,"output_tokens":7}}"#,
                        )
                    };

                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                        response_body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                });
            }
        });

        let state_dir = tempfile::tempdir().unwrap();
        std::fs::write(state_dir.path().join("pricing_cache.json"), "{}").unwrap();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.path()))], async {
            let client = provider_registry()
                .create_llm(&LLMClientConfig::Ollama(OllamaConfig {
                    model: "test-model".into(),
                    base_url,
                    max_tokens: 128,
                    max_retries: 0,
                    ..OllamaConfig::default()
                }))
                .unwrap();

            let store = Arc::new(InMemoryStore {
                items: vec![
                    make_zotero_item("GOOD", "GOOD", "Some useful paper content."),
                    make_zotero_item("FAIL", "FAIL", "Paper that triggers an error."),
                    make_zotero_item("BLANK", "BLANK", "  \n\t "),
                    make_zotero_item("SLOW", "SLOW", "Paper that stays in flight."),
                ],
            });

            // Phase 1: missing IDs are reported (deduplicated, in order), blank PDFs are
            // reported, and failed LLM calls name the failing paper's library key.
            let (cost_tx, mut cost_rx) = tokio::sync::mpsc::unbounded_channel();
            let tool = SummarizationTool::new(client.clone(), Arc::clone(&store), cost_tx);

            let response = tool
                .call(json!({
                    "query": "What is the main result?",
                    "ids": ["GOOD", "MISSING_A", "BLANK", "MISSING_A", "FAIL", "MISSING_B"]
                }))
                .await
                .unwrap();

            let summaries = response["summaries"].as_array().unwrap();
            let errors: Vec<&str> = response["errors"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| v.as_str().unwrap())
                .collect();

            test_eq!(summaries.len(), 1);
            test_eq!(summaries[0].as_str().unwrap(), "Good summary");
            test_eq!(errors.len(), 4);
            test_contains!(errors[0], "MISSING_A");
            test_contains!(errors[1], "MISSING_B");
            test_contains!(errors[2], "BLANK");
            test_contains!(errors[3], "FAIL");

            let usage = cost_rx.try_recv().unwrap();
            test_eq!(usage.input_tokens, 15);
            test_eq!(usage.output_tokens, 7);
            assert!(cost_rx.try_recv().is_err());

            // Phase 2: completed summaries send their cost immediately via `join_next`, so
            // cancelling while another summary is still running preserves completed costs.
            let (cost_tx, mut cost_rx) = tokio::sync::mpsc::unbounded_channel();
            let tool = SummarizationTool::new(client, store, cost_tx);

            let received = tokio::time::timeout(Duration::from_secs(5), async {
                let mut call = pin!(tool.call(json!({
                    "query": "What is the main result?",
                    "ids": ["GOOD", "SLOW"]
                })));
                tokio::select! {
                    res = &mut call => panic!("call completed while SLOW was blocked: {res:?}"),
                    usage = cost_rx.recv() => usage.expect("completed summary should emit usage"),
                }
            })
            .await
            .expect("finished summary cost should arrive before SLOW completes");

            test_eq!(received.input_tokens, 15);
            test_eq!(received.output_tokens, 7);
            let _ = release_slow_tx.send(());
        })
        .await;

        server.abort();
    }
}
