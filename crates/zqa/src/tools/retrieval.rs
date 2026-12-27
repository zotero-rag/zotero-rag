use std::path::PathBuf;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Instant;

use schemars::{JsonSchema, schema_for};
use serde::Deserialize;
use serde_json::json;
use tokio::sync::mpsc::UnboundedSender;
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::llm::tools::Tool;
use zqa_rag::pricing::BilledUsage;
use zqa_rag::reranking::common::RerankProviderConfig;

use crate::state::{UsageMetadata, get_model_usage};
use crate::store::common::{PaperMatch, ZoteroStore};
use crate::tools::summarization::SUMMARIZATION_TOOL_NAME;
use crate::utils::library::get_authors;

pub(crate) const RETRIEVAL_TOOL_NAME: &str = "retrieval_tool";
/// Number of papers returned when the model doesn't specify a limit.
const DEFAULT_RETRIEVAL_LIMIT: usize = 10;
/// Most papers one search may return. Reranking cost grows with the number of results.
const MAX_RETRIEVAL_LIMIT: usize = 50;

/// A tool to perform vector search and reranking.
#[derive(Debug)]
pub(crate) struct RetrievalTool<T>
where
    T: ZoteroStore,
{
    /// The vector store abstraction
    pub(crate) store: Arc<T>,
    /// The embedding provider config to use.
    pub(crate) embedding_config: EmbeddingProviderConfig,
    /// The reranker provider to use.
    pub(crate) reranker_config: Option<RerankProviderConfig>,
    /// Optional override for the Zotero library directory, used when enriching results with author
    /// metadata. When `None`, the path is resolved from the environment.
    pub(crate) library_path: Option<PathBuf>,
    /// Sender for the priced usage of each search.
    cost_tx: UnboundedSender<UsageMetadata>,
}

impl<T> RetrievalTool<T>
where
    T: ZoteroStore,
{
    /// Create a new instance of the [`RetrievalTool`] given a backend, reranker config, and an
    /// optional Zotero library path override (see [`RetrievalTool::library_path`]).
    pub(crate) fn new(
        store: Arc<T>,
        embedding_config: EmbeddingProviderConfig,
        reranker_provider: Option<RerankProviderConfig>,
        library_path: Option<PathBuf>,
        cost_tx: UnboundedSender<UsageMetadata>,
    ) -> Self {
        Self {
            store,
            embedding_config,
            reranker_config: reranker_provider,
            library_path,
            cost_tx,
        }
    }
}

#[derive(Deserialize, JsonSchema)]
pub struct RetrievalToolInput {
    /// Search query into LanceDB
    pub query: String,
    /// Number of papers to return. Use more for broad surveys of a topic, and fewer for targeted
    /// lookups.
    // `Option` so that an explicit `null`, which models send for optional parameters, means the
    // default instead of failing the call.
    #[schemars(default = "default_retrieval_limit")]
    #[schemars(range(min = 1, max = MAX_RETRIEVAL_LIMIT))]
    pub limit: Option<usize>,
}

/// Default for [`RetrievalToolInput::limit`] as advertised in the tool schema.
fn default_retrieval_limit() -> usize {
    DEFAULT_RETRIEVAL_LIMIT
}

impl<T> Tool for RetrievalTool<T>
where
    T: ZoteroStore + 'static,
{
    fn name(&self) -> String {
        RETRIEVAL_TOOL_NAME.into()
    }

    fn description(&self) -> String {
        format!(
            "Searches the user's Zotero library and returns the top matching papers \
             ({DEFAULT_RETRIEVAL_LIMIT} by default, up to {MAX_RETRIEVAL_LIMIT}) as metadata only: \
             title, authors, and paper ID. If a paper has other PDFs, such as supplementary \
             material, their IDs are listed too. To retrieve paper passages, call \
             `{SUMMARIZATION_TOOL_NAME}` with promising IDs."
        )
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(RetrievalToolInput)
    }

    /// Executes a vector search against LanceDB using the provided query arguments,
    /// then enriches the results with author metadata.
    ///
    /// # Arguments
    ///
    /// * `args` - A JSON value expected to deserialize into [`RetrievalToolInput`],
    ///   containing a `query` string and an optional `limit`, which is clamped to
    ///   `1..=MAX_RETRIEVAL_LIMIT`.
    ///
    /// # Returns
    ///
    /// A JSON object with a `results` key mapping to a list of formatted strings,
    /// one per matching paper (see the `Display` implementation of [`PaperMatch`]).
    /// Returns an error string if argument deserialization, vector search, or author
    /// retrieval fails.
    fn call(
        &self,
        args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + '_>> {
        let reranker_config = self.reranker_config.clone();
        let store = Arc::clone(&self.store);
        let library_path = self.library_path.clone();

        Box::pin(async move {
            let input: RetrievalToolInput =
                serde_json::from_value(args).map_err(|e| format!("Invalid arguments: {e}"))?;
            let limit = input
                .limit
                .unwrap_or(DEFAULT_RETRIEVAL_LIMIT)
                .clamp(1, MAX_RETRIEVAL_LIMIT);
            let (papers, stats) = store
                .vector_search(input.query, limit, reranker_config.as_ref())
                .await
                .map_err(|e| format!("Search failed: {e}"))?;

            // Calculate priced usage
            let mut usage = get_model_usage(
                self.embedding_config.provider_name(),
                self.embedding_config.model_name(),
                BilledUsage::InputTokens(stats.embedding_tokens),
            )
            .await;
            if let Some(reranker) = &reranker_config
                && let Some(rerank_usage) = stats.rerank_usage
            {
                usage += get_model_usage(
                    reranker.provider_name(),
                    reranker.model_name(),
                    rerank_usage,
                )
                .await;
            }

            // A send fails only when the handler is gone, and then nobody is counting.
            let _ = self.cost_tx.send(usage);

            let author_lookup_start = Instant::now();
            // While Zotero is open, this copies its database and may wait between attempts.
            let (papers, author_result) = tokio::task::spawn_blocking(move || {
                let (mut items, other_pdfs): (Vec<_>, Vec<_>) = papers
                    .into_iter()
                    .map(|paper| (paper.item, paper.other_pdfs))
                    .unzip();
                let author_result = get_authors(&mut items, library_path.as_deref());
                let papers: Vec<PaperMatch> = items
                    .into_iter()
                    .zip(other_pdfs)
                    .map(|(item, other_pdfs)| PaperMatch { item, other_pdfs })
                    .collect();

                (papers, author_result)
            })
            .await
            .map_err(|e| format!("Author lookup failed: {e}"))?;
            log::debug!(
                "Zotero author lookup took {:.2?}",
                author_lookup_start.elapsed()
            );
            author_result.map_err(|e| {
                log::warn!("Failed to get authors: {e}");
                format!("Failed to get authors: {e}")
            })?;

            let tool_results: Vec<String> = papers.iter().map(ToString::to_string).collect();

            Ok(json!({
                "results": tool_results
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::json;
    use zqa_macros::test_eq;
    use zqa_rag::constants::{
        DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
    };
    use zqa_rag::embedding::common::EmbeddingProviderConfig;

    use async_trait::async_trait;
    use zqa_rag::pricing::{PricingCacheOptions, get_model_pricing};

    use super::*;
    use crate::LanceZoteroStore;
    use crate::cli::errors::CLIError;
    use crate::store::common::VectorSearchStats;
    use crate::utils::library::{ZoteroItem, ZoteroItemMetadata};

    /// A store whose searches find nothing but report fixed usage, to test search pricing offline.
    /// It records the limit of each search.
    #[derive(Default)]
    struct ReportedUsageStore {
        limits: std::sync::Mutex<Vec<usize>>,
    }

    #[async_trait]
    impl ZoteroStore for ReportedUsageStore {
        type StoreError = CLIError;
        type Metadata = ();

        async fn vector_search(
            &self,
            _query: String,
            limit: usize,
            _reranker_config: Option<&RerankProviderConfig>,
        ) -> Result<(Vec<PaperMatch>, VectorSearchStats), CLIError> {
            self.limits.lock().unwrap().push(limit);
            Ok((
                Vec::new(),
                VectorSearchStats {
                    embedding_tokens: 7_000,
                    rerank_usage: Some(BilledUsage::SearchUnits(1)),
                },
            ))
        }

        async fn exists(&self) -> bool {
            unreachable!("search pricing does not check the store")
        }

        async fn get_metadata(&self) -> Result<(), CLIError> {
            unreachable!("search pricing does not read metadata")
        }

        async fn update_item_metadata(&self, _: &[ZoteroItemMetadata]) -> Result<(), CLIError> {
            unreachable!("search pricing does not update metadata")
        }

        async fn existing_item_metadata(&self) -> Result<Vec<ZoteroItemMetadata>, CLIError> {
            unreachable!("search pricing does not read metadata")
        }

        async fn library_keys(&self) -> Result<Vec<String>, CLIError> {
            unreachable!("search pricing does not read keys")
        }

        async fn upsert_items(&self, _items: Vec<ZoteroItem>) -> Result<(), CLIError> {
            unreachable!("search pricing does not write")
        }

        async fn vector_search_raw(
            &self,
            _query: &str,
            _limit: usize,
        ) -> Result<(Vec<ZoteroItem>, Option<u32>), CLIError> {
            unreachable!("the retrieval tool calls `vector_search`")
        }

        async fn get_items_by_keys(&self, _keys: &[String]) -> Result<Vec<ZoteroItem>, CLIError> {
            unreachable!("search pricing does not read items")
        }

        async fn delete_by_library_keys(&self, _keys: &[String]) -> Result<(), CLIError> {
            unreachable!("search pricing does not write")
        }

        async fn dedup_by_title(&self) -> Result<usize, CLIError> {
            unreachable!("search pricing does not write")
        }
    }

    fn make_tool() -> RetrievalTool<LanceZoteroStore> {
        let config = zqa_rag::config::VoyageAIConfig {
            api_key: String::new(),
            embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        };
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("library_key", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("pdf_text", arrow_schema::DataType::Utf8, false),
        ]));
        let embedding_config = EmbeddingProviderConfig::VoyageAI(config.clone());
        let store = LanceZoteroStore::from_schema(embedding_config.clone(), schema);

        // These tests don't check usage, so the receiver is dropped and sends are discarded.
        let (cost_tx, _) = tokio::sync::mpsc::unbounded_channel();
        RetrievalTool::new(
            Arc::new(store),
            embedding_config,
            Some(RerankProviderConfig::VoyageAI(config)),
            None,
            cost_tx,
        )
    }

    #[test]
    fn test_name() {
        let tool = make_tool();
        assert_eq!(tool.name(), RETRIEVAL_TOOL_NAME);
    }

    #[test]
    fn test_description() {
        let tool = make_tool();
        assert_eq!(
            tool.description(),
            format!(
                "Searches the user's Zotero library and returns the top matching papers \
                 (10 by default, up to 50) as metadata only: title, authors, and paper ID. If a \
                 paper has other PDFs, such as supplementary material, their IDs are listed too. To \
                 retrieve paper passages, call `{SUMMARIZATION_TOOL_NAME}` with promising IDs."
            )
        );
    }

    #[test]
    fn test_parameters_contains_query_field() {
        let tool = make_tool();
        let schema = tool.parameters();
        let schema_value = serde_json::to_value(&schema).unwrap();
        let properties = &schema_value["properties"];
        assert!(
            properties.get("query").is_some(),
            "Expected 'query' in parameters schema, got: {schema_value}"
        );
        let limit = &properties["limit"];
        test_eq!(limit["minimum"], json!(1));
        test_eq!(limit["maximum"], json!(MAX_RETRIEVAL_LIMIT));
        test_eq!(limit["default"], json!(DEFAULT_RETRIEVAL_LIMIT));
    }

    #[tokio::test]
    async fn test_call_returns_error_on_invalid_args() {
        let tool = make_tool();
        // Pass an object that is missing the required `query` field.
        let result = tool.call(json!({"not_query": "value"})).await;
        assert!(result.is_err(), "Expected error on invalid args");
        let err = result.unwrap_err();
        assert!(
            err.contains("Invalid arguments"),
            "Unexpected error message: {err}"
        );
    }

    #[tokio::test]
    async fn test_search_is_priced_from_reported_usage() {
        let state_dir = tempfile::tempdir().unwrap();
        // Seeding this file with a small catalog would leave every later test in this process
        // pricing against it, since the catalog is loaded once per process. So the first test to
        // price anything downloads the real one.
        let cache_path = state_dir.path().join("pricing_cache.json");

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.path()))], async {
            let embedding_config =
                EmbeddingProviderConfig::VoyageAI(zqa_rag::config::VoyageAIConfig {
                    api_key: String::new(),
                    embedding_model: "voyage-3.5".into(),
                    embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                    reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
                    max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                    max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
                });
            let reranker_config = RerankProviderConfig::Cohere(zqa_rag::config::CohereConfig {
                api_key: String::new(),
                embedding_model: String::new(),
                embedding_dims: 0,
                reranker: "rerank-v4.0-pro".into(),
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
            });
            let (cost_tx, mut cost_rx) = tokio::sync::mpsc::unbounded_channel();
            let store = Arc::new(ReportedUsageStore::default());
            let tool = RetrievalTool::new(
                Arc::clone(&store),
                embedding_config,
                Some(reranker_config),
                Some(state_dir.path().to_path_buf()),
                cost_tx,
            );

            // The query is 40,000 bytes, so the byte estimate (10,000 tokens) differs from the 7,000
            // reported. Both are large enough to price well above a microdollar.
            // The author lookup after pricing fails without a Zotero library, which is fine here.
            let _ = tool.call(json!({"query": "a".repeat(40_000)})).await;
            let usage = cost_rx.try_recv().unwrap();

            // Price against whichever catalog copy this process loaded, which may be newer.
            let cache_opts = PricingCacheOptions {
                cache_path: cache_path.clone(),
                ttl: None,
            };
            let embedding_pricing = get_model_pricing("voyageai", "voyage-3.5", Some(cache_opts))
                .await
                .unwrap();

            let cache_opts = PricingCacheOptions {
                cache_path: cache_path.clone(),
                ttl: None,
            };
            let rerank_pricing = get_model_pricing("cohere", "rerank-v4.0-pro", Some(cache_opts))
                .await
                .unwrap();

            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let to_microdollars = |usd: f64| (usd * 1_000_000.0).round() as u64;
            let embedding_cost = to_microdollars(
                embedding_pricing.estimate_billed_cost(BilledUsage::InputTokens(7_000)),
            );
            let rerank_cost =
                to_microdollars(rerank_pricing.estimate_billed_cost(BilledUsage::SearchUnits(1)));

            assert!(embedding_cost > 0 && rerank_cost > 0);
            assert_ne!(
                embedding_cost,
                to_microdollars(
                    embedding_pricing.estimate_billed_cost(BilledUsage::InputTokens(10_000))
                )
            );
            assert_eq!(usage.estimated_cost, embedding_cost + rerank_cost);

            // Embedding and reranking tokens are priced but not added to the displayed counts.
            assert_eq!(usage.input_tokens, 0);

            // A missing or null limit uses the default, and a requested one is capped.
            let _ = tool.call(json!({"query": "q", "limit": 500})).await;
            let _ = tool.call(json!({"query": "q", "limit": null})).await;
            test_eq!(
                *store.limits.lock().unwrap(),
                [
                    DEFAULT_RETRIEVAL_LIMIT,
                    MAX_RETRIEVAL_LIMIT,
                    DEFAULT_RETRIEVAL_LIMIT
                ]
            );
        })
        .await;
    }
}
