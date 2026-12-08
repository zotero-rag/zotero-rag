use std::pin::Pin;
use std::time::Instant;

use http::HeaderMap;
use serde::{Deserialize, Serialize};

use crate::embedding::cohere::CohereClient;
use crate::http_client::HttpClient;
use crate::llm::errors::LLMError;
use crate::pricing::BilledUsage;
use crate::reranking::common::{Rerank, Reranked};

#[derive(Serialize)]
struct CohereRerankRequest<'a> {
    model: String,
    query: String,
    top_n: Option<usize>,
    documents: &'a [&'a str],
}

#[derive(Clone, Deserialize)]
struct CohereRerankedDocument {
    index: usize,
}

/// The units Cohere billed for a rerank request. Rerank 3.5 and 4 are billed in search units,
/// and Rerank 5 in input tokens. The API types both as numbers, not integers.
#[derive(Deserialize)]
struct CohereRerankBilledUnits {
    search_units: Option<f64>,
    input_tokens: Option<f64>,
}

#[derive(Deserialize)]
struct CohereRerankMeta {
    billed_units: Option<CohereRerankBilledUnits>,
}

#[derive(Deserialize)]
struct CohereRerankResponse {
    results: Vec<CohereRerankedDocument>,
    /// Request metadata, which the API marks optional.
    meta: Option<CohereRerankMeta>,
}

impl<T: HttpClient> Rerank for CohereClient<T> {
    fn rerank<'a>(
        &'a self,
        items: &'a [&str],
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Reranked, LLMError>> + Send + 'a>> {
        Box::pin(async move {
            const RERANK_API_URL: &str = "https://api.cohere.com/v2/rerank";

            let config = &self.config;
            let request = CohereRerankRequest {
                model: config.reranker.clone(),
                query: query.into(),
                top_n: None,
                documents: items,
            };

            let mut headers = HeaderMap::new();
            headers.insert(
                "Authorization",
                format!("Bearer {}", config.api_key).parse()?,
            );
            headers.insert("Content-Type", "application/json".parse()?);
            headers.insert("Accept", "application/json".parse()?);

            let start_time = Instant::now();
            let response = self
                .client
                .post_json(RERANK_API_URL, headers, &request)
                .await?;

            let status = response.status();
            let body = response.text().await?;
            log::debug!("Cohere rerank request took {:.1?}", start_time.elapsed());
            if !status.is_success() {
                return Err(LLMError::from_status(status, body));
            }

            let cohere_response: CohereRerankResponse =
                serde_json::from_str(&body).map_err(|e| {
                    log::warn!("Error deserializing Cohere reranker response: {e}");
                    LLMError::DeserializationError(e.to_string())
                })?;

            let billed_units = cohere_response.meta.and_then(|meta| meta.billed_units);

            // A token-billed model may also report `search_units: 0`, which would price it at zero.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let usage = billed_units.and_then(|units| {
                match (units.search_units.filter(|&n| n > 0.0), units.input_tokens) {
                    (Some(search_units), _) => {
                        Some(BilledUsage::SearchUnits(search_units.round() as u32))
                    }
                    (None, Some(input_tokens)) => {
                        Some(BilledUsage::InputTokens(input_tokens.round() as u32))
                    }
                    (None, None) => None,
                }
            });

            Ok(Reranked {
                indices: cohere_response
                    .results
                    .iter()
                    .map(|result| result.index)
                    .collect(),
                usage,
            })
        })
    }
}

#[cfg(test)]
mod tests {
    use dotenv::dotenv;
    use zqa_macros::{test_eq, test_ok};

    use super::CohereClient;
    use crate::config::CohereConfig;
    use crate::http_client::{ReqwestClient, SequentialMockHttpClient};
    use crate::llm::errors::LLMError;
    use crate::pricing::BilledUsage;
    use crate::reranking::common::Rerank;

    #[tokio::test]
    async fn test_rerank_reads_billed_units() {
        let results = serde_json::json!([{"index": 1}, {"index": 0}]);
        let client = CohereClient {
            client: SequentialMockHttpClient::from_bodies(
                [
                    serde_json::json!({
                        "results": results,
                        "meta": {"billed_units": {"search_units": 1}}
                    }),
                    serde_json::json!({
                        "results": results,
                        "meta": {"billed_units": {"input_tokens": 192}}
                    }),
                    serde_json::json!({
                        "results": results,
                        "meta": {"billed_units": {"search_units": 0, "input_tokens": 192}}
                    }),
                    serde_json::json!({"results": results}),
                ]
                .map(|body| body.to_string()),
            ),
            config: CohereConfig {
                api_key: "test-key".into(),
                embedding_model: String::new(),
                embedding_dims: 0,
                reranker: "test-reranker".into(),
                max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: crate::constants::DEFAULT_MAX_RETRIES,
            },
        };

        for expected in [
            Some(BilledUsage::SearchUnits(1)),
            Some(BilledUsage::InputTokens(192)),
            Some(BilledUsage::InputTokens(192)),
            None,
        ] {
            let reranked = client.rerank(&["a", "b"], "a query").await.unwrap();
            test_eq!(reranked.indices, vec![1, 0]);
            test_eq!(reranked.usage, expected);
        }
    }

    #[tokio::test]
    async fn test_rerank_classifies_error_statuses() {
        for (status, is_credential_error) in [(401, true), (403, true), (500, false)] {
            let client = CohereClient {
                client: SequentialMockHttpClient::from_status_bodies([(
                    status,
                    String::from("request rejected"),
                )]),
                config: CohereConfig {
                    api_key: "test-key".into(),
                    embedding_model: String::new(),
                    embedding_dims: 0,
                    reranker: "test-reranker".into(),
                    max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                    max_retries: crate::constants::DEFAULT_MAX_RETRIES,
                },
            };

            let result = client.rerank(&["a document"], "a query").await;
            if is_credential_error {
                assert!(matches!(result, Err(LLMError::CredentialError(_))));
            } else {
                assert!(matches!(result, Err(LLMError::HttpStatusError(_))));
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn test_rerank() {
        dotenv().ok();

        let array = ["Hello, World!", "A second string", "A third string"];
        let query = "A string";

        let client = CohereClient::<ReqwestClient>::with_config(crate::config::test_env::cohere());
        let reranked = client.rerank(&array, query).await;

        test_ok!(reranked);

        let reranked = reranked.unwrap();
        test_eq!(reranked.indices.len(), array.len());
        assert!(reranked.usage.is_some());
    }
}
