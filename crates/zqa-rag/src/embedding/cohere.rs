//! Functions, structs, and trait implementations for interacting with the Cohere API. This module
//! includes support for embedding only.

use std::borrow::Cow;
use std::pin::Pin;
use std::sync::Arc;

use arrow_schema::{DataType, Field};
use lancedb::embeddings::EmbeddingFunction;
use serde::{Deserialize, Serialize};

use super::common::{
    DocumentEmbeddings, Embed, EmbeddingApiResponse, QueryEmbedding, embed_query_async,
};
use crate::capabilities::EmbeddingProvider;
use crate::embedding::common::compute_embeddings_async;
use crate::http_client::{HttpClient, ReqwestClient};
use crate::llm::errors::LLMError;

/// A client for Cohere's embeddings API.
#[derive(Debug, Clone)]
pub(crate) struct CohereClient<T: HttpClient = ReqwestClient> {
    /// The HTTP client. The generic parameter allows for mocking in tests.
    pub(crate) client: T,
    /// Configuration for the Cohere client.
    pub(crate) config: crate::config::CohereConfig,
}

impl<T> CohereClient<T>
where
    T: HttpClient + Default + Clone,
{
    /// Creates a new CohereClient instance with provided configuration
    #[must_use]
    pub(crate) fn with_config(config: crate::config::CohereConfig) -> Self {
        Self {
            client: T::default(),
            config,
        }
    }
}

impl<T: HttpClient + Clone> CohereClient<T> {
    /// The `output_dimension` to request for the configured model.
    ///
    /// # Returns
    ///
    /// The configured dimensions, or `None` for Embed v3 models, which have fixed widths and
    /// reject `output_dimension`.
    ///
    /// # Errors
    ///
    /// * [`LLMError::GenericLLMError`] - If a fixed-width model is configured with other dimensions
    fn output_dimension(&self) -> Result<Option<u32>, LLMError> {
        let model = self.config.embedding_model.as_str();
        let embedding_dims = self.config.embedding_dims as u32;

        // Embed v3 models have fixed widths and do not support output_dimension.
        let fixed_dims = match model {
            "embed-english-v3.0" | "embed-multilingual-v3.0" => Some(1024),
            "embed-english-light-v3.0" | "embed-multilingual-light-v3.0" => Some(384),
            _ => None,
        };
        match fixed_dims {
            Some(expected_dims) if embedding_dims != expected_dims => {
                Err(LLMError::GenericLLMError(format!(
                    "Cohere model {model} requires {expected_dims} embedding dimensions, got {embedding_dims}"
                )))
            }
            Some(_) => Ok(None),
            None => Ok(Some(embedding_dims)),
        }
    }

    /// Embed `source` as `input_type` ("search_document" or "search_query"), with the usage
    /// Cohere reported.
    ///
    /// # Errors
    ///
    /// * [`LLMError::TimeoutError`] - If the HTTP request times out
    /// * [`LLMError::CredentialError`] - If the API returns 401 or 403 status
    /// * [`LLMError::HttpStatusError`] - If the API returns other unsuccessful HTTP status codes
    /// * [`LLMError::NetworkError`] - If a network connectivity error occurs
    /// * [`LLMError::DeserializationError`] - If the API response cannot be parsed
    /// * [`LLMError::InvalidHeaderError`] - If header values cannot be parsed
    /// * [`LLMError::GenericLLMError`] - If a fixed-width model is configured with other dimensions, other HTTP
    ///   errors occur, or Arrow array creation fails
    async fn embed_texts(
        &self,
        source: Arc<dyn arrow_array::Array>,
        input_type: &'static str,
    ) -> Result<DocumentEmbeddings, LLMError> {
        // For a non-trial API key, Cohere's RPM is 2000 and the Embed model has a 128k context
        // window. It does not appear that there is a TPM limit. In theory, we could therefore send
        // 2000 requests spread over 1 minute (so 30 requests/second), each with one input.
        const BATCH_SIZE: usize = 30;
        const WAIT_AFTER_REQUEST_S: u64 = 0;

        let config = &self.config;
        let model = config.embedding_model.as_str();
        let output_dimension = self.output_dimension()?;

        compute_embeddings_async::<CohereEmbedRequest, CohereAIResponse, _>(
            source,
            COHERE_EMBEDDING_URL,
            &config.api_key,
            self.client.clone(),
            |texts| CohereEmbedRequest {
                texts,
                model: model.to_string(),
                input_type: input_type.into(),
                output_dimension,
                // Requesting float vectors explicitly for newer APIs; ignored by older
                embedding_types: Some(vec!["float".into()]),
            },
            EmbeddingProvider::Cohere.as_str().to_string(),
            BATCH_SIZE,
            WAIT_AFTER_REQUEST_S,
            config.embedding_dims,
            config.max_concurrent_requests,
            config.max_retries,
        )
        .await
    }

    /// Embed `source` synchronously, for LanceDB's [`EmbeddingFunction`].
    ///
    /// # Errors
    ///
    /// The same as [`Self::embed_texts`]:
    ///
    /// * [`LLMError::TimeoutError`] - If the HTTP request times out
    /// * [`LLMError::CredentialError`] - If the API returns 401 or 403 status
    /// * [`LLMError::HttpStatusError`] - If the API returns other unsuccessful HTTP status codes
    /// * [`LLMError::NetworkError`] - If a network connectivity error occurs
    /// * [`LLMError::DeserializationError`] - If the API response cannot be parsed
    /// * [`LLMError::InvalidHeaderError`] - If header values cannot be parsed
    /// * [`LLMError::GenericLLMError`] - If a fixed-width model is configured with other dimensions, other HTTP
    ///   errors occur, or Arrow array creation fails
    fn compute_embeddings_internal(
        &self,
        source: Arc<dyn arrow_array::Array>,
        input_type: &'static str,
    ) -> Result<Arc<dyn arrow_array::Array>, LLMError> {
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(self.embed_texts(source, input_type))
        })
        .map(|embeddings| embeddings.embeddings)
    }
}

impl<T: HttpClient + Clone + std::fmt::Debug> Embed for CohereClient<T> {
    fn embed_query<'a>(
        &'a self,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<QueryEmbedding, LLMError>> + Send + 'a>> {
        Box::pin(async move {
            let request = CohereEmbedRequest {
                texts: vec![query.to_owned()],
                model: self.config.embedding_model.clone(),
                input_type: "search_query".into(),
                output_dimension: self.output_dimension()?,
                embedding_types: Some(vec!["float".into()]),
            };

            embed_query_async::<_, CohereAIResponse>(
                COHERE_EMBEDDING_URL,
                &self.config.api_key,
                &self.client,
                &request,
                self.config.max_retries,
            )
            .await
        })
    }

    fn embed_documents(
        &self,
        texts: Arc<dyn arrow_array::Array>,
    ) -> Pin<Box<dyn Future<Output = Result<DocumentEmbeddings, LLMError>> + Send + '_>> {
        Box::pin(self.embed_texts(texts, "search_document"))
    }
}

/// The Cohere embeddings endpoint.
const COHERE_EMBEDDING_URL: &str = "https://api.cohere.com/v2/embed";

/// A request to the Cohere embeddings API.
#[derive(Serialize, Debug)]
struct CohereEmbedRequest {
    texts: Vec<String>,
    model: String,
    input_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    output_dimension: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    embedding_types: Option<Vec<String>>,
}

/// The embeddings returned by the Cohere API.
#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct CohereAIEmbeddings {
    /// The embeddings, returned as a vector of floats for each text.
    float: Vec<Vec<f32>>,
}

/// The units Cohere billed for a request.
#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct CohereBilledUnits {
    /// Input tokens billed. The API types this as a number, not an integer.
    input_tokens: Option<f64>,
}

/// Request metadata returned by the Cohere API.
#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct CohereMeta {
    billed_units: Option<CohereBilledUnits>,
}

/// Represents a successful response from the Cohere embeddings API.
#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct CohereAISuccess {
    embeddings: CohereAIEmbeddings,
    meta: Option<CohereMeta>,
}

/// Represents an error response from the Cohere embeddings API.
#[derive(Serialize, Deserialize, Debug)]
pub(crate) struct CohereAIError {
    message: String,
}

#[derive(Serialize, Deserialize, Debug)]
#[serde(untagged)]
enum CohereAIResponse {
    Success(CohereAISuccess),
    Error(CohereAIError),
}

impl EmbeddingApiResponse for CohereAIResponse {
    type Success = CohereAISuccess;
    type Error = CohereAIError;

    fn is_success(&self) -> bool {
        matches!(self, Self::Success(_))
    }

    fn get_embeddings(self) -> Option<Vec<Vec<f32>>> {
        match self {
            CohereAIResponse::Error(_) => None,
            CohereAIResponse::Success(res) => Some(res.embeddings.float),
        }
    }

    fn get_error_message(self) -> Option<String> {
        match self {
            CohereAIResponse::Error(err) => Some(err.message),
            CohereAIResponse::Success(_) => None,
        }
    }

    fn get_input_tokens(&self) -> Option<u32> {
        let CohereAIResponse::Success(res) = self else {
            return None;
        };
        let tokens = res.meta.as_ref()?.billed_units.as_ref()?.input_tokens?;

        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Some(tokens.round() as u32)
    }
}

impl<T: HttpClient + Clone + std::fmt::Debug> EmbeddingFunction for CohereClient<T> {
    fn name(&self) -> &'static str {
        "Cohere"
    }

    fn source_type(&self) -> Result<Cow<'_, DataType>, lancedb::Error> {
        Ok(Cow::Owned(DataType::Utf8))
    }

    fn dest_type(&self) -> Result<Cow<'_, DataType>, lancedb::Error> {
        Ok(Cow::Owned(DataType::FixedSizeList(
            Arc::new(Field::new("item", DataType::Float32, true)),
            self.config.embedding_dims as i32,
        )))
    }

    fn compute_source_embeddings(
        &self,
        source: Arc<dyn arrow_array::Array>,
    ) -> Result<Arc<dyn arrow_array::Array>, lancedb::Error> {
        match self.compute_embeddings_internal(source, "search_document") {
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
        match self.compute_embeddings_internal(input, "search_query") {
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
    use std::sync::Arc;

    use arrow_array::Array;
    use dotenv::dotenv;
    use lancedb::embeddings::EmbeddingFunction;
    use serde_json::json;
    use zqa_macros::{test_eq, test_ok};

    use super::CohereClient;
    use crate::config::CohereConfig;
    use crate::constants::DEFAULT_COHERE_EMBEDDING_DIM;
    use crate::embedding::common::Embed;
    use crate::http_client::{
        ConcurrencyTrackingMockHttpClient, RecordingSequentialMockHttpClient, ReqwestClient,
    };
    use crate::llm::errors::LLMError;

    /// Build an `embed-v4.0` config with 256 dimensions and the given request limits.
    fn embed_v4_config(max_concurrent_requests: usize, max_retries: usize) -> CohereConfig {
        CohereConfig {
            api_key: "test-key".into(),
            embedding_model: "embed-v4.0".into(),
            embedding_dims: 256,
            reranker: String::new(),
            max_concurrent_requests,
            max_retries,
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn test_failed_batch_keeps_successful_batches() {
        // A failed batch becomes null entries without discarding or reordering the batches that
        // succeeded, whether the provider returns an error status or a body that is not JSON.
        let batch_response = json!({"embeddings": {"float": vec![vec![0.5_f32; 256]; 30]}});
        let http_client = RecordingSequentialMockHttpClient::from_status_bodies([
            (200, batch_response.to_string()),
            (502, String::from("<html>502 Bad Gateway</html>")),
            (200, String::from("<html>not JSON</html>")),
            (
                200,
                json!({"embeddings": {"float": [vec![0.25_f32; 256]]}}).to_string(),
            ),
        ]);
        let client = CohereClient {
            client: http_client.clone(),
            config: embed_v4_config(1, 0),
        };
        // Row 31 is empty, so it keeps its zero vector even though its batch fails.
        let mut texts = vec!["configured input"; 91];
        texts[31] = "";
        let input = Arc::new(arrow_array::StringArray::from(texts));
        let embeddings = client.compute_source_embeddings(input).unwrap();
        let vectors = arrow_array::cast::as_fixed_size_list_array(&embeddings);
        let values = vectors
            .values()
            .as_any()
            .downcast_ref::<arrow_array::Float32Array>()
            .unwrap()
            .values();
        test_eq!(vectors.len(), 91);
        test_eq!(http_client.requests().len(), 4);
        let (first, rest) = values.split_at(30 * 256);
        let (_, last) = rest.split_at(60 * 256);
        assert!(first.iter().all(|v| (v - 0.5).abs() < f32::EPSILON));
        assert!((0..91).all(|row| vectors.is_null(row) == (row != 31 && (30..90).contains(&row))));
        assert!(rest[256..512].iter().all(|v| v.abs() < f32::EPSILON));
        assert!(last.iter().all(|v| (v - 0.25).abs() < f32::EPSILON));

        // A rejected API key fails every batch, so it stops the run, without sending the remaining
        // batches, instead of zero-filling.
        let http_client = RecordingSequentialMockHttpClient::from_status_bodies([
            (200, batch_response.to_string()),
            (401, String::from("invalid api token")),
            (200, batch_response.to_string()),
        ]);
        let client = CohereClient {
            client: http_client.clone(),
            config: embed_v4_config(1, 0),
        };
        let input = Arc::new(arrow_array::StringArray::from(vec!["configured input"; 90]));
        let result = client.compute_embeddings_internal(input, "search_document");
        assert!(matches!(result, Err(LLMError::CredentialError(_))));
        test_eq!(http_client.requests().len(), 2);
    }

    #[tokio::test]
    async fn test_embed_documents_reads_billed_units() {
        let config = CohereConfig {
            api_key: "test-key".into(),
            embedding_model: "embed-v4.0".into(),
            embedding_dims: 4,
            reranker: String::new(),
            max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: crate::constants::DEFAULT_MAX_RETRIES,
        };
        let embeddings = json!({"float": [vec![0.5; 4], vec![0.5; 4]]});
        let client = CohereClient {
            client: RecordingSequentialMockHttpClient::new([
                json!({"embeddings": embeddings, "meta": {"billed_units": {"input_tokens": 5}}}),
                json!({"embeddings": embeddings}),
            ]),
            config,
        };
        let texts = || -> Arc<dyn arrow_array::Array> {
            Arc::new(arrow_array::StringArray::from(vec!["a", "b"]))
        };

        let reported = client.embed_documents(texts()).await.unwrap();
        test_eq!(reported.embeddings.len(), 2);
        test_eq!(reported.input_tokens, Some(5));

        let unreported = client.embed_documents(texts()).await.unwrap();
        test_eq!(unreported.input_tokens, None);

        // 32 texts take two batches of 30 and 2. One request at a time keeps the responses in
        // batch order.
        let batch = |n: usize| json!({"float": vec![vec![0.5; 4]; n]});
        let client = CohereClient {
            client: RecordingSequentialMockHttpClient::new([
                json!({"embeddings": batch(30), "meta": {"billed_units": {"input_tokens": 60}}}),
                json!({"embeddings": batch(2), "meta": {"billed_units": {"input_tokens": 4}}}),
                json!({"embeddings": batch(30), "meta": {"billed_units": {"input_tokens": 60}}}),
                json!({"embeddings": batch(2)}),
            ]),
            config: CohereConfig {
                max_concurrent_requests: 1,
                ..client.config
            },
        };
        let texts = || -> Arc<dyn arrow_array::Array> {
            Arc::new(arrow_array::StringArray::from(vec!["a"; 32]))
        };

        let summed = client.embed_documents(texts()).await.unwrap();
        test_eq!(summed.embeddings.len(), 32);
        test_eq!(summed.input_tokens, Some(64));

        let partly_unreported = client.embed_documents(texts()).await.unwrap();
        test_eq!(partly_unreported.input_tokens, None);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn test_configured_embeddings() {
        for (embedding_model, embedding_dims, output_dimension) in [
            ("embed-v4.0", 256, Some(json!(256))),
            ("embed-english-v3.0", 1024, None),
            ("embed-english-light-v3.0", 384, None),
        ] {
            let config = CohereConfig {
                api_key: "test-key".into(),
                embedding_model: embedding_model.into(),
                embedding_dims,
                reranker: String::new(),
                max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: crate::constants::DEFAULT_MAX_RETRIES,
            };
            let response = json!({"embeddings": {"float": [vec![0.5; config.embedding_dims]]}});
            let query_response = json!({
                "embeddings": {"float": [vec![0.5; config.embedding_dims]]},
                "meta": {"billed_units": {"input_tokens": 3}}
            });
            let http_client = RecordingSequentialMockHttpClient::new([
                response.clone(),
                response,
                query_response,
            ]);
            let client = CohereClient {
                client: http_client.clone(),
                config: config.clone(),
            };

            for input_type in ["search_document", "search_query"] {
                let input = Arc::new(arrow_array::StringArray::from(vec!["configured input"]));

                let embeddings = if input_type == "search_document" {
                    client.compute_source_embeddings(input)
                } else {
                    client.compute_query_embeddings(input)
                }
                .unwrap();

                let vector = arrow_array::cast::as_fixed_size_list_array(&embeddings);
                let dest_type = client.dest_type().unwrap();

                test_eq!(vector.len(), 1);
                test_eq!(vector.value_length(), config.embedding_dims as i32);
                test_eq!(embeddings.data_type(), dest_type.as_ref());
            }

            let query_embedding = client.embed_query("configured input").await.unwrap();
            test_eq!(query_embedding.embedding.len(), config.embedding_dims);
            test_eq!(query_embedding.input_tokens, Some(3));

            let requests = http_client.requests();
            test_eq!(requests.len(), 3);

            for (request, input_type) in
                requests
                    .iter()
                    .zip(["search_document", "search_query", "search_query"])
            {
                test_eq!(request["model"], config.embedding_model);
                test_eq!(request.get("output_dimension"), output_dimension.as_ref());
                test_eq!(request["input_type"], input_type);
            }
        }

        // Batches are requested concurrently, up to the configured limit.
        let batch_response = json!({"embeddings": {"float": vec![vec![0.5_f32; 256]; 30]}});
        let http_client =
            ConcurrencyTrackingMockHttpClient::new(std::iter::repeat_n(batch_response, 4));
        let client = CohereClient {
            client: http_client.clone(),
            config: embed_v4_config(2, crate::constants::DEFAULT_MAX_RETRIES),
        };
        let input = Arc::new(arrow_array::StringArray::from(vec![
            "configured input";
            120
        ]));
        let embeddings = client.compute_source_embeddings(input).unwrap();
        test_eq!(embeddings.len(), 120);
        test_eq!(http_client.peak_in_flight(), 2);

        let http_client = RecordingSequentialMockHttpClient::new::<serde_json::Value>([]);
        let client = CohereClient {
            client: http_client.clone(),
            config: CohereConfig {
                api_key: "test-key".into(),
                embedding_model: "embed-english-v3.0".into(),
                embedding_dims: 256,
                reranker: String::new(),
                max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: crate::constants::DEFAULT_MAX_RETRIES,
            },
        };
        let input = Arc::new(arrow_array::StringArray::from(vec!["configured input"]));
        let error = client.compute_source_embeddings(input).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("requires 1024 embedding dimensions, got 256")
        );
        test_eq!(http_client.requests(), Vec::<serde_json::Value>::new());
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

        let client = CohereClient::<ReqwestClient>::with_config(crate::config::test_env::cohere());
        let embeddings = client.compute_embeddings_internal(Arc::new(array), "search_document");

        test_ok!(embeddings);

        let embeddings = embeddings.unwrap();
        let vector = arrow_array::cast::as_fixed_size_list_array(&embeddings);

        test_eq!(vector.len(), 6);
        test_eq!(vector.value_length(), DEFAULT_COHERE_EMBEDDING_DIM as i32);
    }
}
