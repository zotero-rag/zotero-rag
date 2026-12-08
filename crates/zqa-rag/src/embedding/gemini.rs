use std::borrow::Cow;
use std::pin::Pin;
use std::sync::Arc;

use arrow_schema::{DataType, Field};
use futures::{StreamExt, stream};
use http::HeaderMap;
use lancedb::embeddings::EmbeddingFunction;
use serde::{Deserialize, Serialize};

use crate::clients::gemini::GeminiClient;
use crate::embedding::common::{DocumentEmbeddings, Embed, QueryEmbedding};
use crate::http_client::HttpClient;
use crate::llm::errors::LLMError;
use crate::requests::request_with_backoff;

impl<T> GeminiClient<T>
where
    T: HttpClient,
{
    /// Internal method to compute embeddings that works with LLMError
    ///
    /// # Errors
    ///
    /// * `LLMError::TimeoutError` - If the HTTP request times out
    /// * `LLMError::CredentialError` - If the API returns 401 or 403 status
    /// * `LLMError::HttpStatusError` - If the API returns other unsuccessful HTTP status codes
    /// * `LLMError::NetworkError` - If a network connectivity error occurs
    /// * `LLMError::DeserializationError` - If the API response cannot be parsed
    /// * `LLMError::GenericLLMError` - If other HTTP errors occur or Arrow array creation fails
    pub fn compute_embeddings_internal(
        &self,
        source: Arc<dyn arrow_array::Array>,
    ) -> Result<Arc<dyn arrow_array::Array>, LLMError> {
        tokio::task::block_in_place(|| {
            tokio::runtime::Handle::current().block_on(self.compute_embeddings_async(source))
        })
        .map(|embeddings| embeddings.embeddings)
    }

    /// Compute embeddings asynchronously using the Gemini API.
    ///
    /// # Arguments:
    ///
    /// * `source`: An Arrow array
    ///
    /// # Returns
    ///
    /// If successful, the embeddings for each source text, and the prompt tokens Gemini reported
    /// for them, or `None` if any response left its usage out.
    pub(crate) async fn compute_embeddings_async(
        &self,
        source: Arc<dyn arrow_array::Array>,
    ) -> Result<DocumentEmbeddings, LLMError> {
        let source_array = arrow_array::cast::as_string_array(&source);
        let texts: Vec<String> = source_array
            .iter()
            .filter_map(|s| Some(s?.to_owned()))
            .collect();
        let config = &self.config;
        let embedding_dim = config.embedding_dims;

        let embeddings: Vec<QueryEmbedding> = if texts.is_empty() {
            Vec::new()
        } else {
            let model = format!("models/{}", config.embedding_model);
            let url =
                format!("https://generativelanguage.googleapis.com/v1beta/{model}:embedContent");
            let mut headers = HeaderMap::new();
            headers.insert("content-type", "application/json".parse()?);
            headers.insert("x-goog-api-key", config.api_key.parse()?);

            let futures = texts.into_iter().map(|text| {
                let request_body =
                    GeminiEmbeddingRequest::from_text(text, model.clone(), embedding_dim);
                call_gemini_embedding_api(
                    &self.client,
                    &url,
                    &headers,
                    request_body,
                    config.max_retries,
                )
            });

            // Preserve input order so vectors remain associated with their source rows.
            let results = stream::iter(futures)
                .buffered(config.max_concurrent_requests.max(1))
                .collect::<Vec<_>>()
                .await;

            results.into_iter().collect::<Result<_, _>>()?
        };

        let input_tokens = embeddings.iter().try_fold(0_u32, |total, embedding| {
            Some(total.saturating_add(embedding.input_tokens?))
        });

        // Convert to Arrow FixedSizeListArray
        let flattened: Vec<f32> = embeddings
            .iter()
            .flat_map(|embedding| embedding.embedding.iter().copied())
            .collect();
        let values = arrow_array::Float32Array::from(flattened);

        let list_array = arrow_array::FixedSizeListArray::try_new(
            Arc::new(Field::new("item", DataType::Float32, true)),
            embedding_dim as i32,
            Arc::new(values),
            None,
        )
        .map_err(|e| {
            LLMError::GenericLLMError(format!(
                "Failed to create FixedSizeListArray in Gemini embeddings: {e}"
            ))
        })?;

        Ok(DocumentEmbeddings {
            embeddings: Arc::new(list_array),
            input_tokens,
        })
    }
}

impl<T: HttpClient + std::fmt::Debug> Embed for GeminiClient<T> {
    fn embed_query<'a>(
        &'a self,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<QueryEmbedding, LLMError>> + Send + 'a>> {
        Box::pin(async move {
            let config = &self.config;
            let model = format!("models/{}", config.embedding_model);
            let url =
                format!("https://generativelanguage.googleapis.com/v1beta/{model}:embedContent");
            let mut headers = HeaderMap::new();
            headers.insert("content-type", "application/json".parse()?);
            headers.insert("x-goog-api-key", config.api_key.parse()?);

            let request_body =
                GeminiEmbeddingRequest::from_text(query.to_owned(), model, config.embedding_dims);
            call_gemini_embedding_api(
                &self.client,
                &url,
                &headers,
                request_body,
                config.max_retries,
            )
            .await
        })
    }

    fn embed_documents(
        &self,
        texts: Arc<dyn arrow_array::Array>,
    ) -> Pin<Box<dyn Future<Output = Result<DocumentEmbeddings, LLMError>> + Send + '_>> {
        Box::pin(self.compute_embeddings_async(texts))
    }
}

/// Call the Gemini embeddings API.
///
/// # Arguments
///
/// * `client` - An `HTTPClient` implementation.
/// * `url` - The endpoint for the configured model.
/// * `headers` - Request headers containing the configured API key.
/// * `request_body` - The text, model, and output dimensions for this request.
/// * `max_retries` - The maximum number of retries for a rate-limited request.
///
/// # Returns
///
/// An embedding vector of the requested width, normalized for reduced-width Gemini Embedding 001
/// requests, with the prompt tokens Gemini reported if the response includes usage metadata.
/// See: [Google's normalization guidance](https://ai.google.dev/gemini-api/docs/embeddings#ensuring-quality-for-smaller-dimensions).
async fn call_gemini_embedding_api(
    client: &impl HttpClient,
    url: &str,
    headers: &HeaderMap,
    request_body: GeminiEmbeddingRequest,
    max_retries: usize,
) -> Result<QueryEmbedding, LLMError> {
    let res = request_with_backoff(client, url, headers, &request_body, max_retries).await?;
    let body = res.text().await?;
    let json: serde_json::Value = serde_json::from_str(&body)?;
    let parsed: GeminiEmbeddingResponse = serde_json::from_value(json)?;
    let input_tokens = parsed
        .usage_metadata
        .and_then(|usage| usage.prompt_token_count);

    let mut values = parsed.embedding.values;
    let embedding_dim = match request_body.dimensions {
        GeminiEmbeddingDimensions::OutputDimensionality(dimensions)
        | GeminiEmbeddingDimensions::EmbedContentConfig {
            output_dimensionality: dimensions,
        } => dimensions,
    };

    if values.len() != embedding_dim {
        return Err(LLMError::GenericLLMError(format!(
            "Gemini embeddings must have the requested dimension {embedding_dim}, got {}",
            values.len()
        )));
    }

    // Gemini Embedding 001 leaves reduced-width vectors unnormalized.
    const GEMINI_EMBEDDING_001_NATIVE_DIM: usize = 3072;
    if request_body.model == "models/gemini-embedding-001"
        && embedding_dim < GEMINI_EMBEDDING_001_NATIVE_DIM
    {
        let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();

        if norm > 0.0 {
            for value in &mut values {
                *value /= norm;
            }
        }
    }

    Ok(QueryEmbedding {
        embedding: values,
        input_tokens,
    })
}

/// A text part of an embedding API request
#[derive(Serialize, Deserialize)]
struct GeminiEmbeddingRequestPart {
    text: String,
}

/// Content for an embedding API request
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbeddingRequestContent {
    parts: Vec<GeminiEmbeddingRequestPart>,
}

/// A request to embed texts using the Gemini API
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbeddingRequest {
    model: String,
    content: GeminiEmbeddingRequestContent,
    #[serde(flatten)]
    dimensions: GeminiEmbeddingDimensions,
}

/// Model-specific placement of the requested Gemini embedding dimensions.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", rename_all_fields = "camelCase")]
enum GeminiEmbeddingDimensions {
    // Gemini Embedding 001 ignores the nested embedContentConfig field.
    OutputDimensionality(usize),
    EmbedContentConfig { output_dimensionality: usize },
}

impl GeminiEmbeddingRequest {
    fn from_text(text: String, model: String, embedding_dim: usize) -> Self {
        let dimensions = if model == "models/gemini-embedding-001" {
            GeminiEmbeddingDimensions::OutputDimensionality(embedding_dim)
        } else {
            GeminiEmbeddingDimensions::EmbedContentConfig {
                output_dimensionality: embedding_dim,
            }
        };

        Self {
            model,
            content: GeminiEmbeddingRequestContent {
                parts: vec![GeminiEmbeddingRequestPart { text }],
            },
            dimensions,
        }
    }
}

/// A vector containing the embeddings, returned as a nested object by Gemini's embedding API.
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbeddingVector {
    values: Vec<f32>,
}

/// Usage metadata for an embedding request. Neither the API reference nor Google's published
/// [`EmbedContentResponse` schema] marks this or its fields as required (the schema does not list
/// usage at all), so a response may leave them out.
///
/// [`EmbedContentResponse` schema]: https://github.com/googleapis/googleapis/blob/1f1c7b0dcc54db44484594a766cc90d4bc4bfd70/google/ai/generativelanguage/v1beta/generative_service.proto#L1277-L1280
///
/// See: [`EmbeddingUsageMetadata`](https://ai.google.dev/api/embeddings#EmbeddingUsageMetadata).
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbeddingUsageMetadata {
    prompt_token_count: Option<u32>,
}

/// The full embedding API response
#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
struct GeminiEmbeddingResponse {
    embedding: GeminiEmbeddingVector,
    usage_metadata: Option<GeminiEmbeddingUsageMetadata>,
}

/// Implements the LanceDB EmbeddingFunction trait for Gemini client.
impl<T: HttpClient + std::fmt::Debug> EmbeddingFunction for GeminiClient<T> {
    fn name(&self) -> &'static str {
        "Gemini"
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
    use std::sync::Arc;

    use serde_json::json;
    use zqa_macros::test_eq;

    use crate::clients::gemini::GeminiClient;
    use crate::config::GeminiConfig;
    use crate::embedding::common::Embed;
    use crate::http_client::SequentialMockHttpClient;

    #[tokio::test]
    async fn test_embed_query_reads_usage_metadata() {
        let config = GeminiConfig {
            api_key: "test-key".into(),
            model: String::new(),
            embedding_model: "gemini-embedding-2".into(),
            embedding_dims: 4,
            reasoning_effort: None,
            max_retries: 0,
            max_concurrent_requests: 1,
        };
        // Usage metadata is not required, so a response may leave it out.
        let client = GeminiClient {
            client: SequentialMockHttpClient::from_bodies([
                json!({
                    "embedding": {"values": [0.5, 0.5, 0.5, 0.5]},
                    "usageMetadata": {"promptTokenCount": 7}
                })
                .to_string(),
                json!({"embedding": {"values": [0.5, 0.5, 0.5, 0.5]}}).to_string(),
            ]),
            config,
        };

        let reported = client.embed_query("a query").await.unwrap();
        test_eq!(reported.embedding, vec![0.5; 4]);
        test_eq!(reported.input_tokens, Some(7));

        let unreported = client.embed_query("a query").await.unwrap();
        test_eq!(unreported.input_tokens, None);
    }

    #[tokio::test]
    async fn test_embed_documents_sums_usage_metadata() {
        let config = GeminiConfig {
            api_key: "test-key".into(),
            model: String::new(),
            embedding_model: "gemini-embedding-2".into(),
            embedding_dims: 4,
            reasoning_effort: None,
            max_retries: 0,
            max_concurrent_requests: 1,
        };
        let response = |tokens: Option<u32>| {
            let mut body = json!({"embedding": {"values": [0.5, 0.5, 0.5, 0.5]}});
            if let Some(tokens) = tokens {
                body["usageMetadata"] = json!({"promptTokenCount": tokens});
            }
            body.to_string()
        };
        let client = GeminiClient {
            client: SequentialMockHttpClient::from_bodies([
                response(Some(3)),
                response(Some(4)),
                response(Some(3)),
                response(None),
            ]),
            config,
        };
        let texts = || -> Arc<dyn arrow_array::Array> {
            Arc::new(arrow_array::StringArray::from(vec!["a", "b"]))
        };

        let reported = client.embed_documents(texts()).await.unwrap();
        test_eq!(reported.embeddings.len(), 2);
        test_eq!(reported.input_tokens, Some(7));

        // One response without usage makes the total unknown, so callers fall back to an estimate.
        let partly_reported = client.embed_documents(texts()).await.unwrap();
        test_eq!(partly_reported.input_tokens, None);
    }
}
