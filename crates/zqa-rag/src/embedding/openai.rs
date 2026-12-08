//! Shared functionality for generating OpenAI embeddings. Presently, this is also used by the
//! Anthropic client, but that will likely be changed, at which point this module will move to
//! `llm`.

use std::pin::Pin;
use std::sync::Arc;

use arrow_array;
use futures::{StreamExt, stream};
use http::HeaderMap;
use lancedb::arrow::arrow_schema::{DataType, Field};
use serde::{Deserialize, Serialize};

use crate::clients::openai::OpenAIClient;
use crate::embedding::common::{
    DocumentEmbeddings, Embed, EmbeddingApiResponse, QueryEmbedding, embed_query_async,
};
use crate::http_client::HttpClient;
use crate::llm::errors::LLMError;
use crate::requests::request_with_backoff;

impl<T> OpenAIClient<T>
where
    T: HttpClient + Default,
{
    /// Internal implementation for computing embeddings using shared logic.
    ///
    /// # Arguments:
    ///
    /// * `source` - An Arrow array of strings to embed.
    ///
    /// # Returns
    ///
    /// An Arrow array of `FixedSizeList<Float32>` containing the embeddings.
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
            tokio::runtime::Handle::current().block_on(compute_openai_embeddings_async(
                &self.client,
                source,
                &self.config,
            ))
        })
        .map(|embeddings| embeddings.embeddings)
    }
}

impl<T> Embed for OpenAIClient<T>
where
    T: HttpClient + Default + std::fmt::Debug,
{
    fn embed_query<'a>(
        &'a self,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<QueryEmbedding, LLMError>> + Send + 'a>> {
        Box::pin(async move {
            let request = OpenAIEmbeddingRequest {
                model: self.config.embedding_model.clone(),
                input: vec![query.to_owned()],
                encoding_format: "float".to_string(),
                dimensions: self.config.embedding_dims,
            };

            embed_query_async::<_, OpenAIEmbeddingResponse>(
                OPENAI_EMBEDDING_URL,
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
        Box::pin(compute_openai_embeddings_async(
            &self.client,
            texts,
            &self.config,
        ))
    }
}

/// The OpenAI embeddings endpoint.
const OPENAI_EMBEDDING_URL: &str = "https://api.openai.com/v1/embeddings";

/// A request to OpenAI's embeddings endpoint.
#[derive(Serialize)]
struct OpenAIEmbeddingRequest {
    model: String,
    input: Vec<String>,
    encoding_format: String,
    /// Requested embedding width. Supported by the text-embedding-3 family; older models
    /// (e.g. text-embedding-ada-002) reject this field.
    dimensions: usize,
}

// Adding #[allow(dead_code)] to suppress warnings for fields required by the API
// but not used directly in our code
#[derive(Deserialize)]
#[allow(dead_code)]
struct OpenAIEmbeddingUsage {
    prompt_tokens: u32,
    total_tokens: u32,
}

#[derive(Deserialize)]
#[allow(dead_code)]
struct OpenAIEmbeddingData {
    object: String,
    embedding: Vec<f32>,
    index: u16,
}

/// A successful response from OpenAI's embeddings endpoint. Unsuccessful statuses are errors in
/// [`request_with_backoff`], so there is no error variant to parse.
#[derive(Deserialize)]
#[allow(dead_code)]
struct OpenAIEmbeddingResponse {
    model: String,
    usage: OpenAIEmbeddingUsage,
    object: String,
    data: Vec<OpenAIEmbeddingData>,
}

impl EmbeddingApiResponse for OpenAIEmbeddingResponse {
    type Success = Self;
    type Error = std::convert::Infallible;

    fn is_success(&self) -> bool {
        true
    }

    fn get_embeddings(self) -> Option<Vec<Vec<f32>>> {
        // Sort by index to ensure order matches input
        let mut data = self.data;
        data.sort_by_key(|d| d.index);

        Some(data.into_iter().map(|d| d.embedding).collect())
    }

    fn get_error_message(self) -> Option<String> {
        None
    }

    fn get_input_tokens(&self) -> Option<u32> {
        Some(self.usage.prompt_tokens)
    }
}

/// Process the actual embedding request with the OpenAI API.
///
/// This function solely interacts with the OpenAI API; as such, it is not intended to be used
/// without the other wrapper functions provided in this file.
///
/// # Arguments:
///
/// * `client` - The reqwest client to use.
/// * `texts` - The list of texts to embed.
/// * `api_key` - The OpenAI API key.
/// * `model` - The OpenAI model to use.
/// * `dims` - The requested embedding dimensions.
/// * `max_retries` - The maximum number of retries for a rate-limited request.
///
/// # Returns
///
/// If successful, a tuple containing:
///
/// * The embeddings, in the same order as the input.
/// * The input tokens OpenAI reported for the request.
async fn get_openai_embeddings(
    client: &impl HttpClient,
    texts: Vec<String>,
    api_key: String,
    model: String,
    dims: usize,
    max_retries: usize,
) -> Result<(Vec<Vec<f32>>, u32), LLMError> {
    let request_body = OpenAIEmbeddingRequest {
        model,
        input: texts,
        encoding_format: "float".to_string(),
        dimensions: dims,
    };

    let mut headers = HeaderMap::new();
    headers.insert("content-type", "application/json".parse()?);
    headers.insert("Authorization", format!("Bearer {api_key}").parse()?);

    let response = request_with_backoff(
        client,
        OPENAI_EMBEDDING_URL,
        &headers,
        &request_body,
        max_retries,
    )
    .await?;

    let body = response.text().await?;
    let json: serde_json::Value = serde_json::from_str(&body)?;
    let response: OpenAIEmbeddingResponse = serde_json::from_value(json.clone()).map_err(|e| {
        log::error!("Failed to deserialize OpenAI embedding response: {e}");
        log::error!("Response body: {}", crate::logging::preview(&body));
        e
    })?;

    // Sort by index to ensure order matches input
    let mut data = response.data;
    data.sort_by_key(|d| d.index);

    Ok((
        data.into_iter().map(|d| d.embedding).collect(),
        response.usage.prompt_tokens,
    ))
}

/// Shared embedding computation logic for OpenAI embeddings
/// This eliminates code duplication between OpenAI and Anthropic clients
///
/// # Errors
///
/// * `LLMError::TimeoutError` - If the HTTP request times out
/// * `LLMError::CredentialError` - If the API returns 401 or 403 status
/// * `LLMError::HttpStatusError` - If the API returns other unsuccessful HTTP status codes
/// * `LLMError::NetworkError` - If a network connectivity error occurs
/// * `LLMError::DeserializationError` - If the API response cannot be parsed
/// * `LLMError::GenericLLMError` - If other HTTP errors occur or Arrow array creation fails
pub(crate) async fn compute_openai_embeddings_async(
    client: &impl HttpClient,
    source: Arc<dyn arrow_array::Array>,
    config: &crate::config::OpenAIConfig,
) -> Result<DocumentEmbeddings, LLMError> {
    let source_array = arrow_array::cast::as_string_array(&source);
    let texts: Vec<String> = source_array
        .iter()
        .filter_map(|s| Some(s?.to_owned()))
        .collect();

    let dims = config.embedding_dims;

    // Create a stream of futures
    // Batch size of 100 to respect API limits and efficiency
    let batch_size = 100;
    // Owned batches keep the stream `Send` when the caller boxes this future.
    let batches: Vec<Vec<String>> = texts.chunks(batch_size).map(<[_]>::to_vec).collect();
    let futures = batches.into_iter().map(|chunk| {
        get_openai_embeddings(
            client,
            chunk,
            config.api_key.clone(),
            config.embedding_model.clone(),
            dims,
            config.max_retries,
        )
    });

    // Process futures with limited concurrency, preserving order
    let results = stream::iter(futures)
        .buffered(config.max_concurrent_requests.max(1))
        .collect::<Vec<_>>()
        .await;

    // Process results and construct Arrow array
    let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(texts.len());
    let mut input_tokens = 0_u32;
    for result in results {
        let (batch_embeddings, batch_tokens) = result?;
        embeddings.extend(batch_embeddings);
        input_tokens = input_tokens.saturating_add(batch_tokens);
    }

    // The requested `dimensions` matches the configured dims, so the schema width is exact.
    let embedding_dim = dims;

    let flattened: Vec<f32> = embeddings.iter().flatten().copied().collect();
    let values = arrow_array::Float32Array::from(flattened);

    let list_array = arrow_array::FixedSizeListArray::try_new(
        Arc::new(Field::new("item", DataType::Float32, true)),
        embedding_dim as i32,
        Arc::new(values),
        None,
    )
    .map_err(|e| LLMError::GenericLLMError(format!("Failed to create FixedSizeListArray: {e}")))?;

    Ok(DocumentEmbeddings {
        embeddings: Arc::new(list_array),
        input_tokens: Some(input_tokens),
    })
}
