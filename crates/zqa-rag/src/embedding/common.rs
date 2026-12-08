//! Structs, functions, and traits shared by embedding clients and other embedding-related code in
//! this crate.

use std::pin::Pin;
use std::sync::Arc;
use std::time::{Duration, Instant};

use arrow_array::builder::{FixedSizeListBuilder, Float32Builder};
use arrow_schema::{DataType, Field};
use futures::{StreamExt, TryStreamExt, stream};
use lancedb::embeddings::EmbeddingFunction;
use reqwest::header::HeaderMap;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};

use crate::capabilities::EmbeddingProvider;
use crate::http_client::HttpClient;
use crate::llm::errors::LLMError;
use crate::providers::ProviderId;
use crate::providers::registry::provider_registry;
use crate::requests::request_with_backoff;

/// A struct containing information about texts that failed to embed.
#[derive(Debug, serde::Serialize, serde::Deserialize)]
pub struct FailedTexts {
    /// The embedding provider that was used.
    pub embedding_provider: String,
    /// The texts that failed to embed.
    pub texts: Vec<String>,
}

impl std::fmt::Display for FailedTexts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_fmt(format_args!(
            "Embedding provider: {}\n\nTexts that failed:\n",
            self.embedding_provider
        ))?;

        for text in &self.texts {
            let words = text
                .split_whitespace()
                .take(10)
                .collect::<Vec<_>>()
                .join(" ");

            f.write_fmt(format_args!("\t{words}\n"))?;
        }

        Ok(())
    }
}

/// The embedding of one search query, with the usage the provider reported for it.
#[derive(Debug, Clone, PartialEq)]
pub struct QueryEmbedding {
    /// The query's embedding vector.
    pub embedding: Vec<f32>,
    /// Input tokens the provider reported for the request, or `None` if the provider does not
    /// report usage.
    pub input_tokens: Option<u32>,
}

/// Embeddings of several texts, with the usage the provider reported for them.
#[derive(Debug, Clone)]
pub struct DocumentEmbeddings {
    /// The embeddings, as an Arrow `FixedSizeList<Float32>` array with a null entry for each text
    /// that could not be embedded.
    pub embeddings: Arc<dyn arrow_array::Array>,
    /// Input tokens the provider reported across its requests, or `None` if any request that
    /// succeeded did not report usage.
    pub input_tokens: Option<u32>,
}

/// An embedding provider that can embed a search query without going through Arrow arrays, so
/// that it can return the usage the provider reports. LanceDB's [`EmbeddingFunction`] is
/// synchronous and Arrow-in, Arrow-out, so it has no way to return usage; it remains the path for
/// indexing.
pub trait Embed: EmbeddingFunction {
    /// Embed a search query, using the provider's query-specific input type where it has one.
    ///
    /// # Arguments
    ///
    /// * `query` - The query to embed.
    ///
    /// # Returns
    ///
    /// The query's embedding and the usage the provider reported for it.
    fn embed_query<'a>(
        &'a self,
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<QueryEmbedding, LLMError>> + Send + 'a>>;

    /// Embed documents, as [`EmbeddingFunction::compute_source_embeddings`] does, but
    /// asynchronously and with the usage the provider reported.
    ///
    /// # Arguments
    ///
    /// * `texts` - An Arrow array of strings to embed.
    ///
    /// # Returns
    ///
    /// The embeddings, with a null entry for each text that could not be embedded, and the
    /// reported usage.
    fn embed_documents(
        &self,
        texts: Arc<dyn arrow_array::Array>,
    ) -> Pin<Box<dyn Future<Output = Result<DocumentEmbeddings, LLMError>> + Send + '_>>;
}

/// Gets an embedding provider with configuration
///
/// # Arguments
///
/// * `config`: Provider-specific configuration
///
/// # Returns
///
/// A thread-safe object that can compute document and query embeddings
///
/// # Errors
///
/// Returns an error if provider configuration is invalid or initialization fails.
pub fn get_embedding_provider_with_config(
    config: &EmbeddingProviderConfig,
) -> Result<Arc<dyn Embed>, LLMError> {
    provider_registry().create_embedding(config)
}

/// Configuration enum for embedding providers
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum EmbeddingProviderConfig {
    /// Configuration for OpenAI embedding provider
    OpenAI(crate::config::OpenAIConfig),
    /// Configuration for VoyageAI embedding provider
    VoyageAI(crate::config::VoyageAIConfig),
    /// Configuration for Gemini embedding provider
    Gemini(crate::config::GeminiConfig),
    /// Configuration for Cohere embedding provider
    Cohere(crate::config::CohereConfig),
    /// Configuration for `ollama` embedding provider
    Ollama(crate::config::OllamaConfig),
}

impl EmbeddingProviderConfig {
    /// Return the canonical provider ID.
    #[must_use]
    pub const fn provider_id(&self) -> ProviderId {
        match self {
            Self::Ollama(_) => ProviderId::Ollama,
            Self::OpenAI(_) => ProviderId::OpenAI,
            Self::Gemini(_) => ProviderId::Gemini,
            Self::VoyageAI(_) => ProviderId::VoyageAI,
            Self::Cohere(_) => ProviderId::Cohere,
        }
    }

    /// Returns the embedding provider enum
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn provider(&self) -> EmbeddingProvider {
        self.provider_id()
            .try_into()
            .expect("Embedding configs always map to embedding providers")
    }

    /// Returns the name of the embedding provider.
    #[must_use]
    pub fn provider_name(&self) -> &str {
        self.provider_id().as_str()
    }

    /// Returns the embedding model name.
    #[must_use]
    pub fn model_name(&self) -> &str {
        match self {
            Self::OpenAI(c) => &c.embedding_model,
            Self::VoyageAI(c) => &c.embedding_model,
            Self::Gemini(c) => &c.embedding_model,
            Self::Cohere(c) => &c.embedding_model,
            Self::Ollama(c) => &c.embedding_model,
        }
    }

    /// Returns the embedding dimensions.
    #[must_use]
    pub fn dims(&self) -> usize {
        match self {
            Self::OpenAI(c) => c.embedding_dims,
            Self::VoyageAI(c) => c.embedding_dims,
            Self::Gemini(c) => c.embedding_dims,
            Self::Cohere(c) => c.embedding_dims,
            Self::Ollama(c) => c.embedding_dims,
        }
    }
}

/// A trait intended to be used for responses from embedding provider APIs. Typically, these APIs
/// return different structures for successful (200) vs. non-successful (4xx or 5xx) requests. The
/// pattern this repo uses is to have an untagged enum as the response struct that `serde`
/// deserializes to.
pub trait EmbeddingApiResponse {
    /// The type of the successful response.
    type Success;
    /// The type of the error response.
    type Error;

    /// Returns whether the request was successful.
    fn is_success(&self) -> bool;

    /// Returns a list of embedding vectors for each text passed in the request, or `None` if the
    /// request was unsuccessful.
    fn get_embeddings(self) -> Option<Vec<Vec<f32>>>;

    /// Returns the error message from the API, or `None` if it was successful.
    fn get_error_message(self) -> Option<String>;

    /// Returns the input tokens the provider reported for the request, or `None` if the request
    /// was unsuccessful or the provider did not report usage.
    fn get_input_tokens(&self) -> Option<u32>;
}

/// Build the headers for a request to an embedding provider that authenticates with a bearer
/// token.
///
/// # Arguments
///
/// * `api_key` - The API key for the service.
///
/// # Returns
///
/// Headers with the bearer token and JSON content type.
///
/// # Errors
///
/// * `LLMError::InvalidHeaderError` - If the API key is not a valid header value
fn embedding_request_headers(api_key: &str) -> Result<HeaderMap, LLMError> {
    let mut headers = HeaderMap::new();
    headers.insert("Authorization", format!("Bearer {api_key}").parse()?);
    headers.insert("Content-Type", "application/json".parse()?);
    headers.insert("Accept", "application/json".parse()?);

    Ok(headers)
}

/// Embed one search query in a single request, for providers whose responses implement
/// [`EmbeddingApiResponse`]. Unlike [`compute_embeddings_async`], this neither batches nor masks
/// empty texts, and an unsuccessful response is an error, since a search cannot go on without the
/// query vector.
///
/// # Arguments
///
/// * `api_url` - The embedding API endpoint.
/// * `api_key` - The API key for the service.
/// * `api_client` - The `HttpClient` implementation to use.
/// * `request` - The provider-specific request containing only the query.
/// * `max_retries` - The maximum number of retries for a request that fails in a retryable way.
///
/// # Returns
///
/// The query's embedding and the input tokens the provider reported.
///
/// # Errors
///
/// * `LLMError::TimeoutError` - If the HTTP request times out
/// * `LLMError::NetworkError` - If a network connectivity error occurs
/// * `LLMError::CredentialError` - If the API returns 401 or 403
/// * `LLMError::HttpStatusError` - If the API returns another unsuccessful status
/// * `LLMError::InvalidHeaderError` - If header values cannot be parsed
/// * `LLMError::DeserializationError` - If the response cannot be parsed
/// * `LLMError::GenericLLMError` - If the provider reports an error or returns no vector
pub(crate) async fn embed_query_async<T, U>(
    api_url: &str,
    api_key: &str,
    api_client: &impl HttpClient,
    request: &T,
    max_retries: usize,
) -> Result<QueryEmbedding, LLMError>
where
    T: Serialize + Send + Sync,
    U: EmbeddingApiResponse + DeserializeOwned,
{
    let headers = embedding_request_headers(api_key)?;
    let response =
        request_with_backoff(api_client, api_url, &headers, request, max_retries).await?;
    let body = response.text().await?;
    let api_response: U = serde_json::from_str(&body)?;

    if !api_response.is_success() {
        let message = api_response
            .get_error_message()
            .unwrap_or_else(|| String::from("No error found."));
        return Err(LLMError::GenericLLMError(format!(
            "Could not embed the query: {message}"
        )));
    }

    let input_tokens = api_response.get_input_tokens();
    let embedding = api_response
        .get_embeddings()
        .and_then(|embeddings| embeddings.into_iter().next())
        .ok_or_else(|| {
            LLMError::GenericLLMError("The provider returned no query embedding".into())
        })?;

    Ok(QueryEmbedding {
        embedding,
        input_tokens,
    })
}

/// A generic version of a function that sends a request to an embedding provider. This allows you
/// to simply define the types of the request and response, write the corresponding traits for
/// those types, and then use this function to handle the details of the request batching and error
/// handling.
///
/// Rate-limited requests and transient server errors are retried with exponential backoff (see
/// [`request_with_backoff`]) before a batch counts as failed. A batch also counts as failed, rather
/// than returning an error, when the provider returns any other unsuccessful status or a body that
/// cannot be parsed.
///
/// Texts in a failed batch, and texts the provider returned no vector for, are null entries in
/// the returned array, so callers can tell them apart from real embeddings: search should fail on
/// them, and ingestion should skip those rows and retry them later. Empty texts are not sent to
/// the provider and get zero vectors.
///
/// # Arguments:
///
/// * `source` - The source Arrow array containing the texts. This is expected to be an `Arc<dyn
///   Array>`, since that is what LanceDB gives you; as such this is the "native" type. This might
///   be made more general via an extension trait in the future.
/// * `api_url` - The embedding API endpoint.
/// * `api_key` - The API key for the service.
/// * `api_client` - The `HttpClient` trait implementation to use. For real use, you almost
///   certainly want a `ReqwestClient`; the trait allows for easy testing.
/// * `make_request` - A function that transforms a raw `Vec<String>` inputs to the API's expected
///   request format
/// * `embedding_provider` - An owned type containing the name of the embedding provider. This does
///   *not* have to be the same as the value in the `EmbeddingProviders` enum, though it is
///   recommended that you use that value. This is mainly for logging purposes.
/// * `batch_size` - To account for RPM and TPM limits imposed by APIs, you should calculate
///   reasonable values of a "batch size"--the number of texts to send at once, and the time to
///   wait between requests in seconds.
/// * `wait_after_request_s` - See `batch_size`.
/// * `embedding_dim` - The embedding dimensions you expect to receive.
/// * `max_concurrent` - The maximum number of batches to request at once.
/// * `max_retries` - The maximum number of retries for a batch that fails in a retryable way.
///
/// # Returns
///
/// If successful, the embeddings, with a null entry for each text that could not be embedded, and
/// the input tokens the provider reported for the batches that succeeded.
///
/// # Errors
///
/// * `LLMError::TimeoutError` - If the HTTP request times out
/// * `LLMError::NetworkError` - If a network connectivity error occurs
/// * `LLMError::CredentialError` - If the API returns 401 or 403
/// * `LLMError::InvalidHeaderError` - If header values cannot be parsed
/// * `LLMError::GenericLLMError` - If other HTTP errors occur or Arrow array creation fails
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) async fn compute_embeddings_async<T, U, F>(
    source: Arc<dyn arrow_array::Array>,
    api_url: &str,
    api_key: &str,
    api_client: impl HttpClient + Clone,
    make_request: F,
    embedding_provider: String,
    batch_size: usize,
    wait_after_request_s: u64,
    embedding_dim: usize,
    max_concurrent: usize,
    max_retries: usize,
) -> Result<DocumentEmbeddings, LLMError>
where
    T: Serialize + Send + Sync + std::fmt::Debug,
    U: EmbeddingApiResponse + for<'de> Deserialize<'de> + std::fmt::Debug + Send,
    F: Fn(Vec<String>) -> T + Send + Clone,
{
    let source_array = arrow_array::cast::as_string_array(&source);
    let texts: Vec<Option<String>> = source_array.iter().map(|s| s.map(str::to_owned)).collect();

    log::info!("Processing {} input texts.", texts.len());

    let max_concurrent = max_concurrent.max(1);

    let api_url = api_url.to_string();
    let api_key = api_key.to_string();

    let batches: Vec<Vec<Option<String>>> = texts.chunks(batch_size).map(<[_]>::to_vec).collect();
    let num_batches = batches.len();
    log::debug!(
        "Embedding run: provider={embedding_provider}, dimensions={embedding_dim}, batches={num_batches}, batch_size={batch_size}, concurrency={max_concurrent}, wait_seconds={wait_after_request_s}"
    );

    let futures = batches.into_iter().enumerate().map(|(i, batch)| {
        let api_url = api_url.clone();
        let api_key = api_key.clone();
        let api_client = api_client.clone();
        let make_request = make_request.clone();
        let embedding_provider = embedding_provider.clone();

        async move {
            // Build a mask of "real" vs "empty" slots to handle providers that reject empty strings.
            let mask: Vec<bool> = batch
                .iter()
                .map(|opt| opt.as_ref().is_some_and(|s| !s.trim().is_empty()))
                .collect();

            let cur_texts: Vec<String> = batch
                .iter()
                .filter_map(|opt| opt.clone().filter(|s| !s.trim().is_empty()))
                .collect();
            log::debug!("{embedding_provider} embedding batch {}/{num_batches}: inputs={}, nonempty={}",
                i + 1, batch.len(), cur_texts.len());

            // (embeddings_for_batch, fail_count, failed_texts, masked_count, input_tokens). A
            // `None` embedding marks a text that could not be embedded, and `None` tokens a
            // successful request that did not report usage.
            type BatchResult = (Vec<Option<Vec<f32>>>, usize, Vec<String>, usize, Option<u32>);

            if cur_texts.is_empty() {
                log::debug!("{embedding_provider} embedding batch {}: skipping API call, {} empty inputs replaced with zero vectors", i + 1, batch.len());
                let embeddings =
                    std::iter::repeat_n(Some(vec![0.0f32; embedding_dim]), batch.len()).collect();
                if wait_after_request_s > 0 && i < num_batches - 1 {
                    tokio::time::sleep(Duration::from_secs(wait_after_request_s)).await;
                }
                return Ok::<BatchResult, LLMError>((embeddings, 0, vec![], mask.len(), Some(0)));
            }

            let headers = embedding_request_headers(&api_key)?;

            let start_time = Instant::now();
            let request = make_request(cur_texts);
            let outcome: Result<(Vec<Vec<f32>>, Option<u32>), String> =
                match request_with_backoff(&api_client, &api_url, &headers, &request, max_retries).await {
                    Ok(response) => {
                        let body = response.text().await?;
                        match serde_json::from_str::<U>(&body) {
                            Ok(api_response) if api_response.is_success() => {
                                let input_tokens = api_response.get_input_tokens();
                                api_response
                                    .get_embeddings()
                                    .map(|embeddings| (embeddings, input_tokens))
                                    .ok_or_else(|| String::from("No embeddings in response."))
                            }
                            Ok(api_response) => Err(api_response
                                .get_error_message()
                                .unwrap_or_else(|| String::from("No error found."))),
                            Err(e) => Err(format!("Could not parse response ({e}): {body}")),
                        }
                    }
                    // The status was not retryable, or retries ran out: record the batch as failed
                    // instead of discarding the batches that succeeded.
                    Err(LLMError::HttpStatusError(body)) => Err(body),
                    Err(e) => return Err(e),
                };
            log::debug!(
                "{embedding_provider} embedding batch {}: succeeded={}, elapsed={:.1?}",
                i + 1, outcome.is_ok(), start_time.elapsed()
            );

            let result: BatchResult = match outcome {
                Ok((emb, input_tokens)) => {
                    let expected = mask.iter().filter(|&&is_real| is_real).count();
                    let missing = expected.saturating_sub(emb.len());
                    log::debug!("{embedding_provider} embedding batch {}: expected_vectors={expected}, returned_vectors={}, empty_inputs={}, missing_vectors={missing}",
                        i + 1, emb.len(), batch.len() - expected);
                    let mut it = emb.into_iter();
                    let mut batch_embs = Vec::with_capacity(batch.len());
                    let masked_count = batch.len() - expected;
                    for &is_real in &mask {
                        if is_real {
                            // `None` if the provider returned fewer vectors than texts.
                            batch_embs.push(it.next());
                        } else {
                            batch_embs.push(Some(vec![0.0_f32; embedding_dim]));
                        }
                    }
                    (batch_embs, missing, vec![], masked_count, input_tokens)
                }
                Err(error_msg) => {
                    log::error!("{embedding_provider} embedding batch {} failed: {}", i + 1, crate::logging::preview(&error_msg));

                    // Empty texts were never sent, so they keep their zero vectors.
                    let fail_texts: Vec<String> = batch
                        .iter()
                        .zip(&mask)
                        .filter(|&(_, &is_real)| is_real)
                        .filter_map(|(t, _)| t.clone())
                        .collect();
                    let embs = mask
                        .iter()
                        .map(|&is_real| (!is_real).then(|| vec![0.0_f32; embedding_dim]))
                        .collect();
                    let fail_count = fail_texts.len();
                    // A failed request is not billed.
                    (embs, fail_count, fail_texts, batch.len() - fail_count, Some(0))
                }
            };

            if wait_after_request_s > 0 && i < num_batches - 1 {
                tokio::time::sleep(Duration::from_secs(wait_after_request_s)).await;
            }

            Ok::<BatchResult, LLMError>(result)
        }
    });

    // `try_collect` stops at the first error (such as a rejected API key), so the remaining batches
    // are not sent.
    let results: Vec<_> = stream::iter(futures)
        .buffered(max_concurrent)
        .try_collect()
        .await?;

    let mut all_embeddings: Vec<Option<Vec<f32>>> = Vec::new();
    let mut fail_count = 0;
    let mut total_masked = 0;
    let mut failed_texts: Vec<String> = Vec::new();
    let mut input_tokens = Some(0_u32);

    for (batch_embs, batch_fail_count, batch_failed_texts, batch_masked, batch_tokens) in results {
        input_tokens = input_tokens
            .zip(batch_tokens)
            .map(|(total, batch)| total.saturating_add(batch));
        all_embeddings.extend(batch_embs);
        fail_count += batch_fail_count;
        total_masked += batch_masked;
        failed_texts.extend(batch_failed_texts);
    }

    if fail_count > 0 {
        log::error!(
            "{embedding_provider}: {fail_count} texts failed to embed: {}",
            crate::logging::preview(format_args!("{failed_texts:?}"))
        );
    }

    log::info!(
        "Processing finished. Statistics:\n{fail_count} items failed.\n{total_masked} items were empty."
    );

    // Convert to an Arrow FixedSizeListArray, with a null entry for each text that failed.
    let mut builder = FixedSizeListBuilder::with_capacity(
        Float32Builder::with_capacity(all_embeddings.len() * embedding_dim),
        embedding_dim as i32,
        all_embeddings.len(),
    )
    .with_field(Arc::new(Field::new("item", DataType::Float32, true)));
    for embedding in &all_embeddings {
        match embedding {
            Some(embedding) if embedding.len() == embedding_dim => {
                builder.values().append_slice(embedding);
                builder.append(true);
            }
            Some(embedding) => {
                return Err(LLMError::GenericLLMError(format!(
                    "Failed to create FixedSizeListArray: expected {embedding_dim} dimensions, got {}",
                    embedding.len()
                )));
            }
            None => {
                builder.values().append_nulls(embedding_dim);
                builder.append(false);
            }
        }
    }

    Ok(DocumentEmbeddings {
        embeddings: Arc::new(builder.finish()),
        input_tokens,
    })
}

/// Public-facing embedding request struct for batch embedding providers. Each
/// [`BatchEmbeddingProvider`] is expected to convert these to their native formats.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchEmbeddingRequest {
    /// Embedding inputs
    pub inputs: Vec<BatchEmbeddingInput>,
    /// The model to use
    pub model: String,
    /// The output dimensions
    pub dims: usize,
}

/// Input to the batch API. This struct corresponds to one of the batch's inputs. Usually, providers
/// expose such functionality by requiring one JSONL line per [`BatchEmbeddingInput`].
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchEmbeddingInput {
    /// A unique ID for this input.
    pub id: String,
    /// The text to embed.
    pub text: String,
}

/// A result of a successful embedding batch submission. The contained ID is used to check on the
/// status of batches.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchSubmission {
    /// The batch's unique ID.
    pub batch_id: String,
    /// The ID of the uploaded file. This is useful to correctly reference batches when actually
    /// submitting a batch request.
    pub file_id: String,
}

/// Results of a completed batch embedding job.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchEmbeddingResults {
    /// The results for successfully embedded inputs
    pub succeeded: Vec<BatchEmbeddingResult>,
    /// Errors for failed inputs
    pub failed: Vec<BatchEmbeddingError>,
}

/// A response part containing the result of a successful embedding, when a batch embedding provider
/// is used.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchEmbeddingResult {
    /// The ID for this input. Corresponds to the `id` in [`BatchEmbeddingInput`].
    pub id: String,
    /// The embedding result
    pub embedding: Vec<f32>,
}

/// Description for a failed batch embedding input.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct BatchEmbeddingError {
    /// The ID for this input. Corresponds to the `id` in [`BatchEmbeddingInput`].
    pub id: String,
    /// The error message
    pub error: String,
}
