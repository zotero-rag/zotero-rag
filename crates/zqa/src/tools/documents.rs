//! Tools for interacting with documents that are not from the user's Zotero library.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, RwLock};

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, StringArray};
use futures::StreamExt;
use futures::stream::FuturesOrdered;
use schemars::{JsonSchema, schema_for};
use serde::Deserialize;
use serde_json::json;
use thiserror::Error;
use tokio::sync::mpsc::UnboundedSender;
use zqa_pdftools::chunk::{Chunker, ChunkingStrategy, DocumentChunk};
use zqa_pdftools::parse::{ExtractedContent, extract_text};
use zqa_rag::embedding::common::{EmbeddingProviderConfig, get_embedding_provider_with_config};
use zqa_rag::llm::base::ChatRequest;
use zqa_rag::llm::errors::LLMError;
use zqa_rag::llm::factory::LLMClient;
use zqa_rag::llm::tools::Tool;
use zqa_rag::logging::preview;
use zqa_rag::pricing::BilledUsage;
use zqa_rag::reranking::common::{RerankProviderConfig, get_reranking_provider_with_config};

use crate::common::UserDocument;
use crate::io::EngineEvent;
use crate::state::{UsageMetadata, estimate_tokens, get_model_usage};
use crate::tools::arxiv::ARXIV_FETCH_TOOL_NAME;
use crate::tools::mixins::ToolExt;

/// The name of [`QueryDocumentsTool`], as the model sees it.
pub(crate) const QUERY_DOCUMENTS_TOOL_NAME: &str = "user_document_tool";

// TODO: Tune this in a future story; possibly look at embedding provider
// docs and create a constant or a function.

/// Threshold for cosine similarity to keep a chunk
const SCORE_THRESHOLD: f32 = 0.7;
/// If no chunks are found, this is how many chunks we keep.
const FALLBACK_CHUNK_LIMIT: usize = 8;
/// Threshold for percentage of chunks falling in one section, to "zoom out" to the parent section.
const ZOOM_OUT_THRESHOLD: f32 = 0.25;

/// Newtype wrapper for `zqa_pdftools` type-erased error.
#[derive(Debug, Error)]
pub struct TextExtractionError(String);

impl std::fmt::Display for TextExtractionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// Errors arising from working with user-imported documents.
#[derive(Debug, Error)]
pub enum DocumentError {
    #[error("Provider error: {0}")]
    ApiError(#[from] LLMError),
    #[error("Configuration issue: {0}")]
    BadConfig(String),
    #[error("Failed to process document: {0}")]
    DocumentProcessingFailed(String),
    #[error("Error computing embeddings: {0}")]
    LanceError(#[from] lancedb::Error),
    #[error("Path conversion failed: {0}")]
    PathConversionFailed(String),
    #[error("Text extraction failed: {0}")]
    TextExtractionFailed(TextExtractionError),
}

/// A context object containing a thread-safe reference to user-imported documents and configs
/// necessary to process them.
pub(crate) struct DocumentsToolContext {
    /// User documents. These are shared with the tools created by [`DocumentsToolFactory`].
    pub(crate) documents: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
    /// The config for the embedding provider.
    pub(crate) embedding_config: EmbeddingProviderConfig,
    /// The config for the reranking provider. May be `None`, in which case reranking is skipped.
    pub(crate) reranker_config: Option<RerankProviderConfig>,
    /// The client to interface with the LLM provider's text generation endpoint.
    pub(crate) client: Option<LLMClient>,
    /// The channel that priced embedding, reranking and sub-agent usage is sent on.
    pub(crate) cost_tx: UnboundedSender<UsageMetadata>,
}

/// Factory to create the canonical toolset used by agents to interact with the user-imported
/// documents. It holds a thread-safe reference to a [`DocumentsToolContext`], which is effectively
/// the single source of truth for what documents are visible to agents.
pub(crate) struct DocumentsToolFactory {
    ctx: Arc<DocumentsToolContext>,
}

impl DocumentsToolFactory {
    /// Create a new factory. The tools it builds send their priced usage on `cost_tx`.
    pub(crate) fn new(
        imports: &Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
        embedding_config: EmbeddingProviderConfig,
        reranker_config: Option<RerankProviderConfig>,
        client: Option<LLMClient>,
        cost_tx: UnboundedSender<UsageMetadata>,
    ) -> Self {
        let documents = Arc::clone(imports);

        Self {
            ctx: Arc::new(DocumentsToolContext {
                documents,
                embedding_config,
                reranker_config,
                client,
                cost_tx,
            }),
        }
    }

    /// Return a list of tools to interact with the user-imported documents. As of now, all the
    /// tools are effectively pure functions in that they do not modify anything in the context.
    ///
    /// # Arguments
    ///
    /// * `status_tx` - The channel on which the `Timed` wrapper reports how long each call took.
    pub(crate) fn build_tools(
        &self,
        status_tx: UnboundedSender<EngineEvent>,
    ) -> Vec<Box<dyn Tool>> {
        vec![
            // `ListDocumentsTool` doesn't take very long since it's just a listing, so it doesn't
            // need to be `timed()`.
            Box::new(ListDocumentsTool::new(Arc::clone(&self.ctx))),
            Box::new(QueryDocumentsTool::new(Arc::clone(&self.ctx)).timed(status_tx)),
        ]
    }
}

/// Parse an imported user document (one not from Zotero, but from the file system), and return a
/// [`UserDocument`] to store in state.
///
/// # Arguments
///
/// * `path` - The path to the file
///
/// # Returns
///
/// A [`UserDocument`] containing the "summary" (text before the Introduction) and extracted contents.
///
/// # Errors
///
/// * [`DocumentError::PathConversionFailed`] if `path` could not be converted to an `&str`.
/// * [`DocumentError::TextExtractionFailed`] if `extract_text` returned an error or extracted no
///   text.
pub(crate) fn parse_user_document(path: &Path) -> Result<UserDocument, DocumentError> {
    let filename = path.to_str().ok_or(DocumentError::PathConversionFailed(
        path.to_string_lossy().to_string(),
    ))?;
    let contents = extract_text(filename).map_err(|e| {
        DocumentError::TextExtractionFailed(TextExtractionError(format!("{filename}: {e}")))
    })?;
    if contents.text_content.trim().is_empty() {
        return Err(DocumentError::TextExtractionFailed(TextExtractionError(
            format!("{filename}: PDF contains no extractable text"),
        )));
    }
    let summary_end_index = get_summary_end_index(&contents, SummaryIndexConfig::default());

    Ok(UserDocument {
        filename: filename.to_string(),
        summary: contents.text_content[..summary_end_index].to_string(),
        contents,
    })
}

/// Default value for the minimum length of a section to be considered a summary.
const DEFAULT_MIN_SUMMARY_SEC_LEN: usize = 100;
/// Default value for the maximum position a summary section can start.
const DEFAULT_MAX_SUMMARY_SEC_POS: usize = 1000;

/// Configuration passed to [`get_summary_end_index`] with heuristic thresholds for the maximum
/// summary length, the minimum length of a summary section, and the maximum position for the
/// *beginning* of the summary section.
#[derive(Copy, Clone, Debug)]
pub(crate) struct SummaryIndexConfig {
    /// The minimum length of a section to be considered a summary. Default: 100
    pub(crate) min_summary_sec_len: usize,
    /// The maximum position a summary section can start. Default: 1000
    pub(crate) max_summary_sec_pos: usize,
}

impl Default for SummaryIndexConfig {
    fn default() -> Self {
        Self {
            min_summary_sec_len: DEFAULT_MIN_SUMMARY_SEC_LEN,
            max_summary_sec_pos: DEFAULT_MAX_SUMMARY_SEC_POS,
        }
    }
}

/// Given a `parsed_doc`, return the index where the "summary" ends.
///
/// The "summary" is defined as the contents up to the "Introduction" text. If this does not exist
/// or is "too far" from the beginning of the document, the first document section within a
/// threshold is used instead. The returned index is the exclusive end index of the summary, so the next
/// index is where the Introduction starts.
///
/// Note that this does *not* guarantee that the index afer the returned position is valid. For
/// example, if the document is small and unformatted, it is likely that the returned index will be
/// the last valid index in the contents.
fn get_summary_end_index(
    parsed_doc: &ExtractedContent,
    summary_index_config: SummaryIndexConfig,
) -> usize {
    const INTRODUCTION_LEN: usize = "introduction".len();
    let text = &parsed_doc.text_content;

    match text
        .as_bytes()
        .windows(INTRODUCTION_LEN)
        .position(|w| w.eq_ignore_ascii_case(b"introduction"))
    {
        Some(pos) if pos <= summary_index_config.max_summary_sec_pos => pos,
        _ => parsed_doc
            .sections
            .windows(2)
            .find(|w| {
                w[0].byte_index <= summary_index_config.max_summary_sec_pos
                    && w[1].byte_index.saturating_sub(w[0].byte_index)
                        >= summary_index_config.min_summary_sec_len
            })
            .map_or_else(
                || {
                    // Snap to valid UTF-8 boundary
                    text.floor_char_boundary(
                        summary_index_config.max_summary_sec_pos.min(text.len()),
                    )
                },
                |w| w[1].byte_index,
            ),
    }
}

/// The query method to use.
#[derive(Debug, Clone, Copy, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
enum QueryMethod {
    /// Fast, lower-cost semantic retrieval. Use when directly relevant passages are sufficient and
    /// broader document context is unnecessary.
    Embedding,
    /// Uses an LLM to refine passages and include surrounding sections. Use when the question
    /// needs broader context; this is slower and requires an LLM client.
    Hybrid,
}

/// SIMD-friendly dot-product.
fn dot<'a, T>(a: T, b: T) -> f32
where
    T: Iterator<Item = &'a f32>,
{
    a.zip(b).map(|(x, y)| x * y).sum()
}

/// Scale the provided vector to unit norm.
fn normalize(v: &[f32]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > f32::EPSILON {
        v.iter().map(|x| x / norm).collect()
    } else {
        vec![0.0; v.len()]
    }
}

/// Get the prompt used in [`QueryDocumentsTool`] when a sub-agent is enabled.
///
/// # Arguments
///
/// * `query` - A query from a model or the user
/// * `retrieved_chunks` - A list of relevant chunks retrieved via embeddings
/// * `summary` - Extracted summary. See [`get_summary_end_index`].
fn get_prompt(query: &str, retrieved_chunks: &[&str], summary: &str) -> String {
    let chunks = retrieved_chunks.join("\n-----\n");

    format!(
        "You are a research assistant tasked with finding relevant chunks in a user-provided document. Some chunks
have been retrieved for you. You are also provided with what is possibly the paper's abstract, though this might not be fully accurate. Your task is to refine the chunks to be relevant to the user's query.

    <user_query>
    {query}
    </user_query>

    <paper_abstract>
    {summary}
    </paper_abstract>

    <chunks>
    {chunks}
    </chunks>

    Your returned chunks do not need to be entire chunks from the list above, and you may choose subsets as
applicable. However, you MUST return the text verbatim.

    Place each chunk on a new line, and separate chunks using 5 dashes (-----).
"
    )
}

/// Call a sub-agent LLM to refine retrieved chunks to be relevant to `query`.
///
/// # Arguments
///
/// * `query` - A query from a model or the user
/// * `retrieved_chunks` - A list of relevant chunks retrieved via embeddings
/// * `summary` - Extracted summary. See [`get_summary_end_index`].
/// * `client` - A configured [`LLMClient`] to use for the sub-agent call
/// * `cost_tx` - The channel the sub-agent call's priced usage is sent on.
///
/// # Returns
///
/// A string containing the refined chunks, separated by `-----`.
///
/// # Errors
///
/// * [`DocumentError::ApiError`] if the LLM client returns an error. No usage is sent in that case.
async fn call_subagent(
    query: &str,
    retrieved_chunks: &[&str],
    summary: &str,
    client: &LLMClient,
    cost_tx: &UnboundedSender<UsageMetadata>,
) -> Result<String, DocumentError> {
    let request = ChatRequest {
        message: get_prompt(query, retrieved_chunks, summary),
        reasoning: client.get_reasoning_config(),
        ..ChatRequest::default()
    };

    let response = client.send_message(&request).await?;
    let usage = UsageMetadata::from_rag_usage(
        &response.usage,
        client.get_provider(),
        client.get_model_name(),
    )
    .await;
    let _ = cost_tx.send(usage);

    // TODO: In a future refactor, this will be updated to actually get
    // a `Vec` of chunks. That requires implementing structured
    // outputs, which is a larger-scale change
    Ok(response.text().trim().to_string())
}

/// Compute cosine similarity scores between each flattened chunk embedding and `query_embedding`.
///
/// # Arguments
///
/// * `chunk_embeddings` - Flattened chunk embeddings (`chunk_count * query_embedding.len()`
///   floats).
/// * `chunk_count` - Number of chunks represented in `chunk_embeddings`.
/// * `query_embedding` - Embedding vector for the query.
///
/// # Returns
///
/// One cosine similarity score per chunk, in the same order as the input chunks.
///
/// # Errors
///
/// * `DocumentError::DocumentProcessingFailed` if `query_embedding` is empty or
///   `chunk_embeddings.len()` does not equal `chunk_count * query_embedding.len()`.
fn score_chunks(
    chunk_embeddings: &[f32],
    chunk_count: usize,
    query_embedding: &[f32],
) -> Result<Vec<f32>, DocumentError> {
    let dim = query_embedding.len();
    if dim == 0 {
        return Err(DocumentError::DocumentProcessingFailed(
            "Query embedding has zero dimensions.".into(),
        ));
    }

    if chunk_count.checked_mul(dim) != Some(chunk_embeddings.len()) {
        return Err(DocumentError::DocumentProcessingFailed(format!(
            "Chunk embedding length {} does not match {chunk_count} chunk(s) of dimension {dim}.",
            chunk_embeddings.len()
        )));
    }

    let query_normalized = normalize(query_embedding);
    let scores = chunk_embeddings
        .chunks_exact(dim)
        .map(|chunk| {
            let normalized = normalize(chunk);
            dot(normalized.iter(), query_normalized.iter())
        })
        .collect();

    Ok(scores)
}

/// Order the kept chunks according to the indices returned by the reranker, skipping any
/// out-of-bounds reranker index with a warning.
///
/// # Arguments
///
/// * `chunks` - All chunks extracted from the document.
/// * `kept` - Valid indices into `chunks` of the candidate chunks sent to the reranker.
/// * `rerank_indices` - Indices into `kept` returned by the reranker, most relevant first.
///
/// # Returns
///
/// The reranked chunks, omitting any reranker index that is out of range for `kept`.
///
/// # Panics
///
/// * If any selected entry in `kept` is out of bounds for `chunks`.
fn select_reranked_chunks(
    chunks: &[DocumentChunk],
    kept: &[usize],
    rerank_indices: &[usize],
) -> Vec<DocumentChunk> {
    rerank_indices
        .iter()
        .filter_map(|&rerank_idx| {
            let Some(&chunk_idx) = kept.get(rerank_idx) else {
                log::warn!(
                    "Reranker returned out-of-bounds index {rerank_idx} for {} candidate chunk(s); skipping.",
                    kept.len()
                );
                return None;
            };

            Some(chunks[chunk_idx].clone())
        })
        .collect()
}

/// Perform embedding-only retrieval from unchunked `contents`, based on `query`.
///
/// # Arguments
///
/// * `query` - A query, either from a model or the user
/// * `contents` - The [`zqa_pdftools::parse::ExtractedContent`] from the PDF parser.
/// * `embedding_config` - Configuration for an embedding provider
/// * `reranker_config` - Configuration for an reranker provider
/// * `cost_tx` - The channel that priced usage is sent on: after embedding the chunks, after
///   embedding the query, and after reranking if it runs. Each is priced from the usage the
///   provider reports, or estimated from byte counts if it reports none (see
///   [`estimate_tokens`]).
///
/// # Returns
///
/// The kept chunks, most relevant first when a reranker is configured. Without a reranker, chunks
/// are in document order when any pass the score threshold, and in descending similarity order
/// when the fallback is used. Each keeps its `byte_range` into `contents.text_content`.
///
/// # Errors
///
/// * `DocumentError::ApiError` if either the embedding or reranker provider could not be
///   obtained, or if the embeddings or reranked chunks could not be computed.
/// * `DocumentError::DocumentProcessingFailed` if any chunk could not be embedded, the query
///   embedding is empty, or the chunk embedding dimensions do not match the query embedding.
#[allow(
    clippy::too_many_lines,
    reason = "one retrieval pipeline: embed, report usage, score, and rerank, which reads best in order"
)]
async fn embedding_retrieval(
    query: &str,
    contents: &ExtractedContent,
    embedding_config: &EmbeddingProviderConfig,
    reranker_config: Option<&RerankProviderConfig>,
    cost_tx: &UnboundedSender<UsageMetadata>,
) -> Result<Vec<DocumentChunk>, DocumentError> {
    let chunker = Chunker::new(contents.clone(), ChunkingStrategy::SectionBased(2048));
    let chunks = chunker.chunk();
    log::debug!(
        "Document retrieval: chunks={}, embedding_provider={}, embedding_model={}",
        chunks.len(),
        embedding_config.provider_name(),
        embedding_config.model_name()
    );

    let chunk_texts: Vec<&str> = chunks.iter().map(|c| c.content.as_str()).collect();

    let provider = get_embedding_provider_with_config(embedding_config)?;
    let embedded = provider
        .embed_documents(Arc::new(StringArray::from_iter_values(&chunk_texts)))
        .await?;

    let chunk_embeddings = embedded.embeddings.as_fixed_size_list();
    let billed_tokens = embedded.input_tokens.unwrap_or_else(|| {
        estimate_tokens(
            chunk_texts
                .iter()
                .zip(0..chunk_embeddings.len())
                .filter(|&(_, i)| chunk_embeddings.is_valid(i))
                .map(|(t, _)| t.len())
                .sum::<usize>(),
        )
    });
    let usage = get_model_usage(
        embedding_config.provider_name(),
        embedding_config.model_name(),
        BilledUsage::InputTokens(billed_tokens),
    )
    .await;
    let _ = cost_tx.send(usage);

    if chunk_embeddings.null_count() > 0 {
        return Err(DocumentError::DocumentProcessingFailed(format!(
            "{} of {} texts could not be embedded",
            chunk_embeddings.null_count(),
            chunk_texts.len()
        )));
    }
    let chunk_embeddings: &[f32] = chunk_embeddings
        .values()
        .as_primitive::<Float32Type>()
        .values();

    let query_embedding = provider.embed_query(query).await?;
    let query_embeddings = query_embedding.embedding;

    let usage = get_model_usage(
        embedding_config.provider_name(),
        embedding_config.model_name(),
        BilledUsage::InputTokens(
            query_embedding
                .input_tokens
                .unwrap_or_else(|| estimate_tokens(query.len())),
        ),
    )
    .await;
    let _ = cost_tx.send(usage);

    let scores = score_chunks(chunk_embeddings, chunks.len(), &query_embeddings)?;

    let mut kept: Vec<usize> = scores
        .iter()
        .copied()
        .enumerate()
        .filter(|(_, v)| *v >= SCORE_THRESHOLD)
        .map(|(i, _)| i)
        .collect();

    log::debug!(
        "Document retrieval: candidates={}, threshold={SCORE_THRESHOLD}, kept={}, preview={}",
        scores.len(),
        kept.len(),
        preview(format_args!(
            "{:?}",
            kept.iter().map(|&i| chunk_texts[i]).collect::<Vec<_>>()
        ))
    );

    if kept.is_empty() {
        let mut scored_indices = scores.iter().copied().enumerate().collect::<Vec<_>>();
        scored_indices.sort_by(|a, b| b.1.total_cmp(&a.1));

        kept = scored_indices
            .into_iter()
            .take(FALLBACK_CHUNK_LIMIT)
            .map(|(i, _)| i)
            .collect();

        log::debug!(
            "No chunks passed score threshold {}; falling back to top {} chunk(s) for query '{}'",
            SCORE_THRESHOLD,
            kept.len(),
            preview(query)
        );
    }

    if kept.is_empty() {
        return Ok(Vec::new());
    }

    let Some(reranker_config) = reranker_config else {
        log::debug!(
            "Document retrieval: reranking disabled, returning {} chunks",
            kept.len()
        );
        return Ok(kept.into_iter().map(|i| chunks[i].clone()).collect());
    };

    let kept_texts: Vec<&str> = kept.iter().map(|&i| chunk_texts[i]).collect();
    let reranker = get_reranking_provider_with_config(reranker_config)?;
    let rerank_result = reranker.rerank(&kept_texts, query).await?;

    let rerank_usage = rerank_result.usage.unwrap_or_else(|| {
        BilledUsage::InputTokens(estimate_tokens(
            kept_texts.iter().map(|s| s.len()).sum::<usize>() + query.len(),
        ))
    });
    let usage = get_model_usage(
        reranker_config.provider_name(),
        reranker_config.model_name(),
        rerank_usage,
    )
    .await;
    let _ = cost_tx.send(usage);

    let reranked_chunks = select_reranked_chunks(&chunks, &kept, &rerank_result.indices);
    log::debug!(
        "Document reranking: input_chunks={}, output_chunks={}",
        kept.len(),
        reranked_chunks.len()
    );

    Ok(reranked_chunks)
}

/// Retrieve relevant chunks from one document.
///
/// It uses an embedding-based chunk retrieval from the user-provided file. To do so, it first
/// splits each section into chunks of at most 2048 characters. From here, it uses
/// `embedding_config` to generate embeddings for the query and the chunks, and performs a cosine
/// similarity to prune chunks to those whose similarity scores are at least `SCORE_THRESHOLD`
/// (currently: 0.7). It then uses the `reranker_config` to perform reranking of the retrieved
/// chunks.
///
/// For [`QueryMethod::Hybrid`], this function gives an agent whole sections around the retrieved
/// chunks instead of the chunks themselves, so it has more context; see [`expand_sections`] for
/// how the sections are chosen.
///
/// # Arguments
///
/// * `document` - The document to process
/// * `query` - A query, either from a model or the user
/// * `query_method` - See [`QueryMethod`]
/// * `embedding_config` - Configuration for an embedding provider
/// * `reranker_config` - Configuration for an reranker provider
/// * `client` - An optional [`zqa_rag::llm::factory::LLMClient`]. Must be `Some(..)` if
///   `query_method` is [`QueryMethod::Hybrid`].
/// * `cost_tx` - The channel that priced usage is sent on, once per provider call.
///
/// # Returns
///
/// A list of chunks.
///
/// # Errors
///
/// * `DocumentError::ApiError` if either the embedding or reranker provider could not be
///   obtained, or if the embeddings or reranked chunks could not be computed.
/// * `DocumentError::BadConfig` if `query_method` is [`QueryMethod::Hybrid`] and `client` is
///   `None`.
async fn process_document(
    document: &UserDocument,
    query: &str,
    query_method: QueryMethod,
    embedding_config: &EmbeddingProviderConfig,
    reranker_config: Option<&RerankProviderConfig>,
    client: Option<&LLMClient>,
    cost_tx: &UnboundedSender<UsageMetadata>,
) -> Result<Vec<String>, DocumentError> {
    log::debug!(
        "Processing document {}: method={query_method:?}",
        document.filename
    );
    let reranked_chunks = embedding_retrieval(
        query,
        &document.contents,
        embedding_config,
        reranker_config,
        cost_tx,
    )
    .await?;

    log::debug!(
        "Retrieved {} chunks for {}: {}",
        reranked_chunks.len(),
        document.filename,
        preview(format_args!(
            "{:?}",
            reranked_chunks
                .iter()
                .map(|c| c.content.as_str())
                .collect::<Vec<_>>()
        ))
    );

    if reranked_chunks.is_empty() {
        log::debug!(
            "No document chunks passed retrieval for query '{}' in file '{}'",
            preview(query),
            document.filename
        );
        return Ok(Vec::new());
    }

    if let QueryMethod::Hybrid = query_method {
        let Some(client) = client else {
            return Err(DocumentError::BadConfig(
                "`client` cannot be `None` when `query_method` is 'hybrid'. This is likely a bug."
                    .to_string(),
            ));
        };

        let returned_chunks = expand_sections(&document.contents, &reranked_chunks);

        if returned_chunks.is_empty() {
            log::debug!(
                "No expanded section chunks found for query '{}' in file '{}'; falling back to reranked chunks",
                preview(query),
                document.filename
            );
            return Ok(reranked_chunks.into_iter().map(|c| c.content).collect());
        }

        log::debug!(
            "Hybrid retrieval for {}: retrieved_chunks={}, expanded_sections={}",
            document.filename,
            reranked_chunks.len(),
            returned_chunks.len()
        );
        let result =
            call_subagent(query, &returned_chunks, &document.summary, client, cost_tx).await?;

        // TODO: This is terribly hacky, and is just a stupid way to do this in general.
        // However, the right solution is to use structured outputs (see the other todo in this
        // file).
        let agent_chunks = result
            .split("-----")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>();
        log::debug!(
            "Hybrid retrieval for {}: final_chunks={}",
            document.filename,
            agent_chunks.len()
        );

        Ok(agent_chunks)
    } else {
        Ok(reranked_chunks.into_iter().map(|c| c.content).collect())
    }
}

/// Choose the sections of a document to give the hybrid agent, given the chunks retrieval kept.
///
/// Each chunk counts toward every section it overlaps, since one chunk can hold several short
/// sections. A section that at least `ZOOM_OUT_THRESHOLD` (currently: 0.25) of the chunks overlap
/// is replaced by its parent, so the agent sees the surrounding context. A chosen section's text
/// runs to the next section at the same level or higher, so it includes its subsections. The document
/// title (level 0) is the exception: its subsections are the whole document, so it is never a
/// zoom-out target, and when chosen directly, its text ends at the next section. A section whose
/// ancestor is also chosen is skipped, because the ancestor's text already contains it.
///
/// Section 0 starts at byte 0, so text before the first heading, such as an abstract under an
/// undetected title, belongs to it, as it does in the chunker. `contents.sections` must be sorted
/// by `byte_index`, as `extract_text` returns them.
///
/// # Arguments
///
/// * `contents` - The parsed document the chunks came from.
/// * `chunks` - The chunks retrieval kept, in any order.
///
/// # Returns
///
/// The text of each chosen section, each once and in document order. The list is empty when
/// `contents` has no sections.
fn expand_sections<'a>(contents: &'a ExtractedContent, chunks: &[DocumentChunk]) -> Vec<&'a str> {
    let sections = &contents.sections;
    let text = &contents.text_content;

    if sections.is_empty() {
        return Vec::new();
    }

    let mut section_counts: HashMap<usize, usize> = HashMap::new();

    for chunk in chunks {
        let (start, end) = chunk.byte_range;
        // The sections from the one containing `start` to the last one starting before `end`.
        // Section 0 starts at byte 0, so every chunk overlaps at least one section.
        let first = sections
            .partition_point(|sec| sec.byte_index <= start)
            .saturating_sub(1);
        let last = sections[1..].partition_point(|sec| sec.byte_index < end) + 1;

        for section_idx in first..last {
            *section_counts.entry(section_idx).or_insert(0) += 1;
        }
    }

    let total = chunks.len() as f32;
    let chosen: BTreeSet<usize> = section_counts
        .into_iter()
        .map(|(idx, count)| {
            let parent = sections[idx]
                .parent_idx
                .filter(|&parent| sections[parent].level > 0);

            match parent {
                Some(parent) if count as f32 / total >= ZOOM_OUT_THRESHOLD => parent,
                _ => idx,
            }
        })
        .collect();

    let mut texts = Vec::new();
    // Sections are visited in document order, so an ancestor is always visited before the
    // sections inside it, and those start before the end of its text.
    let mut covered_until = 0;

    for idx in chosen {
        // NOTE: `Chunker::chunk` in `zqa-pdftools` also starts section 0 at byte 0, so text before
        // the first heading is chunked with it. Maintainers should keep the two rules in step.
        let start = if idx == 0 {
            0
        } else {
            sections[idx].byte_index
        };

        if start < covered_until {
            continue;
        }

        let level = sections[idx].level;
        let rest = &sections[idx + 1..];
        let next = if level == 0 {
            rest.first()
        } else {
            rest.iter().find(|sec| sec.level <= level)
        };
        let end = next.map_or(text.len(), |sec| sec.byte_index);

        texts.push(&text[start..end]);
        covered_until = end;
    }

    texts
}

/// Result of the [`QueryDocumentsTool`].
#[derive(serde::Serialize)]
struct QueryDocumentsResult {
    /// The filename, corresponding to a key in the context's `documents`.
    filename: String,
    /// The chunks extracted from the file.
    chunks: Vec<String>,
}

/// Input to [`QueryDocumentsTool`].
#[derive(Deserialize, JsonSchema)]
struct QueryDocumentsToolInput {
    /// The names of the documents to use, e.g., `paper.pdf` or `arxiv:2401.01234v2`. Optional; if
    /// omitted or empty, uses every document in the session.
    filenames: Option<Vec<String>>,
    /// A query to obtain relevant passages
    query: String,
    /// Retrieval strategy. Use `embedding` for a fast, lower-cost lookup, or `hybrid` when the
    /// question needs surrounding context and an LLM is available.
    query_method: QueryMethod,
}

/// The [`ListDocumentsTool`] takes no input, but we need an empty struct as opposed to a unit type
/// to pass to `schema_for`.
#[derive(JsonSchema)]
struct ListDocumentsToolInput {}

/// A tool to list available user-imported documents.
pub(crate) struct ListDocumentsTool {
    ctx: Arc<DocumentsToolContext>,
}

impl ListDocumentsTool {
    pub(crate) fn new(ctx: Arc<DocumentsToolContext>) -> Self {
        Self { ctx }
    }
}

impl Tool for ListDocumentsTool {
    fn name(&self) -> String {
        "list_documents".into()
    }

    fn description(&self) -> String {
        "List all documents available in the session: files the user imported, and fetched arXiv \
         papers, which are named `arxiv:<id>`."
            .into()
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(ListDocumentsToolInput)
    }

    fn call<'a>(
        &'a self,
        _args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + 'a>> {
        Box::pin(async move {
            let map = self
                .ctx
                .documents
                .read()
                .map_err(|e| format!("Failed to obtain RwLock in ListDocumentsTool: {e}"))?;
            let mut files: Vec<&str> = map.keys().map(String::as_str).collect();
            files.sort_unstable();

            Ok(json!({ "documents": files }))
        })
    }
}

/// A tool to get relevant contents from user-imported (non-Zotero) documents.
pub(crate) struct QueryDocumentsTool {
    ctx: Arc<DocumentsToolContext>,
}

impl QueryDocumentsTool {
    pub(crate) fn new(ctx: Arc<DocumentsToolContext>) -> Self {
        Self { ctx }
    }
}

impl Tool for QueryDocumentsTool {
    fn name(&self) -> String {
        QUERY_DOCUMENTS_TOOL_NAME.into()
    }

    fn description(&self) -> String {
        format!(
            "A tool to get relevant contents from the session's documents, which are files the user \
             imported and arXiv papers added by `{ARXIV_FETCH_TOOL_NAME}`. It does not cover the \
             user's Zotero library."
        )
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(QueryDocumentsToolInput)
    }

    #[allow(clippy::too_many_lines)]
    fn call<'a>(
        &'a self,
        args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + 'a>> {
        type FileFuture<'a> =
            Pin<Box<dyn Future<Output = Result<QueryDocumentsResult, DocumentError>> + Send + 'a>>;

        log::debug!("QueryDocumentsTool called with args: {}", preview(&args));

        Box::pin(async move {
            let input: QueryDocumentsToolInput =
                serde_json::from_value(args).map_err(|e| format!("Invalid arguments: {e}"))?;

            let embedding_config = self.ctx.embedding_config.clone();
            let reranker_config = self.ctx.reranker_config.clone();
            let client = self.ctx.client.clone();
            if client.is_none() && matches!(input.query_method, QueryMethod::Hybrid) {
                log::debug!(
                    "Invalid query method {:?} (no LLM client passed)",
                    input.query_method
                );

                return Err(format!(
                    "Query method {:?} was used, but no LLM client was provided during tool creation. This is likely a bug.",
                    input.query_method,
                ));
            }
            let selected_documents: Vec<(String, Arc<UserDocument>)> = {
                let docs_map = self.ctx.documents.read().map_err(|e| {
                    log::debug!("Failed to obtain RwLock in QueryDocumentsTool: {e}");
                    format!("Failed to obtain RwLock in QueryDocumentsTool: {e}")
                })?;

                if docs_map.is_empty() {
                    log::debug!("Error in QueryDocumentsTool: no documents in session.");

                    return Err(format!(
                        "There are no documents in this session. Ask the user to add some by @ing the file name, or add arXiv papers with `{ARXIV_FETCH_TOOL_NAME}`."
                    ));
                }

                if let Some(filenames) = input.filenames.as_deref().filter(|f| !f.is_empty()) {
                    filenames
                        .iter()
                        .map(|filename| {
                            docs_map
                                .get(filename)
                                .map(|doc| (filename.clone(), Arc::clone(doc)))
                                .ok_or_else(|| {
                                    log::debug!("File {filename} does not exist in the session.");
                                    format!("File {filename} does not exist in the session.")
                                })
                        })
                        .collect::<Result<_, _>>()?
                } else {
                    let mut docs = docs_map
                        .iter()
                        .map(|(filename, doc)| (filename.clone(), Arc::clone(doc)))
                        .collect::<Vec<_>>();
                    docs.sort_by(|(a, _), (b, _)| a.cmp(b));
                    docs
                }
            };

            let query = input.query;
            let query_method = input.query_method;
            log::debug!(
                "Document query: selected_documents={}, method={query_method:?}",
                selected_documents.len()
            );

            let mut futures: FuturesOrdered<FileFuture> = FuturesOrdered::new();
            for (filename, doc) in selected_documents {
                let query = query.clone();
                let embedding_config = embedding_config.clone();
                let reranker_config = reranker_config.clone();
                let client = client.clone();
                let cost_tx = &self.ctx.cost_tx;

                futures.push_back(Box::pin(async move {
                    let chunks = process_document(
                        doc.as_ref(),
                        &query,
                        query_method,
                        &embedding_config,
                        reranker_config.as_ref(),
                        client.as_ref(),
                        cost_tx,
                    )
                    .await
                    .map_err(|e| {
                        log::debug!("Document retrieval failed for {filename}: {}", preview(&e));
                        DocumentError::DocumentProcessingFailed(format!("{filename}: {e}"))
                    })?;

                    Ok(QueryDocumentsResult { filename, chunks })
                }));
            }

            let mut all_results = Vec::new();
            let mut errors = Vec::new();

            while let Some(res) = futures.next().await {
                match res {
                    Ok(result) => all_results.push(result),
                    Err(e) => errors.push(e.to_string()),
                }
            }

            log::debug!(
                "QueryDocumentsTool completed: successful_documents={}, failed_documents={}, errors={}",
                all_results.len(),
                errors.len(),
                preview(format_args!("{errors:?}"))
            );

            Ok(json!({
                "results": all_results,
                "errors": errors
            }))
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fmt::Write as _;
    use std::path::PathBuf;

    use dotenv::dotenv;
    use serde_json::json;
    use serial_test::serial;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::{Mutex, mpsc, oneshot};
    use zqa_macros::{test_contains, test_eq, test_ok};
    use zqa_pdftools::parse::{ExtractedContent, SectionBoundary};
    use zqa_rag::config::{
        CohereConfig, GeminiConfig, LLMClientConfig, OllamaConfig, OpenAIConfig, VoyageAIConfig,
    };
    use zqa_rag::constants::{
        DEFAULT_COHERE_EMBEDDING_DIM, DEFAULT_COHERE_EMBEDDING_MODEL, DEFAULT_COHERE_RERANK_MODEL,
        DEFAULT_GEMINI_EMBEDDING_DIM, DEFAULT_GEMINI_EMBEDDING_MODEL, DEFAULT_MAX_RETRIES,
        DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL, DEFAULT_OPENAI_MAX_TOKENS,
        DEFAULT_OPENAI_MODEL_SMALL, DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL,
        DEFAULT_VOYAGE_RERANK_MODEL,
    };
    use zqa_rag::llm::factory::get_client_with_config;

    use super::*;

    fn test_pdf() -> UserDocument {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets/Zotero/storage/7R5XZ5PX/Yedida et al. - 2023 - An expert system for redesigning software for cloud applications.pdf")
            .to_string_lossy()
            .to_string();
        let text = extract_text(&path);

        UserDocument {
            filename: "mono2micro.pdf".into(),
            contents: text.unwrap(),
            summary: String::new(),
        }
    }

    #[test]
    fn query_method_schema_describes_query_tradeoffs() {
        let schema = serde_json::to_value(schemars::schema_for!(QueryMethod)).unwrap();
        let schema_text = schema.to_string();

        assert!(schema_text.contains("Fast, lower-cost semantic retrieval."));
        assert!(
            schema_text
                .contains("Uses an LLM to refine passages and include surrounding sections.")
        );
    }

    async fn run_user_document_tool_test(tool: QueryDocumentsTool, provider_name: &str) {
        let args = json!({
            "filenames": ["mono2micro.pdf"],
            "query": "What problem does this paper solve?",
            "query_method": "embedding",
        });

        let result = tool.call(args).await;
        assert!(
            result.is_ok(),
            "{} QueryDocumentsTool call failed: {:?}",
            provider_name,
            result.err()
        );

        let value = result.unwrap();
        let results = value["results"]
            .as_array()
            .expect("results should be an array");
        assert!(
            !results.is_empty(),
            "{provider_name} results should not be empty; errors: {}",
            value["errors"]
        );

        println!(
            "{} QueryDocumentsTool test passed. Got {} file result(s).",
            provider_name,
            results.len()
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_user_document_tool_openai_embedding() {
        dotenv().ok();

        let api_key =
            std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set for this test");
        let voyage_api_key = std::env::var("VOYAGE_AI_API_KEY")
            .expect("VOYAGE_AI_API_KEY must be set for this test");

        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([(
                "mono2micro.pdf".into(),
                Arc::new(test_pdf()),
            )]))),
            embedding_config: EmbeddingProviderConfig::OpenAI(OpenAIConfig {
                api_key,
                model: String::new(),
                max_tokens: 0,
                embedding_model: DEFAULT_OPENAI_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_OPENAI_EMBEDDING_DIM as usize,
                reasoning_effort: None,
                max_retries: DEFAULT_MAX_RETRIES,
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            }),
            reranker_config: Some(RerankProviderConfig::VoyageAI(VoyageAIConfig {
                api_key: voyage_api_key,
                embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                reranker: DEFAULT_VOYAGE_RERANK_MODEL.to_string(),
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
            })),
            client: None,
            cost_tx: mpsc::unbounded_channel().0,
        });
        let tool = QueryDocumentsTool::new(ctx);

        run_user_document_tool_test(tool, "OpenAI+VoyageAI").await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_user_document_tool_voyageai_embedding() {
        dotenv().ok();

        let api_key = std::env::var("VOYAGE_AI_API_KEY")
            .expect("VOYAGE_AI_API_KEY must be set for this test");

        let voyage_config = VoyageAIConfig {
            api_key,
            embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.to_string(),
            embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            reranker: DEFAULT_VOYAGE_RERANK_MODEL.to_string(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        };

        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([(
                "mono2micro.pdf".into(),
                Arc::new(test_pdf()),
            )]))),
            embedding_config: EmbeddingProviderConfig::VoyageAI(voyage_config.clone()),
            reranker_config: Some(RerankProviderConfig::VoyageAI(voyage_config)),
            client: None,
            cost_tx: mpsc::unbounded_channel().0,
        });
        let tool = QueryDocumentsTool::new(ctx);

        run_user_document_tool_test(tool, "VoyageAI").await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_user_document_tool_cohere_embedding() {
        dotenv().ok();

        let api_key =
            std::env::var("COHERE_API_KEY").expect("COHERE_API_KEY must be set for this test");

        let cohere_config = CohereConfig {
            api_key,
            embedding_model: DEFAULT_COHERE_EMBEDDING_MODEL.to_string(),
            embedding_dims: DEFAULT_COHERE_EMBEDDING_DIM as usize,
            reranker: DEFAULT_COHERE_RERANK_MODEL.to_string(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        };

        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([(
                "mono2micro.pdf".into(),
                Arc::new(test_pdf()),
            )]))),
            embedding_config: EmbeddingProviderConfig::Cohere(cohere_config.clone()),
            reranker_config: Some(RerankProviderConfig::Cohere(cohere_config)),
            client: None,
            cost_tx: mpsc::unbounded_channel().0,
        });
        let tool = QueryDocumentsTool::new(ctx);

        run_user_document_tool_test(tool, "Cohere").await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_user_document_tool_gemini_embedding() {
        dotenv().ok();

        let gemini_api_key = std::env::var("GEMINI_API_KEY")
            .or_else(|_| std::env::var("GOOGLE_API_KEY"))
            .expect("GEMINI_API_KEY or GOOGLE_API_KEY must be set for this test");
        let voyage_api_key = std::env::var("VOYAGE_AI_API_KEY")
            .expect("VOYAGE_AI_API_KEY must be set for this test");

        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([(
                "mono2micro.pdf".into(),
                Arc::new(test_pdf()),
            )]))),
            embedding_config: EmbeddingProviderConfig::Gemini(GeminiConfig {
                api_key: gemini_api_key,
                model: String::new(),
                embedding_model: DEFAULT_GEMINI_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_GEMINI_EMBEDDING_DIM as usize,
                reasoning_effort: None,
                max_retries: DEFAULT_MAX_RETRIES,
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            }),
            reranker_config: Some(RerankProviderConfig::VoyageAI(VoyageAIConfig {
                api_key: voyage_api_key,
                embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                reranker: DEFAULT_VOYAGE_RERANK_MODEL.to_string(),
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
            })),
            client: None,
            cost_tx: mpsc::unbounded_channel().0,
        });
        let tool = QueryDocumentsTool::new(ctx);

        run_user_document_tool_test(tool, "Gemini+VoyageAI").await;
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_user_document_tool_hybrid_openai() {
        dotenv().ok();

        let api_key =
            std::env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY must be set for this test");
        let voyage_api_key = std::env::var("VOYAGE_AI_API_KEY")
            .expect("VOYAGE_AI_API_KEY must be set for this test");

        let client =
            get_client_with_config(&LLMClientConfig::OpenAI(zqa_rag::config::OpenAIConfig {
                api_key: api_key.clone(),
                model: DEFAULT_OPENAI_MODEL_SMALL.to_string(),
                max_tokens: DEFAULT_OPENAI_MAX_TOKENS,
                embedding_model: DEFAULT_OPENAI_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_OPENAI_EMBEDDING_DIM as usize,
                reasoning_effort: None,
                max_retries: DEFAULT_MAX_RETRIES,
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            }))
            .expect("Failed to create OpenAI client");

        let (cost_tx, mut cost_rx) = mpsc::unbounded_channel();
        let _documents = test_pdf();
        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([(
                "mono2micro.pdf".into(),
                Arc::new(test_pdf()),
            )]))),
            embedding_config: EmbeddingProviderConfig::OpenAI(OpenAIConfig {
                api_key,
                model: String::new(),
                max_tokens: 0,
                embedding_model: DEFAULT_OPENAI_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_OPENAI_EMBEDDING_DIM as usize,
                reasoning_effort: None,
                max_retries: DEFAULT_MAX_RETRIES,
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            }),
            reranker_config: Some(RerankProviderConfig::VoyageAI(VoyageAIConfig {
                api_key: voyage_api_key,
                embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.to_string(),
                embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                reranker: DEFAULT_VOYAGE_RERANK_MODEL.to_string(),
                max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
            })),
            client: Some(client),
            cost_tx,
        });
        let tool = QueryDocumentsTool::new(ctx);

        let args = serde_json::json!({
            "filenames": ["mono2micro.pdf"],
            "query": "What problem does this paper solve?",
            "query_method": "hybrid",
        });

        let result = tool.call(args).await;
        assert!(
            result.is_ok(),
            "Hybrid OpenAI QueryDocumentsTool call failed: {:?}",
            result.err()
        );

        let value = result.unwrap();
        let results = value["results"]
            .as_array()
            .expect("results should be an array");
        assert!(
            !results.is_empty(),
            "Hybrid OpenAI results should not be empty"
        );

        let mut usage = UsageMetadata::default();
        while let Ok(update) = cost_rx.try_recv() {
            usage += update;
        }
        assert!(usage.input_tokens > 0, "document usage should be reported");

        println!(
            "Hybrid OpenAI QueryDocumentsTool test passed. Got {} file result(s).",
            results.len()
        );
    }

    fn make_doc(text: &str, sections: Vec<SectionBoundary>) -> UserDocument {
        UserDocument {
            filename: "test".to_string(),
            contents: ExtractedContent {
                text_content: text.to_string(),
                sections,
                page_count: 1,
            },
            summary: String::new(),
        }
    }

    fn make_section(byte_index: usize, level: usize, parent_idx: Option<usize>) -> SectionBoundary {
        SectionBoundary {
            page_number: 0,
            byte_index,
            level,
            parent_idx,
            font_size: 12.0,
        }
    }

    #[test]
    fn test_expand_sections() {
        // The kept chunks' byte ranges, and the section texts expected for them.
        type Case<'a> = (&'a [(usize, usize)], &'a [&'a str]);

        let contents = ExtractedContent {
            text_content: "Title     1 Intro   2 Method  2.1 Data  2.2 Model 3 Results ".into(),
            sections: vec![
                make_section(0, 0, None),
                make_section(10, 1, Some(0)),
                make_section(20, 1, Some(0)),
                make_section(30, 2, Some(2)),
                make_section(40, 2, Some(2)),
                make_section(50, 1, Some(0)),
            ],
            page_count: 1,
        };
        let chunk_at = |byte_range: (usize, usize)| DocumentChunk {
            chunk_id: 1,
            chunk_count: 1,
            content: String::new(),
            byte_range,
            page_range: (1, 1),
            strategy: ChunkingStrategy::SectionBased(2048),
        };
        let cases: [Case; 6] = [
            // A busy subsection zooms out to its parent, subsections included.
            (&[(30, 35), (35, 40)], &["2 Method  2.1 Data  2.2 Model "]),
            // Two subsections of one parent give one copy of the parent.
            (&[(30, 35), (40, 45)], &["2 Method  2.1 Data  2.2 Model "]),
            // A top-level section does not zoom out to the title.
            (&[(10, 15), (15, 20)], &["1 Intro   "]),
            // Below the threshold, sections stay as they are; "2.1" is skipped because "2" holds
            // it, and the output is in document order.
            (
                &[
                    (50, 55),
                    (30, 35),
                    (20, 25),
                    (10, 15),
                    (10, 15),
                    (10, 15),
                    (10, 15),
                    (10, 15),
                ],
                &["1 Intro   ", "2 Method  2.1 Data  2.2 Model ", "3 Results "],
            ),
            // A chunk spanning two sections counts toward both.
            (
                &[(45, 55)],
                &["2 Method  2.1 Data  2.2 Model ", "3 Results "],
            ),
            // A title chosen directly gives only its own text, not the whole document.
            (&[(0, 5), (50, 55)], &["Title     ", "3 Results "]),
        ];

        for (ranges, expected) in cases {
            let chunks: Vec<DocumentChunk> = ranges.iter().map(|&range| chunk_at(range)).collect();
            assert_eq!(
                expand_sections(&contents, &chunks),
                expected,
                "chunks at {ranges:?}"
            );
        }

        // Text before the first heading belongs to section 0, so a chunk there counts toward it
        // and section 0's text includes it.
        let contents = ExtractedContent {
            text_content: "Abstract. 1 Intro   2 Method  ".into(),
            sections: vec![make_section(10, 1, None), make_section(20, 1, None)],
            page_count: 1,
        };
        let chunks = [chunk_at((0, 5)), chunk_at((20, 25))];
        assert_eq!(
            expand_sections(&contents, &chunks),
            ["Abstract. 1 Intro   ", "2 Method  "]
        );
    }

    #[test]
    fn test_parse_user_document_file_not_found() {
        let path = PathBuf::from("/nonexistent/path/file.pdf");
        let result = parse_user_document(&path);
        assert!(matches!(
            result,
            Err(DocumentError::TextExtractionFailed(_))
        ));
    }

    #[test]
    fn test_parse_user_document_success() {
        let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets/Zotero/storage/7R5XZ5PX/Yedida et al. - 2023 - An expert system for redesigning software for cloud applications.pdf");
        let result = parse_user_document(&path);
        test_ok!(result);

        let doc = result.unwrap();
        test_eq!(doc.filename, path.to_str().unwrap());
        assert_ne!(doc.contents.text_content, "");
        assert_ne!(doc.summary, "");
    }

    #[test]
    fn test_summary_end_index_introduction_within_threshold() {
        // "introduction" starts at byte 50, which is within max_summary_sec_pos=1000
        let text = format!("{}introduction rest of document", " ".repeat(50));
        let doc = make_doc(&text, vec![]);
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 50);
    }

    #[test]
    fn test_summary_end_index_introduction_case_insensitive() {
        let text = format!("{}Introduction rest of document", " ".repeat(50));
        let doc = make_doc(&text, vec![]);
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 50);
    }

    #[test]
    fn test_summary_end_index_introduction_beyond_threshold_falls_back_to_sections() {
        // "introduction" at 2000, beyond max_summary_sec_pos=1000
        // Section at byte 200, next section at byte 500 (diff=300 >= min_summary_sec_len=100)
        let text = format!("{}introduction", "x".repeat(2000));
        let doc = make_doc(
            &text,
            vec![make_section(200, 1, None), make_section(500, 1, None)],
        );
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        // Should return s.byte_index = 500
        test_eq!(idx, 500);
    }

    #[test]
    fn test_summary_end_index_no_introduction_uses_sections() {
        let text = "x".repeat(2000);
        let doc = make_doc(
            &text,
            vec![make_section(100, 1, None), make_section(400, 1, None)],
        );
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 400);
    }

    #[test]
    fn test_summary_end_index_no_introduction_section_too_small() {
        // Section gap is 10 < min_summary_sec_len=100, so falls through to the default
        let text = "x".repeat(2000);
        let doc = make_doc(
            &text,
            vec![make_section(100, 1, None), make_section(110, 1, None)],
        );
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        // Falls to min(len-1, max_summary_sec_pos) = min(1999, 1000) = 1000
        test_eq!(idx, 1000);
    }

    #[test]
    fn test_summary_end_index_no_introduction_no_sections() {
        let text = "x".repeat(2000);
        let doc = make_doc(&text, vec![]);
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 1000);
    }

    #[test]
    fn test_summary_end_index_short_document_no_sections() {
        // Document shorter than max_summary_sec_pos; returns len-1
        let text = "short".to_string();
        let doc = make_doc(&text, vec![]);
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 5); // len=5, min(5, 1000)=5
    }

    #[test]
    fn test_score_chunks_guards_zero_and_mismatched_dims() {
        // An empty query embedding must return an explicit error instead of panicking.
        assert!(matches!(
            score_chunks(&[1.0, 0.0], 1, &[]),
            Err(DocumentError::DocumentProcessingFailed(_))
        ));

        // Mismatched chunk embedding buffer length returns an explicit error.
        assert!(matches!(
            score_chunks(&[1.0, 0.0, 0.0], 2, &[1.0, 0.0]),
            Err(DocumentError::DocumentProcessingFailed(_))
        ));

        let scores = score_chunks(&[1.0, 0.0, 0.0, 1.0], 2, &[2.0, 0.0]).unwrap();
        test_eq!(scores.len(), 2);
        assert!((scores[0] - 1.0).abs() < 1e-6);
        assert!(scores[1].abs() < 1e-6);
    }

    #[test]
    fn test_select_reranked_chunks_skips_out_of_bounds_indices() {
        let make_chunk = |content: &str| DocumentChunk {
            chunk_id: 1,
            chunk_count: 3,
            content: content.into(),
            byte_range: (0, content.len()),
            page_range: (1, 1),
            strategy: ChunkingStrategy::SectionBased(2048),
        };
        let chunks = vec![make_chunk("c0"), make_chunk("c1"), make_chunk("c2")];
        let kept = [2, 0];

        let reranked = select_reranked_chunks(&chunks, &kept, &[1, 5, 0]);
        let contents: Vec<&str> = reranked.iter().map(|c| c.content.as_str()).collect();
        test_eq!(contents, vec!["c0", "c2"]);
    }

    #[test]
    fn test_summary_end_index_section_beyond_threshold_skipped() {
        // Section starts at 1500, beyond max_summary_sec_pos=1000, so no valid pair found
        let text = "x".repeat(3000);
        let doc = make_doc(
            &text,
            vec![make_section(1500, 1, None), make_section(2000, 1, None)],
        );
        let config = SummaryIndexConfig::default();
        let idx = get_summary_end_index(&doc.contents, config);

        test_eq!(idx, 1000);
    }

    fn minimal_blank_pdf() -> Vec<u8> {
        let objects = [
            "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
        ];
        let mut out = String::from("%PDF-1.4\n");
        let mut offsets = Vec::with_capacity(objects.len());
        for obj in objects {
            offsets.push(out.len());
            out.push_str(obj);
        }
        let xref_offset = out.len();
        write!(out, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).unwrap();
        for offset in offsets {
            writeln!(out, "{offset:010} 00000 n ").unwrap();
        }
        write!(
            out,
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .unwrap();
        out.into_bytes()
    }

    #[test]
    fn test_parse_user_document_rejects_blank_pdf() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("blank.pdf");
        std::fs::write(&path, minimal_blank_pdf()).unwrap();

        // Confirm the PDF itself parses cleanly with empty text, so the error comes from the
        // blank-text guard rather than a malformed PDF.
        let extracted = extract_text(path.to_str().unwrap()).unwrap();
        test_eq!(extracted.text_content.trim(), "");

        let Err(err) = parse_user_document(&path) else {
            panic!("expected blank PDF to return an error");
        };
        assert!(matches!(err, DocumentError::TextExtractionFailed(_)));
        test_contains!(err.to_string(), "no extractable text");
    }

    #[tokio::test]
    async fn test_list_documents_tool_sorts_keys_and_ignores_args() {
        let ctx = Arc::new(DocumentsToolContext {
            documents: Arc::new(RwLock::new(HashMap::from([
                ("zeta.pdf".into(), Arc::new(make_doc("z", vec![]))),
                ("alpha.pdf".into(), Arc::new(make_doc("a", vec![]))),
                ("mid.pdf".into(), Arc::new(make_doc("m", vec![]))),
            ]))),
            embedding_config: EmbeddingProviderConfig::Ollama(OllamaConfig::default()),
            reranker_config: None,
            client: None,
            cost_tx: mpsc::unbounded_channel().0,
        });
        let tool = ListDocumentsTool::new(ctx);

        for args in [json!({}), json!(null), json!("")] {
            let result = tool.call(args).await;
            test_ok!(result);
            test_eq!(
                result.unwrap(),
                json!({ "documents": ["alpha.pdf", "mid.pdf", "zeta.pdf"] })
            );
        }
    }

    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, String) {
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF before HTTP headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };

        let headers = std::str::from_utf8(&buf[..header_end]).unwrap();
        let path = headers
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("")
            .to_string();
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

        let body =
            String::from_utf8(buf[header_end..header_end + content_length].to_vec()).unwrap();
        (path, body)
    }

    #[serial]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_query_documents_tool_offline_ordering_errors_and_partial_usage() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());

        // Make `a.pdf` wait until `b.pdf` has already responded so `FuturesOrdered` is tested
        // against out-of-order completion.
        let (b_done_tx, b_done_rx) = oneshot::channel::<()>();
        let b_done_tx = Arc::new(Mutex::new(Some(b_done_tx)));
        let b_done_rx = Arc::new(Mutex::new(Some(b_done_rx)));

        let server_tx = Arc::clone(&b_done_tx);
        let server_rx = Arc::clone(&b_done_rx);
        let server = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let tx = Arc::clone(&server_tx);
                let rx = Arc::clone(&server_rx);
                tokio::spawn(async move {
                    let (path, body) = read_http_request(&mut stream).await;
                    let (status, response_body, notify_b_done) = if path == "/v1/messages" {
                        (
                            "500 Internal Server Error",
                            r#"{"error":{"type":"api_error","message":"subagent down"}}"#.into(),
                            false,
                        )
                    } else {
                        let parsed: serde_json::Value = serde_json::from_str(&body).unwrap();
                        let inputs = parsed["input"].as_array().unwrap();

                        // Trigger a partial batch failure on the 1-item tail batch for the
                        // 33-chunk document (the 32-item first batch succeeds with tokens).
                        if inputs.len() == 1 && inputs[0].as_str().unwrap().starts_with("PARTIAL_")
                        {
                            (
                                "500 Internal Server Error",
                                r#"{"error":"second batch failed"}"#.into(),
                                false,
                            )
                        } else {
                            if inputs
                                .iter()
                                .any(|v| v.as_str().is_some_and(|s| s.contains("DOC_A")))
                                && let Some(rx) = rx.lock().await.take()
                            {
                                let _ = rx.await;
                            }

                            let embeddings: Vec<[f32; 2]> = vec![[1.0, 0.0]; inputs.len()];
                            let resp = json!({
                                "embeddings": embeddings,
                                "prompt_eval_count": 120,
                            })
                            .to_string();

                            let is_doc_b = inputs
                                .iter()
                                .any(|v| v.as_str().is_some_and(|s| s.contains("DOC_B")));

                            ("200 OK", resp, is_doc_b)
                        }
                    };

                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                        response_body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                    if notify_b_done && let Some(tx) = tx.lock().await.take() {
                        let _ = tx.send(());
                    }
                });
            }
        });

        let state_dir = tempfile::tempdir().unwrap();
        std::fs::write(state_dir.path().join("pricing_cache.json"), "{}").unwrap();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.path()))], async {
            let ollama_cfg = OllamaConfig {
                model: "test-model".into(),
                embedding_model: "test-embed".into(),
                embedding_dims: 2,
                base_url,
                max_tokens: 128,
                max_retries: 0,
                ..OllamaConfig::default()
            };
            let embedding_config = EmbeddingProviderConfig::Ollama(ollama_cfg.clone());
            let client = get_client_with_config(&LLMClientConfig::Ollama(ollama_cfg)).unwrap();

            // Case A: empty `filenames: []` searches all session documents and preserves sorted
            // filename order even when `b.pdf` finishes before `a.pdf`.
            let (cost_tx, _cost_rx) = mpsc::unbounded_channel();
            let ctx = Arc::new(DocumentsToolContext {
                documents: Arc::new(RwLock::new(HashMap::from([
                    (
                        "b.pdf".into(),
                        Arc::new(make_doc("DOC_B relevant text", vec![])),
                    ),
                    (
                        "a.pdf".into(),
                        Arc::new(make_doc("DOC_A relevant text", vec![])),
                    ),
                ]))),
                embedding_config: embedding_config.clone(),
                reranker_config: None,
                client: Some(client.clone()),
                cost_tx,
            });
            let tool = QueryDocumentsTool::new(ctx);

            let res = tool
                .call(json!({
                    "filenames": [],
                    "query": "relevant",
                    "query_method": "embedding",
                }))
                .await
                .unwrap();
            let filenames: Vec<&str> = res["results"]
                .as_array()
                .unwrap()
                .iter()
                .map(|r| r["filename"].as_str().unwrap())
                .collect();
            test_eq!(filenames, vec!["a.pdf", "b.pdf"]);
            test_eq!(res["errors"].as_array().unwrap().len(), 0);

            // Case B: hybrid sub-agent failure names the file and uses neutral provider error text.
            let (cost_tx, _cost_rx) = mpsc::unbounded_channel();
            let hybrid_doc = UserDocument {
                filename: "hybrid_fail.pdf".into(),
                contents: ExtractedContent {
                    text_content: "Intro text\nMethod details".into(),
                    sections: vec![make_section(0, 1, None), make_section(11, 1, None)],
                    page_count: 1,
                },
                summary: "Intro text".into(),
            };
            let ctx = Arc::new(DocumentsToolContext {
                documents: Arc::new(RwLock::new(HashMap::from([(
                    "hybrid_fail.pdf".into(),
                    Arc::new(hybrid_doc),
                )]))),
                embedding_config: embedding_config.clone(),
                reranker_config: None,
                client: Some(client),
                cost_tx,
            });
            let tool = QueryDocumentsTool::new(ctx);

            let res = tool
                .call(json!({
                    "filenames": ["hybrid_fail.pdf"],
                    "query": "method",
                    "query_method": "hybrid",
                }))
                .await
                .unwrap();
            let errors = res["errors"].as_array().unwrap();
            test_eq!(errors.len(), 1);
            let err_msg = errors[0].as_str().unwrap();
            test_contains!(err_msg, "hybrid_fail.pdf");
            test_contains!(err_msg, "Provider error");
            assert!(!err_msg.contains("Embedding-based retrieval failed"));
            assert!(!err_msg.contains("Error getting embedding provider"));

            // Case C: partial batch embedding failure sends billed usage before returning Err.
            let (cost_tx, mut cost_rx) = mpsc::unbounded_channel();
            let mut partial_text = "x".repeat(2048 * 32);
            partial_text.push_str("PARTIAL_TAIL");
            let partial_doc = make_doc(&partial_text, vec![]);

            let err = embedding_retrieval(
                "query",
                &partial_doc.contents,
                &embedding_config,
                None,
                &cost_tx,
            )
            .await
            .unwrap_err();
            assert!(matches!(err, DocumentError::DocumentProcessingFailed(_)));
            test_contains!(err.to_string(), "1 of 33 texts could not be embedded");
            assert!(
                cost_rx.try_recv().is_ok(),
                "billed embedding usage should be sent before returning null-row error"
            );
        })
        .await;

        server.abort();
    }
}
