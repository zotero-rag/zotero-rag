use std::fmt;
use std::sync::Arc;

use arrow_array::cast::AsArray;
use arrow_array::types::Float32Type;
use arrow_array::{Array, ArrayRef, FixedSizeListArray, Float32Array, RecordBatch, StringArray};
use arrow_schema;
use thiserror::Error;
use tokio::sync::mpsc;
use zqa_rag::embedding::common::{EmbeddingProviderConfig, get_embedding_provider_with_config};
use zqa_rag::llm::errors::LLMError;
use zqa_rag::vector::backends::lance::LanceError;

use super::library::{LibraryParsingError, parse_library};
use crate::io::EngineEvent;
use crate::store::lance::LanceZoteroStore;
use crate::utils::library::{ZoteroItem, ZoteroItemMetadata};

/// Version of the schema returned by [`get_schema`]. When you change the schema, increase this and
/// add a step to `LanceZoteroStore::migrate`. Stores without a recorded version are version 0.
pub(crate) const SCHEMA_VERSION: i64 = 1;

/// An enum containing the fields stored by our application in `LanceDB`, in order. Implementations
/// `as_ref()` and `into()` are provided to convert this to `&str` and `String` respectively.
#[derive(Debug, Copy, Clone)]
pub(crate) enum DbFields {
    LibraryKey,
    Title,
    FilePath,
    PdfText,
    Embeddings,
    ParentKey,
    FileHash,
    AttachmentTitle,
}

impl DbFields {
    /// The fields that make up a [`ZoteroItemMetadata`]. This leaves out the PDF text and embedding,
    /// which are large, so prefer selecting these when you only need the metadata.
    pub(crate) const fn metadata_fields() -> [Self; 6] {
        [
            Self::LibraryKey,
            Self::Title,
            Self::FilePath,
            Self::ParentKey,
            Self::FileHash,
            Self::AttachmentTitle,
        ]
    }
}

impl AsRef<str> for DbFields {
    fn as_ref(&self) -> &str {
        match self {
            Self::LibraryKey => "library_key",
            Self::Title => "title",
            Self::PdfText => "pdf_text",
            Self::FilePath => "file_path",
            Self::Embeddings => "embeddings",
            Self::ParentKey => "parent_key",
            Self::FileHash => "file_hash",
            Self::AttachmentTitle => "attachment_title",
        }
    }
}

impl fmt::Display for DbFields {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_ref())
    }
}

impl From<DbFields> for String {
    fn from(value: DbFields) -> Self {
        value.as_ref().into()
    }
}

/// This name is a bit of a misnomer, in that this does not only represent errors from Arrow.
/// However, the rationale behind naming it as such is that `arrow.rs` is the high-level interface
/// for the application to `LanceDB`, PDF parsing, and other lower-level operations. As errors from
/// those functions propagate, they are captured here. In general, this enum should not be used
/// outside this file, except perhaps to `impl From<ArrowError>`.
#[derive(Debug, Error)]
pub enum ArrowError {
    #[error("Arrow schema error: {0}")]
    ArrowSchemaError(#[from] arrow_schema::ArrowError),
    #[error("LanceDB error: {0}")]
    LanceError(String),
    #[error("SQLite error: {0}")]
    SqliteError(String),
    #[error(transparent)]
    LLMError(#[from] LLMError),
    #[error("Path contains invalid UTF-8 characters")]
    PathEncodingError,
    #[error("{0}")]
    PdfParsingError(String),
    #[error("{0}")]
    Other(String),
}

impl From<lancedb::Error> for ArrowError {
    fn from(value: lancedb::Error) -> Self {
        Self::LanceError(value.to_string())
    }
}

impl From<LibraryParsingError> for ArrowError {
    fn from(value: LibraryParsingError) -> Self {
        match value {
            LibraryParsingError::SqlError(msg) => Self::SqliteError(msg),
            LibraryParsingError::LanceDBError(msg) => Self::LanceError(msg),
            LibraryParsingError::PdfParsingError(msg) => Self::PdfParsingError(msg),
        }
    }
}

impl From<LanceError> for ArrowError {
    fn from(value: LanceError) -> Self {
        Self::LanceError(value.to_string())
    }
}

/// Validate that configured embedding dimensions are positive and fit within Arrow's `i32`
/// fixed-size list width.
///
/// # Errors
///
/// * `ArrowError::Other` if `dims` is zero or exceeds `i32::MAX`.
fn validate_embedding_dim(dims: usize) -> Result<i32, ArrowError> {
    if dims == 0 {
        return Err(ArrowError::Other(
            "Embedding dimensions must be greater than zero.".into(),
        ));
    }

    i32::try_from(dims).map_err(|_| {
        ArrowError::Other(format!(
            "Embedding dimensions ({dims}) exceed Arrow's maximum ({}).",
            i32::MAX
        ))
    })
}

/// Fallibly build the schema for our `LanceDB` table using the configured embedding dimensions.
///
/// # Arguments
///
/// * `embedding_config` - The embedding provider and its configuration.
///
/// # Returns
///
/// The schema in Arrow format.
///
/// # Errors
///
/// * `ArrowError::Other` if `embedding_config.dims()` is zero or exceeds Arrow's `i32` limit.
pub fn try_get_schema(
    embedding_config: &EmbeddingProviderConfig,
) -> Result<arrow_schema::Schema, ArrowError> {
    let dims = validate_embedding_dim(embedding_config.dims())?;

    Ok(arrow_schema::Schema::new(vec![
        arrow_schema::Field::new(DbFields::LibraryKey, arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new(DbFields::Title, arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new(DbFields::FilePath, arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new(DbFields::PdfText, arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new(
            DbFields::Embeddings,
            arrow_schema::DataType::FixedSizeList(
                Arc::new(arrow_schema::Field::new(
                    "item",
                    arrow_schema::DataType::Float32,
                    true,
                )),
                dims,
            ),
            false,
        ),
        arrow_schema::Field::new(DbFields::ParentKey, arrow_schema::DataType::Utf8, false),
        arrow_schema::Field::new(DbFields::FileHash, arrow_schema::DataType::Utf8, true),
        arrow_schema::Field::new(
            DbFields::AttachmentTitle,
            arrow_schema::DataType::Utf8,
            true,
        ),
    ]))
}

/// Get the schema for our `LanceDB` table using the configured embedding dimensions.
///
/// Prefer [`try_get_schema`] when embedding dimensions come from user configuration.
///
/// # Arguments
///
/// * `embedding_config` - The embedding provider and its configuration.
///
/// # Returns
///
/// The schema in Arrow format.
///
/// # Panics
///
/// * If `embedding_config.dims()` is zero or exceeds Arrow's `i32` limit.
#[must_use]
pub fn get_schema(embedding_config: &EmbeddingProviderConfig) -> arrow_schema::Schema {
    try_get_schema(embedding_config)
        .expect("Embedding dimensions must be positive and fit within Arrow's i32 limit")
}

/// A helper that converts an arbitrary `Vec<ZoteroItem>` into a `RecordBatch`, computing their
/// embeddings. Note that because we need the embedding provider as well, this can't be done with
/// just a `From<..>` implementation.
///
/// Items the embedding provider could not embed are left out of the batch rather than stored with
/// a placeholder vector. Since they are not in the store, the next `/process` picks them up again.
///
/// # Arguments:
///
/// * `items` - The items to convert to a `RecordBatch`
/// * `embedding_config` - Configuration for the embedding provider to use when computing embeddings.
///
/// # Errors
///
/// * `ArrowError::PathEncodingError` if a Zotero item's path is not valid Unicode.
/// * `ArrowError::LLMError` if the embedding provider could not be obtained or embedding fails.
/// * `ArrowError::ArrowSchemaError` if creating the final `RecordBatch` fails.
///
/// # Returns
///
/// A tuple with:
/// * a `RecordBatch` that can be used to interact with `LanceDB`;
/// * a `Vec` of indices of items where embedding failed.
pub fn library_to_arrow(
    items: &[ZoteroItem],
    embedding_config: &EmbeddingProviderConfig,
) -> Result<(RecordBatch, Vec<usize>), ArrowError> {
    let embedding_provider = get_embedding_provider_with_config(embedding_config)?;
    let pdf_texts = StringArray::from(
        items
            .iter()
            .map(|item| item.text.as_str())
            .collect::<Vec<&str>>(),
    );
    let embeddings = embedding_provider.compute_source_embeddings(Arc::new(pdf_texts))?;

    embedded_items_to_arrow(items, embeddings.as_fixed_size_list(), embedding_config)
}

/// Build a `RecordBatch` with only the library key and the columns copied from Zotero without
/// parsing the PDF, for example to update rows that are already stored.
///
/// # Arguments
///
/// * `items` - The metadata to convert.
///
/// # Returns
///
/// A `RecordBatch` with one row per item.
///
/// # Errors
///
/// * `ArrowError::PathEncodingError` if an item's path is not valid Unicode.
/// * `ArrowError::ArrowSchemaError` if creating the `RecordBatch` fails.
pub(crate) fn item_metadata_to_arrow<'a>(
    items: impl Iterator<Item = &'a ZoteroItemMetadata> + Clone,
) -> Result<RecordBatch, ArrowError> {
    let library_keys = StringArray::from_iter_values(items.clone().map(|i| &i.library_key));
    let titles = StringArray::from_iter_values(items.clone().map(|i| &i.title));
    let file_paths = items
        .clone()
        .map(|i| i.file_path.to_str().ok_or(ArrowError::PathEncodingError))
        .collect::<Result<Vec<&str>, ArrowError>>()?;
    let parent_keys = StringArray::from_iter_values(items.clone().map(|i| &i.parent_key));
    let file_hashes: StringArray = items.clone().map(|i| i.file_hash.as_deref()).collect();
    let attachment_titles: StringArray = items.map(|i| i.attachment_title.as_deref()).collect();

    Ok(RecordBatch::try_from_iter_with_nullable([
        (
            DbFields::LibraryKey,
            Arc::new(library_keys) as ArrayRef,
            false,
        ),
        (DbFields::Title, Arc::new(titles), false),
        (
            DbFields::FilePath,
            Arc::new(StringArray::from(file_paths)),
            false,
        ),
        (DbFields::ParentKey, Arc::new(parent_keys), false),
        (DbFields::FileHash, Arc::new(file_hashes), true),
        (DbFields::AttachmentTitle, Arc::new(attachment_titles), true),
    ])?)
}

/// Build a `RecordBatch` from items and their computed embeddings, leaving out the items whose
/// embedding is null because the provider failed to embed them.
///
/// # Arguments
///
/// * `items` - The items to convert to a `RecordBatch`
/// * `embeddings` - The embeddings for `items`, in the same order, with a null entry for each item
///   that could not be embedded.
/// * `embedding_config` - The embedding config, which determines the schema.
///
/// # Errors
///
/// * `ArrowError::PathEncodingError` if a Zotero item's path is not valid Unicode.
/// * `ArrowError::Other` if the number or dimension of the embeddings does not match the items
///   and the config.
/// * `ArrowError::ArrowSchemaError` if creating the final `RecordBatch` fails.
///
/// # Returns
///
/// A tuple with:
/// * a `RecordBatch` containing only the items that were embedded;
/// * a `Vec` of indices of items where embedding failed.
fn embedded_items_to_arrow(
    items: &[ZoteroItem],
    embeddings: &FixedSizeListArray,
    embedding_config: &EmbeddingProviderConfig,
) -> Result<(RecordBatch, Vec<usize>), ArrowError> {
    if embeddings.len() != items.len() {
        return Err(ArrowError::Other(format!(
            "Got {} embeddings for {} items.",
            embeddings.len(),
            items.len()
        )));
    }

    let dim = embedding_config.dims();
    let value_len = embeddings.value_length();

    if usize::try_from(value_len) != Ok(dim) {
        return Err(ArrowError::Other(format!(
            "All embeddings must have dimension {dim}."
        )));
    }

    let (embedded, failed): (Vec<_>, Vec<_>) = items
        .iter()
        .enumerate()
        .partition(|&(i, _)| embeddings.is_valid(i));
    let embedding_values = embeddings.values().as_primitive::<Float32Type>();
    let embedding_values = if failed.is_empty() {
        // The common case: reuse the provider's buffer instead of copying it.
        embedding_values.clone()
    } else {
        log::warn!(
            "{} items could not be embedded and were not saved; they will be retried on a later run: {}",
            failed.len(),
            failed
                .iter()
                .map(|(_, item)| item.metadata.title.as_str())
                .collect::<Vec<_>>()
                .join(", ")
        );
        embedded
            .iter()
            .flat_map(|&(i, _)| &embedding_values.values()[i * dim..(i + 1) * dim])
            .copied()
            .collect::<Float32Array>()
    };

    let embedded: Vec<&ZoteroItem> = embedded.into_iter().map(|(_, item)| item).collect();
    let pdf_texts: StringArray = embedded
        .iter()
        .map(|item| Some(item.text.as_str()))
        .collect();
    let embeddings = FixedSizeListArray::try_new(
        Arc::new(arrow_schema::Field::new(
            "item",
            arrow_schema::DataType::Float32,
            true,
        )),
        value_len,
        Arc::new(embedding_values),
        None,
    )?;
    let metadata_columns = item_metadata_to_arrow(embedded.iter().map(|item| &item.metadata))?;
    let metadata_column = |field: DbFields| Arc::clone(&metadata_columns[field.as_ref()]);

    let failed_idx = failed.into_iter().map(|(idx, _)| idx).collect();

    Ok((
        RecordBatch::try_new(
            Arc::new(try_get_schema(embedding_config)?),
            vec![
                metadata_column(DbFields::LibraryKey),
                metadata_column(DbFields::Title),
                metadata_column(DbFields::FilePath),
                Arc::new(pdf_texts),
                Arc::new(embeddings),
                metadata_column(DbFields::ParentKey),
                metadata_column(DbFields::FileHash),
                metadata_column(DbFields::AttachmentTitle),
            ],
        )?,
        failed_idx,
    ))
}

/// Converts new Zotero library items to an Arrow `RecordBatch`.
///
/// This function parses the Zotero library using `parse_library()` and converts
/// the resulting `ZoteroItemMetadata` entries into a structured Arrow `RecordBatch`.
/// The `RecordBatch` contains the following columns:
/// - `library_key`: The unique key for each item in the Zotero library
/// - `title`: The title of the paper/document
/// - `file_path`: Path to the document file
/// - `pdf_text`: The text extracted from the PDF
/// - `embeddings`: The embedding of `pdf_text`, with the configured provider's dimension
///
/// # Arguments
///
/// * `event_tx` - Where parsing progress and the failure summary are sent. `None` discards them.
/// * `store` - [`LanceZoteroStore`] with configuration
/// * `library_path` - An optional override for the Zotero library directory. When `None`, the path
///   is resolved from the environment.
/// * `start_from` - An optional offset for the SQL query. Useful for debugging, pagination,
///   multi-threading, etc.
/// * `limit` - Optional limit, meant to be used in conjunction with `start_from`.
///
/// # Errors
///
/// This function returns an error if:
/// * The Zotero library can't be found or parsed
/// * There's an error creating the Arrow schema
/// * There's an error converting the data to Arrow format
/// * Any file paths contain invalid UTF-8 characters
///
/// # Returns
///
/// A `RecordBatch` with one row per new item that was both parsed and embedded. Items that failed
/// either step are left out: parse failures are summarized through `event_tx`, but embedding
/// failures are only logged. Callers that need to know which items failed to embed should call
/// [`parse_library`] and [`library_to_arrow`] themselves.
pub async fn full_library_to_arrow(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    store: &LanceZoteroStore,
    library_path: Option<&std::path::Path>,
    start_from: Option<usize>,
    limit: Option<usize>,
) -> Result<RecordBatch, ArrowError> {
    let lib_items = parse_library(event_tx, store, library_path, start_from, limit).await?;
    log::info!("Finished parsing library items.");

    library_to_arrow(&lib_items, &store.get_embedding_config()).map(|(batch, _)| batch)
}

/// Convert Zotero items to a `RecordBatch` using embeddings that were already computed.
///
/// This is an alternative to [`library_to_arrow`] for when you already have the embeddings, such as
/// from a batch job. It does not check that the items exist in Zotero.
///
/// # Arguments
///
/// * `items` - The items to convert to a `RecordBatch`
/// * `embeddings` - The embedding for each item, in the same order as `items`
/// * `embedding_config` - The embedding config, which determines the schema.
///
/// # Returns
///
/// An Arrow [`RecordBatch`] with the Zotero schema and passed items.
///
/// # Errors
///
/// * `ArrowError::PathEncodingError` if a Zotero item's path is not valid Unicode.
/// * `ArrowError::Other` if the configured embedding dimension is zero or exceeds Arrow's `i32`
///   limit, the number of embeddings does not match the items, or any embedding does not have the
///   dimensions configured in `embedding_config`.
/// * `ArrowError::ArrowSchemaError` if creating the final `RecordBatch` fails.
pub fn library_to_arrow_with_embeddings(
    items: &[ZoteroItem],
    embeddings: Vec<Vec<f32>>,
    embedding_config: &EmbeddingProviderConfig,
) -> Result<RecordBatch, ArrowError> {
    let expected_dim = embedding_config.dims();
    let dim_i32 = validate_embedding_dim(expected_dim)?;

    if embeddings.iter().any(|e| e.len() != expected_dim) {
        return Err(ArrowError::Other(format!(
            "All embeddings must have dimension {expected_dim}."
        )));
    }

    let embedding_values: Float32Array = embeddings.into_iter().flatten().collect();
    let field = Arc::new(arrow_schema::Field::new(
        "item",
        arrow_schema::DataType::Float32,
        true,
    ));

    let embeddings = FixedSizeListArray::try_new(field, dim_i32, Arc::new(embedding_values), None)?;

    embedded_items_to_arrow(items, &embeddings, embedding_config).map(|(batch, _)| batch)
}

#[cfg(test)]
mod tests {
    use arrow_array::RecordBatchIterator;
    use dotenv::dotenv;
    use zqa_macros::test_eq;
    use zqa_rag::constants::{
        DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
    };

    use super::*;
    use crate::common::setup_logger;
    use crate::common::test_support::make_zotero_item;
    use crate::config::{Config, VoyageAIConfig};
    use crate::store::common::ZoteroStore;
    use crate::utils::library::ZoteroItemSet;

    fn get_config() -> Config {
        let mut config = Config {
            voyageai: Some(VoyageAIConfig {
                reranker: Some(DEFAULT_VOYAGE_RERANK_MODEL.into()),
                embedding_model: Some(DEFAULT_VOYAGE_EMBEDDING_MODEL.into()),
                embedding_dims: Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize),
                api_key: Some(String::new()),
            }),
            ..Default::default()
        };

        temp_env::with_var_unset("MAX_CONCURRENT_REQUESTS", || config.read_env()).unwrap();
        config
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_library_to_arrow_works() {
        dotenv().ok();
        let _ = setup_logger(log::LevelFilter::Info);

        let temp_dir = tempfile::tempdir().unwrap();
        let db_uri = temp_dir.path().join("lancedb-table");

        let config = get_config();

        // Isolate this test: pin the store to a temp DB URI and read the toy library shipped in
        // `assets/`, so it touches no process-global `LANCEDB_URI`/`CI` state and is parallel-safe.
        let library_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("Zotero");
        let embedding_config = config.get_embedding_config().unwrap();
        let schema = Arc::new(get_schema(&embedding_config));
        let store = LanceZoteroStore::from_schema(embedding_config, schema)
            .with_uri(db_uri.to_str().unwrap());
        let record_batch =
            full_library_to_arrow(None, &store, Some(&library_path), Some(0), Some(5))
                .await
                .expect("Failed to fetch library");
        let schema = record_batch.schema();
        let batches = vec![Ok(record_batch)];
        let mut batch_iter = RecordBatchIterator::new(batches.into_iter(), schema);

        // Get the first batch
        let batch = batch_iter
            .next()
            .expect("No batches in iterator")
            .expect("Error in batch");

        test_eq!(batch.num_columns(), 8);
        assert!(
            (1..=5).contains(&batch.num_rows()),
            "Expected between one and five rows in record batch"
        );

        let mut item = ZoteroItemSet::try_from(vec![batch])
            .unwrap()
            .items
            .remove(0);
        // Empty text exercises configured zero embeddings without calling the live API.
        item.text.clear();

        for (embedding_config, expected_dims) in [
            (
                EmbeddingProviderConfig::Cohere(zqa_rag::config::CohereConfig {
                    api_key: "test-key".into(),
                    embedding_model: "embed-v4.0".into(),
                    embedding_dims: 256,
                    reranker: String::new(),
                    max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                    max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
                }),
                256,
            ),
            (
                EmbeddingProviderConfig::VoyageAI(zqa_rag::config::VoyageAIConfig {
                    api_key: "test-key".into(),
                    embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
                    embedding_dims: 256,
                    reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
                    max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                    max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
                }),
                256,
            ),
            (
                EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
                    embedding_dims: 768,
                    ..Default::default()
                }),
                768,
            ),
        ] {
            let (batch, _) = library_to_arrow(&[], &embedding_config).unwrap();
            test_eq!(
                batch.column(4).as_fixed_size_list().value_length(),
                expected_dims
            );

            let uri = temp_dir.path().join(embedding_config.provider_name());
            let store = LanceZoteroStore::from_embedding_config(embedding_config.clone())
                .with_uri(uri.to_str().unwrap());

            if matches!(embedding_config, EmbeddingProviderConfig::Cohere(_)) {
                // Cover both initial table creation and ingestion into an existing table.
                store.upsert_items(vec![item.clone()]).await.unwrap();
                store.upsert_items(vec![item.clone()]).await.unwrap();
            } else {
                let (source_batch, _) = library_to_arrow(&[], &embedding_config).unwrap();
                store.upsert_batches(vec![source_batch]).await.unwrap();
                test_eq!(store.existing_item_metadata().await.unwrap().len(), 0);
            }

            let batch = library_to_arrow_with_embeddings(
                &[make_zotero_item(
                    "configured",
                    "configured",
                    "Text with precomputed embeddings",
                )],
                vec![vec![0.5; embedding_config.dims()]],
                &embedding_config,
            )
            .unwrap();
            test_eq!(
                batch.column(4).as_fixed_size_list().value_length(),
                expected_dims
            );
            store.upsert_batches(vec![batch]).await.unwrap();

            // The empty-text item is left out, so that `/process` parses it again.
            test_eq!(store.existing_item_metadata().await.unwrap().len(), 1);
        }
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_existing_item_metadata_leaves_out_rows_to_parse_again() {
        let temp_dir = tempfile::tempdir().unwrap();
        let embedding_config = EmbeddingProviderConfig::Cohere(zqa_rag::config::CohereConfig {
            api_key: "test-key".into(),
            embedding_model: "embed-v4.0".into(),
            embedding_dims: 8,
            reranker: String::new(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        });
        let store = LanceZoteroStore::from_embedding_config(embedding_config.clone())
            .with_uri(temp_dir.path().to_str().unwrap());
        let dims = embedding_config.dims();

        // A legacy row with text but a zero vector (older versions stored failed embeddings this
        // way), an empty-text row, and a blank-text row with a nonzero vector are all left out.
        let batch = library_to_arrow_with_embeddings(
            &[
                make_zotero_item("ok", "ok", "Some text"),
                make_zotero_item("legacy", "legacy", "Text whose embedding failed"),
                make_zotero_item("empty", "empty", ""),
                make_zotero_item("blank", "blank", " \n "),
            ],
            vec![
                vec![0.5; dims],
                vec![0.0; dims],
                vec![0.0; dims],
                vec![0.5; dims],
            ],
            &embedding_config,
        )
        .unwrap();
        store.upsert_batches(vec![batch]).await.unwrap();
        let keys = |metadata: Vec<crate::utils::library::ZoteroItemMetadata>| {
            metadata
                .into_iter()
                .map(|m| m.library_key)
                .collect::<Vec<_>>()
        };
        test_eq!(
            keys(store.existing_item_metadata().await.unwrap()),
            vec!["ok"]
        );

        // Parsing the legacy item again replaces its stored row.
        let batch = library_to_arrow_with_embeddings(
            &[make_zotero_item(
                "legacy",
                "legacy",
                "Text whose embedding failed",
            )],
            vec![vec![0.5; dims]],
            &embedding_config,
        )
        .unwrap();
        store.upsert_batches(vec![batch]).await.unwrap();
        let mut existing = keys(store.existing_item_metadata().await.unwrap());
        existing.sort_unstable();
        test_eq!(existing, vec!["legacy", "ok"]);
    }

    #[test]
    fn test_embedded_items_to_arrow_skips_failed_items() {
        let embedding_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: 4,
            ..Default::default()
        });
        let item = |key: &str| ZoteroItem {
            metadata: crate::utils::library::ZoteroItemMetadata {
                library_key: key.into(),
                title: format!("Paper {key}"),
                file_path: "paper.pdf".into(),
                authors: None,
                parent_key: format!("parent-{key}"),
                file_hash: None,
                attachment_title: Some(format!("PDF {key}")),
            },
            text: "Some text".into(),
        };

        // The second item's embedding is null because the provider failed to embed it.
        let embeddings = FixedSizeListArray::new(
            Arc::new(arrow_schema::Field::new(
                "item",
                arrow_schema::DataType::Float32,
                true,
            )),
            4,
            Arc::new(Float32Array::from(vec![0.5; 12])),
            Some(vec![true, false, true].into()),
        );
        // The store reads and writes the same metadata columns.
        let metadata_batch = item_metadata_to_arrow([&item("a").metadata].into_iter()).unwrap();
        let metadata_schema = metadata_batch.schema();
        let written: Vec<&String> = metadata_schema.fields().iter().map(|f| f.name()).collect();
        let read: [String; 6] = DbFields::metadata_fields().map(Into::into);
        test_eq!(written, read.iter().collect::<Vec<_>>());

        let (batch, failed_idx) = embedded_items_to_arrow(
            &[item("a"), item("b"), item("c")],
            &embeddings,
            &embedding_config,
        )
        .unwrap();

        let keys = batch.column(0).as_string::<i32>();
        test_eq!(keys.iter().flatten().collect::<Vec<_>>(), vec!["a", "c"]);
        test_eq!(batch.column(4).null_count(), 0);

        let parent_keys = batch.column(5).as_string::<i32>();
        test_eq!(
            parent_keys.iter().collect::<Vec<_>>(),
            vec![Some("parent-a"), Some("parent-c")]
        );
        test_eq!(batch.column(6).null_count(), 2);

        let attachment_titles = batch.column(7).as_string::<i32>();
        test_eq!(
            attachment_titles.iter().collect::<Vec<_>>(),
            vec![Some("PDF a"), Some("PDF c")]
        );
        test_eq!(failed_idx, vec![1]);

        // Mismatched lengths are rejected rather than misaligning items and embeddings.
        assert!(embedded_items_to_arrow(&[item("a")], &embeddings, &embedding_config).is_err());
    }

    #[test]
    fn test_invalid_embedding_dims_return_error() {
        let zero_dim_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: 0,
            ..Default::default()
        });
        assert!(matches!(
            try_get_schema(&zero_dim_config),
            Err(ArrowError::Other(_))
        ));
        assert!(matches!(
            library_to_arrow_with_embeddings(
                &[make_zotero_item("k", "p", "text")],
                vec![vec![]],
                &zero_dim_config,
            ),
            Err(ArrowError::Other(_))
        ));

        let overflow_dim_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: usize::MAX,
            ..Default::default()
        });
        assert!(matches!(
            try_get_schema(&overflow_dim_config),
            Err(ArrowError::Other(_))
        ));
        assert!(matches!(
            library_to_arrow_with_embeddings(&[], vec![], &overflow_dim_config),
            Err(ArrowError::Other(_))
        ));
    }
}
