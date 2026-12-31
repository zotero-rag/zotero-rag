use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_array::cast::AsArray;
use arrow_schema::Schema;
use async_trait::async_trait;
use futures::TryStreamExt;
use lancedb::DistanceType;
use lancedb::query::{ExecutableQuery, QueryBase, Select};
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::pricing::BilledUsage;
use zqa_rag::reranking::common::{RerankProviderConfig, get_reranking_provider_with_config};
use zqa_rag::vector::backends::backend::VectorBackend;
use zqa_rag::vector::backends::lance::{
    LANCE_DATA_TABLE_NAME, LANCEDB_URI, LanceBackend, LanceError, LanceMetadata,
};
use zqa_rag::vector::checkhealth::{HealthCheckResult, HealthCheckable};

use crate::cli::errors::CLIError;
use crate::config::Config;
use crate::state::{estimate_tokens, get_state_dir};
use crate::store::common::{PaperMatch, VectorSearchStats, ZoteroStore};
use crate::utils::arrow::{
    DbFields, SCHEMA_VERSION, get_schema, item_metadata_to_arrow, library_to_arrow, try_get_schema,
};
use crate::utils::library::{
    ZoteroItem, ZoteroItemMetadata, ZoteroItemSet, parse_library_metadata,
};

/// Bytes of query and PDF text sent to the reranker in one search. Voyage's lite rerank models
/// reject requests over 300K tokens, counting the query once per document. PDF text with
/// equations, references, and tables can tokenize at about 2 bytes per token, so this stays under
/// that cap. Rerank cost also grows with the text sent.
const RERANK_BYTE_BUDGET: usize = 600_000;

/// Keep only the PDFs of the first `limit` papers in `items`. A paper can keep several PDFs.
///
/// # Arguments
///
/// * `items` - The PDFs found by a search, best match first.
/// * `limit` - The maximum number of papers.
fn keep_first_papers(items: &mut Vec<ZoteroItem>, limit: usize) {
    let mut papers = HashSet::new();

    items.retain(|item| {
        let paper = &item.metadata.parent_key;
        papers.contains(paper) || (papers.len() < limit && papers.insert(paper.clone()))
    });
}

/// Cut each PDF's text to an equal share of [`RERANK_BYTE_BUDGET`], so that one rerank request
/// stays within it however many PDFs the search returns.
///
/// # Arguments
///
/// * `texts` - The full text of each PDF.
/// * `query_len` - Length of the query in bytes. Rerankers count the query once per document.
///
/// # Returns
///
/// A prefix of each text, cut at a char boundary.
fn rerank_prefixes<'a>(texts: &[&'a str], query_len: usize) -> Vec<&'a str> {
    let max_len = (RERANK_BYTE_BUDGET / texts.len().max(1)).saturating_sub(query_len);
    texts
        .iter()
        .map(|text| &text[..text.floor_char_boundary(max_len)])
        .collect()
}

/// Resolve the LanceDB URI from an optional `LANCEDB_URI` override and an optional state directory.
///
/// Prefers `env_uri`, then `<state_dir>/data/lancedb-table` when `state_dir` is available and
/// produces a valid UTF-8 path, and otherwise falls back to [`LANCEDB_URI`].
fn resolve_lancedb_uri(env_uri: Option<String>, state_dir: Option<&Path>) -> String {
    if let Some(uri) = env_uri {
        return uri;
    }

    if let Some(state_dir) = state_dir
        && let Ok(uri) = state_dir.join(LANCEDB_URI).into_os_string().into_string()
    {
        return uri;
    }

    LANCEDB_URI.to_string()
}

/// Resolve the default LanceDB URI from `LANCEDB_URI`, the XDG state directory, or [`LANCEDB_URI`].
fn default_lancedb_uri() -> String {
    let state_dir = get_state_dir().ok();
    resolve_lancedb_uri(std::env::var("LANCEDB_URI").ok(), state_dir.as_deref())
}

/// Zotero-specific store backed by LanceDB.
#[derive(Clone)]
pub struct LanceZoteroStore {
    backend: LanceBackend,
    embedding_config: EmbeddingProviderConfig,
}

impl LanceZoteroStore {
    /// Create a new Lance-backed Zotero store from an existing backend and embedding config.
    #[must_use]
    fn new(backend: LanceBackend, embedding_config: EmbeddingProviderConfig) -> Self {
        Self {
            backend,
            embedding_config,
        }
    }

    /// Create a Lance-backed Zotero store from an embedding config and Arrow schema.
    ///
    /// The store resolves its database URI from the `LANCEDB_URI` environment variable if set,
    /// otherwise `<state_dir>/data/lancedb-table` (see [`crate::state::get_state_dir`]), and
    /// finally falls back to the relative [`LANCEDB_URI`] default.
    #[must_use]
    pub fn from_schema(embedding_config: EmbeddingProviderConfig, schema: Arc<Schema>) -> Self {
        let backend = LanceBackend::new(
            embedding_config.clone(),
            schema,
            DbFields::PdfText.as_ref().to_string(),
        )
        .with_schema_version(SCHEMA_VERSION)
        .with_uri(default_lancedb_uri());

        Self::new(backend, embedding_config)
    }

    /// Point this store at an explicit database URI, overriding the `LANCEDB_URI` environment
    /// variable and the state-directory default. This mirrors [`LanceBackend::with_uri`] and is
    /// primarily useful in tests: each store can be isolated in its own temporary directory rather
    /// than sharing process-global environment or state paths, which lets those tests run in
    /// parallel without `#[serial]`.
    #[must_use]
    pub fn with_uri(mut self, uri: impl Into<String>) -> Self {
        self.backend = self.backend.with_uri(uri);
        self
    }

    /// Run health checks on the underlying LanceDB database.
    pub async fn health_check(&self) -> HealthCheckResult<LanceError> {
        self.backend.health_check().await
    }

    /// Get a reference to the underlying LanceDB backend.
    pub(crate) fn backend(&self) -> &LanceBackend {
        &self.backend
    }

    /// Get a read-only embedding config
    #[must_use]
    pub fn get_embedding_config(&self) -> EmbeddingProviderConfig {
        self.embedding_config.clone()
    }

    /// Returns the effective database URI this store is bound to: the explicit override from
    /// [`LanceZoteroStore::with_uri`] if set, otherwise the default resolved by
    /// [`LanceZoteroStore::from_schema`] (`LANCEDB_URI`, the XDG state directory, or the built-in
    /// relative default). Callers that reach LanceDB through a free function taking a URI (such
    /// as the health check) should pass this so they stay consistent with the store.
    #[must_use]
    pub fn db_uri(&self) -> String {
        self.backend.get_db_path()
    }

    /// Create a Lance-backed Zotero store from an embedding configuration.
    #[must_use]
    pub fn from_embedding_config(embedding_config: EmbeddingProviderConfig) -> Self {
        let schema = Arc::new(get_schema(&embedding_config));
        Self::from_schema(embedding_config, schema)
    }

    /// Create a Lance-backed Zotero store from the application config.
    ///
    /// # Errors
    ///
    /// * [`CLIError::ConfigError`] if no embedding configuration is available or its embedding
    ///   dimensions are zero or exceed Arrow's `i32` limit.
    pub(crate) fn from_config(config: &Config) -> Result<Self, CLIError> {
        let embedding_config = config.get_embedding_config().ok_or(CLIError::ConfigError(
            "Could not get embedding config".into(),
        ))?;
        let schema = Arc::new(
            try_get_schema(&embedding_config).map_err(|e| CLIError::ConfigError(e.to_string()))?,
        );

        Ok(Self::from_schema(embedding_config, schema))
    }

    /// Upsert Arrow record batches into the LanceDB table by Zotero library key.
    ///
    /// TODO: We should probably deprecate this at some point in favor of the `upsert_items` from
    /// the trait. I'm keeping this around for now to keep refactor scopes relatively manageable.
    /// Ideally, we would not have any Lance-specific architecture, but currently, commands such as
    /// `/process` rely on this.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if LanceDB insertion fails.
    pub(crate) async fn upsert_batches(&self, batches: Vec<RecordBatch>) -> Result<(), CLIError> {
        self.backend
            .insert_items(batches, Some(&[DbFields::LibraryKey.as_ref()]))
            .await
            .map_err(Into::into)
    }

    /// Bring a store created by an earlier version of `zqa` up to [`SCHEMA_VERSION`]. This does
    /// nothing if the store does not exist or is already up to date.
    ///
    /// Call this before anything else reads or writes the store. The version is recorded only once
    /// every step has finished, so a step that was interrupted runs again on the next start and must
    /// be safe to run twice.
    ///
    /// # Arguments
    ///
    /// * `library_path` - An optional override for the Zotero library directory.
    ///
    /// # Returns
    ///
    /// Whether the store was migrated. If so, call [`Self::update_indices`], since migrating drops
    /// rows from the indices.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the store is newer than this version of `zqa` supports, or if it
    ///   cannot be read or updated.
    /// * [`CLIError::ArrowError`] if the Zotero metadata cannot be converted to a `RecordBatch`.
    pub(crate) async fn migrate(&self, library_path: Option<&Path>) -> Result<bool, CLIError> {
        if !self.exists().await {
            return Ok(false);
        }

        let version = self.backend.schema_version().await?.unwrap_or(0);
        if version > SCHEMA_VERSION {
            return Err(CLIError::LanceError(format!(
                "This index has schema version {version}, but this version of zqa only supports up to {SCHEMA_VERSION}. Please update zqa."
            )));
        }

        if version == SCHEMA_VERSION {
            return Ok(false);
        }

        if version < 1 && !self.migrate_to_v1(library_path).await? {
            return Ok(false);
        }

        self.backend.set_schema_version(SCHEMA_VERSION).await?;
        Ok(true)
    }

    /// Add the parent key, file hash, and attachment title columns, and fill them in from Zotero. No
    /// embeddings are recomputed.
    ///
    /// Until they are filled in, each item is its own parent, with no file hash or attachment title.
    ///
    /// # Arguments
    ///
    /// * `library_path` - An optional override for the Zotero library directory.
    ///
    /// # Returns
    ///
    /// `false` if the columns exist but Zotero could not be read, or had no items, to fill them in.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the table cannot be read or updated.
    /// * [`CLIError::ArrowError`] if the Zotero metadata cannot be converted to a `RecordBatch`.
    async fn migrate_to_v1(&self, library_path: Option<&Path>) -> Result<bool, CLIError> {
        // The columns may already exist from a run that could not read Zotero, so fill them in
        // whether or not any were added.
        self.backend
            .add_missing_columns(&[
                (DbFields::ParentKey.as_ref(), DbFields::LibraryKey.as_ref()),
                (DbFields::FileHash.as_ref(), "CAST(NULL AS STRING)"),
                (DbFields::AttachmentTitle.as_ref(), "CAST(NULL AS STRING)"),
            ])
            .await?;

        let items = match parse_library_metadata(library_path, None, None) {
            // An empty library more likely means that the library path is wrong, or that Zotero has
            // not synced yet, so wait for a start that finds items.
            Ok(items) if items.is_empty() => {
                log::warn!("Found no items in Zotero to fill in the new columns from");
                return Ok(false);
            }
            Ok(items) => items,
            Err(e) => {
                log::warn!("Could not read Zotero to fill in the new columns: {e}");
                return Ok(false);
            }
        };

        self.update_item_metadata(&items).await.map(|()| true)
    }

    /// Merge the PDFs of the same paper, and look up each paper's other stored PDFs.
    ///
    /// # Arguments
    ///
    /// * `items` - The PDFs found by a search, best match first.
    ///
    /// # Returns
    ///
    /// One match per paper, in the order of each paper's best PDF. Its other PDFs are sorted by key.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the other PDFs cannot be fetched from LanceDB.
    /// * [`CLIError::ArrowError`] if a stored row is missing a required metadata column or has an
    ///   unexpected Arrow type.
    async fn group_by_paper(
        &self,
        mut items: Vec<ZoteroItem>,
    ) -> Result<Vec<PaperMatch>, CLIError> {
        if items.is_empty() {
            return Ok(Vec::new());
        }

        let mut papers = HashSet::new();
        items.retain(|item| papers.insert(item.metadata.parent_key.clone()));

        let parent_keys = papers
            .iter()
            .map(|key| format!("'{}'", key.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(", ");

        // Select only the metadata, since the texts and embeddings are large.
        let batches: Vec<RecordBatch> = self
            .backend
            .connect()
            .await?
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await?
            .query()
            .only_if(format!("{} IN ({parent_keys})", DbFields::ParentKey))
            .select(Select::columns(
                &DbFields::metadata_fields().each_ref().map(AsRef::as_ref),
            ))
            .execute()
            .await?
            .try_collect()
            .await?;

        let mut pdfs: HashMap<String, Vec<ZoteroItemMetadata>> = HashMap::new();

        for batch in &batches {
            for row in 0..batch.num_rows() {
                let pdf = ZoteroItemMetadata::try_from_row(batch, row)?;
                pdfs.entry(pdf.parent_key.clone()).or_default().push(pdf);
            }
        }

        Ok(items
            .into_iter()
            .map(|item| {
                let mut other_pdfs = pdfs.remove(&item.metadata.parent_key).unwrap_or_default();
                other_pdfs.retain(|pdf| pdf.library_key != item.metadata.library_key);
                other_pdfs.sort_unstable_by(|a, b| a.library_key.cmp(&b.library_key));

                PaperMatch { item, other_pdfs }
            })
            .collect())
    }

    /// Add the rows that the existing indices do not cover to them, without creating indices.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the indices could not be updated.
    pub(crate) async fn update_indices(&self) -> Result<(), CLIError> {
        self.backend.update_indices().await.map_err(Into::into)
    }

    /// Create or update retrieval indices for the LanceDB table.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if index creation or update fails.
    pub(crate) async fn create_or_update_indices(&self) -> Result<(), CLIError> {
        self.backend
            .create_or_update_indices(DbFields::PdfText.as_ref(), DbFields::Embeddings.as_ref())
            .await
            .map_err(Into::into)
    }
}

#[async_trait]
impl ZoteroStore for LanceZoteroStore {
    type StoreError = CLIError;
    type Metadata = LanceMetadata;

    async fn exists(&self) -> bool {
        self.backend.db_exists().await
    }

    /// Perform vector search and optional reranking, and group the results by paper.
    ///
    /// This looks at the `2 * limit` closest PDFs, so it can return fewer than `limit` papers if many
    /// of those belong to the same paper. Only the PDFs of the first `limit` papers are reranked.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if search or reranking fails, or if the papers' other PDFs cannot be
    /// fetched.
    async fn vector_search(
        &self,
        query: String,
        limit: usize,
        reranker_config: Option<&RerankProviderConfig>,
    ) -> Result<(Vec<PaperMatch>, VectorSearchStats), CLIError> {
        let (items, reported_tokens) =
            <Self as ZoteroStore>::vector_search_raw(self, &query, limit * 2).await?;
        let embedding_tokens = reported_tokens.unwrap_or_else(|| estimate_tokens(query.len()));
        let raw_count = items.len();

        let mut filtered_items: Vec<ZoteroItem> = items
            .into_iter()
            .filter(|item| !item.text.trim().is_empty())
            .collect();
        let nonempty_count = filtered_items.len();
        keep_first_papers(&mut filtered_items, limit);

        log::debug!(
            "Library retrieval: limit={limit}, raw_results={raw_count}, nonempty_results={nonempty_count}, kept_results={}, reranker_configured={}",
            filtered_items.len(),
            reranker_config.is_some()
        );

        if filtered_items.is_empty() {
            log::debug!("Library retrieval stopped: no nonempty results");
            return Ok((
                Vec::new(),
                VectorSearchStats {
                    embedding_tokens,
                    rerank_usage: None,
                },
            ));
        }

        let Some(reranker) = reranker_config else {
            log::debug!("Library retrieval: reranking disabled");
            return Ok((
                self.group_by_paper(filtered_items).await?,
                VectorSearchStats {
                    embedding_tokens,
                    rerank_usage: None,
                },
            ));
        };

        let rerank_provider = get_reranking_provider_with_config(reranker)?;
        log::debug!(
            "Reranking library results: provider={}, model={}, inputs={}",
            reranker.provider_name(),
            reranker.model_name(),
            filtered_items.len()
        );
        let full_texts = filtered_items
            .iter()
            .map(|f| f.text.as_str())
            .collect::<Vec<_>>();
        let item_strings = rerank_prefixes(&full_texts, query.len());

        let rerank_result = rerank_provider.rerank(&item_strings, &query).await?;
        let rerank_usage = rerank_result.usage.unwrap_or_else(|| {
            BilledUsage::InputTokens(estimate_tokens(
                item_strings.iter().map(|s| s.len()).sum::<usize>() + query.len(),
            ))
        });

        let reranked_items: Vec<ZoteroItem> = rerank_result
            .indices
            .into_iter()
            .filter_map(|idx| filtered_items.get(idx).cloned())
            .collect();
        log::debug!(
            "Library retrieval completed: reranked_results={}",
            reranked_items.len()
        );

        Ok((
            self.group_by_paper(reranked_items).await?,
            VectorSearchStats {
                embedding_tokens,
                rerank_usage: Some(rerank_usage),
            },
        ))
    }

    /// Updates the metadata of items that are already in the store, matching them by `library_key`.
    /// Items that are not in the store are ignored, and the stored text and embeddings are kept.
    ///
    /// This also writes `file_hash`, which should describe the PDF that the stored text came from. If
    /// you haven't parsed the PDF again, pass the hash that is already stored.
    ///
    /// LanceDB drops the updated rows from the search indices. Call [`Self::update_indices`] afterwards
    /// to add them back.
    ///
    /// # Arguments
    ///
    /// * `items` - The items with their new metadata.
    ///
    /// # Errors
    ///
    /// * [`CLIError::ArrowError`] if the metadata could not be converted to a `RecordBatch`.
    /// * [`CLIError::LanceError`] if the rows cannot be updated.
    async fn update_item_metadata(&self, items: &[ZoteroItemMetadata]) -> Result<(), CLIError> {
        self.backend
            .update_existing_rows(
                item_metadata_to_arrow(items.iter())?,
                &[DbFields::LibraryKey.as_ref()],
            )
            .await
            .map_err(Into::into)
    }

    /// Return metadata for Zotero items that already exist in the store. Items with blank text or
    /// an all-zero embedding are left out, so that `/process` parses them again: blank texts may
    /// come from a PDF that has changed since, and older versions stored failed embeddings as zero
    /// vectors.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the existing rows cannot be fetched from LanceDB.
    /// * [`CLIError::ArrowError`] if a stored row is missing a required metadata column or has an
    ///   unexpected Arrow type.
    async fn existing_item_metadata(&self) -> Result<Vec<ZoteroItemMetadata>, CLIError> {
        let db_items = self
            .backend
            .get_items(&DbFields::metadata_fields().map(Into::into))
            .await?;

        let tbl = self
            .backend
            .connect()
            .await?
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await?;
        let num_rows = tbl.count_rows(None).await?;
        if num_rows == 0 {
            return Ok(Vec::new());
        }

        // Find the zero vectors with an exact L2 search, since an approximate index could miss some
        // and cosine distance is undefined for them.
        let zero_vector_rows = tbl
            .query()
            .nearest_to(vec![0.0; self.embedding_config.dims()])?
            .column(DbFields::Embeddings.as_ref())
            .distance_type(DistanceType::L2)
            .bypass_vector_index()
            .distance_range(Some(0.0), Some(1e-8))
            .select(Select::columns(&[DbFields::LibraryKey.as_ref()]))
            .limit(num_rows)
            .execute()
            .await?
            .try_collect::<Vec<_>>()
            .await?;

        // Not every provider embeds blank texts as zero vectors, so look for those separately.
        let blank_text_rows = tbl
            .query()
            .only_if(format!(
                r"regexp_match({}, '^\s*$')",
                DbFields::PdfText.as_ref()
            ))
            .select(Select::columns(&[DbFields::LibraryKey.as_ref()]))
            .limit(num_rows)
            .execute()
            .await?
            .try_collect::<Vec<_>>()
            .await?;

        let recheck_keys: HashSet<String> = zero_vector_rows
            .iter()
            .chain(&blank_text_rows)
            .filter_map(|batch| batch.column_by_name(DbFields::LibraryKey.as_ref()))
            .flat_map(|keys| keys.as_string::<i32>().iter().flatten().map(str::to_owned))
            .collect();

        let mut existing = Vec::new();

        for batch in &db_items {
            for row in 0..batch.num_rows() {
                let item = ZoteroItemMetadata::try_from_row(batch, row)?;
                if !recheck_keys.contains(&item.library_key) {
                    existing.push(item);
                }
            }
        }

        Ok(existing)
    }

    /// Return metadata for the underlying LanceDB table.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if LanceDB metadata could not be read.
    async fn get_metadata(&self) -> Result<LanceMetadata, CLIError> {
        self.backend.get_metadata().await.map_err(Into::into)
    }

    /// Upserts the given items into the store.
    ///
    /// # Arguments
    ///
    /// * `items` - The items to upsert.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if the upsert fails.
    async fn upsert_items(&self, items: Vec<ZoteroItem>) -> Result<(), Self::StoreError> {
        let (batch, _) = library_to_arrow(&items, &self.embedding_config)?;
        self.upsert_batches(vec![batch]).await
    }

    /// Performs a raw vector search on the store, returning the top `limit` results.
    ///
    /// # Arguments
    ///
    /// * `query` - The query string.
    /// * `limit` - The maximum number of results to return.
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * The matching items.
    /// * The input tokens the embedding provider reported for the query, or `None` if it does not
    ///   report usage.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the search fails.
    /// * [`CLIError::ArrowError`] if a returned batch is missing a required column or has an
    ///   unexpected Arrow type.
    async fn vector_search_raw(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<(Vec<ZoteroItem>, Option<u32>), Self::StoreError> {
        let (batches, input_tokens) = self.backend.vector_search(query.to_string(), limit).await?;
        Ok((ZoteroItemSet::try_from(batches)?.into(), input_tokens))
    }

    /// Returns the items with the given keys from the store.
    ///
    /// # Arguments
    ///
    /// * `keys` - The keys of the items to return.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the lookup fails.
    /// * [`CLIError::ArrowError`] if a returned batch is missing a required column or has an
    ///   unexpected Arrow type.
    async fn get_items_by_keys(
        &self,
        keys: &[String],
    ) -> Result<Vec<ZoteroItem>, Self::StoreError> {
        let batches = self
            .backend
            .search_by_column(DbFields::LibraryKey.as_ref(), keys)
            .await?;
        Ok(ZoteroItemSet::try_from(batches)?.into())
    }

    /// Return the library key of every row in the data table, including rows that
    /// [`ZoteroStore::existing_item_metadata`] leaves out to be parsed again.
    ///
    /// # Errors
    ///
    /// * [`CLIError::LanceError`] if the rows cannot be fetched from LanceDB.
    async fn library_keys(&self) -> Result<Vec<String>, CLIError> {
        let batches = self
            .backend
            .get_items(&[DbFields::LibraryKey.into()])
            .await?;

        Ok(batches
            .iter()
            .flat_map(|batch| crate::utils::library::get_column_from_batch(batch, 0))
            .collect())
    }

    /// Deletes the items with the given keys from the store.
    ///
    /// # Arguments
    ///
    /// * `keys` - The keys of the items to delete.
    ///
    /// # Errors
    ///
    /// Returns a [`CLIError`] if the deletion fails.
    async fn delete_by_library_keys(&self, keys: &[String]) -> Result<(), Self::StoreError> {
        self.backend
            .delete_rows(DbFields::LibraryKey.as_ref(), keys)
            .await
            .map_err(Into::into)
    }

    /// Deletes duplicate papers by title, keeping all PDFs of the first paper found.
    ///
    /// # Errors
    ///
    /// * [`CLIError::CommandError`] if [`LanceZoteroStore::migrate`] has not filled in the parent keys
    ///   yet. PDFs of the same paper can't be told apart from duplicates until then.
    /// * [`CLIError::LanceError`] if the deduplication fails.
    async fn dedup_by_title(&self) -> Result<usize, Self::StoreError> {
        if self.exists().await && self.backend.schema_version().await?.is_none() {
            return Err(CLIError::CommandError(
                "The index does not know which PDFs belong to the same paper yet. Make sure that zqa can read your Zotero library, then restart it.".into(),
            ));
        }

        self.backend
            .dedup_rows(
                DbFields::Title.as_ref(),
                DbFields::ParentKey.as_ref(),
                DbFields::LibraryKey.as_ref(),
            )
            .await
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use serial_test::serial;
    use zqa_macros::test_eq;

    use super::*;
    use crate::common::test_support::{TestPaths, make_zotero_item};
    use crate::utils::arrow::library_to_arrow_with_embeddings;

    #[test]
    #[serial]
    fn test_default_lancedb_uri_resolution() {
        let temp_dir = tempfile::tempdir().unwrap();
        let state_dir = temp_dir.path().to_str().unwrap();

        // Explicit `LANCEDB_URI` takes precedence over `ZQA_STATE_DIR`.
        temp_env::with_vars(
            [
                ("LANCEDB_URI", Some("/custom/lancedb")),
                ("ZQA_STATE_DIR", Some(state_dir)),
            ],
            || {
                test_eq!(default_lancedb_uri(), "/custom/lancedb");
            },
        );

        // Without `LANCEDB_URI`, `from_schema` resolves under `<state_dir>/data/lancedb-table`.
        temp_env::with_vars(
            [("LANCEDB_URI", None), ("ZQA_STATE_DIR", Some(state_dir))],
            || {
                let expected = temp_dir.path().join(LANCEDB_URI);
                test_eq!(default_lancedb_uri(), expected.to_str().unwrap());

                let embedding_config =
                    EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
                        embedding_dims: 4,
                        ..Default::default()
                    });
                let store = LanceZoteroStore::from_embedding_config(embedding_config);
                test_eq!(store.db_uri(), expected.to_str().unwrap());
            },
        );

        // Without an env override or state directory, fall back to the relative constant.
        test_eq!(resolve_lancedb_uri(None, None), LANCEDB_URI);

        // Invalid embedding dimensions in `Config` return a `ConfigError` rather than panicking.
        for bad_dims in [0, usize::MAX] {
            let mut config = Config {
                embedding_provider: zqa_rag::capabilities::EmbeddingProvider::VoyageAI,
                ..Default::default()
            };
            config.voyageai.as_mut().unwrap().embedding_dims = Some(bad_dims);

            assert!(matches!(
                LanceZoteroStore::from_config(&config),
                Err(CLIError::ConfigError(_))
            ));
        }
    }

    #[test]
    fn test_rerank_prefixes_fit_budget() {
        // Two-byte chars, so a cut at an odd byte index must back off to a char boundary.
        let long = "é".repeat(RERANK_BYTE_BUDGET);
        let query_len = 101;
        let prefixes = rerank_prefixes(&[long.as_str(); 50], query_len);
        let sent: usize = prefixes.iter().map(|p| p.len() + query_len).sum();
        assert!(sent <= RERANK_BYTE_BUDGET, "sent {sent} bytes");
        assert!(prefixes.iter().all(|p| !p.is_empty()));

        // Short papers are sent whole.
        test_eq!(
            rerank_prefixes(&["short"; 10], query_len),
            vec!["short"; 10]
        );
    }

    #[tokio::test]
    async fn test_search_results_are_grouped_by_paper() {
        let paths = TestPaths::new();
        let embedding_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: 4,
            ..Default::default()
        });
        let store = LanceZoteroStore::from_embedding_config(embedding_config.clone())
            .with_uri(&paths.db_uri);

        let stored = [
            make_zotero_item("MAIN", "PAPER1", "text"),
            make_zotero_item("SUPPLEMENT", "PAPER1", "text"),
            make_zotero_item("UNMATCHED", "PAPER1", "text"),
            make_zotero_item("SINGLE", "PAPER2", "text"),
            make_zotero_item("LAST", "PAPER3", "text"),
        ];
        let batch = library_to_arrow_with_embeddings(
            &stored,
            vec![vec![0.5; 4]; stored.len()],
            &embedding_config,
        )
        .unwrap();
        store.upsert_batches(vec![batch]).await.unwrap();

        let [main, supplement, _, single, last] = stored;
        let mut found = vec![supplement, single, last, main];

        // The third paper is over the limit, but the first paper's second PDF is not.
        keep_first_papers(&mut found, 2);
        test_eq!(found.len(), 3);

        let papers = store.group_by_paper(found).await.unwrap();
        let keys: Vec<_> = papers
            .iter()
            .map(|paper| {
                let others: Vec<_> = paper
                    .other_pdfs
                    .iter()
                    .map(|pdf| pdf.library_key.as_str())
                    .collect();
                (paper.item.metadata.library_key.as_str(), others)
            })
            .collect();
        test_eq!(
            keys,
            vec![
                ("SUPPLEMENT", vec!["MAIN", "UNMATCHED"]),
                ("SINGLE", vec![])
            ]
        );
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_migrate_old_store() {
        let paths = TestPaths::new();
        let library = paths.path_options.library_path.as_deref();
        let known = parse_library_metadata(library, None, None)
            .unwrap()
            .remove(0);
        let embedding_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: 4,
            ..Default::default()
        });
        let store = LanceZoteroStore::from_embedding_config(embedding_config.clone())
            .with_uri(&paths.db_uri);
        let batch = |key: &str| {
            library_to_arrow_with_embeddings(
                &[make_zotero_item(key, key, "text")],
                vec![vec![0.5; 4]],
                &embedding_config,
            )
            .unwrap()
        };

        // A backend with no schema version and only the original columns writes an old store.
        let old_columns = batch(&known.library_key).project(&[0, 1, 2, 3, 4]).unwrap();
        LanceBackend::new(
            embedding_config.clone(),
            old_columns.schema(),
            DbFields::PdfText.into(),
        )
        .with_uri(&paths.db_uri)
        .insert_items(vec![old_columns], None)
        .await
        .unwrap();

        let empty_library = paths.dir.path().join("empty");
        std::fs::create_dir(&empty_library).unwrap();
        let empty_db = empty_library.join("zotero.sqlite");
        std::fs::copy(library.unwrap().join("zotero.sqlite"), &empty_db).unwrap();
        rusqlite::Connection::open(&empty_db)
            .unwrap()
            .execute("DELETE FROM itemAttachments", [])
            .unwrap();

        // Without any Zotero items, the store is readable but stays unversioned, so the next start
        // tries again.
        for unusable in [Path::new("/nonexistent"), &empty_library] {
            assert!(!store.migrate(Some(unusable)).await.unwrap());
            test_eq!(store.backend.schema_version().await.unwrap(), None);
            let stored = store.existing_item_metadata().await.unwrap();
            test_eq!(stored[0].parent_key, known.library_key);

            assert!(matches!(
                store.dedup_by_title().await,
                Err(CLIError::CommandError(_))
            ));
        }

        assert!(store.migrate(library).await.unwrap());
        assert!(!store.migrate(library).await.unwrap());
        test_eq!(store.backend.schema_version().await.unwrap(), Some(1));
        let stored = store.existing_item_metadata().await.unwrap();
        test_eq!(stored[0].parent_key, known.parent_key);
        test_eq!(stored[0].attachment_title, known.attachment_title);

        let db = store.backend.connect().await.unwrap();
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .unwrap();
        test_eq!(*tbl.schema().await.unwrap(), get_schema(&embedding_config));

        store.upsert_batches(vec![batch("NEW")]).await.unwrap();
        test_eq!(store.library_keys().await.unwrap().len(), 2);

        store
            .backend
            .set_schema_version(SCHEMA_VERSION + 1)
            .await
            .unwrap();
        assert!(store.migrate(library).await.is_err());
    }

    #[tokio::test(flavor = "multi_thread")]
    async fn test_new_store_records_schema_version() {
        let paths = TestPaths::new();
        let embedding_config = EmbeddingProviderConfig::Gemini(zqa_rag::config::GeminiConfig {
            embedding_dims: 4,
            ..Default::default()
        });
        let store = LanceZoteroStore::from_embedding_config(embedding_config.clone())
            .with_uri(&paths.db_uri);
        let batch = library_to_arrow_with_embeddings(
            &[make_zotero_item("KEY", "PARENT", "text")],
            vec![vec![0.5; 4]],
            &embedding_config,
        )
        .unwrap();
        store.upsert_batches(vec![batch]).await.unwrap();

        test_eq!(
            store.backend.schema_version().await.unwrap(),
            Some(SCHEMA_VERSION)
        );
    }
}
