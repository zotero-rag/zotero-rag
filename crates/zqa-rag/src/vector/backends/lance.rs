//! LanceDB vector backend implementation.

use core::fmt;
use std::collections::HashMap;
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::Arc;
use std::time::Instant;
use std::{fs, io};

use arrow_array::cast::AsArray;
use arrow_array::types::Int64Type;
use arrow_array::{RecordBatch, RecordBatchIterator, record_batch};
use arrow_schema::{ArrowError, Schema};
use async_trait::async_trait;
use futures::TryStreamExt;
use lancedb::database::CreateTableMode;
use lancedb::embeddings::EmbeddingDefinition;
use lancedb::index::scalar::FtsIndexBuilder;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::table::{NewColumnTransform, OptimizeAction, OptimizeOptions};
use lancedb::{Connection, Error as LanceDbError, connect};
use thiserror::Error;

use crate::embedding::common::{EmbeddingProviderConfig, get_embedding_provider_with_config};
use crate::providers::ProviderId;
use crate::providers::registry::provider_registry;
use crate::vector::backends::backend::VectorBackend;
use crate::vector::checkhealth::{HealthCheckResult, HealthCheckable};

// NOTE: Maintainers: ensure that `LANCEDB_URI` begins with `LANCE_DATA_TABLE_NAME`

/// The URI for the LanceDB table. This is the default location for the table, and for now cannot
/// be changed.
pub const LANCEDB_URI: &str = "data/lancedb-table";

/// The name of the table containing data (passages, embeddings, etc.) This is the default table
/// name, and for now cannot be changed.
pub const LANCE_DATA_TABLE_NAME: &str = "data";
/// The name of the table containing metadata (model provider, model string, etc.). Like
/// [`LANCE_DATA_TABLE_NAME`], this also cannot be changed for now.
pub const LANCE_META_TABLE_NAME: &str = "metadata";

/// Enum of columns maintained in the LanceDB metadata table.
enum MetadataTableColumns {
    LibVersion,
    DataTableVersion,
    EmbeddingProvider,
    EmbeddingModel,
    SchemaVersion,
}

impl MetadataTableColumns {
    /// Return the in-table column name for this enum variant.
    fn as_str(&self) -> &'static str {
        match self {
            Self::LibVersion => "zqa_rag_version",
            Self::DataTableVersion => "data_table_version",
            Self::EmbeddingProvider => "embedding_provider",
            Self::EmbeddingModel => "embedding_model",
            Self::SchemaVersion => "schema_version",
        }
    }
}

impl From<MetadataTableColumns> for String {
    fn from(val: MetadataTableColumns) -> Self {
        val.as_str().into()
    }
}

/// Errors that can occur when working with LanceDB
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum LanceError {
    /// Error connecting to LanceDB
    #[error("LanceDB connection error: {0}")]
    ConnectionError(String),
    /// Error running some query
    #[error("Failed to execute query: {0}")]
    QueryError(String),
    /// Error creating or updating a table in LanceDB
    #[error("LanceDB table update error: {0}")]
    TableUpdateError(String),
    /// Invalid params
    #[error("Invalid parameter: {0}")]
    ParameterError(String),
    /// The database is in an invalid state
    #[error("The DB is in an invalid state: {0}")]
    InvalidStateError(String),
    /// IO errors, used by repair.rs.
    #[error(transparent)]
    IOError(#[from] std::io::Error),
    /// Arrow errors, used by repair.rs.
    #[error(transparent)]
    ArrowError(#[from] ArrowError),
    /// Other LanceDB-related errors
    #[error(transparent)]
    Other(#[from] LanceDbError),
}

/// Backend for LanceDB vector store.
#[derive(Debug, Clone)]
pub struct LanceBackend {
    /// Configuration for the LanceDB embedding provider.
    config: EmbeddingProviderConfig,
    /// Arrow schema for the LanceDB table.
    schema: Arc<Schema>,
    /// Column name containing the source text used to generate embeddings.
    source_col: String,
    /// Override for the database URI. When `None`, the backend uses the [`LANCEDB_URI`] default,
    /// which is relative to the current working directory.
    uri: Option<String>,
    /// Version of `schema`, recorded when this backend creates the data table.
    schema_version: Option<i64>,
}

/// Metadata about the LanceDB database.
#[derive(Debug, PartialEq)]
pub struct LanceMetadata {
    /// Number of tables in the database.
    num_tables: usize,
    /// The live data table version, read from the data table itself. Each update to a table
    /// creates a new version, so this is the source of truth for the table's current state.
    embedding_table_version: u64,
    /// The data table version recorded in the metadata table, i.e. the version the metadata was
    /// last synced to. Under normal operation this equals [`Self::embedding_table_version`];
    /// a difference signals that a write bypassed the metadata sync (or the DB was modified out
    /// of band). See [`LanceBackend::sync_table_version`].
    data_table_version: u64,
    /// Number of rows in the table
    num_rows: usize,
    /// Embedding provider used
    embedding_provider: ProviderId,
    /// Embedding model
    embedding_model: String,
}

impl fmt::Display for LanceMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        writeln!(f, "LanceDB metadata:")?;
        writeln!(f, "\tNumber of tables: {}", self.num_tables)?;
        writeln!(f, "\tNumber of rows: {}", self.num_rows)?;
        writeln!(
            f,
            "\tEmbedding table version: {}",
            self.embedding_table_version
        )?;
        if self.data_table_version != self.embedding_table_version {
            writeln!(
                f,
                "\t⚠ metadata last synced at v{} (data table is at v{})",
                self.data_table_version, self.embedding_table_version
            )?;
        }
        writeln!(f, "\tModel provider: {}", self.embedding_provider.as_str())?;
        writeln!(f, "\tModel: {}", self.embedding_model)
    }
}

/// Get the database metadata for a newly-created DB. This data is stored in
/// [`LANCE_META_TABLE_NAME`] and updated on operations that modify the data table version.
fn get_initial_metadata(config: &EmbeddingProviderConfig) -> Result<RecordBatch, LanceError> {
    // The schema version is left out on purpose: this also runs for an old store whose metadata table
    // is missing, and recording the current version would skip its migration.
    //
    // LanceDB allows useful operations such as schema updates, and each of those is
    // associated with a new table version. In the future, we might switch to a different
    // schema, such as with different types (which LanceDB also supports); in this case,
    // recording a minimum supported lib version is necessary.
    let lib_version = env!("CARGO_PKG_VERSION");

    record_batch!(
        (
            MetadataTableColumns::LibVersion.as_str(),
            Utf8,
            [lib_version]
        ),
        // This lets us allow switching models, which is on the roadmap anyway
        (
            MetadataTableColumns::DataTableVersion.as_str(),
            Int64,
            [1] // LanceDB tables start at version 1
        ),
        (
            MetadataTableColumns::EmbeddingProvider.as_str(),
            Utf8,
            [config.provider_id().as_str()]
        ),
        (
            MetadataTableColumns::EmbeddingModel.as_str(),
            Utf8,
            [config.model_name()]
        )
    )
    .map_err(LanceError::ArrowError)
}

/// Ensure that [`LANCE_META_TABLE_NAME`] exists in the database. If it does, no
/// operation is performed.
async fn ensure_metadata_table(
    db: &Connection,
    config: &EmbeddingProviderConfig,
) -> Result<(), LanceError> {
    if !db
        .table_names()
        .execute()
        .await?
        .contains(&LANCE_META_TABLE_NAME.to_string())
    {
        let metadata_record = get_initial_metadata(config)?;
        db.create_table(LANCE_META_TABLE_NAME, metadata_record)
            .mode(CreateTableMode::Overwrite)
            .execute()
            .await
            .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;
    }

    Ok(())
}

impl LanceBackend {
    /// Creates a new `LanceBackend` with the given embedding provider config, Arrow schema, and
    /// source column name.
    #[must_use]
    pub fn new(config: EmbeddingProviderConfig, schema: Arc<Schema>, source_col: String) -> Self {
        Self {
            config,
            schema,
            source_col,
            uri: None,
            schema_version: None,
        }
    }

    /// Overrides the database URI for this backend instance. When unset, the backend uses the
    /// [`LANCEDB_URI`] default, which is relative to the current working directory. Applications
    /// should set this to a stable location; tests can point each backend at its own temporary
    /// directory.
    #[must_use]
    pub fn with_uri(mut self, uri: impl Into<String>) -> Self {
        self.uri = Some(uri.into());
        self
    }

    /// Sets the schema version to record when this backend creates the data table.
    #[must_use]
    pub fn with_schema_version(mut self, version: i64) -> Self {
        self.schema_version = Some(version);
        self
    }

    /// Returns a reference to the embedding provider configuration.
    #[must_use]
    pub fn embedding_config(&self) -> &EmbeddingProviderConfig {
        &self.config
    }

    /// Sync the version stored in the metadata table with the data table version. This should be called
    /// after each DB update, including inserts/upserts, version restores, and schema updates.
    async fn sync_table_version(&self, db: &Connection) -> Result<(), LanceError> {
        ensure_metadata_table(db, &self.config).await?;

        let data_tbl = db.open_table(LANCE_DATA_TABLE_NAME).execute().await?;
        let meta_tbl = db.open_table(LANCE_META_TABLE_NAME).execute().await?;

        let new_version = data_tbl.version().await?;

        // NOTE: If we migrate to a design where we use multiple rows (e.g., if we want to allow
        // different versions with different models/providers/etc.), then an `only_if` should be
        // added here.
        meta_tbl
            .update()
            .column(
                MetadataTableColumns::DataTableVersion,
                new_version.to_string(),
            )
            .execute()
            .await?;

        Ok(())
    }

    /// Add the rows that the existing indices do not cover to them. This does not create indices.
    ///
    /// Searches still find rows that are not in the indices, but more slowly.
    ///
    /// # Errors
    ///
    /// * [`LanceError::Other`] if the DB could not be connected to, or the table could not be opened
    ///   or optimized.
    /// * [`LanceError::TableUpdateError`] if the metadata table does not exist and could not be
    ///   created.
    pub async fn update_indices(&self) -> Result<(), LanceError> {
        let db = self.connect().await?;
        let tbl = db.open_table(LANCE_DATA_TABLE_NAME).execute().await?;
        tbl.optimize(OptimizeAction::Index(OptimizeOptions::default()))
            .await?;

        self.sync_table_version(&db).await
    }

    /// Add the supplied missing columns to the store.
    ///
    /// # Arguments
    ///
    /// * `columns` - A slice of `(column_name, default_expr)` pairs, where `default_expr` is a SQL
    ///   expression that defines the new column. See [`NewColumnTransform::SqlExpressions`] for details.
    ///
    /// # Returns
    ///
    /// Whether new columns were added: `false` if all the specified columns already existed.
    ///
    /// # Errors
    ///
    /// * [`LanceError::ConnectionError`] if the DB could not be connected to.
    /// * [`LanceError::InvalidStateError`] if the table could not be opened or the schema could not
    ///   be obtained.
    /// * [`LanceError::TableUpdateError`] if the operation failed.
    pub async fn add_missing_columns(&self, columns: &[(&str, &str)]) -> Result<bool, LanceError> {
        let db = self
            .connect()
            .await
            .map_err(|e| LanceError::ConnectionError(e.to_string()))?;
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;
        let schema = tbl.schema().await.map_err(|e| {
            LanceError::InvalidStateError(format!("Could not get the table schema: {e}"))
        })?;

        let missing: Vec<(String, String)> = columns
            .iter()
            .filter(|(name, _)| schema.column_with_name(name).is_none())
            .map(|&(name, expr)| (name.into(), expr.into()))
            .collect();
        if missing.is_empty() {
            return Ok(false);
        }

        tbl.add_columns()
            .transform(NewColumnTransform::SqlExpressions(missing))
            .execute()
            .await
            .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;
        self.sync_table_version(&db).await?;

        Ok(true)
    }
}

/// From a `RecordBatch`, return all values from the named column as a `Vec<String>`.
///
/// # Arguments
///
/// * `batch`: A reference to a `RecordBatch`.
/// * `column`: The name of the column to use.
///
/// # Returns
///
/// A `Vec<String>` containing all the items in the named column of the `RecordBatch`. Returns an
/// empty `Vec` if the column does not exist or is not a UTF-8 string column.
#[must_use]
fn get_column_from_batch(batch: &RecordBatch, column: &str) -> Vec<String> {
    let Some(array) = batch.column_by_name(column) else {
        return Vec::new();
    };
    let Some(results) = array.as_string_opt::<i32>() else {
        return Vec::new();
    };

    results
        .iter()
        .filter_map(|s| Some(s?.to_string()))
        .collect()
}

/// Reads the data table version recorded in the metadata table from a metadata `RecordBatch`.
///
/// This is the version the metadata was last synced to (see [`LanceBackend::sync_table_version`]),
/// not the live data table version.
///
/// # Errors
///
/// Returns [`LanceError::InvalidStateError`] if the batch is empty, the
/// [`MetadataTableColumns::DataTableVersion`] column is missing or not `Int64`, or the stored value
/// is negative.
fn stored_version_from_batch(batch: &RecordBatch) -> Result<u64, LanceError> {
    let column = MetadataTableColumns::DataTableVersion.as_str();
    let values = batch
        .column_by_name(column)
        .and_then(|array| array.as_primitive_opt::<Int64Type>())
        .ok_or_else(|| {
            LanceError::InvalidStateError(format!(
                "The metadata table is missing a valid Int64 `{column}` column"
            ))
        })?;

    if values.is_empty() {
        return Err(LanceError::InvalidStateError(format!(
            "The metadata table `{column}` column has no rows"
        )));
    }

    u64::try_from(values.value(values.len() - 1)).map_err(|_| {
        LanceError::InvalidStateError(format!(
            "The stored data table version ({}) is negative",
            values.value(0)
        ))
    })
}

/// Reads the data table version recorded in the metadata table (the version the metadata was
/// last synced to). Compare against the live data table version (`Table::version`) to detect drift.
///
/// # Errors
///
/// Returns a [`LanceError`] if the metadata table cannot be opened or queried, or if its
/// `data_table_version` column is missing, empty, or holds an unexpected value.
pub(crate) async fn read_stored_data_table_version(db: &Connection) -> Result<u64, LanceError> {
    let meta_tbl = db.open_table(LANCE_META_TABLE_NAME).execute().await?;
    let mut stream = meta_tbl.query().execute().await?;
    let Some(batch) = stream.try_next().await? else {
        return Err(LanceError::InvalidStateError(format!(
            "The query to {LANCE_META_TABLE_NAME} was successful, but it returned no results."
        )));
    };

    stored_version_from_batch(&batch)
}

#[async_trait]
impl VectorBackend for LanceBackend {
    type Record = RecordBatch;
    type Error = LanceError;
    // The URI is set on the backend itself (see `LanceBackend::with_uri`), so no config is needed.
    type ConnectionConfig = ();
    type ProviderConfig = EmbeddingProviderConfig;
    type Connection = lancedb::Connection;
    type Metadata = LanceMetadata;

    /// Returns the database URI for this backend: the override set by [`LanceBackend::with_uri`],
    /// or the [`LANCEDB_URI`] default.
    fn get_db_path(&self) -> String {
        self.uri.clone().unwrap_or_else(|| LANCEDB_URI.to_string())
    }

    async fn get_metadata(&self) -> Result<Self::Metadata, Self::Error> {
        let db = connect(&self.get_db_path())
            .execute()
            .await
            .map_err(|e| LanceError::ConnectionError(e.to_string()))?;

        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        let table_version = tbl.version().await.map_err(|e| {
            LanceError::InvalidStateError(format!(
                "Failed to get version of table {LANCE_DATA_TABLE_NAME}: {e}"
            ))
        })?;

        let num_tables = db
            .table_names()
            .execute()
            .await
            .map_err(|e| LanceError::InvalidStateError(format!("Failed to list table names: {e}")))?
            .len();

        let num_rows = tbl.count_rows(None).await.map_err(|e| {
            LanceError::InvalidStateError(format!(
                "Failed to count rows in table {LANCE_DATA_TABLE_NAME}: {e}"
            ))
        })?;

        let meta_tbl = db
            .open_table(LANCE_META_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_META_TABLE_NAME} does not exist"
                ))
            })?;
        let mut stream = meta_tbl.query().execute().await?;
        let Some(batch) = stream.try_next().await? else {
            return Err(LanceError::InvalidStateError(format!(
                "The query to {LANCE_META_TABLE_NAME} was successful, but it returned no results."
            )));
        };

        let data_table_version = stored_version_from_batch(&batch)?;
        let embedding_provider =
            get_column_from_batch(&batch, MetadataTableColumns::EmbeddingProvider.as_str());
        let embedding_model =
            get_column_from_batch(&batch, MetadataTableColumns::EmbeddingModel.as_str());

        let Some(provider_string) = embedding_provider.into_iter().last() else {
            return Err(LanceError::InvalidStateError(format!(
                "We got a batch from {LANCE_META_TABLE_NAME}, but the {} column was empty.",
                MetadataTableColumns::EmbeddingProvider.as_str()
            )));
        };

        let Ok(provider) = ProviderId::from_str(&provider_string) else {
            return Err(LanceError::InvalidStateError(format!(
                concat!(
                    "The provider in the metadata table '{}' is not valid. ",
                    "Either the database is corrupted, or the database was created with a newer version."
                ),
                provider_string
            )));
        };

        let Some(model) = embedding_model.into_iter().last() else {
            return Err(LanceError::InvalidStateError(format!(
                "We got a batch from {LANCE_META_TABLE_NAME}, but the {} column was empty.",
                MetadataTableColumns::EmbeddingModel.as_str()
            )));
        };

        Ok(LanceMetadata {
            num_tables,
            num_rows,
            embedding_table_version: table_version,
            data_table_version,
            embedding_provider: provider,
            embedding_model: model,
        })
    }

    /// Checks if an existing LanceDB exists and has a valid table
    async fn db_exists(&self) -> bool {
        let uri = self.get_db_path();
        if !PathBuf::from(&uri).exists() {
            return false;
        }

        if let Ok(db) = connect(&uri).execute().await {
            db.open_table(LANCE_DATA_TABLE_NAME).execute().await.is_ok()
        } else {
            false
        }
    }

    /// Create indices for the database. This function creates two indices: an IVF-PQ index on the
    /// embedding column, and a FTS index on the text column. This allows for full-text search as well
    /// as more efficient vector searches. If indices already exist, they are optimized instead.
    ///
    /// # Arguments:
    ///
    /// * `text_col` - The name of the column containing text
    /// * `embedding_col` - The name of the embedding column
    ///
    /// # Errors
    ///
    /// Returns an error if the database connection fails, table operations fail, or index creation fails.
    async fn create_or_update_indices(
        &self,
        text_col: &str,
        embedding_col: &str,
    ) -> Result<(), Self::Error> {
        let db = self.connect().await?;
        let tbl = db.open_table(LANCE_DATA_TABLE_NAME).execute().await?;

        let indices = tbl.list_indices().await?;
        let has_vector_index = indices
            .iter()
            .any(|i| i.columns.as_slice() == [embedding_col]);
        let has_fts_index = indices.iter().any(|i| i.columns.as_slice() == [text_col]);
        log::debug!(
            "Index maintenance: vector_index_exists={has_vector_index}, text_index_exists={has_fts_index}"
        );

        if !has_vector_index {
            log::debug!("Creating vector index on {embedding_col}");
            tbl.create_index(&[embedding_col], lancedb::index::Index::Auto)
                .execute()
                .await?;
        }

        if !has_fts_index {
            log::debug!("Creating full-text index on {text_col}");
            // Note that currently, multi-column indexes are not supported by LanceDB.
            tbl.create_index(
                &[text_col],
                lancedb::index::Index::FTS(FtsIndexBuilder::default()),
            )
            .execute()
            .await?;
        }

        self.update_indices().await
    }

    /// Connect to the Lance database and add the embedding `embedding_name` to the database's
    /// embedding registry. Note that if we are opening a database that had one defined, we should use
    /// the same one here. Since that isn't stored (at least, not that I know of), this onus is on the
    /// user.
    async fn connect(&self) -> Result<Self::Connection, Self::Error> {
        log::debug!(
            "Connecting to LanceDB: path={}, embedding_provider={}, embedding_model={}",
            self.get_db_path(),
            self.config.provider_id(),
            self.config.model_name()
        );
        let db = connect(&self.get_db_path()).execute().await?;
        provider_registry().register_embedding_with_lancedb(&db, &self.config)?;

        Ok(db)
    }

    /// Given a column name and a list of key values, delete all matching rows from the database.
    ///
    /// # Arguments
    ///
    /// * `col` - The name of the column to match against.
    /// * `keys` - The list of values to delete. Rows whose `col` value is in this list are deleted.
    ///
    /// # Errors
    ///
    /// * `LanceError::ConnectionError` - If the database connection fails
    /// * `LanceError::InvalidStateError` - If the table doesn't exist
    /// * `LanceError::Other` - If the delete query fails
    async fn delete_rows(&self, col: &str, keys: &[String]) -> Result<(), Self::Error> {
        if keys.is_empty() {
            return Ok(());
        }

        self.schema.field_with_name(col).map_err(|_| {
            LanceError::ParameterError(format!("Column {col} does not exist in the schema"))
        })?;

        let db = self.connect().await?;
        let table = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        for key_chunk in keys.chunks(100) {
            let delete_pred = key_chunk
                .iter()
                .map(|k| format!("{col} = '{}'", k.replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(" OR ");

            table.delete(&delete_pred).await?;
        }

        self.sync_table_version(&db).await?;

        Ok(())
    }

    /// Delete groups of rows in the LanceDB table that duplicate another group. When several groups
    /// share a `by` value, all rows of the first one found are kept, and the rows of the others with
    /// that value are deleted.
    ///
    /// # Arguments
    ///
    /// * `by` - Column name to deduplicate by
    /// * `group` - Column name that identifies a row's group
    /// * `key` - Column name to use as the key for deletion
    ///
    /// # Returns
    ///
    /// Number of rows deleted
    ///
    /// # Errors
    ///
    /// * `LanceError::InvalidStateError` if the table cannot be opened
    /// * `LanceError::ConnectionError` if the database connection fails
    /// * `LanceError::InvalidStateError` if the table doesn't exist
    /// * `LanceError::ParameterError` if one of the columns is not in the schema
    /// * `LanceError::Other` for other LanceDB errors
    async fn dedup_rows(&self, by: &str, group: &str, key: &str) -> Result<usize, Self::Error> {
        let db = self.connect().await?;
        let table = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        if let Some(missing) = [by, group, key]
            .into_iter()
            .find(|column| self.schema.column_with_name(column).is_none())
        {
            return Err(LanceError::ParameterError(format!(
                "column '{missing}' not found in schema"
            )));
        }

        let mut stream = table.query().execute().await?;
        let mut kept_groups: HashMap<String, String> = HashMap::new();
        let mut duplicate_keys = Vec::new();

        while let Some(batch) = stream.try_next().await? {
            let by_values = get_column_from_batch(&batch, by);
            let group_values = get_column_from_batch(&batch, group);
            let key_values = get_column_from_batch(&batch, key);

            for ((by_val, group_val), key_val) in
                by_values.into_iter().zip(group_values).zip(key_values)
            {
                let kept_group = kept_groups
                    .entry(by_val)
                    .or_insert_with(|| group_val.clone());

                if *kept_group != group_val {
                    duplicate_keys.push(key_val);
                }
            }
        }

        // Delete duplicate rows
        let deleted_count = duplicate_keys.len();
        if !duplicate_keys.is_empty() {
            self.delete_rows(key, &duplicate_keys).await?;
        }

        Ok(deleted_count)
    }

    /// Return all the rows in the LanceDB table, selecting only the columns specified. This is useful
    /// for computing what rows do *not* exist in the table, such as in cases where the data source has
    /// new items. Note that LanceDB by default seems to chunk by 1024 items, so if you're certain you
    /// will receive fewer than 1024 rows, it is safe to assume only one element exists.
    ///
    /// # Arguments
    ///
    /// * `columns`: The set of columns to return. Typically, you do not want to include the full-text
    ///   column here.
    ///
    /// # Returns
    ///
    /// A vector of Arrow `RecordBatch` objects containing the results.
    ///
    /// # Errors
    ///
    /// * `LanceError::ConnectionError` - If the database connection fails
    /// * `LanceError::InvalidStateError` - If the table doesn't exist
    /// * `LanceError::Other` - If the query execution fails
    async fn get_items(&self, columns: &[String]) -> Result<Vec<Self::Record>, Self::Error> {
        let db = self.connect().await?;

        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        let string_cols = columns.to_vec();

        // The installed version of LanceDB has a bug where without the `.limit` call here, it only
        // returns 10 rows; see https://github.com/lancedb/lancedb/issues/1852#issuecomment-2489837804
        let results: Vec<RecordBatch> = tbl
            .query()
            .select(lancedb::query::Select::Columns(string_cols))
            .limit(tbl.count_rows(None).await?)
            .execute()
            .await?
            .try_collect()
            .await?;

        Ok(results)
    }

    /// Perform a vector search on the database, embedding `query` with the configured embedding
    /// provider.
    ///
    /// # Arguments
    ///
    /// * `query` - The query string to search for
    /// * `limit` - Limit on the number of returned results
    ///
    /// # Returns
    ///
    /// A tuple containing:
    ///
    /// * Arrow `RecordBatch` objects containing the results.
    /// * The input tokens the embedding provider reported for the query, or `None` if it does not
    ///   report usage.
    ///
    /// # Errors
    ///
    /// * `LanceError::ConnectionError` - If the database connection fails
    /// * `LanceError::InvalidStateError` - If the table doesn't exist
    /// * `LanceError::QueryError` - If the provider could not embed the query
    /// * `LanceError::Other` - If query execution fails
    async fn vector_search(
        &self,
        query: String,
        limit: usize,
    ) -> Result<(Vec<Self::Record>, Option<u32>), Self::Error> {
        let start_time = Instant::now();
        log::debug!("Vector search: limit={limit}, query_bytes={}", query.len());
        let db = self.connect().await?;

        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;
        log::debug!("Opening the DB and table took {:.1?}", start_time.elapsed());

        let start_time = Instant::now();
        let query_embedding = get_embedding_provider_with_config(&self.config)
            .map_err(|e| {
                LanceError::QueryError(format!("Could not get the embedding provider: {e}"))
            })?
            .embed_query(&query)
            .await
            .map_err(|e| {
                LanceError::QueryError(format!("Could not compute the query embedding: {e}"))
            })?;

        let expected_dims = self.config.dims();
        if query_embedding.embedding.len() != expected_dims {
            return Err(LanceError::QueryError(format!(
                "Could not compute the query embedding: expected {expected_dims} dimensions, got {}",
                query_embedding.embedding.len()
            )));
        }
        log::debug!(
            "Computing embeddings took {:.1?}: input_tokens={:?}",
            start_time.elapsed(),
            query_embedding.input_tokens
        );

        let start_time = Instant::now();
        let stream = tbl
            .query()
            .limit(limit)
            .nearest_to(query_embedding.embedding)?
            .execute()
            .await?;
        let batches: Vec<RecordBatch> = stream.try_collect().await?;
        log::debug!(
            "Vector search took {:.1?}: batches={}, rows={}",
            start_time.elapsed(),
            batches.len(),
            batches.iter().map(RecordBatch::num_rows).sum::<usize>()
        );

        Ok((batches, query_embedding.input_tokens))
    }

    /// Given the name of the key column and the value of a row's key, return the row with that key if
    /// it exists, or `None` otherwise. The returned row is returned as a single `RecordBatch`.
    ///
    /// Technically, there's nothing *requiring* you to specify a key as a column name; you could very
    /// well specify any arbitrary column and use this, but note that even if multiple rows match, this
    /// limits the result to one item, and that returned value may change across LanceDB versions, so
    /// you should not rely on that behavior.
    ///
    /// # Arguments
    ///
    /// * `key_col` - The name of the column that's the DB key.
    /// * `key` - The value of the key for the row to retrieve.
    ///
    /// # Returns
    ///
    /// The row with the specified `key`, if it exists, or `None` if no matching row was found.
    ///
    /// # Errors
    ///
    /// Returns a [`LanceError`] if the database connection fails, the table cannot be opened,
    /// the query cannot be executed, or the result stream cannot be collected.
    async fn search_by_key(
        &self,
        key_col: &str,
        key: &str,
    ) -> Result<Option<Self::Record>, Self::Error> {
        self.schema.field_with_name(key_col).map_err(|_| {
            LanceError::ParameterError(format!("Column {key_col} does not exist in the schema"))
        })?;

        let db = self.connect().await?;
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        let stream = tbl
            .query()
            .only_if(format!("{key_col} = '{}'", key.replace('\'', "''")))
            .limit(1)
            .execute()
            .await
            .map_err(|e| LanceError::QueryError(e.to_string()))?;

        let batches: Vec<RecordBatch> = stream
            .try_collect()
            .await
            .map_err(|e| LanceError::QueryError(e.to_string()))?;

        Ok(batches.into_iter().next())
    }

    /// Given the name of a column and some values, return the rows with any matching values.
    ///
    /// # Arguments
    ///
    /// * `col` - The name of the column that's the DB key.
    /// * `values` - The values to match.
    ///
    /// # Returns
    ///
    /// The rows with the specified `values`.
    ///
    /// # Errors
    ///
    /// * `LanceError::ConnectionError` - If the DB connection failed.
    /// * `LanceError::InvalidStateError` - If opening the table failed.
    /// * `LanceError::Other` - If query execution failed.
    async fn search_by_column(
        &self,
        col: &str,
        values: &[String],
    ) -> Result<Vec<Self::Record>, Self::Error> {
        if values.is_empty() {
            return Ok(Vec::new());
        }

        self.schema.field_with_name(col).map_err(|_| {
            LanceError::ParameterError(format!("Column {col} does not exist in the schema"))
        })?;

        let db = self.connect().await?;
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        let queries = values
            .iter()
            .map(|key| format!("{col} = '{}'", key.replace('\'', "''")))
            .collect::<Vec<_>>()
            .join(" OR ");

        let stream = tbl.query().only_if(queries).execute().await?;
        stream.try_collect().await.map_err(Into::into)
    }

    /// Creates and initializes a LanceDB table for vector storage.
    ///
    /// Connects to LanceDB at the default location, creates a table named `TABLE_NAME`,
    /// and registers embedding functions for OpenAI. If this table already exists,
    /// it simply opens it and upserts the data; otherwise, it inserts the data into the newly created
    /// table.
    ///
    /// # Arguments
    ///
    /// * `items` - A vector of `Record` items to insert into the database.
    /// * `merge_on` - `None` if you want to create or overwrite the current database; otherwise, a
    ///   reference to an array of keys to merge on.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the items were inserted successfully
    ///
    /// # Errors
    ///
    /// Returns a `LanceError` if connection, table creation, or registering embedding functions fails
    async fn insert_items(
        &self,
        items: Vec<Self::Record>,
        merge_on: Option<&[&str]>,
    ) -> Result<(), Self::Error> {
        let start = Instant::now();
        log::debug!(
            "LanceDB write: table={LANCE_DATA_TABLE_NAME}, batches={}, input_rows={}, merge_on={merge_on:?}",
            items.len(),
            items.iter().map(RecordBatch::num_rows).sum::<usize>()
        );
        if items.is_empty() {
            log::debug!("LanceDB write skipped: no input batches");
            return Ok(());
        }

        let db = self.connect().await?;

        if self.db_exists().await
            && let Some(merge_on) = merge_on
            && let Some(first_batch) = items.first()
        {
            // Add new rows, and replace existing rows that have the same key
            log::debug!("LanceDB write: merging into existing table");
            let tbl = db
                .open_table(LANCE_DATA_TABLE_NAME)
                .execute()
                .await
                .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;

            let schema = first_batch.schema();

            let reader = RecordBatchIterator::new(
                items.into_iter().map(std::result::Result::Ok),
                schema.clone(),
            );
            tbl.merge_insert(merge_on)
                .when_matched_update_all(None)
                .when_not_matched_insert_all()
                .clone()
                .execute(Box::new(reader))
                .await
                .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;

            self.sync_table_version(&db).await?;
        } else {
            let embedding_params = EmbeddingDefinition::new(
                self.source_col.as_str(),
                self.config.provider_id().as_str(),
                Some("embeddings"),
            );

            // Create the metadata table first. This order guarantees that in the worst case, we
            // end up with a DB that knows which provider is being used and has no data; the
            // alternative would be a DB that has data but does not "know" what model/provider were
            // used to generate those embeddings.
            //
            // If the metadata is stored and creating the data table fails,
            // [`CreateTableMode::Overwrite`] overwrites it on the next attempt anyway.
            ensure_metadata_table(&db, &self.config).await?;
            log::debug!("LanceDB write: creating or overwriting data table");

            // Create a new table and add rows. Callers that computed embeddings themselves (so they
            // could leave out rows that failed to embed) pass them in the batches; otherwise
            // LanceDB computes them with the registered embedding function, and rows that fail to
            // embed are stored with null embeddings. Those rows never match a vector search, so
            // callers that care should embed first.
            let has_embeddings = items
                .first()
                .is_some_and(|batch| batch.schema().column_with_name("embeddings").is_some());
            let mut create = db
                .create_table(LANCE_DATA_TABLE_NAME, items)
                .mode(CreateTableMode::Overwrite);
            if !has_embeddings {
                create = create.add_embedding(embedding_params)?;
            }
            create
                .execute()
                .await
                .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;

            self.sync_table_version(&db).await?;
            if let Some(version) = self.schema_version {
                self.set_schema_version(version).await?;
            }
        }
        log::debug!("LanceDB write completed in {:.2?}", start.elapsed());
        Ok(())
    }

    /// Update the rows in the store that match ones in `batch`, ignoring new rows. Columns
    /// missing from `batch` keep their values.
    ///
    /// LanceDB drops the updated rows from the indices, even if no indexed column changed. Call
    /// [`LanceBackend::update_indices`] afterwards to add them back.
    ///
    /// # Arguments
    ///
    /// * `batch` - A [`RecordBatch`] of items with the new data.
    /// * `merge_on` - A reference to an array of keys to merge on.
    ///
    /// # Errors
    ///
    /// * [`LanceError::ConnectionError`] if the DB could not be connected to.
    /// * [`LanceError::InvalidStateError`] if the table could not be opened.
    /// * [`LanceError::TableUpdateError`] if the operation failed.
    async fn update_existing_rows(
        &self,
        batch: Self::Record,
        merge_on: &[&str],
    ) -> Result<(), Self::Error> {
        let db = self
            .connect()
            .await
            .map_err(|e| LanceError::ConnectionError(e.to_string()))?;
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .map_err(|_| {
                LanceError::InvalidStateError(format!(
                    "The table {LANCE_DATA_TABLE_NAME} does not exist"
                ))
            })?;

        let schema = batch.schema();
        let reader = RecordBatchIterator::new([Ok(batch)], schema);
        let mut merge = tbl.merge_insert(merge_on);

        // Unlike `insert_items` above, without `when_not_matched_insert_all`, rows that are not in
        // the table are ignored.
        merge.when_matched_update_all(None);
        merge
            .execute(Box::new(reader))
            .await
            .map_err(|e| LanceError::TableUpdateError(e.to_string()))?;

        self.sync_table_version(&db).await
    }

    /// Read the schema version from the metadata table.
    ///
    /// # Returns
    ///
    /// The recorded version, or `None` if the metadata table has no `schema_version` column.
    ///
    /// # Errors
    ///
    /// * [`LanceError::Other`] if the DB could not be connected to, or the metadata table could not be
    ///   read.
    /// * [`LanceError::TableUpdateError`] if the metadata table does not exist and could not be
    ///   created.
    async fn schema_version(&self) -> Result<Option<i64>, Self::Error> {
        let db = self.connect().await?;
        ensure_metadata_table(&db, &self.config).await?;

        let tbl = db.open_table(LANCE_META_TABLE_NAME).execute().await?;
        let batches: Vec<RecordBatch> = tbl.query().execute().await?.try_collect().await?;

        Ok(batches
            .iter()
            .filter_map(|b| b.column_by_name(MetadataTableColumns::SchemaVersion.as_str()))
            .filter_map(|array| array.as_primitive_opt::<Int64Type>())
            .flat_map(|values| values.iter().flatten())
            .next())
    }

    /// Record the schema version in the metadata table, adding the column if it is missing.
    ///
    /// # Arguments
    ///
    /// * `version` - The version that the data table now has.
    ///
    /// # Errors
    ///
    /// * [`LanceError::Other`] if the DB could not be connected to, or the metadata table could not be
    ///   opened or updated.
    /// * [`LanceError::TableUpdateError`] if the metadata table does not exist and could not be
    ///   created.
    async fn set_schema_version(&self, version: i64) -> Result<(), Self::Error> {
        let db = self.connect().await?;
        ensure_metadata_table(&db, &self.config).await?;

        let tbl = db.open_table(LANCE_META_TABLE_NAME).execute().await?;
        let column = MetadataTableColumns::SchemaVersion.as_str();

        if tbl.schema().await?.column_with_name(column).is_some() {
            tbl.update()
                .column(column, version.to_string())
                .execute()
                .await?;
        } else {
            let expr = format!("CAST({version} AS BIGINT)");
            tbl.add_columns()
                .transform(NewColumnTransform::SqlExpressions(vec![(
                    column.into(),
                    expr,
                )]))
                .execute()
                .await?;
        }

        Ok(())
    }
}

/// Calculate the size of a directory recursively.
///
/// # Arguments
///
/// * `path` - The directory whose size needs to be computed
///
/// # Returns
///
/// The size in bytes, if successful.
fn calculate_directory_size(path: &std::path::Path) -> Result<u64, io::Error> {
    let mut size = 0;
    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() {
                size += calculate_directory_size(&path)?;
            } else {
                size += entry.metadata()?.len();
            }
        }
    }
    Ok(size)
}

/// Given a LanceDB table, get basic index information. Note that LanceDB's Rust API does not
/// expose all index information directly, so we'll use what's available.
///
/// # Arguments
///
/// * `tbl` - The LanceDB table to get info from
///
/// # Returns
///
/// Index information if we were able to list indices successfully.
async fn check_indexes(tbl: &lancedb::table::Table) -> Result<Vec<(String, String)>, LanceError> {
    match tbl.list_indices().await {
        Ok(indices) => {
            if indices.is_empty() {
                return Ok(Vec::new());
            }

            Ok(indices
                .iter()
                .map(|index| (index.name.clone(), index.index_type.to_string()))
                .collect::<Vec<_>>())
        }
        Err(e) => Err(LanceError::QueryError(format!(
            "Failed to get indexes: {e}"
        ))),
    }
}

#[async_trait]
impl HealthCheckable for LanceBackend {
    /// Performs a comprehensive health check on the LanceDB database.
    ///
    /// This function checks for:
    /// - Directory existence and reports size
    /// - Table accessibility
    /// - Row count (warns if zero rows)
    /// - Index information (warns if missing or incomplete)
    /// - Metadata version drift between the metadata and data tables
    ///
    /// Per-check failures are captured in the corresponding [`HealthCheckResult`] field.
    ///
    /// # Returns
    ///
    /// A `HealthCheckResult<LanceError>` describing each check that ran.
    async fn health_check(&self) -> HealthCheckResult<LanceError> {
        let db_uri = self.get_db_path();

        let mut result = HealthCheckResult {
            storage_exists: false,
            storage_size: None,
            table_accessible: None,
            num_rows: None,
            index_info: None,
            version_drift: None,
        };

        // Check 1: Directory existence and size
        let db_path = PathBuf::from(&db_uri);
        result.storage_exists = db_path.exists();

        if result.storage_exists {
            result.storage_size = Some(calculate_directory_size(&db_path));
        } else {
            // If the directory doesn't exist, none of the other checks make sense.
            return result;
        }

        // Check 2: Table connectivity
        let db = match connect(&db_uri).execute().await {
            Ok(conn) => conn,
            Err(e) => {
                // Capture the error
                result.table_accessible = Some(Err(LanceError::ConnectionError(e.to_string())));

                // None of the future checks make sense here.
                return result;
            }
        };

        // Check 3: Table opening
        let tbl = match db.open_table(LANCE_DATA_TABLE_NAME).execute().await {
            Ok(tbl) => tbl,
            Err(e) => {
                // Capture the error
                result.table_accessible = Some(Err(LanceError::ConnectionError(e.to_string())));

                // None of the future checks make sense here.
                return result;
            }
        };

        result.table_accessible = Some(Ok(()));

        // Check 4: Row count
        // If we get an error here, it may be a temporary error for just this query, so we won't stop
        // our health checks.
        result.num_rows = match tbl.count_rows(None).await {
            Ok(count) => Some(Ok(count)),
            Err(e) => Some(Err(LanceError::QueryError(e.to_string()))),
        };

        // Check 5: Check indexes
        result.index_info = Some(check_indexes(&tbl).await);

        // Check 6: Metadata version drift (stored vs live data table version)
        result.version_drift = Some(match read_stored_data_table_version(&db).await {
            Ok(stored) => match tbl.version().await {
                Ok(live) => Ok((stored, live)),
                Err(e) => Err(LanceError::QueryError(e.to_string())),
            },
            Err(e) => Err(e),
        });

        result
    }
}

#[cfg(test)]
mod tests {
    use std::env;
    use std::sync::Arc;

    use arrow_array::cast::{as_fixed_size_list_array, as_string_array};
    use arrow_array::types::Float32Type;
    use arrow_array::{Array, FixedSizeListArray, StringArray};
    use dotenv::dotenv;
    use futures::StreamExt;
    use lancedb::embeddings::EmbeddingFunction;
    use lancedb::query::ExecutableQuery;
    use zqa_macros::{test_eq, test_ok};
    use zqa_pdftools::chunk::Chunker;

    use super::*;
    use crate::capabilities::EmbeddingProvider;
    use crate::clients::openai::OpenAIClient;
    use crate::config::{CohereConfig, GeminiConfig, OpenAIConfig, VoyageAIConfig};
    use crate::constants::{
        DEFAULT_MAX_RETRIES, DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL,
        DEFAULT_OPENAI_MODEL, DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL,
        DEFAULT_VOYAGE_RERANK_MODEL,
    };
    use crate::http_client::ReqwestClient;
    use crate::vector::checkhealth::HealthCheckStatus;

    fn get_test_openai_embedding_config() -> EmbeddingProviderConfig {
        EmbeddingProviderConfig::OpenAI(OpenAIConfig {
            api_key: env::var("OPENAI_API_KEY").expect("OPENAI_API_KEY not set"),
            model: DEFAULT_OPENAI_MODEL.into(),
            max_tokens: 8192,
            embedding_model: DEFAULT_OPENAI_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_OPENAI_EMBEDDING_DIM as usize,
            reasoning_effort: None,
            max_retries: DEFAULT_MAX_RETRIES,
            max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
        })
    }

    fn get_schema(source_col: &str) -> Schema {
        arrow_schema::Schema::new(vec![arrow_schema::Field::new(
            source_col,
            arrow_schema::DataType::Utf8,
            false,
        )])
    }

    /// Creates an isolated, uniquely-named temporary database location. The returned [`TempDir`]
    /// guard must be kept alive for the duration of the test; dropping it deletes the database.
    /// Because each backend is pointed at its own directory via [`LanceBackend::with_uri`], these
    /// tests are fully isolated and need no shared-state serialization (no `#[serial]`).
    fn temp_db() -> (tempfile::TempDir, String) {
        let dir = tempfile::tempdir().unwrap();
        let uri = dir
            .path()
            .join("lancedb-table")
            .to_str()
            .unwrap()
            .to_string();
        (dir, uri)
    }

    fn get_backend(source_col: &str, config: EmbeddingProviderConfig, uri: &str) -> LanceBackend {
        let schema = get_schema(source_col);

        LanceBackend::new(config, Arc::new(schema), source_col.into()).with_uri(uri)
    }

    fn get_test_voyage_embedding_config() -> EmbeddingProviderConfig {
        EmbeddingProviderConfig::VoyageAI(VoyageAIConfig {
            embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            api_key: env::var("VOYAGE_AI_API_KEY").unwrap_or_default(),
            reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
            max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: crate::constants::DEFAULT_MAX_RETRIES,
        })
    }

    #[tokio::test]
    async fn test_health_check_no_database() {
        dotenv().ok();

        let (_db_dir, uri) = temp_db();
        let backend = get_backend("pdf_text", get_test_voyage_embedding_config(), &uri);
        let health_result = backend.health_check().await;

        assert!(!health_result.storage_exists);
        assert!(health_result.storage_size.is_none());
        assert!(health_result.table_accessible.is_none());
        assert!(health_result.num_rows.is_none());

        let statuses: Vec<_> = health_result
            .report()
            .iter()
            .map(|line| line.status)
            .collect();
        assert_eq!(statuses, [HealthCheckStatus::Fail, HealthCheckStatus::Warn]);
    }

    #[tokio::test]
    async fn test_health_check_with_database() {
        let configs = [
            (
                get_test_voyage_embedding_config(),
                DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            ),
            (
                EmbeddingProviderConfig::Cohere(CohereConfig {
                    api_key: "test-key".into(),
                    embedding_model: "embed-v4.0".into(),
                    embedding_dims: 256,
                    reranker: String::new(),
                    max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                    max_retries: crate::constants::DEFAULT_MAX_RETRIES,
                }),
                256,
            ),
            (
                EmbeddingProviderConfig::Gemini(GeminiConfig {
                    embedding_dims: 768,
                    ..GeminiConfig::default()
                }),
                3072,
            ),
        ];

        for (config, stored_dims) in configs {
            let (_db_dir, uri) = temp_db();
            let pdf_text_data = StringArray::from(vec!["Hello world", "Test document"]);
            let embeddings = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
                [0.0, 1.0].map(|value| Some(vec![Some(value); stored_dims])),
                stored_dims as i32,
            );
            let record_batch = RecordBatch::try_from_iter([
                ("pdf_text", Arc::new(pdf_text_data) as Arc<dyn Array>),
                ("embeddings", Arc::new(embeddings) as Arc<dyn Array>),
            ])
            .unwrap();
            let backend =
                LanceBackend::new(config, record_batch.schema(), "pdf_text".into()).with_uri(uri);

            let db = backend.connect().await.unwrap();
            db.create_table(LANCE_DATA_TABLE_NAME, vec![record_batch])
                .execute()
                .await
                .unwrap();
            ensure_metadata_table(&db, backend.embedding_config())
                .await
                .unwrap();

            let health_result = backend.health_check().await;

            assert!(health_result.storage_exists);
            assert!(health_result.storage_size.unwrap().is_ok_and(|x| x > 0));
            assert!(health_result.table_accessible.unwrap().is_ok());
            assert!(health_result.num_rows.unwrap().is_ok_and(|x| x == 2));
        }
    }

    #[tokio::test]
    async fn test_create_initial_table_with_openai() {
        dotenv().ok();

        let (_db_dir, uri) = temp_db();
        let backend = get_backend("data_openai", get_test_openai_embedding_config(), &uri);
        let data = StringArray::from(vec!["Hello", "World"]);

        let record_batch =
            RecordBatch::try_new(Arc::new(get_schema("data_openai")), vec![Arc::new(data)])
                .unwrap();
        let batches = vec![record_batch];
        let res = backend.insert_items(batches, None).await;

        test_ok!(res);
    }

    #[tokio::test]
    async fn test_create_initial_table_with_voyage() {
        dotenv().ok();

        let schema = get_schema("data_voyage");
        let (_db_dir, uri) = temp_db();
        let backend = get_backend(
            "data_voyage",
            EmbeddingProviderConfig::VoyageAI(VoyageAIConfig {
                embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
                embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                api_key: env::var("VOYAGE_AI_API_KEY").unwrap(),
                reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
                max_concurrent_requests: crate::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
                max_retries: crate::constants::DEFAULT_MAX_RETRIES,
            }),
            &uri,
        );
        let data = StringArray::from(vec!["Hello", "World"]);
        let record_batch = RecordBatch::try_new(Arc::new(schema), vec![Arc::new(data)]).unwrap();
        let batches = vec![record_batch];

        let res = backend.insert_items(batches, None).await;
        test_ok!(res);

        let conn = backend.connect().await;
        test_ok!(conn);
        let conn = conn.unwrap();

        let tbl_names = conn.table_names().execute().await;
        test_ok!(tbl_names);
        test_eq!(
            tbl_names.unwrap(),
            vec![LANCE_DATA_TABLE_NAME, LANCE_META_TABLE_NAME]
        );

        let tbl = conn.open_table(LANCE_DATA_TABLE_NAME).execute().await;
        test_ok!(tbl);

        let tbl = tbl.unwrap();
        let tbl_values = tbl.query().execute().await;

        test_ok!(tbl_values);

        let mut tbl_values = tbl_values.unwrap();
        let row = tbl_values.next().await;

        assert!(row.is_some());
        let row = row.unwrap();

        test_ok!(row);
        let row = row.unwrap();

        for column in ["data_voyage", "embeddings"] {
            assert!(row.column_by_name(column).is_some());
        }
    }

    /// Locks in the canonical metadata-table schema: a freshly-created DB must have a metadata
    /// table whose columns are exactly these, in exactly this order. Changing the metadata
    /// schema is a deliberate act; maintainers should update `get_initial_metadata` and the
    /// canonical order below together.
    #[tokio::test]
    async fn test_metadata_table_has_canonical_columns() {
        dotenv().ok();

        let (_db_dir, uri) = temp_db();
        let backend = get_backend("data_openai", get_test_openai_embedding_config(), &uri);
        let data = StringArray::from(vec!["Hello", "World"]);
        let record_batch =
            RecordBatch::try_new(Arc::new(get_schema("data_openai")), vec![Arc::new(data)])
                .unwrap();
        backend
            .insert_items(vec![record_batch], None)
            .await
            .expect("Failed to create new DB");

        let db = backend.connect().await.expect("Failed to connect");
        let meta_tbl = db
            .open_table(LANCE_META_TABLE_NAME)
            .execute()
            .await
            .expect("Metadata table should exist after DB creation");
        let schema = meta_tbl
            .schema()
            .await
            .expect("Failed to read metadata table schema");

        let columns = schema
            .fields()
            .iter()
            .map(|f| f.name().clone())
            .collect::<Vec<_>>();

        let expected: Vec<String> = [
            MetadataTableColumns::LibVersion,
            MetadataTableColumns::DataTableVersion,
            MetadataTableColumns::EmbeddingProvider,
            MetadataTableColumns::EmbeddingModel,
        ]
        .iter()
        .map(|col| col.as_str().to_string())
        .collect();

        test_eq!(columns, expected);
    }

    /// A freshly-created DB is in sync (stored == live, no warning); mutating the data table out
    /// of band (bypassing `sync_table_version`) advances the live version past the stored one, and
    /// that drift is both detectable on [`LanceMetadata`] and surfaced in its `Display`.
    #[tokio::test]
    async fn test_metadata_version_drift_detection() {
        dotenv().ok();

        let (_db_dir, uri) = temp_db();
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
        ]));
        let rb = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(StringArray::from(vec!["a", "b", "c"])),
                Arc::new(StringArray::from(vec!["one", "two", "three"])),
            ],
        )
        .unwrap();
        let backend = LanceBackend::new(get_test_openai_embedding_config(), schema, "text".into())
            .with_uri(uri.as_str());
        backend.insert_items(vec![rb], None).await.unwrap();

        // Freshly created: metadata is in sync with the live data table version, no warning shown.
        let meta = backend.get_metadata().await.unwrap();
        test_eq!(meta.data_table_version, meta.embedding_table_version);
        assert!(
            !format!("{meta}").contains("metadata last synced at"),
            "in-sync metadata should not render a drift warning"
        );

        // Mutate the data table out of band — `tbl.delete` bumps the data table version, but
        // bypasses `sync_table_version`, so the stored version lags behind.
        let db = backend.connect().await.unwrap();
        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .unwrap();
        tbl.delete("id = 'a'").await.unwrap();

        let meta = backend.get_metadata().await.unwrap();
        assert!(
            meta.embedding_table_version > meta.data_table_version,
            "expected live version {} to exceed stored {}",
            meta.embedding_table_version,
            meta.data_table_version
        );
        assert!(
            format!("{meta}").contains("metadata last synced at"),
            "drifted metadata should render a drift warning"
        );
    }

    #[tokio::test]
    async fn test_search_by_key() {
        dotenv().ok();

        // First create a table with test data
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("content", arrow_schema::DataType::Utf8, false),
        ]));
        let id_data = StringArray::from(vec!["key1", "key2", "key3"]);
        let content_data = StringArray::from(vec!["Content 1", "Content 2", "Content 3"]);
        let record_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_data), Arc::new(content_data)],
        )
        .unwrap();
        let batches = vec![record_batch];

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let backend =
            LanceBackend::new(embedding_config, schema, "content".into()).with_uri(uri.as_str());

        backend.insert_items(batches, None).await.unwrap();

        // Test finding an existing key
        let result = backend.search_by_key("id", "key2").await;
        test_ok!(result);
        let result = result.unwrap();
        assert!(result.is_some());

        let batch = result.unwrap();
        let id_column = batch.column_by_name("id").unwrap();
        let id_array = as_string_array(id_column);
        test_eq!(id_array.value(0), "key2");

        // Test finding a non-existent key
        let result = backend.search_by_key("id", "nonexistent").await;
        test_ok!(result);
        assert!(result.unwrap().is_none());

        // Test with SQL injection attempt (should be escaped)
        let result = backend.search_by_key("id", "'; DROP TABLE data; --").await;
        test_ok!(result);
        assert!(result.unwrap().is_none());
    }

    #[tokio::test]
    async fn test_search_by_column() {
        dotenv().ok();

        // First create a table with test data
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("category", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("item", arrow_schema::DataType::Utf8, false),
        ]));
        let category_data = StringArray::from(vec!["fruit", "vegetable", "fruit", "grain"]);
        let item_data = StringArray::from(vec!["apple", "carrot", "banana", "rice"]);
        let record_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(category_data), Arc::new(item_data)],
        )
        .unwrap();

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let backend =
            LanceBackend::new(embedding_config, schema, "item".into()).with_uri(uri.as_str());
        backend
            .insert_items(vec![record_batch], None)
            .await
            .unwrap();

        // Test finding multiple matching values
        let values = vec!["fruit".to_string(), "grain".to_string()];
        let result = backend.search_by_column("category", &values).await;
        test_ok!(result);
        let batches = result.unwrap();

        // Should find 3 records: 2 fruits and 1 grain
        let total_rows: usize = batches.iter().map(arrow_array::RecordBatch::num_rows).sum();
        test_eq!(total_rows, 3);

        // Test finding single value
        let values = vec!["vegetable".to_string()];
        let result = backend.search_by_column("category", &values).await;
        test_ok!(result);
        let batches = result.unwrap();
        let total_rows: usize = batches.iter().map(arrow_array::RecordBatch::num_rows).sum();
        test_eq!(total_rows, 1);

        // Test with empty values array
        let result = backend.search_by_column("category", &[]).await;
        test_ok!(result);
        let batches = result.unwrap();
        assert_eq!(batches, [] as [RecordBatch; 0]);

        // Test with non-existent values
        let values = vec!["nonexistent".to_string()];
        let result = backend.search_by_column("category", &values).await;
        test_ok!(result);
        let batches = result.unwrap();
        let total_rows: usize = batches.iter().map(arrow_array::RecordBatch::num_rows).sum();
        test_eq!(total_rows, 0);

        // Test with SQL injection attempt (should be escaped)
        let values = vec!["'; DROP TABLE data; --".to_string()];
        let result = backend.search_by_column("category", &values).await;
        test_ok!(result);
    }

    #[tokio::test]
    async fn test_create_or_update_indexes() {
        // IVF-PQ index creation requires at least 256 rows
        let row_count = 256;
        // Keep index training independent of live APIs and production embedding dimensions.
        let embedding_dims = 16;
        let id_data: StringArray = (0..row_count).map(|i| Some(i.to_string())).collect();
        let text_data: StringArray = (0..row_count)
            .map(|i| Some(format!("Sample text for row {i}")))
            .collect();
        let embeddings = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            (0..row_count).map(|row| {
                Some((0..embedding_dims).map(move |dim| Some((row * embedding_dims + dim) as f32)))
            }),
            embedding_dims as i32,
        );
        let record_batch = RecordBatch::try_from_iter([
            ("id", Arc::new(id_data) as Arc<dyn Array>),
            ("text", Arc::new(text_data)),
            ("embeddings", Arc::new(embeddings)),
        ])
        .unwrap();

        let embedding_config = EmbeddingProviderConfig::OpenAI(OpenAIConfig {
            embedding_dims,
            ..OpenAIConfig::default()
        });
        let (_db_dir, uri) = temp_db();
        let backend =
            LanceBackend::new(embedding_config, record_batch.schema(), "text".into()).with_uri(uri);
        let db = backend.connect().await.unwrap();
        db.create_table(LANCE_DATA_TABLE_NAME, vec![record_batch.clone()])
            .execute()
            .await
            .unwrap();
        ensure_metadata_table(&db, backend.embedding_config())
            .await
            .unwrap();

        // First call should create both indices.
        let result = backend.create_or_update_indices("text", "embeddings").await;
        test_ok!(result);

        let tbl = db
            .open_table(LANCE_DATA_TABLE_NAME)
            .execute()
            .await
            .unwrap();
        let indices = tbl.list_indices().await.unwrap();
        test_eq!(indices.len(), 2);

        // Updated rows drop out of the indices until the indices are updated.
        let updated = record_batch.project(&[0, 1]).unwrap();
        test_ok!(backend.update_existing_rows(updated, &["id"]).await);
        test_ok!(backend.update_indices().await);

        // The backend writes through its own connection, so refresh this handle to see the changes.
        tbl.checkout_latest().await.unwrap();

        for index in &indices {
            let stats = tbl.index_stats(&index.name).await.unwrap().unwrap();
            test_eq!(stats.num_unindexed_rows, 0);
        }

        // Second call should index the rows added since the first.
        tbl.add(vec![record_batch.slice(0, 10)])
            .execute()
            .await
            .unwrap();
        let result = backend.create_or_update_indices("text", "embeddings").await;
        test_ok!(result);

        tbl.checkout_latest().await.unwrap();

        for index in &indices {
            let stats = tbl.index_stats(&index.name).await.unwrap().unwrap();
            test_eq!(stats.num_unindexed_rows, 0);
        }
    }

    #[tokio::test]
    async fn test_dedup_rows_removes_duplicates() {
        dotenv().ok();

        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("parent", arrow_schema::DataType::Utf8, false),
        ]));
        // Parents "p2" and "p3" share a title, so the row of "p3" is a duplicate. Both rows of "p2"
        // should stay.
        let id_data = StringArray::from(vec!["id1", "id2", "id3", "id4"]);
        let title_data = StringArray::from(vec!["unique", "dup_title", "dup_title", "dup_title"]);
        let parent_data = StringArray::from(vec!["p1", "p2", "p3", "p2"]);
        let record_batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                Arc::new(id_data),
                Arc::new(title_data),
                Arc::new(parent_data),
            ],
        )
        .unwrap();

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let backend =
            LanceBackend::new(embedding_config, schema, "title".into()).with_uri(uri.as_str());
        backend
            .insert_items(vec![record_batch], None)
            .await
            .unwrap();

        let deleted = backend.dedup_rows("title", "parent", "id").await;
        test_ok!(deleted);
        test_eq!(deleted.unwrap(), 1);

        let mut remaining: Vec<String> = backend
            .get_items(&["id".to_string()])
            .await
            .unwrap()
            .iter()
            .flat_map(|batch| get_column_from_batch(batch, "id"))
            .collect();
        remaining.sort();
        test_eq!(remaining, vec!["id1", "id2", "id4"]);
    }

    #[tokio::test]
    async fn test_dedup_rows_no_duplicates() {
        dotenv().ok();

        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
        ]));
        let id_data = StringArray::from(vec!["id1", "id2", "id3"]);
        let title_data = StringArray::from(vec!["unique_x", "unique_y", "unique_z"]);
        let record_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_data), Arc::new(title_data)],
        )
        .unwrap();

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let backend =
            LanceBackend::new(embedding_config, schema, "title".into()).with_uri(uri.as_str());
        backend
            .insert_items(vec![record_batch], None)
            .await
            .unwrap();

        let deleted = backend.dedup_rows("title", "id", "id").await;
        test_ok!(deleted);
        test_eq!(deleted.unwrap(), 0);
    }

    #[tokio::test]
    async fn test_dedup_rows_missing_columns_returns_zero() {
        dotenv().ok();

        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
        ]));
        let id_data = StringArray::from(vec!["id1", "id2"]);
        let title_data = StringArray::from(vec!["a", "b"]);
        let record_batch = RecordBatch::try_new(
            schema.clone(),
            vec![Arc::new(id_data), Arc::new(title_data)],
        )
        .unwrap();

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let insert_backend = LanceBackend::new(embedding_config.clone(), schema, "title".into())
            .with_uri(uri.as_str());
        insert_backend
            .insert_items(vec![record_batch], None)
            .await
            .unwrap();

        // Backend with non-existent columns in schema — should return Ok(0) rather than an error
        // because all by-column values appear unique when mapped against the actual DB columns
        let missing_schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("nonexistent_by", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("nonexistent_key", arrow_schema::DataType::Utf8, false),
        ]));
        let backend = LanceBackend::new(embedding_config, missing_schema, "nonexistent_by".into())
            .with_uri(uri.as_str());
        let deleted = backend
            .dedup_rows("nonexistent_by", "nonexistent_key", "nonexistent_key")
            .await;
        test_ok!(deleted);
        test_eq!(deleted.unwrap(), 0);
    }

    fn pdf_asset_path() -> String {
        format!("{}/assets/deeply.pdf", env!("CARGO_MANIFEST_DIR"))
    }

    /// Verify that a real PDF is chunked into non-empty, well-formed chunks using the
    /// OpenAI-recommended strategy.
    #[tokio::test]
    async fn test_pdf_chunking_with_openai_strategy() {
        let extracted =
            zqa_pdftools::parse::extract_text(&pdf_asset_path()).expect("Failed to parse PDF");

        let strategy = EmbeddingProvider::OpenAI.recommended_chunking_strategy();
        let chunks = Chunker::new(extracted, strategy).chunk();

        assert!(!chunks.is_empty(), "Expected at least one chunk from PDF");

        for chunk in &chunks {
            assert!(
                !chunk.content.trim().is_empty(),
                "Chunk {} content must not be empty",
                chunk.chunk_id
            );
        }

        // Chunk IDs must be sequential starting from 1
        for (i, chunk) in chunks.iter().enumerate() {
            assert_eq!(chunk.chunk_id, i + 1, "Chunk ID should equal position + 1");
        }

        // chunk_count must agree with the actual number of chunks produced
        let expected_count = chunks.len();
        for chunk in &chunks {
            assert_eq!(
                chunk.chunk_count, expected_count,
                "chunk.chunk_count disagrees with actual chunk count"
            );
        }

        let total_chars: usize = chunks.iter().map(|c| c.content.len()).sum();
        assert!(
            total_chars > 1000,
            "Expected at least 1000 characters of text, got {total_chars}"
        );
    }

    /// Verify that chunks from a real PDF can be embedded with OpenAI and that the resulting
    /// vectors are non-zero.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_pdf_chunk_embeddings_are_non_zero() {
        dotenv().ok();

        let extracted =
            zqa_pdftools::parse::extract_text(&pdf_asset_path()).expect("Failed to parse PDF");

        let strategy = EmbeddingProvider::OpenAI.recommended_chunking_strategy();
        let chunks = Chunker::new(extracted, strategy).chunk();

        // Embed only the first 3 chunks to keep API usage low
        let sample_texts: Vec<&str> = chunks.iter().take(3).map(|c| c.content.as_str()).collect();
        assert!(!sample_texts.is_empty(), "Need at least one chunk to embed");

        let client = OpenAIClient::<ReqwestClient>::with_config(crate::config::test_env::openai());
        let source: Arc<dyn arrow_array::Array> = Arc::new(StringArray::from(sample_texts.clone()));
        let embeddings = client.compute_source_embeddings(source);

        assert!(
            embeddings.is_ok(),
            "compute_source_embeddings failed: {:?}",
            embeddings.err()
        );
        let embeddings = embeddings.unwrap();
        let list_array = as_fixed_size_list_array(&embeddings);

        assert_eq!(
            list_array.len(),
            sample_texts.len(),
            "Expected one embedding per chunk"
        );
        assert_eq!(
            list_array.value_length(),
            DEFAULT_OPENAI_EMBEDDING_DIM as i32,
            "Embedding dimension mismatch — expected text-embedding-3-small size"
        );

        for i in 0..list_array.len() {
            let all_zero = list_array
                .value(i)
                .as_primitive::<Float32Type>()
                .iter()
                .all(|v| v.is_none_or(|f| f == 0.0));
            assert!(
                !all_zero,
                "Embedding for chunk {i} is all zeros — likely a failed API call"
            );
        }
    }

    /// End-to-end test: chunk a PDF, embed and store the chunks, add an unrelated sentinel
    /// document, then verify that a query matching the sentinel retrieves it as the top result
    /// rather than a PDF chunk.
    #[tokio::test(flavor = "multi_thread")]
    async fn test_retrieval_ranks_relevant_content_higher() {
        dotenv().ok();

        let extracted =
            zqa_pdftools::parse::extract_text(&pdf_asset_path()).expect("Failed to parse PDF");

        let strategy = EmbeddingProvider::OpenAI.recommended_chunking_strategy();
        let chunks = Chunker::new(extracted, strategy).chunk();

        // Build corpus: first 5 PDF chunks + one clearly off-topic sentinel
        let sentinel_id = "cooking_sentinel";
        let sentinel_text = "How to bake chocolate chip cookies: cream together butter and \
            sugar, beat in eggs and vanilla extract, stir in flour, baking soda, and salt, \
            then fold in chocolate chips. Drop rounded tablespoons onto an ungreased baking \
            sheet and bake at 375°F for 9 to 11 minutes until golden brown.";

        let pdf_chunk_ids: Vec<String> = (0..chunks.len().min(5))
            .map(|i| format!("pdf_chunk_{i}"))
            .collect();

        let mut ids: Vec<&str> = pdf_chunk_ids.iter().map(String::as_str).collect();
        ids.push(sentinel_id);

        let mut texts: Vec<&str> = chunks.iter().take(5).map(|c| c.content.as_str()).collect();
        texts.push(sentinel_text);

        let schema = arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
        ]);
        let record_batch = RecordBatch::try_new(
            Arc::new(schema),
            vec![
                Arc::new(StringArray::from(ids)),
                Arc::new(StringArray::from(texts)),
            ],
        )
        .unwrap();

        let embedding_config = get_test_openai_embedding_config();
        let (_db_dir, uri) = temp_db();
        let backend = LanceBackend::new(
            embedding_config,
            Arc::new(arrow_schema::Schema::new(vec![
                arrow_schema::Field::new("id", arrow_schema::DataType::Utf8, false),
                arrow_schema::Field::new("text", arrow_schema::DataType::Utf8, false),
            ])),
            "text".into(),
        )
        .with_uri(uri.as_str());
        backend
            .insert_items(vec![record_batch], None)
            .await
            .unwrap();

        let results = backend
            .vector_search(
                "chocolate chip cookie baking recipe ingredients".to_string(),
                10,
            )
            .await;
        test_ok!(results);

        let (results, input_tokens) = results.unwrap();
        assert!(!results.is_empty(), "Expected at least one search result");
        assert!(
            input_tokens.is_some_and(|tokens| tokens > 0),
            "Expected OpenAI to report query tokens, got {input_tokens:?}"
        );

        let returned_ids: Vec<String> = results
            .iter()
            .flat_map(|batch| {
                as_string_array(batch.column_by_name("id").unwrap())
                    .iter()
                    .filter_map(|v| v.map(str::to_owned))
            })
            .collect();

        assert!(
            !returned_ids.is_empty(),
            "No id values found in search results"
        );
        assert_eq!(
            returned_ids[0], sentinel_id,
            "Expected the cooking sentinel to be ranked #1 for a cookie query, \
             but top result was '{}'. Full ranking: {:?}",
            returned_ids[0], returned_ids
        );
    }
}
