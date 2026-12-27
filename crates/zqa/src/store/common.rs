use async_trait::async_trait;
use zqa_rag::pricing::BilledUsage;
use zqa_rag::reranking::common::RerankProviderConfig;

use crate::utils::library::{ZoteroItem, ZoteroItemMetadata};

/// Usage statistics from a vector search call, used for cost estimation. Each is reported by the
/// provider, or estimated from the text's length if the provider does not report usage.
pub struct VectorSearchStats {
    /// Input tokens for embedding the query
    pub(crate) embedding_tokens: u32,
    /// The usage of reranking the results, or `None` if no reranking ran
    pub(crate) rerank_usage: Option<BilledUsage>,
}

/// An application-level trait for Zotero store implementations.
#[async_trait]
pub trait ZoteroStore: Send + Sync {
    /// The error type returned by store operations.
    type StoreError: std::error::Error + Send + Sync;
    /// The metadata type associated with the store.
    type Metadata;

    /// Returns `true` if the store exists, `false` otherwise. Useful to check that the store is
    /// configured correctly.
    async fn exists(&self) -> bool;
    /// Returns the metadata associated with the store.
    async fn get_metadata(&self) -> Result<Self::Metadata, Self::StoreError>;
    /// Updates the metadata of items that are already in the store, matching them by `library_key`.
    /// Items that are not in the store are ignored, and the stored text and embeddings are kept.
    ///
    /// This also writes `file_hash`, which should describe the PDF that the stored text came from. If
    /// you haven't parsed the PDF again, pass the hash that is already stored.
    async fn update_item_metadata(
        &self,
        items: &[ZoteroItemMetadata],
    ) -> Result<(), Self::StoreError>;
    /// Returns the metadata for existing items in the store. This is useful for operations
    /// such as set differences (e.g., finding newly-added items). Implementations may leave out
    /// stored items that should be parsed again.
    async fn existing_item_metadata(&self) -> Result<Vec<ZoteroItemMetadata>, Self::StoreError>;
    /// Returns the library key of every item in the store, including the items that
    /// [`ZoteroStore::existing_item_metadata`] leaves out.
    async fn library_keys(&self) -> Result<Vec<String>, Self::StoreError>;
    /// Performs a vector search on the store, returning the top `limit` results.
    async fn vector_search(
        &self,
        query: String,
        limit: usize,
        reranker_config: Option<&RerankProviderConfig>,
    ) -> Result<(Vec<ZoteroItem>, VectorSearchStats), Self::StoreError>;
    /// Upserts the given items into the store.
    async fn upsert_items(&self, items: Vec<ZoteroItem>) -> Result<(), Self::StoreError>;
    /// Searches the store for items matching the given query, returning the top `limit` results
    /// and the input tokens the embedding provider reported for the query, if it reports usage.
    /// This variant does not perform reranking.
    async fn vector_search_raw(
        &self,
        query: &str,
        limit: usize,
    ) -> Result<(Vec<ZoteroItem>, Option<u32>), Self::StoreError>;
    /// Returns the items with the given keys from the store. This is useful for retrieving
    /// items by their library keys without performing a full text search.
    async fn get_items_by_keys(&self, keys: &[String])
    -> Result<Vec<ZoteroItem>, Self::StoreError>;
    /// Deletes the items with the given keys from the store.
    async fn delete_by_library_keys(&self, keys: &[String]) -> Result<(), Self::StoreError>;
    /// Deletes duplicate papers from the store based on their title. If several papers share a title,
    /// all PDFs of one of them are kept. Returns the number of items deleted.
    async fn dedup_by_title(&self) -> Result<usize, Self::StoreError>;
}
