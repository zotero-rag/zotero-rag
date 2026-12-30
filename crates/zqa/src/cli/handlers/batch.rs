//! Command handlers for `/batch` commands.
//!
//! The philosophy here is that a user shouldn't have to care about how this works. As far as they
//! are concerned, this should "just work" (within reason). Our protocol is as follows:
//!
//! * Users can dispatch multiple `/batch` commands at once (i.e., while others are being processed
//!   by the provider).
//!   * In such cases, we ask ONCE that they intended to do this, and report the overlap size. At
//!     this point, they can either process only the new ones in this batch, or ask to process the
//!     entire thing anyway. In the latter case, we also give them an option to *replace* the
//!     previous batch, but *only* if the former batch is a proper subset of this one. If this is
//!     affirmative, we send a cancellation request to the provider and delete the old file.
//!   * We should always, when asking for such confirmations, also flag if that batch's
//!     provider ID is different from the currently-used one. This is actually a bigger
//!     problem since the DB shouldn't contain embeddings from different providers in the first place.
//! * The entire abstraction for a batch submission is a file placed in the user's state dir (see
//!   [`crate::state`] for an implementation), in a `batches` subdirectory. This means:
//!   * A file existing, and being valid (in its contents) implies that that batch exists. Whether
//!     it *actually* exists or is invalid data (e.g., it contains a batch ID that doesn't exist) is
//!     not guaranteed.
//!   * A file *not* existing means that as far as we are concerned, that batch wasn't dispatched by
//!     us; not our circus, not our monkeys.
//!   * The origin of the file is irrelevant. Users are free to create a file in that directory, and
//!     we will treat it as valid if the structure is right.
//!   * Files are named `batch_<id>.log`, where `id` are (1-based) sequence numbers to avoid dealing with
//!     clock drift ([`std::time::SystemTime`] is a fun read for the uninitiated).
//! * On startup we notify the user of any pending batches — a local scan of the `batches`
//!   directory, with no provider calls — but we only check their status and fetch results when the
//!   user explicitly requests it (`/batch check`).
//! * When the user requests a status check and we fetch results, exactly one of the following
//!   applies:
//!   * If the provider returns a number of results that does not match the items in our batch file,
//!     we treat the file as corrupted and surface a hard error. We don't try to partially reconcile.
//!   * If the batch has completely failed and there are no successes, we prompt the user to try
//!     again. A retry creates a new batch with the same items (see "retries" below).
//!   * If the batch has partially succeeded, we notify the user and let them decide between four
//!     options: (default) add the processed results to our backend and retry the remaining; add
//!     the successes and drop the rest without retrying; ignore all results and retry the whole
//!     thing; or decide later and do nothing for now. Regardless of choice, successes that are
//!     applied flow through the hash cache (see below) so they aren't re-embedded later.
//!   * If the batch has completely succeeded, we add these to our backend and remove the batch
//!     file.
//! * Retries are *new* batches. Batch IDs are immutable at the provider, and we mirror that on disk:
//!   a retry submits a fresh request (containing only the items that need re-embedding) and writes
//!   a new `batch_<id>.log` with its own sequence number. The original file is removed once its
//!   successes have been applied and the retry has been submitted. Each file is a self-contained
//!   record of one batch: `items`, `batch_id`, `provider`, `model`, and `seq_id` are immutable
//!   once written.
//! * Broadly, our semantics resemble a write-ahead log. The files are processed in sequence-number
//!   order, and we scan a cache when inserting a batch into the backend to check conflicts (and
//!   the newest one wins). Moreover, we maintain a cache of hashes (try saying that thrice
//!   quickly) with the following semantics:
//!   * The file is named `.hash_cache`, and is placed in `~/.local/state/zqa/batches`.
//!   * This file is shared across batches. Shared/exclusive locks to this file preclude other
//!     file handles from accessing it (this is unlikely, but it is a stronger guarantee than doing
//!     nothing).
//!   * The file contains a map from text hashes to corresponding provider ID, provider model, and
//!     the sequence number of the (newest) batch it belonged to.
//!   * Before writing to the DB, we filter out items that match the hash, provider, and provider
//!     model.
//!   * After writing to the DB, we add the hashes of the texts added to this cache along with that
//!     same auxiliary information.
//!   * For the structure of this file, see [`BatchEmbeddingMetadata`].
//! * If an item already has an up-to-date row in the DB, the order of the batches does not decide
//!   which text wins. The file on disk does; see [`find_rows_to_keep`].

use std::collections::{HashMap, HashSet};
use std::fmt::Display;
use std::fs::{self, OpenOptions};
use std::io::{self, Read, Seek, Write};
use std::iter;
use std::path::{Path, PathBuf};

use chrono::{DateTime, Utc};
use humantime::format_duration;
use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use xxhash_rust::xxh3;
use zqa_rag::capabilities::{BatchAPIProvider, BatchJobState};
use zqa_rag::embedding::common::{
    BatchEmbeddingInput, BatchEmbeddingRequest, BatchEmbeddingResult, BatchSubmission,
};
use zqa_rag::providers::ProviderId;
use zqa_rag::providers::registry::provider_registry;

use crate::cli::commands::BatchCommand;
use crate::cli::errors::CLIError;
use crate::common::Context;
use crate::io::EngineEvent;
use crate::state::get_state_dir;
use crate::store::common::ZoteroStore;
use crate::utils::arrow::library_to_arrow_with_embeddings;
use crate::utils::library::{
    ZoteroItem, ZoteroItemMetadata, hash_files, parse_library, parse_library_metadata,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
struct BatchItem {
    file_path: PathBuf,
    library_key: String,
    title: String,
    text: String,
    hash: u64,
    parent_key: Option<String>,
    file_hash: Option<String>,
    attachment_title: Option<String>,
}

impl From<ZoteroItem> for BatchItem {
    fn from(value: ZoteroItem) -> Self {
        Self {
            file_path: value.metadata.file_path,
            library_key: value.metadata.library_key,
            title: value.metadata.title,
            hash: xxh3::xxh3_64(value.text.as_bytes()),
            text: value.text,
            parent_key: Some(value.metadata.parent_key),
            file_hash: value.metadata.file_hash,
            attachment_title: value.metadata.attachment_title,
        }
    }
}

impl From<&BatchItem> for ZoteroItem {
    fn from(value: &BatchItem) -> Self {
        Self {
            metadata: ZoteroItemMetadata {
                library_key: value.library_key.clone(),
                title: value.title.clone(),
                file_path: value.file_path.clone(),
                authors: None,
                parent_key: value
                    .parent_key
                    .clone()
                    .unwrap_or_else(|| value.library_key.clone()),
                file_hash: value.file_hash.clone(),
                attachment_title: value.attachment_title.clone(),
            },
            text: value.text.clone(),
        }
    }
}

/// Metadata about a batch embedding request. This is the file structure used to represent a batch
/// in progress.
#[derive(Debug, Clone, Serialize, Deserialize)]
struct BatchEmbeddingMetadata {
    /// The sequence number of this batch
    seq_id: usize,
    /// The batch ID
    batch_id: String,
    /// The file ID from the provider's Files API
    file_id: String,
    /// The batch embedding provider
    provider: ProviderId,
    /// The embedding model name
    model: String,
    /// Date of creation (local time, in UTC). Used to give users context when referring to a batch.
    created_at: DateTime<Utc>,
    /// Items in this batch
    items: Vec<BatchItem>,
}

#[derive(Clone, Serialize, Deserialize)]
struct CacheEntry {
    /// Embedding provider ID
    provider_id: ProviderId,
    /// Embedding model string
    model: String,
    /// Sequence number of the batch that added this hash.
    seq_id: usize,
}

/// The structure stored in the hash cache.
type HashCache = HashMap<u64, CacheEntry>;

impl Display for BatchEmbeddingMetadata {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let elapsed = (Utc::now() - self.created_at)
            .to_std()
            .map_or("Unknown time ago".into(), |d| {
                format_duration(d).to_string()
            });

        f.write_fmt(format_args!(
            "({}) {} ({}) - {} items",
            elapsed,
            self.provider.as_str(),
            self.model,
            self.items.len()
        ))
    }
}

/// Gets the next available sequence number among the batch files in the state directory.
///
/// # Returns
///
/// The next available sequence number
///
/// # Errors
///
/// * `CLIError::StateDirError` if the user's base directory could not be obtained. See
///   `directories::BaseDirError` for when this can occur.
/// * `CLIError::IOError` if writing to the state directory failed. This is typically caused
///   by permission issues.
fn get_seq_id() -> Result<usize, CLIError> {
    let batch_dir = get_state_dir()?.join("batches");
    if !batch_dir.exists() {
        // If it doesn't exist, we start at 1. This also eliminates this cause of an `Err` result
        // from [`std::fs::read_dir`].
        return Ok(1);
    }

    let last_seq = fs::read_dir(batch_dir)?
        .filter_map(|entry| {
            let file_name = entry.ok()?.file_name().into_string().ok()?;
            file_name
                .strip_prefix("batch_")?
                .strip_suffix(".log")?
                .parse::<usize>()
                .ok()
        })
        .max();

    last_seq.map_or_else(|| Ok(1), |val| Ok(val + 1))
}

/// Write out metadata for a *new* batch.
///
/// This creates a new 1-indexed batch file in the state dir and writes out a
/// [`BatchEmbeddingMetadata`] object.
///
/// # Arguments
///
/// * `provider` - The provider of the embedding model
/// * `model` - The embedding model string
/// * `items` - The items in this batch
/// * `submission` - The result of a `submit_batch` on a batch embedding provider
///
/// # Errors
///
/// * `CLIError::StateDirError` if the user's base directory could not be obtained. See
///   `directories::BaseDirError` for when this can occur.
/// * `CLIError::IOError` in the following cases:
///     * writing to the state directory failed. This is typically caused by permission issues.
///     * writing out the serialized data failed
/// * `CLIError::SerializationError` if JSON serialization failed.
fn write_batch_metadata(
    provider: ProviderId,
    model: String,
    items: Vec<BatchItem>,
    submission: BatchSubmission,
) -> Result<(), CLIError> {
    let batch_dir = get_state_dir()?.join("batches");
    if !batch_dir.exists() {
        fs::create_dir_all(&batch_dir)?;
    }

    let seq = get_seq_id()?;
    let metadata = BatchEmbeddingMetadata {
        seq_id: seq,
        batch_id: submission.batch_id,
        file_id: submission.file_id,
        provider,
        model,
        created_at: Utc::now(),
        items,
    };

    let filename = format!("batch_{seq}.log");
    let contents = serde_json::to_string_pretty(&metadata)?;
    fs::write(batch_dir.join(&filename), contents)?;
    log::debug!(
        "Saved batch metadata: file={filename}, batch_id={}, provider={}, model={}, items={}",
        metadata.batch_id,
        metadata.provider,
        metadata.model,
        metadata.items.len()
    );

    Ok(())
}

/// Given an existing hash cache, metadata about a batch, and the hashes of the items this batch
/// added to the backend, return an updated cache. Existing entries owned by this batch (matching
/// provider/model with an older sequence number) have their sequence number bumped; `new_hashes`
/// are inserted with this batch's provider/model/sequence number.
///
/// # Arguments
///
/// * `cache` - The existing hash cache.
/// * `batch` - Details about the batch whose results are being processed.
/// * `new_hashes` - Hashes of the items this batch inserted into the backend.
///
/// # Returns
///
/// An updated hash cache.
fn update_hash_cache(
    cache: HashCache,
    batch: &BatchEmbeddingMetadata,
    new_hashes: impl IntoIterator<Item = u64>,
) -> HashCache {
    let item_hashes: HashSet<u64> = batch.items.iter().map(|i| i.hash).collect();

    // Partition cache items to separate those whose sequence ID needs to be updated
    let (mut overwriteable, rest): (HashMap<_, _>, HashMap<_, _>) =
        cache.into_iter().partition(|(k, v)| {
            item_hashes.contains(k)
                && v.provider_id == batch.provider
                && v.model == batch.model
                && v.seq_id < batch.seq_id
        });

    // For the matches, update the batch seq number
    for v in overwriteable.values_mut() {
        v.seq_id = batch.seq_id;
    }
    overwriteable.extend(rest);

    // Add the batch's new items to the set of cache entries to update
    for hash in new_hashes {
        overwriteable.insert(
            hash,
            CacheEntry {
                provider_id: batch.provider,
                model: batch.model.clone(),
                seq_id: batch.seq_id,
            },
        );
    }

    overwriteable
}

/// Find the stored rows that batch results should not replace.
///
/// Batches can be imported in any order, and `/process` may have updated a row while a batch was
/// pending, so the file on disk decides which text is current. A row is replaced only if the result
/// came from that file and the row did not. If the file can't be read, or the batch item has no file
/// hash, the row is kept; if it is outdated, the next `/process` updates it.
///
/// Rows that `/process` would parse again anyway (see [`ZoteroStore::existing_item_metadata`]) are
/// always replaced.
///
/// # Arguments
///
/// * `ctx` - The app's context object
/// * `results` - The batch items that were embedded, with their embeddings
///
/// # Returns
///
/// The library keys of all rows to keep, including those that are not in `results`.
///
/// # Errors
///
/// * `CLIError::LanceError` if the stored items cannot be read.
async fn find_rows_to_keep(
    ctx: &Context,
    results: &[(&BatchItem, Vec<f32>)],
) -> Result<HashSet<String>, CLIError> {
    if !ctx.store.exists().await {
        return Ok(HashSet::new());
    }

    let mut stored_hashes: HashMap<String, Option<String>> = ctx
        .store
        .existing_item_metadata()
        .await?
        .into_iter()
        .map(|metadata| (metadata.library_key, metadata.file_hash))
        .collect();

    let candidates: Vec<&BatchItem> = results
        .iter()
        .map(|(item, _)| *item)
        .filter(|item| {
            item.file_hash.is_some()
                && stored_hashes
                    .get(&item.library_key)
                    .is_some_and(|stored_hash| *stored_hash != item.file_hash)
        })
        .collect();
    let paths = candidates
        .iter()
        .map(|item| item.file_path.clone())
        .collect();
    let disk_hashes = hash_files(ctx.event_tx.as_ref(), paths).await;

    for (item, disk_hash) in candidates.into_iter().zip(disk_hashes) {
        if disk_hash == item.file_hash {
            stored_hashes.remove(&item.library_key);
        }
    }

    Ok(stored_hashes.into_keys().collect())
}

/// Given a `batch` that has nonzero successes, insert those items into the vector store and update the
/// hash cache. As necessary, this function updates the sequence IDs of elements in the hash cache
/// (since the newest one wins) and adds elements from the batch that are not already present in the
/// cache.
///
/// # Arguments
///
/// * `ctx` - The app's context object
/// * `batch` - Metadata about the batch embedding request
/// * `successes` - Result objects corresponding to the batch API's successful results
///
/// # Errors
///
/// * `CLIError::StateDirError` if the user's base directory could not be obtained. See
///   `directories::BaseDirError` for when this can occur.
/// * `CLIError::IOError` in the following cases:
///     * writing to the state directory failed. This is typically caused by permission issues.
///     * writing out the serialized data failed
/// * `CLIError::SerializationError` if JSON serialization failed.
/// * `CLIError::ChannelSendError` if the event receiver is closed.
/// * `CLIError::CommandError` if Zotero cannot be read or the library is empty.
#[allow(clippy::too_many_lines)]
async fn handle_successful_batch_results(
    ctx: &mut Context,
    batch: &BatchEmbeddingMetadata,
    successes: Vec<BatchEmbeddingResult>,
) -> Result<(), CLIError> {
    let ids_to_items = batch
        .items
        .iter()
        .map(|i| (i.library_key.as_str(), i)) // we use `library_key` as the id in the batch
        .collect::<HashMap<&str, &BatchItem>>();

    let success_count = successes.len();
    let mut items_to_embeddings: Vec<(&BatchItem, Vec<f32>)> = Vec::new();

    for res in successes {
        if let Some(item) = ids_to_items.get(res.id.as_str()) {
            items_to_embeddings.push((*item, res.embedding));
        } else {
            _ = ctx.emit(EngineEvent::Warning {
                message: format!(
                    "Item {} from batch response not in library. If you removed items from your library, this is fine.\n",
                    res.id
                ),
            }).await;
        }
    }

    let matched_count = items_to_embeddings.len();

    let current_keys = find_rows_to_keep(ctx, &items_to_embeddings).await?;

    let batch_dir = get_state_dir()?.join("batches");

    let mut buf = Vec::<u8>::new(); // allocate before obtaining lock
    let mut cache_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(batch_dir.join(".hash_cache"))?;

    cache_file.lock()?;
    cache_file.read_to_end(&mut buf)?;

    // First batch ever: the cache will be empty but the file exists
    let cache = if buf.is_empty() {
        HashCache::new()
    } else {
        serde_json::from_slice::<HashCache>(buf.as_ref())?
    };

    // Filter the items in `batch` using `items_to_embeddings`: if the cache doesn't contain it,
    // it's new so we keep it; otherwise, look for a mismatch
    let num_up_to_date = items_to_embeddings
        .iter()
        .filter(|(item, _)| current_keys.contains(&item.library_key))
        .count();
    let to_insert = items_to_embeddings
        .into_iter()
        .filter(|(item, _)| !current_keys.contains(&item.library_key))
        // Batches submitted by older versions can include PDFs with no text.
        .filter(|(item, _)| !item.text.trim().is_empty())
        .filter(|(item, _)| {
            cache.get(&item.hash).is_none_or(|entry| {
                entry.provider_id != batch.provider || entry.model != batch.model
            })
        })
        .collect::<Vec<_>>();

    let updated_cache = update_hash_cache(cache, batch, to_insert.iter().map(|(i, _)| i.hash));
    log::debug!(
        "Batch {} result filtering: returned_successes={success_count}, matched_items={matched_count}, duplicates={}, items_to_insert={}",
        batch.batch_id,
        matched_count - to_insert.len(),
        to_insert.len()
    );

    if to_insert.is_empty() {
        persist_hash_cache(&mut cache_file, &updated_cache)?;

        // The user likely doesn't really care about the WAL semantics.
        ctx.emit(EngineEvent::Text {
            message:
                "All items in the batch were duplicates, already up to date, or had no text; no action taken.\n"
                    .into(),
        })
        .await?;

        return Ok(());
    }

    ctx.emit(EngineEvent::StatusUpdate {
        message: format!(
            "{} items to insert, {num_up_to_date} items already up to date, {} items dropped as duplicates or for having no text.\n",
            to_insert.len(),
            batch.items.len() - num_up_to_date - to_insert.len()
        ),
    })
    .await?;

    // Build batch to insert into the LanceDB store
    let (batch_items, embeddings): (Vec<&BatchItem>, Vec<Vec<f32>>) = to_insert.into_iter().unzip();
    let items = to_zotero_items(&batch_items, ctx.path_options.library_path.as_deref())?;

    let embedding_config = ctx
        .config
        .get_embedding_config()
        .ok_or(CLIError::ConfigError("Embedding config not set up.".into()))?;

    ctx.store
        .upsert_batches(vec![library_to_arrow_with_embeddings(
            &items,
            embeddings,
            &embedding_config,
        )?])
        .await?;
    ctx.store.create_or_update_indices().await?;

    persist_hash_cache(&mut cache_file, &updated_cache)
}

/// Convert batch items to [`ZoteroItem`]s, reading the parent key, file hash, and attachment title
/// from Zotero for items whose batch file does not have them.
///
/// Zotero is read only if an item needs it. An item that is no longer in Zotero is its own parent.
///
/// # Arguments
///
/// * `items` - The batch items to convert.
/// * `library_path` - An optional override for the Zotero library directory.
///
/// # Returns
///
/// The converted items, in the same order as `items`.
///
/// # Errors
///
/// * `CLIError::CommandError` if an item needs Zotero and it cannot be read or has no items.
///   Inserting the item anyway would keep it from being grouped with the other PDFs of its paper.
fn to_zotero_items(
    items: &[&BatchItem],
    library_path: Option<&Path>,
) -> Result<Vec<ZoteroItem>, CLIError> {
    let mut library: HashMap<String, ZoteroItemMetadata> = HashMap::new();

    if items.iter().any(|item| item.parent_key.is_none()) {
        library = parse_library_metadata(library_path, None, None)
            .map_err(|e| {
                CLIError::CommandError(format!(
                    "Could not read Zotero, which is needed to import this batch. Nothing was imported, so you can run /batch check again. {e}"
                ))
            })?
            .into_iter()
            .map(|metadata| (metadata.library_key.clone(), metadata))
            .collect();

        // As in `migrate_to_v1`, an empty library more likely means that the library path is wrong.
        if library.is_empty() {
            return Err(CLIError::CommandError(
                "Found no items in Zotero, which is needed to import this batch. Nothing was imported, so you can run /batch check again.".into(),
            ));
        }
    }

    Ok(items
        .iter()
        .map(|&item| {
            let mut zotero_item = ZoteroItem::from(item);

            if item.parent_key.is_none()
                && let Some(current) = library.remove(&item.library_key)
            {
                zotero_item.metadata.parent_key = current.parent_key;
                zotero_item.metadata.file_hash = current.file_hash;
                zotero_item.metadata.attachment_title = current.attachment_title;
            }

            zotero_item
        })
        .collect())
}

/// Replace the contents of a locked hash-cache file and release the lock after writing.
///
/// # Arguments
///
/// * `file` - A hash-cache file whose exclusive lock is held by the caller.
/// * `cache` - The cache to persist after processing batch results.
///
/// # Returns
///
/// `Ok(())` once the cache is written and the file is unlocked.
///
/// # Errors
///
/// * Returns a [`CLIError`] if serialization, file writes, or unlocking fails.
fn persist_hash_cache(file: &mut fs::File, cache: &HashCache) -> Result<(), CLIError> {
    file.seek(io::SeekFrom::Start(0))?;
    file.set_len(0)?;
    file.write_all(serde_json::to_string_pretty(cache)?.as_bytes())?;
    file.unlock()?;
    Ok(())
}

/// Given a set of items, submit a batch request based on the configuration in `ctx`, and write the
/// batch metadata file in the state dir.
///
/// Items with no text are left out, since there is nothing to embed. If no items are left, nothing is
/// submitted or written.
///
/// # Arguments
///
/// * `ctx` - The app's context object
/// * `items` - The items to send as a batch request
///
/// # Errors
///
/// * `CLIError::StateDirError` if the user's base directory could not be obtained. See
///   `directories::BaseDirError` for when this can occur.
/// * `CLIError::IOError` in the following cases:
///     * writing to the state directory failed. This is typically caused by permission issues.
///     * writing out the serialized data failed
/// * `CLIError::ChannelSendError` if the event receiver is closed.
async fn retry_items(ctx: &mut Context, mut items: Vec<BatchItem>) -> Result<(), CLIError> {
    // Batches submitted by older versions can include PDFs with no text.
    items.retain(|item| !item.text.trim().is_empty());

    if items.is_empty() {
        ctx.emit(EngineEvent::StatusUpdate {
            message: "None of the items to submit have text, so no batch was created.\n".into(),
        })
        .await?;

        return Ok(());
    }

    let cfg = ctx.config.get_embedding_config();
    let Some(cfg) = cfg else {
        // `CommandError` variants don't exit the CLI
        return Err(CLIError::CommandError(
            concat!(
                "Could not get a config for batch embeddings. Ensure your config has an ",
                "embedding provider configured. See https://github.com/zotero-rag/zotero-rag#configuration ",
                "for configuration instructions."
            )
            .into(),
        ));
    };

    let registry = provider_registry();
    let embedder = match registry.create_batch_embedding(&cfg) {
        Err(e) => {
            return Err(CLIError::CommandError(e.to_string()));
        }
        Ok(embedder) => embedder,
    };

    let request = BatchEmbeddingRequest {
        model: cfg.model_name().into(),
        dims: cfg.dims(),
        inputs: items
            .iter()
            .map(|item| BatchEmbeddingInput {
                id: item.library_key.clone(),
                text: item.text.clone(),
            })
            .collect(),
    };

    log::debug!(
        "Submitting embedding batch: provider={}, model={}, dimensions={}, inputs={}",
        cfg.provider_id(),
        cfg.model_name(),
        cfg.dims(),
        items.len()
    );
    let submission = embedder.submit_batch(request).await?;
    log::debug!(
        "Embedding batch submitted: batch_id={}",
        submission.batch_id
    );
    let batch_id = submission.batch_id.clone();
    write_batch_metadata(
        cfg.provider_id(),
        cfg.model_name().into(),
        items,
        submission,
    )?;

    ctx.emit(EngineEvent::StatusUpdate {
        message: format!("Batch {batch_id} successfully created.\n"),
    })
    .await?;
    Ok(())
}

/// Interactively fetch batch results, and update the LanceDB store and the hash cache following the
/// protocol above.
///
/// # Arguments
///
/// * `ctx` - The app's context object
/// * `client` - The client to use to interact with the batch API
/// * `batch` - Metadata about the batch to fetch results for
///
/// # Errors
///
/// * `CLIError::StateDirError` if the user's base directory could not be obtained. See
///   `directories::BaseDirError` for when this can occur.
/// * `CLIError::IOError` in the following cases:
///     * writing to the state directory failed. This is typically caused by permission issues.
///     * writing out the serialized data failed
/// * `CLIError::SerializationError` if JSON serialization failed.
/// * `CLIError::ChannelSendError` if the event receiver is closed.
/// * `CLIError::ChannelRecvError` if the frontend drops a prompt without replying.
/// * `CLIError::CommandError` if Zotero cannot be read or the library is empty.
#[allow(clippy::too_many_lines)]
async fn prompt_and_fetch_batch_results(
    ctx: &mut Context,
    client: impl BatchAPIProvider,
    batch: &BatchEmbeddingMetadata,
) -> Result<(), CLIError> {
    let (tx, rx) = oneshot::channel();
    ctx.emit(EngineEvent::Confirm {
        message: "Fetch results now? ".into(),
        default: true,
        reply: tx,
    })
    .await?;

    if !rx.await? {
        return Ok(());
    }

    let batch_dir = get_state_dir()?.join("batches");

    let batch_id = batch.batch_id.as_str();
    let results = client.get_batch_results(batch_id).await?;
    log::debug!(
        "Fetched batch {batch_id}: expected_items={}, succeeded={}, failed={}",
        batch.items.len(),
        results.succeeded.len(),
        results.failed.len()
    );

    if results.succeeded.len() + results.failed.len() != batch.items.len() {
        return Err(CLIError::CommandError("Length mismatch between batch results and saved batch. The file may have been corrupted.".into()));
    }

    if batch.items.is_empty() {
        return Err(CLIError::CommandError(
            "Cannot fetch the results of an empty batch. This may be due to a corrupted file."
                .into(),
        ));
    }

    match (results.succeeded.is_empty(), results.failed.is_empty()) {
        (true, true) => {
            // The checks above early-return with an error
            unreachable!("Both succeeded and failed batches cannot be empty.");
        }
        (true, false) => {
            // complete failure
            ctx.emit_multiple(
                iter::once(EngineEvent::Error {
                    message: format!("All {} batch items failed.\n", results.failed.len()),
                })
                .chain(results.failed.iter().take(3).map(|err| {
                    EngineEvent::Error {
                        message: format!("  {} - {}\n", err.id, err.error),
                    }
                })),
            )
            .await?;

            let (tx, rx) = oneshot::channel();
            ctx.emit(EngineEvent::Confirm {
                message: "Retry the entire batch? ".into(),
                default: true,
                reply: tx,
            })
            .await?;

            if rx.await? {
                retry_items(ctx, batch.items.clone()).await?;
                fs::remove_file(batch_dir.join(format!("batch_{}.log", batch.seq_id)))?;
            }
        }
        (false, true) => {
            // complete success
            handle_successful_batch_results(ctx, batch, results.succeeded).await?;

            fs::remove_file(batch_dir.join(format!("batch_{}.log", batch.seq_id)))?;
        }
        (false, false) => {
            // partial success
            // Show a few of the failures so the user can make an informed choice below.
            ctx.emit_multiple(
                [
                    EngineEvent::StatusUpdate {
                        message: format!(
                            "{} of {} items succeeded.\n",
                            results.succeeded.len(),
                            results.succeeded.len() + results.failed.len()
                        ),
                    },
                    EngineEvent::Error {
                        message: "Below are a few of the errors sent by the API:\n".into(),
                    },
                ]
                .into_iter()
                .chain(results.failed.iter().take(3).map(|err| EngineEvent::Error {
                    message: format!("  {} - {}\n", err.id, err.error),
                })),
            )
            .await?;

            let log_file = batch_dir.join(format!("batch_{}.log", batch.seq_id));

            let (tx, rx) = oneshot::channel();
            ctx.emit(EngineEvent::Choose {
                message: "What do you want to do?".into(),
                options: vec![
                    "Import the successful items and retry the remaining (default)".into(),
                    "Import the successful items and drop the remaining ones without retrying"
                        .into(),
                    "Drop all results and retry the entire batch".into(),
                    "Decide later, do nothing right now".into(),
                ],
                reply: tx,
                default: 0,
            })
            .await?;

            match rx.await? {
                0 => {
                    handle_successful_batch_results(ctx, batch, results.succeeded).await?;

                    let failed_ids: HashSet<&str> =
                        results.failed.iter().map(|err| err.id.as_str()).collect();
                    let failed_items: Vec<BatchItem> = batch
                        .items
                        .iter()
                        .filter(|i| failed_ids.contains(i.library_key.as_str()))
                        .cloned()
                        .collect();

                    debug_assert_eq!(failed_items.len(), results.failed.len());
                    retry_items(ctx, failed_items).await?;

                    fs::remove_file(log_file)?;
                }
                1 => {
                    handle_successful_batch_results(ctx, batch, results.succeeded).await?;
                    fs::remove_file(log_file)?;
                }
                2 => {
                    retry_items(ctx, batch.items.clone()).await?;
                    fs::remove_file(log_file)?;
                }
                3 => {}
                _ => {
                    ctx.emit(EngineEvent::Error {
                        message: "Invalid selection.\n".into(),
                    })
                    .await?;
                }
            }
        }
    }

    Ok(())
}

/// Read the files in the batches directory and get a list of pending batches. "Pending" in this
/// context means "not checked", and independent of whether the batch is currently being processed
/// by the provider.
fn get_pending_batches() -> Result<Vec<BatchEmbeddingMetadata>, CLIError> {
    let batch_dir = get_state_dir()?.join("batches");
    if !batch_dir.exists() {
        return Ok(Vec::new());
    }

    let mut files = fs::read_dir(&batch_dir)?
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|f| {
            f.starts_with("batch_")
                && Path::new(f)
                    .extension()
                    .is_some_and(|ext| ext.eq_ignore_ascii_case("log"))
        })
        .filter_map(|f| {
            f.strip_prefix("batch_")?
                .strip_suffix(".log")?
                .parse::<usize>()
                .ok()
        })
        .collect::<Vec<_>>();
    files.sort_unstable();
    files.reverse();

    Ok(files
        .into_iter()
        .filter_map(|id| {
            let path = batch_dir.join(format!("batch_{id}.log"));
            let contents = fs::read_to_string(&path)
                .inspect_err(|error| {
                    log::debug!(
                        "Skipping unreadable batch metadata {}: {error}",
                        path.display()
                    );
                })
                .ok()?;
            serde_json::from_str::<BatchEmbeddingMetadata>(&contents)
                .inspect_err(|error| {
                    log::debug!(
                        "Skipping invalid batch metadata {}: {error}",
                        path.display()
                    );
                })
                .ok()
        })
        .collect())
}

async fn handle_batch_check_status_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    let config = &ctx
        .config
        .get_embedding_config()
        .ok_or(CLIError::CommandError(
        concat!(
            "Embedding config not set up. Verify that ~/.config/zqa/config.toml exists ",
            "and is set up correctly. See https://github.com/zotero-rag/zotero-rag#configuration ",
            "for configuration instructions."
        )
        .into(),
    ))?;

    // Get a list of batches
    let batch_dir = get_state_dir()?.join("batches");
    if !batch_dir.exists() {
        ctx.emit(EngineEvent::Warning {
            message: "No batches have been submitted. Try `/batch create` to submit one.\n".into(),
        })
        .await?;
        return Ok(());
    }

    let pending_batches = get_pending_batches()?;

    let selected_batch = match pending_batches.len() {
        0 => {
            ctx.emit(EngineEvent::Warning {
                message:
                    "No valid batches were found. Your state directory may have been corrupted.\n"
                        .into(),
            })
            .await?;
            return Ok(());
        }
        1 => pending_batches.first().unwrap(),
        _ => {
            let choices = pending_batches
                .iter()
                .map(|batch| format!("[seq {}] {batch}", batch.seq_id))
                .collect::<Vec<_>>();
            let (tx, rx) = oneshot::channel();

            ctx.emit(EngineEvent::Choose {
                message:
                    "You have multiple submitted batches. Please choose one from the below options:"
                        .into(),
                options: choices,
                reply: tx,
                default: 0,
            })
            .await?;

            let Some(batch) = pending_batches.get(rx.await?) else {
                ctx.emit(EngineEvent::Error {
                    message: "Invalid selection.\n".into(),
                })
                .await?;
                return Ok(());
            };

            batch
        }
    };

    let registry = provider_registry();
    let embedder = match registry.create_batch_embedding(config) {
        Err(e) => {
            return Err(CLIError::CommandError(e.to_string()));
        }
        Ok(embedder) => embedder,
    };

    let status = embedder.get_batch_status(&selected_batch.batch_id).await?;
    log::debug!(
        "Embedding batch {}: status={status:?}",
        selected_batch.batch_id
    );
    ctx.emit(EngineEvent::StatusUpdate {
        message: format!("Current status: {}\n", status.as_str()),
    })
    .await?;

    if status == BatchJobState::Completed {
        prompt_and_fetch_batch_results(ctx, embedder, selected_batch).await?;
    }

    Ok(())
}

#[allow(clippy::too_many_lines)]
async fn handle_batch_create_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    let embedding_config = ctx
        .config
        .get_embedding_config()
        .ok_or(CLIError::ConfigError(
            "In `handle_batch_create_cmd`, embedding config not set.".into(),
        ))?;

    let embedding_provider = embedding_config.provider_id();
    let embedding_model = embedding_config.model_name();

    let pending_batches = get_pending_batches()?;
    let pending_items: HashSet<(u64, ProviderId, &str)> = pending_batches
        .iter()
        .flat_map(|b| {
            b.items
                .iter()
                .map(move |i| (i.hash, b.provider, b.model.as_str()))
        })
        .collect();

    // Check for discrepancies in the provider ID. Technically, the model string being different
    // *may* be okay, and we deliberately leave this to the user's risk. For example, the Voyage 4
    // series models can retrieve from embeddings generated by others in the same family, and a user
    // might want to, for example, use the API to compute embeddings and use voyage-4-nano
    // locally-hosted for querying; we should not block this.
    //
    // We can prove by induction that absent external interference to the batch files, checking the
    // first item as below suffices.
    //
    // NOTE: In theory, we could have a corrupted file where the different items don't have the same
    // provider or model. I'm not sure this is worth implementing yet.
    if let Some(first_batch) = pending_batches.first() {
        let old_batch_provider = first_batch.provider;
        if old_batch_provider != embedding_provider {
            ctx.emit(EngineEvent::Error {
                message: format!(
                    concat!(
                        "A previous batch used {} for embedding, but the current configuration uses {}, which is incompatible.",
                        " Consider using `/batch cancel` to cancel an older batch if it had the wrong provider, ",
                        "or update your config and restart the program.\n"
                    ),
                    old_batch_provider, embedding_provider
                ),
            }).await?;

            // We don't need the caller to show an error
            return Ok(());
        }
    }

    let lib_items = match parse_library(
        ctx.event_tx.as_ref(),
        &ctx.store,
        ctx.path_options.library_path.as_deref(),
        None,
        None,
    )
    .await
    {
        Ok(items) => items,
        Err(parse_err) => {
            return Err(CLIError::CommandError(format!(
                "Could not parse library metadata: {parse_err}",
            )));
        }
    };
    let lib_items: Vec<BatchItem> = lib_items.into_iter().map(Into::into).collect();
    if lib_items.is_empty() {
        ctx.emit(EngineEvent::Text {
            message: "No new items in Zotero library. Nothing to do.\n".into(),
        })
        .await?;
        return Ok(());
    }

    let (mut overlap, mut new_items): (Vec<BatchItem>, Vec<BatchItem>) =
        lib_items.into_iter().partition(|item| {
            pending_items.contains(&(item.hash, embedding_provider, embedding_model))
        });

    log::debug!(
        "Batch submission filtering: pending_overlap={}, new_items={}",
        overlap.len(),
        new_items.len()
    );
    match (overlap.is_empty(), new_items.is_empty()) {
        (true, true) => unreachable!("lib_items is nonempty, so both subsets cannot be empty"),
        (true, false) => {
            // Creating a new batch is equivalent to "retrying" with all items
            retry_items(ctx, new_items).await
        }
        (false, true) => {
            // This batch is a proper subset of the union of pending batches
            ctx.emit(EngineEvent::Text {
                message: "All items are already pending in other batches; nothing new to submit.\n"
                    .into(),
            })
            .await?;
            Ok(())
        }
        (false, false) => {
            let (tx, rx) = oneshot::channel();
            ctx.emit(EngineEvent::Choose {
                message: "Some new items from Zotero are currently pending in other batches. What do you want to do?".into(),
                options: vec![
                    "Create a new batch with only the non-overlapping items (default)".into(),
                    "Process all items anyway".into()
                ],
                reply: tx,
                default: 0
            }).await?;

            match rx.await? {
                0 => retry_items(ctx, new_items).await,
                1 => {
                    // It is possible to end up in this branch when there are pending batches, some
                    // of which are proper subsets of the batch we are submitting. In this case, we
                    // should let the user know and ask before deleting those.
                    let new_keys: HashSet<(u64, ProviderId, &str)> = overlap
                        .iter()
                        .chain(new_items.iter())
                        .map(|i| (i.hash, embedding_provider, embedding_model))
                        .collect();
                    let subsumed = pending_batches
                        .iter()
                        .filter(|b| {
                            let batch_keys: HashSet<(u64, ProviderId, &str)> = b
                                .items
                                .iter()
                                .map(|bi| (bi.hash, b.provider, b.model.as_str()))
                                .collect();

                            // Second condition ensures proper subset
                            batch_keys.is_subset(&new_keys) && batch_keys.len() != new_keys.len()
                        })
                        .collect::<Vec<_>>();

                    // Always submit the new batch
                    overlap.append(&mut new_items);
                    retry_items(ctx, overlap).await?;

                    if !subsumed.is_empty() {
                        let (tx, rx) = oneshot::channel();
                        ctx.emit(EngineEvent::Choose {
                            message: format!(
                                "{} pending batch{} {} proper subset{} of this batch, and can be deleted. What do you want to do?",
                                subsumed.len(),
                                if subsumed.len() > 1 { "es" } else { "" },
                                if subsumed.len() > 1 { "are" } else { "is a" },
                                if subsumed.len() > 1 { "s" } else { "" }
                            ),
                            options: vec![
                                "Cancel batches that are subsets".into(),
                                "Do not cancel subset batches.".into(),
                            ],
                            reply: tx,
                            default: 0
                        })
                        .await?;

                        if rx.await? == 0 {
                            for batch in subsumed {
                                handle_batch_cancel_cmd(batch.seq_id, ctx).await?;
                            }
                        }
                    }

                    Ok(())
                }
                _ => {
                    ctx.emit(EngineEvent::Error {
                        message: "Invalid selection.\n".into(),
                    })
                    .await?;
                    Ok(())
                }
            }
        }
    }
}

async fn handle_batch_cancel_cmd(batch_id: usize, ctx: &mut Context) -> Result<(), CLIError> {
    let batch_dir = get_state_dir()?.join("batches");
    if !batch_dir.exists() {
        ctx.emit(EngineEvent::Error {
            message: "Cannot cancel batch because the batches directory does not exist.\n".into(),
        })
        .await?;
        return Ok(());
    }

    let batch_file = batch_dir.join(format!("batch_{batch_id}.log"));
    if !batch_file.exists() {
        ctx.emit(EngineEvent::Error {
            message: format!(
                "Cannot cancel batch {batch_id} because its batch file does not exist.\n"
            ),
        })
        .await?;
        return Ok(());
    }

    // The provider knows the batch by its own ID (stored in the file), not our sequence number.
    let metadata: BatchEmbeddingMetadata = serde_json::from_str(&fs::read_to_string(&batch_file)?)
        .map_err(|e| CLIError::CommandError(format!("Corrupted batch file: {e}")))?;

    let embedding_config = ctx
        .config
        .get_embedding_provider_config(metadata.provider)
        .ok_or(CLIError::ConfigError(
            "In `handle_batch_cancel_cmd`, embedding config not set.".into(),
        ))?;
    let registry = provider_registry();

    let Ok(embedder) = registry.create_batch_embedding(&embedding_config) else {
        return Err(CLIError::CommandError(
            "Failed to create batch embedding client.".into(),
        ));
    };

    embedder.cancel_batch(&metadata.batch_id).await?;

    // NOTE: Technically prone to a TOCTOU bug, but quite a few stars have to (poorly) align, so we
    // won't worry about it
    Ok(fs::remove_file(batch_file)?)
}

/// Handle the `/batch` commands.
pub(crate) async fn handle_batch_cmd(
    subcmd: BatchCommand,
    ctx: &mut Context,
) -> Result<(), CLIError> {
    match subcmd {
        BatchCommand::Cancel(id) => handle_batch_cancel_cmd(id, ctx).await,
        BatchCommand::CheckStatus => handle_batch_check_status_cmd(ctx).await,
        BatchCommand::Create => handle_batch_create_cmd(ctx).await,
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::future::{Future, ready};
    use std::path::Path;

    use chrono::{Duration, Utc};
    use serial_test::serial;
    use tempfile::tempdir;
    use zqa_macros::{test_contains, test_eq, test_ok};
    use zqa_rag::capabilities::{BatchAPIProvider, BatchJobState};
    use zqa_rag::embedding::common::{
        BatchEmbeddingError, BatchEmbeddingRequest, BatchEmbeddingResult, BatchEmbeddingResults,
        BatchSubmission,
    };
    use zqa_rag::llm::errors::LLMError;
    use zqa_rag::providers::ProviderId;

    use super::{
        BatchEmbeddingMetadata, BatchItem, CacheEntry, HashCache, get_pending_batches, get_seq_id,
        handle_batch_cancel_cmd, handle_batch_check_status_cmd, handle_batch_create_cmd,
        handle_successful_batch_results, prompt_and_fetch_batch_results, to_zotero_items,
        update_hash_cache, write_batch_metadata,
    };
    use crate::common::test_support::{
        TestPaths, capture_events, create_test_context, make_zotero_item, respond_to_events,
    };
    use crate::io::EngineEvent;
    use crate::store::common::ZoteroStore;
    use crate::utils::library::{ZoteroItem, ZoteroItemMetadata, parse_library_metadata};

    /// A [`CacheEntry`] for a VoyageAI batch with the given model and sequence number.
    fn entry(model: &str, seq: usize) -> CacheEntry {
        CacheEntry {
            provider_id: ProviderId::VoyageAI,
            model: model.into(),
            seq_id: seq,
        }
    }

    #[test]
    fn update_hash_cache_inserts_new_items() {
        // `make_metadata_at` gives items with hashes 0..count and model "voyage-3".
        let mut batch = make_metadata_at(Utc::now(), 2);
        batch.seq_id = 5;

        let updated =
            update_hash_cache(HashCache::new(), &batch, batch.items.iter().map(|i| i.hash));

        for item in &batch.items {
            let e = updated.get(&item.hash).expect("new item should be cached");
            test_eq!(e.seq_id, 5);
            test_eq!(e.provider_id, ProviderId::VoyageAI);
            test_eq!(e.model, "voyage-3");
        }
    }

    #[test]
    fn update_hash_cache_bumps_seq_for_duplicate() {
        let mut batch = make_metadata_at(Utc::now(), 1);
        batch.seq_id = 5;
        let h = batch.items[0].hash;

        let mut cache = HashCache::new();
        cache.insert(h, entry("voyage-3", 2)); // older, same provider/model

        // Nothing to insert (it's a duplicate), but the seq must advance to the newer batch so
        // a later overlapping batch is correctly judged older.
        let updated = update_hash_cache(cache, &batch, std::iter::empty());

        test_eq!(updated.get(&h).unwrap().seq_id, 5);
    }

    #[test]
    fn update_hash_cache_does_not_lower_seq() {
        let mut batch = make_metadata_at(Utc::now(), 1);
        batch.seq_id = 5;
        let h = batch.items[0].hash;

        let mut cache = HashCache::new();
        cache.insert(h, entry("voyage-3", 9)); // newer than this batch

        let updated = update_hash_cache(cache, &batch, std::iter::empty());

        // A newer batch already owns this hash; an older one must not claw it back.
        test_eq!(updated.get(&h).unwrap().seq_id, 9);
    }

    #[test]
    fn update_hash_cache_overwrites_on_model_change() {
        let mut batch = make_metadata_at(Utc::now(), 1);
        batch.seq_id = 5;
        let h = batch.items[0].hash;

        let mut cache = HashCache::new();
        cache.insert(h, entry("old-model", 9)); // model mismatch

        // On a model change the item is re-embedded (so its hash is in `new_hashes`); the new
        // batch wins regardless of the old, higher seq.
        let updated = update_hash_cache(cache, &batch, [h]);

        let e = updated.get(&h).unwrap();
        test_eq!(e.model, "voyage-3");
        test_eq!(e.seq_id, 5);
    }

    #[test]
    fn update_hash_cache_leaves_unrelated_entries() {
        let mut batch = make_metadata_at(Utc::now(), 1);
        batch.seq_id = 5;

        // Hashes for this batch are 0..1, so this entry belongs to some other batch.
        let unrelated_hash = 999_999_u64;
        let mut cache = HashCache::new();
        cache.insert(unrelated_hash, entry("voyage-3", 2));

        let updated = update_hash_cache(cache, &batch, std::iter::empty());

        let e = updated.get(&unrelated_hash).unwrap();
        test_eq!(e.seq_id, 2); // untouched
        test_eq!(e.model, "voyage-3");
    }

    /// A stand-in [`BatchAPIProvider`] that returns canned results, so the fetch and branch logic
    /// in [`prompt_and_fetch_batch_results`] can be exercised without a real provider or network.
    /// Injecting this is exactly what the `BatchAPIProvider`-trait refactor enabled.
    struct MockBatchProvider {
        results: BatchEmbeddingResults,
    }

    impl BatchAPIProvider for MockBatchProvider {
        fn submit_batch(
            &self,
            _request: BatchEmbeddingRequest,
        ) -> impl Future<Output = Result<BatchSubmission, LLMError>> {
            ready(Ok(make_submission("mock-batch")))
        }

        fn get_batch_status(
            &self,
            _batch_id: &str,
        ) -> impl Future<Output = Result<BatchJobState, LLMError>> {
            ready(Ok(BatchJobState::Completed))
        }

        fn get_batch_results(
            &self,
            _batch_id: &str,
        ) -> impl Future<Output = Result<BatchEmbeddingResults, LLMError>> {
            ready(Ok(self.results.clone()))
        }

        fn cancel_batch(&self, _batch_id: &str) -> impl Future<Output = Result<(), LLMError>> {
            ready(Ok(()))
        }
    }

    /// Build a [`BatchEmbeddingResults`] from the ids that should land in each bucket. Embeddings
    /// are zero vectors — the branch logic under test never inspects their contents.
    fn make_results(succeeded_ids: &[&str], failed_ids: &[&str]) -> BatchEmbeddingResults {
        BatchEmbeddingResults {
            succeeded: succeeded_ids
                .iter()
                .map(|id| BatchEmbeddingResult {
                    id: (*id).into(),
                    embedding: vec![0.0_f32; 8],
                })
                .collect(),
            failed: failed_ids
                .iter()
                .map(|id| BatchEmbeddingError {
                    id: (*id).into(),
                    error: "mock failure".into(),
                })
                .collect(),
        }
    }

    fn make_submission(batch_id: &str) -> BatchSubmission {
        BatchSubmission {
            batch_id: batch_id.into(),
            file_id: "file-id".into(),
        }
    }

    #[test]
    fn get_seq_id_returns_one_when_batch_dir_absent() {
        let tmp = tempdir().unwrap();
        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 1);
        });
    }

    #[test]
    fn get_seq_id_returns_one_for_empty_dir() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 1);
        });
    }

    #[test]
    fn get_seq_id_returns_next_after_existing_files() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::write(batch_dir.join("batch_1.log"), "").unwrap();
        fs::write(batch_dir.join("batch_2.log"), "").unwrap();
        fs::write(batch_dir.join("batch_3.log"), "").unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 4);
        });
    }

    #[test]
    fn get_seq_id_ignores_non_batch_files() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::write(batch_dir.join("other_file"), "").unwrap();
        fs::write(batch_dir.join("cache.bin"), "").unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 1);
        });
    }

    #[test]
    fn get_seq_id_ignores_non_numeric_batch_suffixes() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::write(batch_dir.join("batch_1.log"), "").unwrap();
        // "batch_abc.log" has a non-numeric suffix and should be silently skipped
        fs::write(batch_dir.join("batch_abc.log"), "").unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 2);
        });
    }

    #[test]
    fn write_batch_metadata_creates_batches_dir() {
        let tmp = tempdir().unwrap();
        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            write_batch_metadata(
                ProviderId::VoyageAI,
                "voyage-3".into(),
                vec![],
                make_submission("batch-abc"),
            )
            .unwrap();

            assert!(tmp.path().join("batches").exists());
        });
    }

    #[test]
    fn write_batch_metadata_stores_correct_fields() {
        let tmp = tempdir().unwrap();
        let items = vec![
            BatchItem {
                file_path: std::path::PathBuf::from("/tmp/a.pdf"),
                library_key: "KEY-A".into(),
                title: "Title A".into(),
                text: "text a".into(),
                hash: 1,
                parent_key: Some("KEY-A".into()),
                file_hash: None,
                attachment_title: None,
            },
            BatchItem {
                file_path: std::path::PathBuf::from("/tmp/b.pdf"),
                library_key: "KEY-B".into(),
                title: "Title B".into(),
                text: "text b".into(),
                hash: 2,
                parent_key: Some("KEY-B".into()),
                file_hash: None,
                attachment_title: None,
            },
        ];

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            write_batch_metadata(
                ProviderId::VoyageAI,
                "voyage-3".into(),
                items,
                make_submission("my-batch-id"),
            )
            .unwrap();

            let batch_dir = tmp.path().join("batches");
            let files: Vec<_> = fs::read_dir(&batch_dir)
                .unwrap()
                .filter_map(std::result::Result::ok)
                .collect();
            test_eq!(files.len(), 1);

            let content = fs::read_to_string(files[0].path()).unwrap();
            let meta: BatchEmbeddingMetadata = serde_json::from_str(&content).unwrap();

            test_eq!(meta.batch_id, "my-batch-id");
            test_eq!(meta.provider, ProviderId::VoyageAI);
            test_eq!(meta.model, "voyage-3");
            test_eq!(meta.items.len(), 2);
            test_eq!(meta.items[0].library_key, "KEY-A");
            test_eq!(meta.items[0].hash, 1);
            test_eq!(meta.items[1].library_key, "KEY-B");
            test_eq!(meta.items[1].hash, 2);
        });
    }

    #[test]
    fn write_batch_metadata_increments_sequence_number() {
        let tmp = tempdir().unwrap();
        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            write_batch_metadata(
                ProviderId::VoyageAI,
                "voyage-3".into(),
                vec![],
                make_submission("batch-1"),
            )
            .unwrap();

            write_batch_metadata(
                ProviderId::VoyageAI,
                "voyage-3".into(),
                vec![],
                make_submission("batch-2"),
            )
            .unwrap();

            let batch_dir = tmp.path().join("batches");
            assert!(batch_dir.join("batch_1.log").exists());
            assert!(batch_dir.join("batch_2.log").exists());
        });
    }

    #[tokio::test]
    #[serial]
    async fn check_status_errors_when_embedding_config_missing() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);
                // Strip the (only) embedding provider config so `get_embedding_config` returns
                // `None`, which should short-circuit before any provider/network interaction.
                ctx.config.voyageai = None;

                let result = handle_batch_check_status_cmd(&mut ctx).await;
                assert!(matches!(
                    result,
                    Err(crate::cli::errors::CLIError::CommandError(_))
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn check_status_reports_when_no_batch_dir() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                let (result, events) = capture_events(&mut ctx, handle_batch_check_status_cmd).await;
                assert!(result.is_ok());
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Warning { message } if message.contains("No batches have been submitted")
                )));
            },
        )
        .await;
    }

    #[test]
    fn from_zotero_item_maps_all_fields() {
        let zi = ZoteroItem {
            metadata: ZoteroItemMetadata {
                library_key: "KEY-1".into(),
                title: "Some Title".into(),
                file_path: std::path::PathBuf::from("/tmp/x.pdf"),
                authors: Some(vec!["Author A".into()]),
                parent_key: "PARENT-1".into(),
                file_hash: Some("hash-1".into()),
                attachment_title: Some("Full Text PDF".into()),
            },
            text: "body text".into(),
        };

        let bi: BatchItem = zi.into();
        test_eq!(bi.library_key, "KEY-1");
        test_eq!(bi.title, "Some Title");
        test_eq!(bi.file_path, std::path::PathBuf::from("/tmp/x.pdf"));
        test_eq!(bi.text, "body text");
        test_eq!(bi.parent_key.as_deref(), Some("PARENT-1"));
        test_eq!(bi.file_hash.as_deref(), Some("hash-1"));
        test_eq!(bi.attachment_title.as_deref(), Some("Full Text PDF"));
    }

    #[test]
    fn from_zotero_item_hash_is_deterministic() {
        let a: BatchItem = make_zotero_item("K", "K", "identical text").into();
        let b: BatchItem = make_zotero_item("K", "K", "identical text").into();
        test_eq!(a.hash, b.hash);
    }

    #[test]
    fn from_zotero_item_hash_distinguishes_text() {
        let a: BatchItem = make_zotero_item("K", "K", "one").into();
        let b: BatchItem = make_zotero_item("K", "K", "two").into();
        assert_ne!(a.hash, b.hash);
    }

    #[test]
    fn to_zotero_items_fills_missing_fields_from_zotero() {
        let paths = TestPaths::new();
        let library = paths.path_options.library_path.as_deref();
        let missing = Some(Path::new("/nonexistent"));
        let known = parse_library_metadata(library, None, None)
            .unwrap()
            .remove(0);

        let item = |key: &str, parent_key: Option<&str>| BatchItem {
            parent_key: parent_key.map(Into::into),
            ..make_zotero_item(key, key, "text").into()
        };
        let old = item(&known.library_key, None);
        let removed = item("REMOVED", None);
        let new = item("NEW", Some("PARENT"));

        let items = to_zotero_items(&[&old, &removed, &new], library).unwrap();
        test_eq!(items[0].metadata.parent_key, known.parent_key);
        test_eq!(items[0].metadata.file_hash, known.file_hash);
        test_eq!(items[0].metadata.attachment_title, known.attachment_title);
        test_eq!(items[1].metadata.parent_key, "REMOVED");
        test_eq!(items[2].metadata.parent_key, "PARENT");

        // Only items without a parent key need Zotero.
        assert!(to_zotero_items(&[&new], missing).is_ok());
        assert!(to_zotero_items(&[&old], missing).is_err());
    }

    fn make_metadata_at(when: chrono::DateTime<Utc>, items_count: usize) -> BatchEmbeddingMetadata {
        let items = (0..items_count)
            .map(|i| BatchItem {
                file_path: std::path::PathBuf::from(format!("/tmp/{i}.pdf")),
                library_key: format!("K{i}"),
                title: format!("T{i}"),
                text: format!("text {i}"),
                hash: i as u64,
                parent_key: Some(format!("K{i}")),
                file_hash: None,
                attachment_title: None,
            })
            .collect();
        BatchEmbeddingMetadata {
            seq_id: 1,
            batch_id: "bid".into(),
            file_id: "fid".into(),
            provider: ProviderId::VoyageAI,
            model: "voyage-3".into(),
            created_at: when,
            items,
        }
    }

    #[test]
    fn display_includes_provider_model_and_count() {
        let meta = make_metadata_at(Utc::now() - Duration::seconds(30), 3);
        let s = format!("{meta}");

        test_contains!(s, "voyageai");
        test_contains!(s, "voyage-3");
        test_contains!(s, "3 items");
    }

    #[test]
    fn display_handles_future_created_at() {
        // A negative duration can't be converted to `std::time::Duration`, so the formatter
        // falls back to the "Unknown" branch.
        let meta = make_metadata_at(Utc::now() + Duration::days(365), 0);
        let s = format!("{meta}");
        assert!(s.contains("Unknown"), "expected unknown-time fallback: {s}");
    }

    #[test]
    fn get_seq_id_handles_gaps_in_sequence() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        // Gaps from deleted batches: next seq should be (max + 1), not (count + 1).
        fs::write(batch_dir.join("batch_1.log"), "").unwrap();
        fs::write(batch_dir.join("batch_3.log"), "").unwrap();
        fs::write(batch_dir.join("batch_7.log"), "").unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_seq_id().unwrap(), 8);
        });
    }

    #[test]
    fn metadata_round_trips() {
        let meta = make_metadata_at(Utc::now() - Duration::seconds(10), 4);

        let json = serde_json::to_string_pretty(&meta).unwrap();
        let round_tripped: BatchEmbeddingMetadata = serde_json::from_str(&json).unwrap();

        test_eq!(round_tripped.items.len(), 4);
        test_eq!(round_tripped.batch_id, "bid");
        test_eq!(round_tripped.provider, ProviderId::VoyageAI);
        test_eq!(round_tripped.model, "voyage-3");
        test_eq!(round_tripped.seq_id, 1);
    }

    /// Serialize a batch with the given sequence number to `batch_<seq>.log` under `dir`.
    fn write_batch_file(dir: &std::path::Path, seq: usize) {
        let mut meta = make_metadata_at(Utc::now(), 1);
        meta.seq_id = seq;
        meta.batch_id = format!("batch-{seq}");
        fs::write(
            dir.join(format!("batch_{seq}.log")),
            serde_json::to_string(&meta).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn get_pending_batches_empty_when_dir_absent() {
        let tmp = tempdir().unwrap();
        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            test_eq!(get_pending_batches().unwrap().len(), 0);
        });
    }

    #[test]
    fn get_pending_batches_parses_sorted_descending_and_skips_invalid() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        write_batch_file(&batch_dir, 1);
        write_batch_file(&batch_dir, 2);
        // A correctly-named file with unparseable contents is silently skipped.
        fs::write(batch_dir.join("batch_3.log"), "not json").unwrap();

        temp_env::with_var("ZQA_STATE_DIR", Some(tmp.path()), || {
            let batches = get_pending_batches().unwrap();
            test_eq!(batches.len(), 2);
            // Newest sequence number first.
            test_eq!(batches[0].seq_id, 2);
            test_eq!(batches[1].seq_id, 1);
        });
    }

    #[tokio::test]
    #[serial]
    async fn cancel_reports_when_no_batch_dir() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);
                let (result, events) = capture_events(&mut ctx, async |ctx| {
                    handle_batch_cancel_cmd(1, ctx).await
                })
                .await;
                assert!(result.is_ok());
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Error { message } if message.contains("batches directory does not exist")
                )));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn cancel_reports_when_batch_file_absent() {
        let tmp = tempdir().unwrap();
        fs::create_dir_all(tmp.path().join("batches")).unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);
                let (result, events) =
                    capture_events(&mut ctx, async |ctx| handle_batch_cancel_cmd(7, ctx).await)
                        .await;
                assert!(result.is_ok());
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Error { message } if message.contains("batch file does not exist")
                )));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn cancel_errors_on_corrupt_batch_file() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        // Present but unparseable: cancel must fail with a CommandError before any provider call.
        fs::write(batch_dir.join("batch_1.log"), "not valid json").unwrap();

        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);
                let result = handle_batch_cancel_cmd(1, &mut ctx).await;
                assert!(matches!(
                    result,
                    Err(crate::cli::errors::CLIError::CommandError(_))
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn create_warns_on_provider_mismatch_and_returns_ok() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        // A pending batch from a *different* provider than the test context's (VoyageAI) config.
        // The provider-mismatch guard must warn and bail before touching the library or backend.
        let mut meta = make_metadata_at(Utc::now(), 1);
        meta.provider = ProviderId::OpenAI;
        fs::write(
            batch_dir.join("batch_1.log"),
            serde_json::to_string(&meta).unwrap(),
        )
        .unwrap();

        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);
                let (result, events) = capture_events(&mut ctx, handle_batch_create_cmd).await;
                assert!(result.is_ok());
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Error { message } if message.contains("incompatible")
                )));
                // The mismatching batch must be left untouched.
                assert!(batch_dir.join("batch_1.log").exists());
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn fetch_results_declined_returns_early() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                let batch = make_metadata_at(Utc::now() - Duration::seconds(5), 2);
                // The provider would return a mismatched (empty) payload, but declining must
                // short-circuit before it is ever consulted.
                let mock = MockBatchProvider {
                    results: make_results(&[], &[]),
                };

                let mut answers = [false].into_iter();
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| prompt_and_fetch_batch_results(ctx, mock, &batch).await,
                    |event| match event {
                        EngineEvent::Confirm {
                            message,
                            default,
                            reply,
                        } => {
                            test_eq!(message, "Fetch results now? ");
                            assert!(default);
                            reply
                                .send(answers.next().expect("unexpected confirmation"))
                                .unwrap();
                        }
                        event => panic!("unexpected event: {event:?}"),
                    },
                )
                .await;
                assert!(result.is_ok());
                test_eq!(answers.next(), None);
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn fetch_results_errors_on_length_mismatch() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                // The batch has 3 items, but the provider returns results for only 2. The
                // length-mismatch guard must reject before any DB write or retry.
                let batch = make_metadata_at(Utc::now() - Duration::seconds(5), 3);
                let mock = MockBatchProvider {
                    results: make_results(&["K0"], &["K1"]),
                };

                let mut answers = [true].into_iter();
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| prompt_and_fetch_batch_results(ctx, mock, &batch).await,
                    |event| match event {
                        EngineEvent::Confirm {
                            message,
                            default,
                            reply,
                        } => {
                            test_eq!(message, "Fetch results now? ");
                            assert!(default);
                            reply
                                .send(answers.next().expect("unexpected confirmation"))
                                .unwrap();
                        }
                        event => panic!("unexpected event: {event:?}"),
                    },
                )
                .await;
                test_eq!(answers.next(), None);
                assert!(matches!(
                    result,
                    Err(crate::cli::errors::CLIError::CommandError(_))
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn fetch_results_errors_on_empty_batch() {
        let tmp = tempdir().unwrap();
        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                // 0 items + 0 results passes the length check (0 == 0) but trips the empty-batch
                // guard right after it.
                let batch = make_metadata_at(Utc::now() - Duration::seconds(5), 0);
                let mock = MockBatchProvider {
                    results: make_results(&[], &[]),
                };

                let mut answers = [true].into_iter();
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| prompt_and_fetch_batch_results(ctx, mock, &batch).await,
                    |event| match event {
                        EngineEvent::Confirm {
                            message,
                            default,
                            reply,
                        } => {
                            test_eq!(message, "Fetch results now? ");
                            assert!(default);
                            reply
                                .send(answers.next().expect("unexpected confirmation"))
                                .unwrap();
                        }
                        event => panic!("unexpected event: {event:?}"),
                    },
                )
                .await;
                test_eq!(answers.next(), None);
                assert!(matches!(
                    result,
                    Err(crate::cli::errors::CLIError::CommandError(_))
                ));
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn fetch_results_all_failed_declining_retry_keeps_log() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        // `make_metadata_at` uses seq_id 1, so this is the batch's own WAL entry.
        fs::write(batch_dir.join("batch_1.log"), "placeholder").unwrap();

        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                let batch = make_metadata_at(Utc::now() - Duration::seconds(5), 2);
                let mock = MockBatchProvider {
                    results: make_results(&[], &["K0", "K1"]),
                };

                let mut answers = [true, false].into_iter();
                let mut events = Vec::new();
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| prompt_and_fetch_batch_results(ctx, mock, &batch).await,
                    |event| match event {
                        EngineEvent::Confirm {
                            message,
                            default,
                            reply,
                        } => {
                            let answer = answers.next().expect("unexpected confirmation");
                            test_eq!(
                                message,
                                if answer {
                                    "Fetch results now? "
                                } else {
                                    "Retry the entire batch? "
                                }
                            );
                            assert!(default);
                            reply.send(answer).unwrap();
                        }
                        EngineEvent::Choose { .. }
                        | EngineEvent::Line { .. }
                        | EngineEvent::Secret { .. } => {
                            panic!("unexpected input request: {event:?}");
                        }
                        event => events.push(event),
                    },
                )
                .await;
                assert!(result.is_ok());
                test_eq!(answers.next(), None);
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Error { message } if message.contains("All 2 batch items failed")
                )));
                // Declining the retry must leave the WAL entry untouched: nothing was applied,
                // so there is nothing to clean up.
                assert!(batch_dir.join("batch_1.log").exists());
            },
        )
        .await;
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial]
    async fn fetch_results_drops_items_with_no_text() {
        let paths = TestPaths::new();
        let batch_dir = paths.dir.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::write(batch_dir.join("batch_1.log"), "placeholder").unwrap();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(paths.dir.path()))], async {
            let mut ctx = paths.context(vec![]);

            // K0 and K1 were embedded, but only K0 has text. K2 failed and has no text either.
            let mut batch = make_metadata_at(Utc::now() - Duration::seconds(5), 3);
            batch.items[1].text = " \n ".into();
            batch.items[2].text = String::new();

            let mut results = make_results(&["K0", "K1"], &["K2"]);
            for result in &mut results.succeeded {
                result.embedding = vec![0.5; ctx.store.get_embedding_config().dims()];
            }

            let mut events = Vec::new();
            let result = respond_to_events(
                &mut ctx,
                async |ctx| {
                    prompt_and_fetch_batch_results(ctx, MockBatchProvider { results }, &batch).await
                },
                |event| match event {
                    EngineEvent::Confirm { reply, .. } => reply.send(true).unwrap(),
                    // Import the successful items and retry the rest.
                    EngineEvent::Choose { reply, .. } => reply.send(0).unwrap(),
                    event => events.push(event),
                },
            )
            .await;
            test_ok!(result);
            test_eq!(ctx.store.library_keys().await.unwrap(), vec!["K0"]);

            let cache = fs::read_to_string(batch_dir.join(".hash_cache")).unwrap();
            let cache: HashCache = serde_json::from_str(&cache).unwrap();
            test_eq!(cache.keys().collect::<Vec<_>>(), vec![&batch.items[0].hash]);

            // The retry has nothing to submit, so the batch is finished and no new one is written.
            assert!(events.iter().any(|event| matches!(
                event,
                EngineEvent::StatusUpdate { message } if message.contains("no batch was created")
            )));
            assert!(get_pending_batches().unwrap().is_empty());
            assert!(!batch_dir.join("batch_1.log").exists());
        })
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn batch_results_replace_rows_only_if_they_match_the_file_on_disk() {
        let paths = TestPaths::new();
        fs::create_dir_all(paths.dir.path().join("batches")).unwrap();

        let library_path = paths.path_options.library_path.as_deref();
        let pdf = parse_library_metadata(library_path, None, None)
            .unwrap()
            .into_iter()
            .find(|item| item.library_key == "5KWS383N")
            .unwrap();
        let disk_hash = pdf.file_hash.as_deref();

        // Batches for the same PDF in the order they are imported: the hash of the file that each one
        // embedded, its text, and the text that should be stored afterwards. The texts all differ, so
        // the hash cache doesn't drop any of them.
        let imports = [
            (Some("old hash"), "old text", "old text"),
            (disk_hash, "current text", "current text"),
            (Some("old hash"), "retried old text", "current text"),
            (None, "text from an unknown file", "current text"),
        ];

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(paths.dir.path()))], async {
            let mut ctx = paths.context(vec![]);

            for (file_hash, text, expected) in imports {
                let item = ZoteroItem {
                    metadata: ZoteroItemMetadata {
                        file_hash: file_hash.map(Into::into),
                        ..pdf.clone()
                    },
                    text: text.into(),
                };
                let mut batch = make_metadata_at(Utc::now(), 0);
                batch.items = vec![item.into()];

                let successes = vec![BatchEmbeddingResult {
                    id: pdf.library_key.clone(),
                    embedding: vec![0.5; ctx.store.get_embedding_config().dims()],
                }];
                test_ok!(handle_successful_batch_results(&mut ctx, &batch, successes).await);

                let stored = ctx
                    .store
                    .get_items_by_keys(std::slice::from_ref(&pdf.library_key))
                    .await
                    .unwrap();
                test_eq!(stored.len(), 1);
                test_eq!(stored[0].text, expected);
            }
        })
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn fetch_results_partial_decide_later_keeps_log() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        fs::write(batch_dir.join("batch_1.log"), "placeholder").unwrap();

        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                // An out-of-range reply must be handled like "Decide later".
                for choice in [3, 4] {
                    // K0 succeeded, K1 failed => partial success.
                    let batch = make_metadata_at(Utc::now() - Duration::seconds(5), 2);
                    let mock = MockBatchProvider {
                        results: make_results(&["K0"], &["K1"]),
                    };

                    let mut answers = [true].into_iter();
                    let mut choices = [choice].into_iter();
                    let mut events = Vec::new();
                    let result = respond_to_events(
                        &mut ctx,
                        async |ctx| prompt_and_fetch_batch_results(ctx, mock, &batch).await,
                        |event| match event {
                            EngineEvent::Confirm { message, default, reply } => {
                                test_eq!(message, "Fetch results now? ");
                                assert!(default);
                                reply.send(answers.next().expect("unexpected confirmation")).unwrap();
                            }
                            EngineEvent::Choose { message, options, default, reply } => {
                                test_eq!(message, "What do you want to do?");
                                test_eq!(default, 0);
                                test_eq!(options.len(), 4);
                                test_eq!(options[3], "Decide later, do nothing right now");
                                reply.send(choices.next().expect("unexpected choice")).unwrap();
                            }
                            EngineEvent::Line { .. } | EngineEvent::Secret { .. } => {
                                panic!("unexpected input request: {event:?}");
                            }
                            event => events.push(event),
                        },
                    )
                    .await;
                    assert!(result.is_ok());
                    test_eq!(answers.next(), None);
                    test_eq!(choices.next(), None);
                    assert!(events.iter().any(|event| matches!(
                        event,
                        EngineEvent::StatusUpdate { message } if message.contains("1 of 2 items succeeded")
                    )));

                    test_eq!(
                        events.iter().any(|event| matches!(
                            event,
                            EngineEvent::Error { message } if message == "Invalid selection.\n"
                        )),
                        choice == 4
                    );

                    // "Decide later" must touch nothing: the WAL entry stays put.
                    assert!(batch_dir.join("batch_1.log").exists());
                }
            },
        )
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn check_status_reports_when_no_valid_batches() {
        let tmp = tempdir().unwrap();
        let batch_dir = tmp.path().join("batches");
        fs::create_dir_all(&batch_dir).unwrap();
        // A correctly-named file whose contents don't deserialize into `BatchEmbeddingMetadata`
        // should be skipped, leaving no valid batches to choose from.
        fs::write(batch_dir.join("batch_1.log"), "not valid json").unwrap();

        temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(tmp.path().to_str().unwrap()))],
            async {
                let mut ctx = create_test_context(vec![]);

                let (result, events) = capture_events(&mut ctx, handle_batch_check_status_cmd).await;
                assert!(result.is_ok());
                assert!(events.iter().any(|event| matches!(
                    event,
                    EngineEvent::Warning { message } if message.contains("No valid batches were found")
                )));
            },
        )
        .await;
    }
}
