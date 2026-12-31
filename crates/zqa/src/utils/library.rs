use std::collections::{HashMap, HashSet};
use std::fmt::Write;
use std::fs::File;
use std::hash::Hash;
use std::io::Read;
use std::num::NonZeroUsize;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Path, PathBuf};
use std::sync::atomic;
use std::sync::atomic::AtomicUsize;
use std::time::{Duration, Instant, SystemTime};
use std::{env, fs, io, thread};

use arrow_array::cast::AsArray;
use arrow_array::{Array, ArrayAccessor, RecordBatch, StringArray};
use directories::UserDirs;
use futures::{StreamExt, stream};
use md5::{Digest, Md5};
use rusqlite::{Connection, ErrorCode, OpenFlags};
use serde::Serialize;
use thiserror::Error;
use tokio::sync::mpsc;
use tokio::task;
use zqa_pdftools::parse::extract_text;

use crate::io::EngineEvent;
use crate::store::common::ZoteroStore;
use crate::utils::arrow::DbFields;

/// Gets the Zotero library path. Works on Linux, macOS, and Windows systems.
/// On CI environments, returns a location to a toy library in assets/ instead.
///
/// Returns None if either the OS is not one of the above, or if we could not
/// get the directory.
fn get_lib_path() -> Option<PathBuf> {
    if env::var("CI").is_ok() {
        let assets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("Zotero");

        if assets_dir.exists() {
            return Some(assets_dir);
        }
        return None;
    }

    match env::consts::OS {
        "linux" | "macos" | "windows" => {
            UserDirs::new().map(|user_dirs| PathBuf::from(user_dirs.home_dir()).join("Zotero"))
        }
        _ => None,
    }
}

/// Resolves the Zotero library path, preferring an explicit `override_path` and otherwise falling
/// back to [`get_lib_path`]'s environment-based resolution.
///
/// The override is how tests point at the isolated toy library under `assets/` without setting the
/// process-global `CI` env var, which is what lets them avoid `#[serial]`.
fn resolve_lib_path(override_path: Option<&Path>) -> Option<PathBuf> {
    override_path.map(Path::to_path_buf).or_else(get_lib_path)
}

/// The magic number at the start of an active SQLite rollback journal. See
/// <https://sqlite.org/fileformat.html#the_rollback_journal>.
const JOURNAL_MAGIC: [u8; 8] = [0xd9, 0xd5, 0x05, 0xf9, 0x20, 0xa1, 0x63, 0xd7];

/// How many times to attempt copying a database that Zotero keeps writing to. The attempts span
/// 4.5 s, well past [`MTIME_RESOLUTION`], so a single write just before the first attempt does not
/// exhaust them.
const UNLOCKED_READ_ATTEMPTS: u32 = 10;

/// How long to wait between copy attempts.
const UNLOCKED_READ_RETRY_DELAY: Duration = Duration::from_millis(500);

/// The coarsest modification-time resolution we expect. HFS+ records mtimes to 1 s, and FAT and
/// exFAT to 2 s.
const MTIME_RESOLUTION: Duration = Duration::from_secs(2);

// The retries must outlast the recent-write guard in `db_file_state`.
const _: () = assert!(
    UNLOCKED_READ_RETRY_DELAY.as_millis() * (UNLOCKED_READ_ATTEMPTS as u128 - 1)
        > MTIME_RESOLUTION.as_millis()
);

/// Runs `read` against `zotero.sqlite` in the Zotero library directory `lib_path`.
///
/// A running Zotero holds an exclusive lock on its database, so reads through a normal connection
/// fail with `SQLITE_BUSY`. In that case, this copies the database, and its write-ahead log if
/// there is one, to a temporary directory and runs `read` again on the copy. Zotero 10 keeps
/// recent commits in the write-ahead log until it checkpoints, so reading the main file alone
/// would miss them.
///
/// The copy is taken without locks, so it only counts if no rollback-journal write was in
/// progress and the main file did not change while it was copied (see [`db_file_state`]).
/// Otherwise it is retried a few times. A write-ahead log copied mid-append is fine: SQLite only
/// replays frames up to the last complete commit.
///
/// # Arguments
///
/// * `lib_path` - The Zotero library directory, containing `zotero.sqlite`.
/// * `read` - The read to run. It may run twice, so it must be safe to repeat. It must return lock
///   errors (see [`is_lock_error`]) rather than skipping them.
///
/// # Returns
///
/// The result of `read`.
///
/// # Errors
///
/// * `LibraryParsingError::SqlError` if the database cannot be opened or copied, `read` fails for
///   a reason other than the lock, or Zotero kept writing to the database through every attempt.
fn with_zotero_db<T>(
    lib_path: &Path,
    mut read: impl FnMut(&Connection) -> Result<T, rusqlite::Error>,
) -> Result<T, LibraryParsingError> {
    let db_path = lib_path.join("zotero.sqlite");
    // Not `SQLITE_OPEN_READ_ONLY`: if Zotero crashed mid-write, SQLite needs write access to roll
    // back the leftover journal before anything can read the database.
    let conn = Connection::open_with_flags(&db_path, OpenFlags::SQLITE_OPEN_READ_WRITE)?;

    // Zotero never releases its lock while running, so waiting on it only delays the fallback.
    conn.busy_timeout(Duration::ZERO)?;
    match read(&conn) {
        Err(e) if is_lock_error(&e) => {}
        result => return Ok(result?),
    }

    log::debug!(
        "{} is locked, likely by a running Zotero; reading a copy",
        db_path.display()
    );
    let mut wal_path = db_path.as_os_str().to_owned();
    wal_path.push("-wal");
    let copy_dir = tempfile::tempdir()?;
    let copy_path = copy_dir.path().join("zotero.sqlite");
    let copy_wal_path = copy_dir.path().join("zotero.sqlite-wal");
    for attempt in 1..=UNLOCKED_READ_ATTEMPTS {
        if let Some(before) = db_file_state(&db_path)? {
            std::fs::copy(&db_path, &copy_path)?;
            match std::fs::copy(&wal_path, &copy_wal_path) {
                Ok(_) => {}
                // Don't let a log copied by an earlier attempt replay over this copy.
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    match std::fs::remove_file(&copy_wal_path) {
                        Err(e) if e.kind() != std::io::ErrorKind::NotFound => {
                            return Err(e.into());
                        }
                        _ => {}
                    }
                }
                Err(e) => return Err(e.into()),
            }
            if db_file_state(&db_path)? == Some(before) {
                return Ok(read(&Connection::open(&copy_path)?)?);
            }
        }
        if attempt < UNLOCKED_READ_ATTEMPTS {
            thread::sleep(UNLOCKED_READ_RETRY_DELAY);
        }
    }

    Err(LibraryParsingError::SqlError(
        "Zotero is busy writing to its database. Try again in a moment.".into(),
    ))
}

/// Describes the database file at `db_path`, so that callers can tell whether it changed.
///
/// # Arguments
///
/// * `db_path` - Path to the SQLite database file.
///
/// # Returns
///
/// `None` if a write transaction is in progress, judged by whether the rollback journal starts
/// with [`JOURNAL_MAGIC`], or if the file was modified within [`MTIME_RESOLUTION`]. Otherwise, the
/// file's modification time and length.
///
/// The second condition makes sure that a later write changes the modification time even on a
/// filesystem with coarse mtimes. SQLite's file change counter can't replace it: in exclusive
/// locking mode, which Zotero uses, the counter is not incremented on each transaction.
///
/// # Errors
///
/// * `std::io::Error` if the journal exists but cannot be read, or the database file's metadata
///   cannot be read.
fn db_file_state(db_path: &Path) -> Result<Option<(SystemTime, u64)>, std::io::Error> {
    let mut journal_path = db_path.as_os_str().to_owned();
    journal_path.push("-journal");

    // An idle journal is missing, empty, or has a zeroed header, depending on the journal mode.
    let mut header = [0; JOURNAL_MAGIC.len()];
    match File::open(&journal_path) {
        Ok(mut journal) => {
            if journal.read_exact(&mut header).is_ok() && header == JOURNAL_MAGIC {
                return Ok(None);
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(e),
    }

    let metadata = std::fs::metadata(db_path)?;
    let modified = metadata.modified()?;
    // An mtime in the future (clock skew) also counts as recent.
    if modified
        .elapsed()
        .map_or(true, |age| age < MTIME_RESOLUTION)
    {
        return Ok(None);
    }
    Ok(Some((modified, metadata.len())))
}

/// Whether `e` means another connection, such as a running Zotero, holds a lock on the database.
fn is_lock_error(e: &rusqlite::Error) -> bool {
    matches!(
        e,
        rusqlite::Error::SqliteFailure(e, _)
            if matches!(e.code, ErrorCode::DatabaseBusy | ErrorCode::DatabaseLocked)
    )
}

/// Metadata for items in the Zotero library.
///
/// Note that the `PartialEq` implementation only compares the Zotero identity via the
/// `library_key`, and not every attribute. To check if one source's metadata is stale, use the
/// `is_stale` method instead.
#[derive(Debug, Clone, Serialize)]
pub struct ZoteroItemMetadata {
    /// Zotero key of the PDF attachment. This is unique to each PDF.
    pub library_key: String,
    /// The paper's title.
    pub title: String,
    /// Disk path to the PDF.
    pub file_path: PathBuf,
    /// If available in the Zotero DB, the list of authors.
    pub authors: Option<Vec<String>>,
    /// Zotero key of the paper that the PDF is attached to. PDFs of the same paper share it.
    pub parent_key: String,
    /// MD5 hash of the PDF file, in hex. For an item read from Zotero, this is the hash that Zotero
    /// recorded, or `None` if it has not recorded one. For a stored item, this describes the PDF that
    /// the stored text came from.
    pub file_hash: Option<String>,
    /// Title of the attachment itself, such as "Full Text PDF". The paper's title is in `title`.
    pub attachment_title: Option<String>,
}

impl PartialEq for ZoteroItemMetadata {
    fn eq(&self, other: &Self) -> bool {
        self.library_key == other.library_key
    }
}

impl Eq for ZoteroItemMetadata {}

impl Hash for ZoteroItemMetadata {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        state.write(self.library_key.as_bytes());
    }
}

impl ZoteroItemMetadata {
    /// Read the metadata of a stored item. The store has no authors, so `authors` is `None`.
    ///
    /// # Arguments
    ///
    /// * `batch` - A `RecordBatch` from the store with at least the required metadata columns.
    /// * `row` - The 0-indexed row to read.
    ///
    /// # Errors
    ///
    /// * [`arrow_schema::ArrowError::SchemaError`] if a required column (`library_key`, `title`,
    ///   `file_path`, or `parent_key`) is missing from `batch`.
    /// * [`arrow_schema::ArrowError::InvalidArgumentError`] if `row` is out of bounds or a
    ///   required column is null at `row`.
    /// * [`arrow_schema::ArrowError::CastError`] if a metadata column has an unexpected Arrow
    ///   data type.
    pub(crate) fn try_from_row(
        batch: &RecordBatch,
        row: usize,
    ) -> Result<Self, arrow_schema::ArrowError> {
        Ok(Self {
            library_key: get_required_string(batch, DbFields::LibraryKey, row)?,
            title: get_required_string(batch, DbFields::Title, row)?,
            file_path: get_required_string(batch, DbFields::FilePath, row)?.into(),
            authors: None,
            parent_key: get_required_string(batch, DbFields::ParentKey, row)?,
            file_hash: get_string(batch, DbFields::FileHash, row)?,
            attachment_title: get_string(batch, DbFields::AttachmentTitle, row)?,
        })
    }

    /// Whether the `current` item has different values for the columns that can be updated without
    /// parsing the PDF again. This is different from the comparison run by `PartialEq` and `Eq`:
    /// those test whether the item is the same as far as Zotero is concerned (by only checking the
    /// `library_key`), while this tests if we can update the metadata in the store from the assumed
    /// newer metadata in Zotero.
    ///
    /// # Arguments
    ///
    /// * `current` - The item metadata to compare to.
    pub(crate) fn is_stale(&self, current: &Self) -> bool {
        // List every field, so that adding one means needing to decide here whether to compare it.
        let Self {
            title,
            parent_key,
            attachment_title,
            library_key: _,
            file_path,
            authors: _,
            file_hash: _,
        } = self;

        // Compare the fields that determine whether the store's metadata is stale.
        // `authors` has no column in the store, so we don't compare it yet.
        *title != current.title
            || *parent_key != current.parent_key
            || *attachment_title != current.attachment_title
            || *file_path != current.file_path
    }
}

/// A Zotero library item. Includes full-text from parsing PDFs when they exist.
#[derive(Clone, Serialize)]
pub struct ZoteroItem {
    pub metadata: ZoteroItemMetadata,
    pub text: String,
}

// A convenience struct that represents a set of Zotero library items; this helps get around
// coherence rules so we can implement `TryFrom<Vec<RecordBatch>>`.
#[derive(Clone)]
pub struct ZoteroItemSet {
    pub items: Vec<ZoteroItem>,
}

impl From<ZoteroItemSet> for Vec<ZoteroItem> {
    fn from(value: ZoteroItemSet) -> Self {
        value.items
    }
}

impl From<Vec<ZoteroItem>> for ZoteroItemSet {
    fn from(value: Vec<ZoteroItem>) -> Self {
        Self { items: value }
    }
}

/// Get an optional value from a [`RecordBatch`] given a `field` and a `row` index.
///
/// For convenience, [`get_string`] handles the Arrow string conversion.
///
/// # Arguments
///
/// * `batch` - A [`RecordBatch`] reference.
/// * `field` - The field to fetch. This may be nullable or absent in older store schemas.
/// * `row` - The 0-indexed row to fetch.
///
/// # Returns
///
/// `Ok(Some(value))` when the column exists and `row` is non-null, or `Ok(None)` when the field
/// is null or a column by that name does not exist (such as when opening an older store schema).
///
/// # Errors
///
/// * [`arrow_schema::ArrowError::InvalidArgumentError`] if `row` is out of bounds for `batch`.
/// * [`arrow_schema::ArrowError::CastError`] if the column exists but cannot be downcast to `T`.
pub(crate) fn get_value<'a, T>(
    batch: &'a RecordBatch,
    field: DbFields,
    row: usize,
) -> Result<Option<<&'a T as ArrayAccessor>::Item>, arrow_schema::ArrowError>
where
    T: Array + 'static,
    &'a T: ArrayAccessor,
{
    if row >= batch.num_rows() {
        return Err(arrow_schema::ArrowError::InvalidArgumentError(format!(
            "row index {row} out of bounds for batch with {} row(s)",
            batch.num_rows()
        )));
    }

    let Some(raw_column) = batch.column_by_name(field.as_ref()) else {
        return Ok(None);
    };

    let column = raw_column.as_any().downcast_ref::<T>().ok_or_else(|| {
        arrow_schema::ArrowError::CastError(format!(
            "field `{field}` has type {:?}, which does not match the expected Arrow array type",
            raw_column.data_type()
        ))
    })?;

    Ok(column.is_valid(row).then(|| column.value(row)))
}

/// Convenience wrapper over [`get_value`] for optional string values.
///
/// # Errors
///
/// * [`arrow_schema::ArrowError::InvalidArgumentError`] if `row` is out of bounds for `batch`.
/// * [`arrow_schema::ArrowError::CastError`] if the column exists but is not a `StringArray`.
pub(crate) fn get_string(
    batch: &RecordBatch,
    field: DbFields,
    row: usize,
) -> Result<Option<String>, arrow_schema::ArrowError> {
    Ok(get_value::<StringArray>(batch, field, row)?.map(Into::into))
}

/// Read a required non-null string column value from `batch` at `row`.
///
/// # Errors
///
/// * [`arrow_schema::ArrowError::SchemaError`] if the column is missing from `batch`.
/// * [`arrow_schema::ArrowError::InvalidArgumentError`] if `row` is out of bounds or the value is
///   null.
/// * [`arrow_schema::ArrowError::CastError`] if the column is not a `StringArray`.
fn get_required_string(
    batch: &RecordBatch,
    field: DbFields,
    row: usize,
) -> Result<String, arrow_schema::ArrowError> {
    if batch.column_by_name(field.as_ref()).is_none() {
        return Err(arrow_schema::ArrowError::SchemaError(format!(
            "required column `{field}` is missing from record batch"
        )));
    }

    get_string(batch, field, row)?.ok_or_else(|| {
        arrow_schema::ArrowError::InvalidArgumentError(format!(
            "required column `{field}` is null at row {row}"
        ))
    })
}

impl TryFrom<Vec<RecordBatch>> for ZoteroItemSet {
    type Error = arrow_schema::ArrowError;

    fn try_from(batches: Vec<RecordBatch>) -> Result<Self, Self::Error> {
        let items = batches
            .iter()
            .flat_map(|batch| {
                (0..batch.num_rows()).map(move |row| {
                    Ok(ZoteroItem {
                        metadata: ZoteroItemMetadata::try_from_row(batch, row)?,
                        text: get_required_string(batch, DbFields::PdfText, row)?,
                    })
                })
            })
            .collect::<Result<Vec<_>, Self::Error>>()?;

        Ok(items.into())
    }
}

/// A general error struct for Zotero library parsing.
#[derive(Clone, Debug, Error)]
#[non_exhaustive]
pub enum LibraryParsingError {
    #[error("SQLite error: {0}")]
    SqlError(String),
    #[error("LanceDB error when parsing library: {0}")]
    LanceDBError(String),
    #[error("PDF parsing error: {0}")]
    PdfParsingError(String),
}

impl From<std::io::Error> for LibraryParsingError {
    fn from(e: std::io::Error) -> Self {
        LibraryParsingError::SqlError(e.to_string())
    }
}

impl From<rusqlite::Error> for LibraryParsingError {
    fn from(e: rusqlite::Error) -> Self {
        LibraryParsingError::SqlError(e.to_string())
    }
}

impl From<Box<dyn std::error::Error>> for LibraryParsingError {
    fn from(value: Box<dyn std::error::Error>) -> Self {
        LibraryParsingError::PdfParsingError(value.to_string())
    }
}

/// From a `RecordBatch`, return all values from a specified column as a `Vec<String>`.
#[must_use]
pub(crate) fn get_column_from_batch(batch: &RecordBatch, column: usize) -> Vec<String> {
    let results = batch.column(column).as_string::<i32>();

    results
        .iter()
        .filter_map(|s| Some(s?.to_string()))
        .collect()
}

/// Filter `library_items` down to items that are not already stored.
///
/// Items are matched by `library_key` only, so an item that was renamed or moved in Zotero does not
/// count as new. Use [`refresh_stale_metadata`] to update those in the store.
///
/// # Arguments
///
/// * `stored` - The stored items to compare against (from [`ZoteroStore::existing_item_metadata`]).
/// * `library_items` - Candidate Zotero library items (from [`parse_library_metadata`]).
///
/// # Returns
///
/// The subset of `library_items` not in `stored`.
pub(crate) fn filter_new_library_items(
    stored: &[ZoteroItemMetadata],
    library_items: Vec<ZoteroItemMetadata>,
) -> Vec<ZoteroItemMetadata> {
    let library_count = library_items.len();
    let db_items_set: HashSet<_> = stored.iter().collect();

    let new_items = library_items
        .into_iter()
        .filter(|item| !db_items_set.contains(item))
        .collect::<Vec<_>>();
    log::debug!(
        "Library filtering: metadata_items={library_count}, existing_items={}, new_items={}",
        stored.len(),
        new_items.len()
    );

    new_items
}

/// Assuming an existing `LanceDB` database exists, returns a list of items present in the Zotero
/// library but not in the database. The primary use case for this is to update the DB with new
/// items. Note that this does not take into account removed items, or stored items whose metadata has
/// changed in Zotero; the next `/process` handles both.
///
/// # Arguments
///
/// * `store` - The vector store to compare against.
/// * `library_path` - An optional override for the Zotero library directory. When `None`, the path
///   is resolved from the environment (see [`get_lib_path`]).
///
/// # Returns
///
/// If successful, a list of `ZoteroItemMetadata` objects corresponding to new items.
///
/// # Errors
///
/// * [`LibraryParsingError::SqlError`] if the library path was not found, the query could not be
///   prepared, columns from the result set could not be parsed, or `query_map` fails.
/// * [`LibraryParsingError::LanceDBError`] if fetching the rows from LanceDB fails.
pub async fn get_new_library_items<T: ZoteroStore>(
    store: &T,
    library_path: Option<&Path>,
) -> Result<Vec<ZoteroItemMetadata>, LibraryParsingError> {
    let library_items = parse_library_metadata(library_path, None, None)?;
    let stored = store
        .existing_item_metadata()
        .await
        .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?;

    Ok(filter_new_library_items(&stored, library_items))
}

/// Compute the MD5 hash of a file, in the same format as the hashes that Zotero records.
///
/// # Arguments
///
/// * `path` - The file to hash.
///
/// # Returns
///
/// The hash as 32 lowercase hex digits.
///
/// # Errors
///
/// * [`io::Error`] if the file cannot be read.
fn hash_file(path: &Path) -> Result<String, io::Error> {
    let digest = Md5::digest(fs::read(path)?);

    Ok(format!("{:032x}", u128::from_be_bytes(digest.into())))
}

/// Hash files on several threads, showing a progress bar in the meantime.
///
/// Reading a whole library can take a while, so this runs on Tokio's blocking threads. The caller's
/// task stays free to render events.
///
/// # Arguments
///
/// * `event_tx` - Where to send progress events, if anywhere.
/// * `paths` - The files to hash.
///
/// # Returns
///
/// The hash of each file (see [`hash_file`]), in the order of `paths`, or `None` for files that can't
/// be read.
pub(crate) async fn hash_files(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    paths: Vec<PathBuf>,
) -> Vec<Option<String>> {
    if paths.is_empty() {
        return Vec::new();
    }

    let n_threads = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let progress_id = String::from("hash-pdfs");
    EngineEvent::ProgressStart {
        id: progress_id.clone(),
        label: "Checking PDFs for changes".into(),
        total: Some(paths.len() as u64),
    }
    .maybe_send(event_tx)
    .await;

    let mut hashes = Vec::with_capacity(paths.len());
    let mut results = stream::iter(paths)
        .map(|path| task::spawn_blocking(move || hash_file(&path).ok()))
        .buffered(n_threads);

    while let Some(result) = results.next().await {
        hashes.push(result.unwrap_or_else(|e| {
            log::error!("Failed to hash a PDF: {e}");
            None
        }));

        EngineEvent::ProgressUpdate {
            id: progress_id.clone(),
            completed: hashes.len() as u64,
        }
        .maybe_send(event_tx)
        .await;
    }

    EngineEvent::ProgressComplete { id: progress_id }
        .maybe_send(event_tx)
        .await;

    hashes
}

/// Find the stored items whose PDF has changed since it was parsed.
///
/// A PDF is only read if the hash that Zotero recorded is missing or differs from the stored one.
/// The file on disk then decides, since it may not match Zotero's hash, for example if Zotero has not
/// downloaded the new version yet. Items with no stored hash, or whose PDF can't be read, are left
/// out.
///
/// # Arguments
///
/// * `event_tx` - Where to send progress events while PDFs are read, if anywhere.
/// * `stored` - The stored items to check (from [`ZoteroStore::existing_item_metadata`]).
/// * `library_items` - Current Zotero library items (from [`parse_library_metadata`]).
///
/// # Returns
///
/// The current Zotero metadata of the items whose PDF should be parsed again.
pub(crate) async fn find_changed_items(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    stored: &[ZoteroItemMetadata],
    library_items: &[ZoteroItemMetadata],
) -> Vec<ZoteroItemMetadata> {
    let current: HashSet<&ZoteroItemMetadata> = library_items.iter().collect();

    let (candidates, stored_hashes): (Vec<&ZoteroItemMetadata>, Vec<&String>) = stored
        .iter()
        .filter_map(|stored| {
            let item = *current.get(stored)?;
            let stored_hash = stored.file_hash.as_ref()?;

            (item.file_hash.as_ref() != Some(stored_hash)).then_some((item, stored_hash))
        })
        .unzip();

    let paths = candidates
        .iter()
        .map(|item| item.file_path.clone())
        .collect();
    let disk_hashes = hash_files(event_tx, paths).await;

    candidates
        .into_iter()
        .zip(stored_hashes)
        .zip(disk_hashes)
        .filter(|((_, stored_hash), disk_hash)| {
            disk_hash.as_ref().is_some_and(|hash| hash != *stored_hash)
        })
        .map(|((item, _), _)| item.clone())
        .collect()
}

/// Update the stored metadata of items that were parsed again but whose text is still the same, for
/// example because only annotations were added to the PDF. Their stored embeddings are kept.
///
/// # Arguments
///
/// * `store` - The vector store to update.
/// * `items` - Newly parsed items, which may include items that are not in the store.
/// * `changed_keys` - Library keys of the stored items whose PDF changed, whether or not they are in
///   `items`.
///
/// # Returns
///
/// A tuple with:
/// * the items that still have to be embedded and saved;
/// * the number of items whose text is the same.
///
/// # Errors
///
/// * [`LibraryParsingError::LanceDBError`] if the store could not be read or updated.
pub(crate) async fn save_items_with_same_text<T: ZoteroStore>(
    store: &T,
    items: Vec<ZoteroItem>,
    changed_keys: &[String],
) -> Result<(Vec<ZoteroItem>, usize), LibraryParsingError> {
    // `changed_keys` can include items that this run did not parse. Leave those out, since the lookup
    // loads whole rows.
    let changed_keys: HashSet<&String> = changed_keys.iter().collect();
    let parsed_keys: Vec<String> = items
        .iter()
        .map(|item| &item.metadata.library_key)
        .filter(|key| changed_keys.contains(key))
        .cloned()
        .collect();

    if parsed_keys.is_empty() {
        return Ok((items, 0));
    }

    let stored_texts: HashMap<String, String> = store
        .get_items_by_keys(&parsed_keys)
        .await
        .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?
        .into_iter()
        .map(|item| (item.metadata.library_key, item.text))
        .collect();

    let (same_text, to_embed): (Vec<_>, Vec<_>) = items
        .into_iter()
        .partition(|item| stored_texts.get(&item.metadata.library_key) == Some(&item.text));

    if !same_text.is_empty() {
        let metadata: Vec<_> = same_text.into_iter().map(|item| item.metadata).collect();
        store
            .update_item_metadata(&metadata)
            .await
            .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?;

        return Ok((to_embed, metadata.len()));
    }

    Ok((to_embed, 0))
}

/// Update `store`'s metadata from `library_meta`, which are assumed to be fresh.
///
/// For items that are considered stale (see [`ZoteroItemMetadata::is_stale`]), this copies the new
/// metadata to the store, except for the file hash, which has to keep describing the PDF that the
/// stored text came from. An item with no stored hash gets the hash of the file on disk, so that later
/// changes to its PDF can be found. Zotero's hash is not used for this, since it may belong to a
/// version that has not been downloaded yet. If the file can't be read, the item still has no hash.
///
/// # Arguments
///
/// * `event_tx` - Where to send progress events while PDFs are read, if anywhere.
/// * `store` - The vector store to update.
/// * `stored` - The stored items to compare against (from [`ZoteroStore::existing_item_metadata`]).
/// * `library_meta` - Fresh metadata from Zotero's DB.
///
/// # Returns
///
/// The number of updated items.
///
/// # Errors
///
/// * [`LibraryParsingError::LanceDBError`] if the store could not be updated.
pub(crate) async fn refresh_stale_metadata<T: ZoteroStore>(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    store: &T,
    stored: &[ZoteroItemMetadata],
    library_meta: &[ZoteroItemMetadata],
) -> Result<usize, LibraryParsingError> {
    let current: HashSet<&ZoteroItemMetadata> = library_meta.iter().collect();

    let pairs: Vec<(&ZoteroItemMetadata, &ZoteroItemMetadata)> = stored
        .iter()
        .filter_map(|stored| Some((stored, *current.get(stored)?)))
        .collect();

    let unhashed_paths = pairs
        .iter()
        .filter(|(stored, _)| stored.file_hash.is_none())
        .map(|(_, item)| item.file_path.clone())
        .collect();
    let mut disk_hashes = hash_files(event_tx, unhashed_paths).await.into_iter();

    let changed: Vec<ZoteroItemMetadata> = pairs
        .into_iter()
        .filter_map(|(stored, item)| {
            // `disk_hashes` has one entry for each item without a stored hash, in the same order.
            let file_hash = stored
                .file_hash
                .clone()
                .or_else(|| disk_hashes.next().flatten());

            (stored.is_stale(item) || file_hash != stored.file_hash).then(|| ZoteroItemMetadata {
                file_hash,
                ..item.clone()
            })
        })
        .collect();

    if changed.is_empty() {
        return Ok(0);
    }

    store
        .update_item_metadata(&changed)
        .await
        .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?;

    log::debug!("Updated metadata for {} stale items", changed.len());

    Ok(changed.len())
}

/// Delete rows from `store` whose Zotero attachment no longer appears in `library_items`, for
/// example because the item was deleted or its PDF was replaced by a new attachment.
///
/// Callers should pass the full result of [`parse_library_metadata`] (without pagination), so items
/// whose type that query no longer accepts are removed too. When `library_items` is empty, nothing
/// is deleted: an empty result more likely means the library path points somewhere unexpected than
/// that the user removed every paper, and deleting the whole index would be costly to undo.
///
/// # Arguments
///
/// * `store` - The vector store to remove stale rows from.
/// * `library_items` - Current Zotero library items (from [`parse_library_metadata`]).
///
/// # Returns
///
/// The number of rows deleted.
///
/// # Errors
///
/// * [`LibraryParsingError::LanceDBError`] if reading the stored keys or deleting rows fails.
///   Nothing is deleted when reading fails.
pub async fn remove_stale_library_items<T: ZoteroStore>(
    store: &T,
    library_items: &[ZoteroItemMetadata],
) -> Result<usize, LibraryParsingError> {
    if library_items.is_empty() {
        return Ok(0);
    }

    let library_keys: HashSet<&str> = library_items
        .iter()
        .map(|item| item.library_key.as_str())
        .collect();
    let stale_keys: Vec<String> = store
        .library_keys()
        .await
        .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?
        .into_iter()
        .filter(|key| !library_keys.contains(key.as_str()))
        .collect();

    if stale_keys.is_empty() {
        return Ok(0);
    }

    store
        .delete_by_library_keys(&stale_keys)
        .await
        .map_err(|e| LibraryParsingError::LanceDBError(e.to_string()))?;
    log::debug!("Removed {} stale items: {stale_keys:?}", stale_keys.len());

    Ok(stale_keys.len())
}

/// Parses the Zotero library metadata, excluding items whose parent or attachment is in Zotero's
/// trash (`deletedItems`). If successful, returns a list of metadata for each item.
///
/// # Arguments
///
/// * `library_path` - An optional override for the Zotero library directory. When `None`, the path
///   is resolved from the environment (see [`get_lib_path`]).
/// * `start_from` - An optional offset for the SQL query. Useful for debugging, pagination,
///   multi-threading, etc.
/// * `limit` - Optional limit, meant to be used in conjunction with `start_from`.
///
/// # Errors
///
/// * `LibraryParsingError::SqlError` if the library path was not found, the query could not be
///   prepared, columns from the result set could not be parsed, or `query_map` fails.
pub fn parse_library_metadata(
    library_path: Option<&Path>,
    start_from: Option<usize>,
    limit: Option<usize>,
) -> Result<Vec<ZoteroItemMetadata>, LibraryParsingError> {
    if let Some(path) = resolve_lib_path(library_path) {
        log::debug!(
            "Reading Zotero metadata: path={}, offset={start_from:?}, limit={limit:?}",
            path.display()
        );
        let mut query = "SELECT DISTINCT
                idv.value AS title,
                ia.path AS filePath,
                i2.key AS libraryKey,
                i.key AS parentKey,
                ia.storageHash AS fileHash,
                adv.value AS attachmentTitle
            FROM items i
            JOIN itemData id ON i.itemID = id.itemID
            JOIN fields f ON id.fieldID = f.fieldID
            JOIN itemDataValues idv ON id.valueID = idv.valueID
            JOIN itemTypes it ON i.itemTypeID = it.itemTypeID
            LEFT JOIN itemAttachments ia ON i.itemID = ia.parentItemID
            JOIN items i2 ON ia.itemID = i2.itemID
            LEFT JOIN itemData ad
              ON ad.itemID = i2.itemID
             AND ad.fieldID = (SELECT fieldID FROM fields WHERE fieldName = 'title')
            LEFT JOIN itemDataValues adv ON ad.valueID = adv.valueID
            WHERE f.fieldName = 'title'
            AND ia.contentType = 'application/pdf'
            AND it.typeName IN ('conferencePaper', 'journalArticle', 'preprint')
            AND NOT EXISTS (SELECT 1 FROM deletedItems d WHERE d.itemID = i.itemID)
            AND NOT EXISTS (SELECT 1 FROM deletedItems d WHERE d.itemID = i2.itemID) "
            .to_string();

        // Useful for debugging
        if let Some(limit_val) = limit {
            let _ = write!(query, " LIMIT {limit_val}");
        }

        if let Some(offset) = start_from {
            let _ = write!(query, " OFFSET {offset}");
        }

        let item_iter = with_zotero_db(&path, |conn| {
            let mut stmt = conn.prepare(&query)?;
            let rows = stmt.query_map([], |row| {
                let res_path: String = row.get(1)?;
                let split_idx = res_path.find(':').unwrap_or(0);
                let filename = res_path.split_at(split_idx + 1).1;
                let lib_key: String = row.get(2)?;

                Ok(ZoteroItemMetadata {
                    library_key: lib_key.clone(),
                    title: row.get(0)?,
                    file_path: path.join("storage").join(lib_key).join(filename),
                    authors: None,
                    parent_key: row.get(3)?,
                    file_hash: row.get(4)?,
                    attachment_title: row.get(5)?,
                })
            })?;

            let mut items = Vec::new();
            for row in rows {
                match row {
                    Ok(item) => items.push(item),
                    Err(e) if is_lock_error(&e) => return Err(e),
                    Err(e) => log::debug!("Skipping invalid Zotero metadata row: {e}"),
                }
            }
            Ok(items)
        })?;
        log::debug!("Read {} Zotero metadata items", item_iter.len());
        Ok(item_iter)
    } else {
        Err(LibraryParsingError::SqlError(
            "Library not found!".to_string(),
        ))
    }
}

/// Given a set of `items`, set the authors metadata in-place, in the order that Zotero lists them.
/// Items with no authors in Zotero are left unchanged.
///
/// # Arguments
///
/// * `items` - The items whose metadata needs to be filled in.
/// * `library_path` - An optional override for the Zotero library directory. When `None`, the path
///   is resolved from the environment (see [`get_lib_path`]).
///
/// # Errors
///
/// * `LibraryParsingError::SqlError` if the operation failed for any items.
pub fn get_authors(
    items: &mut [ZoteroItem],
    library_path: Option<&Path>,
) -> Result<(), LibraryParsingError> {
    if let Some(path) = resolve_lib_path(library_path) {
        // For some reason, the `key` field in the `items` table (what we call `library_key`) seems
        // to not completely be a key. Specifically, there are separate keys per item depending on
        // whether you want the file path or the authors; the item metadata is stored with the file
        // path, but to get the authors, you need a different key. To save you some debugging
        // effort, here are some SQL queries that are useful here:
        //
        // ```sql
        // SELECT DISTINCT
        //   ia.path AS filePath,
        //   i.key AS authorKey,
        //   i2.key AS filePathKey
        // FROM items i
        // LEFT JOIN itemAttachments ia ON i.itemID = ia.parentItemID
        // JOIN items i2 ON ia.itemID = i2.itemID;
        // ```
        // This gives you the file path and the `key`s associated with that item's author and file path.
        //
        // ```sql
        //  SELECT c.firstName, c.lastName
        //    FROM items i
        //    JOIN itemData id ON i.itemID = id.itemID
        //    JOIN fields f ON id.fieldID = f.fieldID
        //    JOIN itemCreators ic ON i.itemID = ic.itemID
        //    JOIN creators c ON ic.creatorID = c.creatorID
        //    WHERE i.key = 'RQRBISX9'
        //    AND f.fieldName = 'title'
        //    ORDER BY ic.orderIndex;
        // ```
        // For a given (author-associated) key, this gives you the ordered first and last name pairs of
        // the authors for that paper.
        //
        // The query below combines the ideas from the above two queries, returning one row per author.
        // Institutions only have a last name, so there is no comma after it.

        let query = "
            SELECT c.lastName || COALESCE(', ' || NULLIF(c.firstName, ''), '')
            FROM items i
            JOIN itemAttachments ia ON i.itemID = ia.itemID
            JOIN itemCreators ic ON ia.parentItemID = ic.itemID
            JOIN creators c ON ic.creatorID = c.creatorID
            WHERE i.key = ?1
            ORDER BY ic.orderIndex;";

        // Collect first and assign after: `with_zotero_db` may discard an attempt.
        let all_authors = with_zotero_db(&path, |conn| {
            let mut stmt = conn.prepare(query)?;
            let mut all_authors = Vec::with_capacity(items.len());

            for item in items.iter() {
                // Zotero allows null names. A null last name makes the whole expression null, so skip
                // those authors.
                let authors = stmt
                    .query_map([&item.metadata.library_key], |row| {
                        row.get::<_, Option<String>>(0)
                    })?
                    .filter_map(Result::transpose)
                    .map(|author| author.map(|author| author.trim().to_string()))
                    .collect::<Result<Vec<_>, _>>()?;
                all_authors.push(authors);
            }

            Ok(all_authors)
        })?;

        for (item, authors) in items.iter_mut().zip(all_authors) {
            if !authors.is_empty() {
                item.metadata.authors = Some(authors);
            }
        }
    } else {
        return Err(LibraryParsingError::SqlError(
            "Library not found when fetching authors.".into(),
        ));
    }

    Ok(())
}

/// Possible outcomes for PDF parsing, with enumerated failure conditions for more granular
/// accounting.
enum ParseOutcome {
    /// PDF extraction succeeded, and the result is attached.
    Success(ZoteroItem),
    /// The PDF has no extractable text, for example because it is a scan.
    NoText {
        /// The library key of the item.
        library_key: String,
    },
    /// The item in Zotero is not a PDF, and was not parsed.
    NotPdf,
    /// The item's metadata had an invalid path.
    InvalidPath,
    /// The PDF extraction failed.
    FailedExtraction {
        /// The title of the item whose PDF failed to parse.
        title: String,
        /// The error string from the `zqa_pdftools` crate.
        error: String,
    },
    /// The PDF extraction thread panicked.
    Panic,
}

/// Parses the Zotero library, also parsing PDF files if they exist on disk. If not, we currently
/// discard those items. PDFs with no extractable text are discarded too.
///
/// # Arguments
///
/// * `event_tx` - An optional channel for [`EngineEvent`]s used for progress updates and sending a
///   summary of parsing outcomes.
/// * `store` - The vector store, used to determine which items are already present.
/// * `library_path` - An optional override for the Zotero library directory. When `None`, the path
///   is resolved from the environment (see [`get_lib_path`]).
/// * `start_from` - An optional offset for the SQL query. Useful for debugging, pagination,
///   multi-threading, etc.
/// * `limit` - Optional limit, meant to be used in conjunction with `start_from`.
///
/// # Errors
///
/// * [`LibraryParsingError::SqlError`] if reading the Zotero SQLite database fails.
/// * [`LibraryParsingError::LanceDBError`] if fetching existing items from the store fails.
/// * [`LibraryParsingError::PdfParsingError`] if sending tasks to the worker threads fails.
pub async fn parse_library<T: ZoteroStore>(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    store: &T,
    library_path: Option<&Path>,
    start_from: Option<usize>,
    limit: Option<usize>,
) -> Result<Vec<ZoteroItem>, LibraryParsingError> {
    let store_exists = store.exists().await;
    log::debug!("Library parsing: existing_store={store_exists}");
    let metadata = if store_exists {
        get_new_library_items(store, library_path).await?
    } else {
        parse_library_metadata(library_path, start_from, limit)?
    };

    let (items, _) = parse_library_items(event_tx, metadata).await?;
    Ok(items)
}

/// Extract PDF text in parallel for each item in `metadata`, emitting progress and any extraction
/// failure summary through `event_tx`.
///
/// # Arguments
///
/// * `event_tx` - An optional channel for [`EngineEvent`]s used for progress updates and sending a
///   summary of parsing outcomes.
/// * `metadata` - The library items to extract PDF text from.
///
/// # Returns
///
/// A tuple with:
/// * the successfully parsed [`ZoteroItem`]s, which all have text;
/// * the library keys of the PDFs that have no extractable text, such as scans.
///
/// # Errors
///
/// * [`LibraryParsingError::PdfParsingError`] if sending tasks to the worker threads fails.
#[allow(clippy::too_many_lines)]
pub(crate) async fn parse_library_items(
    event_tx: Option<&mpsc::Sender<EngineEvent>>,
    metadata: Vec<ZoteroItemMetadata>,
) -> Result<(Vec<ZoteroItem>, Vec<String>), LibraryParsingError> {
    // Calls (from `parse_library`, which is `pub`, and `/process`) can overlap. Numbering keeps
    // each call's progress IDs unique.
    static NEXT_PARSE_ID: AtomicUsize = AtomicUsize::new(0);

    let start_time = Instant::now();

    if metadata.is_empty() {
        log::warn!("The library seems to be empty.");

        return Ok((Vec::new(), Vec::new()));
    }

    log::info!("Found library with {} new items.", metadata.len());

    let n_threads = thread::available_parallelism()
        .unwrap_or(std::num::NonZero::<usize>::MIN)
        .get();
    log::debug!("Using {n_threads} threads");

    // Channels for sending tasks and receiving results
    let (task_tx, task_rx) = crossbeam_channel::bounded::<ZoteroItemMetadata>(metadata.len());
    let (outcome_tx, mut outcome_rx) = mpsc::unbounded_channel::<ParseOutcome>();

    let metadata_len = metadata.len();
    for item in metadata {
        task_tx.send(item).map_err(|e| {
            log::error!("Failed to send task to worker threads: {e}");
            LibraryParsingError::PdfParsingError("Channel send error".into())
        })?;
    }
    drop(task_tx);

    let handles: Vec<_> = (0..n_threads)
        .map(|_| {
            let task_rx = task_rx.clone();
            let outcome_tx = outcome_tx.clone();

            thread::spawn(move || {
                // This `recv()` is instant since the items have been sent, so blocking is fine.
                while let Ok(task) = task_rx.recv() {
                    let result = catch_unwind(AssertUnwindSafe(|| -> ParseOutcome {
                        /* Handle each ZoteroItemMetadata item. This has all the info needed to
                         * actually figure out where the file is on disk and parse it--it's here
                         * that we integrate with `pdftools` to get text out of each PDF. */
                        let Some(path_str) = task.file_path.to_str() else {
                            // Best not to try printing the file path here, give the user the
                            // library key instead.
                            log::warn!(
                                "Skipping item with invalid UTF-8 in path: {:?}",
                                task.library_key
                            );

                            return ParseOutcome::InvalidPath;
                        };

                        // TODO: Handle other formats
                        if !Path::new(path_str)
                            .extension()
                            .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
                        {
                            log::warn!("Path {path_str} is not a PDF file.");
                            return ParseOutcome::NotPdf;
                        }

                        log::debug!("Processing {path_str}");

                        // Zotero's hash may not match the file on disk, so store the hash of the
                        // file that is parsed here.
                        let file_hash = hash_file(&task.file_path).ok();

                        match extract_text(path_str) {
                            Ok(content) if content.text_content.trim().is_empty() => {
                                log::warn!("No text in PDF {path_str}");
                                ParseOutcome::NoText {
                                    library_key: task.library_key,
                                }
                            }
                            Ok(content) => ParseOutcome::Success(ZoteroItem {
                                metadata: ZoteroItemMetadata {
                                    file_hash: file_hash.or(task.file_hash),
                                    ..task
                                },
                                text: content.text_content,
                            }),
                            Err(e) => {
                                log::warn!(
                                    "Failed to parse PDF for item {} with path {}: {}",
                                    task.library_key,
                                    path_str,
                                    e
                                );
                                ParseOutcome::FailedExtraction {
                                    title: task.title,
                                    error: e.to_string(),
                                }
                            }
                        }
                    }))
                    .unwrap_or_else(|_| {
                        log::error!("Thread panicked while processing item");
                        ParseOutcome::Panic
                    });

                    // The receiver only closes if `parse_library` was cancelled, so nobody wants the rest.
                    if outcome_tx.send(result).is_err() {
                        break;
                    }
                }
            })
        })
        .collect();
    drop(outcome_tx);

    let progress_id = format!(
        "parse-library-{}",
        NEXT_PARSE_ID.fetch_add(1, atomic::Ordering::Relaxed)
    );
    EngineEvent::ProgressStart {
        id: progress_id.clone(),
        label: "Parsing Zotero library".into(),
        total: Some(metadata_len as u64),
    }
    .maybe_send(event_tx)
    .await;

    #[allow(clippy::items_after_statements, reason = "locality of behavior")]
    const FAILED_EXTRACTION_SAMPLE_COUNT: usize = 5;
    let mut results: Vec<ZoteroItem> = Vec::new();
    let mut extraction_failure_samples = Vec::with_capacity(FAILED_EXTRACTION_SAMPLE_COUNT);
    let mut completed = 0;

    // Failure type counts
    let mut no_text_keys = Vec::new();
    let mut not_pdf = 0;
    let mut invalid_path = 0;
    let mut panicked_thread = 0;
    let mut failed_extraction = 0;

    while let Some(item) = outcome_rx.recv().await {
        match item {
            ParseOutcome::Success(item) => results.push(item),
            ParseOutcome::NoText { library_key } => no_text_keys.push(library_key),
            ParseOutcome::NotPdf => not_pdf += 1,
            ParseOutcome::InvalidPath => invalid_path += 1,
            ParseOutcome::Panic => panicked_thread += 1,
            ParseOutcome::FailedExtraction { title, error } => {
                if extraction_failure_samples.len() < FAILED_EXTRACTION_SAMPLE_COUNT {
                    extraction_failure_samples.push(format!("\t\t{title}: {error}"));
                }

                failed_extraction += 1;
            }
        }

        completed += 1;
        EngineEvent::ProgressUpdate {
            id: progress_id.clone(),
            completed,
        }
        .maybe_send(event_tx)
        .await;
    }

    EngineEvent::ProgressComplete { id: progress_id }
        .maybe_send(event_tx)
        .await;

    for handle in handles {
        if let Err(e) = handle.join() {
            log::error!("Thread panicked: {e:?}");
        }
    }

    let end_time = Instant::now();
    let elapsed_time = (end_time - start_time).as_secs();
    let minutes = elapsed_time / 60;
    let seconds = elapsed_time % 60;

    log::info!(
        "Parsed {} items from library in {}min {}s.",
        results.len(),
        minutes,
        seconds
    );

    let fail_count = metadata_len - results.len();
    if fail_count == 0 {
        log::info!("There were no errors during parsing.");
    } else {
        log::warn!("{fail_count} items could not be parsed.");

        let mut summary = format!("{fail_count} items could not be parsed:");

        for (count, reason) in [
            (no_text_keys.len(), "had no extractable text"),
            (not_pdf, "were not PDFs"),
            (invalid_path, "had invalid file paths"),
            (panicked_thread, "had unexpected errors"),
            (
                failed_extraction,
                "had PDFs whose content couldn't be extracted",
            ),
        ] {
            if count > 0 {
                let _ = write!(summary, "\n\t{count} failed because they {reason}.");
            }
        }

        if failed_extraction > 0 {
            let _ = write!(summary, "\n{}", extraction_failure_samples.join("\n"));
        }
        let _ = write!(summary, "\n\n");

        EngineEvent::Warning { message: summary }
            .maybe_send(event_tx)
            .await;
    }

    Ok((results, no_text_keys))
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use arrow_array::Int32Array;
    use arrow_schema::{ArrowError, DataType, Field, Schema};
    use dotenv::dotenv;
    use zqa_macros::{test_eq, test_ok};
    use zqa_rag::config::VoyageAIConfig;
    use zqa_rag::constants::{
        DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
    };
    use zqa_rag::embedding::common::EmbeddingProviderConfig;

    use super::*;
    use crate::LanceZoteroStore;
    use crate::common::setup_logger;
    use crate::common::test_support::make_zotero_item;

    #[test]
    fn test_try_from_row_and_item_set_reject_invalid_batches() {
        // Missing required `title` column returns `SchemaError`.
        let missing_title = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("library_key", DataType::Utf8, false),
                Field::new("file_path", DataType::Utf8, false),
                Field::new("parent_key", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["K1"])),
                Arc::new(StringArray::from(vec!["/tmp/a.pdf"])),
                Arc::new(StringArray::from(vec!["P1"])),
            ],
        )
        .unwrap();
        assert!(matches!(
            ZoteroItemMetadata::try_from_row(&missing_title, 0),
            Err(ArrowError::SchemaError(_))
        ));

        // Wrong Arrow type for `title` returns `CastError`.
        let wrong_type = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("library_key", DataType::Utf8, false),
                Field::new("title", DataType::Int32, false),
                Field::new("file_path", DataType::Utf8, false),
                Field::new("parent_key", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["K1"])),
                Arc::new(Int32Array::from(vec![42])),
                Arc::new(StringArray::from(vec!["/tmp/a.pdf"])),
                Arc::new(StringArray::from(vec!["P1"])),
            ],
        )
        .unwrap();
        assert!(matches!(
            ZoteroItemMetadata::try_from_row(&wrong_type, 0),
            Err(ArrowError::CastError(_))
        ));

        // Null in required column returns `InvalidArgumentError`.
        let null_required = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("library_key", DataType::Utf8, true),
                Field::new("title", DataType::Utf8, false),
                Field::new("file_path", DataType::Utf8, false),
                Field::new("parent_key", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec![None::<&str>])),
                Arc::new(StringArray::from(vec!["Paper"])),
                Arc::new(StringArray::from(vec!["/tmp/a.pdf"])),
                Arc::new(StringArray::from(vec!["P1"])),
            ],
        )
        .unwrap();
        assert!(matches!(
            ZoteroItemMetadata::try_from_row(&null_required, 0),
            Err(ArrowError::InvalidArgumentError(_))
        ));

        // Valid required columns with missing optional columns succeed, while out-of-bounds row
        // and missing `pdf_text` fail cleanly.
        let metadata_only = RecordBatch::try_new(
            Arc::new(Schema::new(vec![
                Field::new("library_key", DataType::Utf8, false),
                Field::new("title", DataType::Utf8, false),
                Field::new("file_path", DataType::Utf8, false),
                Field::new("parent_key", DataType::Utf8, false),
            ])),
            vec![
                Arc::new(StringArray::from(vec!["K1"])),
                Arc::new(StringArray::from(vec!["Paper"])),
                Arc::new(StringArray::from(vec!["/tmp/a.pdf"])),
                Arc::new(StringArray::from(vec!["P1"])),
            ],
        )
        .unwrap();
        let meta = ZoteroItemMetadata::try_from_row(&metadata_only, 0).unwrap();
        test_eq!(meta.library_key, "K1");
        test_eq!(meta.file_hash, None);
        test_eq!(meta.attachment_title, None);
        assert!(matches!(
            ZoteroItemMetadata::try_from_row(&metadata_only, 1),
            Err(ArrowError::InvalidArgumentError(_))
        ));
        assert!(matches!(
            ZoteroItemSet::try_from(vec![metadata_only]),
            Err(ArrowError::SchemaError(_))
        ));
    }

    #[test]
    fn test_library_fetching_works() {
        dotenv().ok();
        // Read the toy library shipped in `assets/` rather than a real `~/Zotero`, so this does not
        // depend on the developer's library (which may be locked by a running Zotero app).
        let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("Zotero");
        let library_items = parse_library_metadata(Some(&library_path), None, None);

        test_ok!(library_items);
        let items = library_items.unwrap();
        // The toy library has 11 PDFs with a parent item, 4 of which have trashed parents in
        // `deletedItems`. Two of the remaining papers have two PDFs each, and each PDF is an item.
        test_eq!(items.len(), 7);
        for trashed_key in ["7R5XZ5PX", "8X6T78H3", "CHGD46GY", "NMMHW8DU"] {
            assert!(
                !items.iter().any(|item| item.library_key == trashed_key),
                "Trashed parent item {trashed_key} should be excluded"
            );
        }

        // Trashing an attachment directly should also exclude it from metadata results.
        let tmp = tempfile::tempdir().unwrap();
        let copy_path = tmp.path().join("zotero.sqlite");
        std::fs::copy(library_path.join("zotero.sqlite"), &copy_path).unwrap();
        let conn = Connection::open(&copy_path).unwrap();
        let trashed_attachment = &items[0].library_key;
        conn.execute(
            "INSERT INTO deletedItems (itemID) SELECT itemID FROM items WHERE key = ?1",
            [trashed_attachment],
        )
        .unwrap();
        drop(conn);

        let after_trashing = parse_library_metadata(Some(tmp.path()), None, None).unwrap();
        test_eq!(after_trashing.len(), 6);
        assert!(
            !after_trashing
                .iter()
                .any(|item| item.library_key == *trashed_attachment),
            "Trashed attachment {trashed_attachment} should be excluded"
        );
    }

    #[test]
    fn test_library_fetching_works_while_locked() {
        let assets = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("Zotero");
        let unlocked = parse_library_metadata(Some(&assets), None, None).unwrap();

        // An awkward directory name, plus invalid UTF-8 on Linux. APFS rejects file names that are
        // not valid UTF-8, and Windows paths are not byte strings.
        let dir = tempfile::tempdir().unwrap();
        #[cfg(target_os = "linux")]
        let dir_name =
            <std::ffi::OsStr as std::os::unix::ffi::OsStrExt>::from_bytes(b"Zotero #1 %20\xff");
        #[cfg(not(target_os = "linux"))]
        let dir_name = std::ffi::OsStr::new("Zotero #1 %20");
        let library_path = dir.path().join(dir_name);
        std::fs::create_dir(&library_path).unwrap();
        std::fs::copy(
            assets.join("zotero.sqlite"),
            library_path.join("zotero.sqlite"),
        )
        .unwrap();

        // Recent writes also block unlocked reads, so age the file to test each guard on its own.
        let age_file = || {
            File::options()
                .write(true)
                .open(library_path.join("zotero.sqlite"))
                .unwrap()
                .set_modified(SystemTime::now() - Duration::from_mins(1))
                .unwrap();
        };

        // Hold the lock the way a running Zotero does, with a write in progress. The small cache
        // makes SQLite spill uncommitted pages into the database file.
        let zotero = Connection::open(library_path.join("zotero.sqlite")).unwrap();
        zotero
            .execute_batch(
                "PRAGMA locking_mode = EXCLUSIVE; PRAGMA cache_size = 1; BEGIN EXCLUSIVE;
                 UPDATE itemDataValues SET value = value || ' (uncommitted)';",
            )
            .unwrap();
        age_file();

        // Checked only on Linux. Apple's system SQLite doesn't spill these pages despite the small
        // cache, so on macOS the database file holds only committed data and the guard has nothing
        // to reject.
        #[cfg(target_os = "linux")]
        assert!(parse_library_metadata(Some(&library_path), None, None).is_err());

        zotero.execute_batch("ROLLBACK; BEGIN EXCLUSIVE;").unwrap();
        age_file();

        let start = Instant::now();
        let locked = parse_library_metadata(Some(&library_path), None, None).unwrap();
        assert!(start.elapsed() < Duration::from_secs(1));
        test_eq!(locked, unlocked);

        // Items are equal if their keys match, so check separately that these are the committed titles.
        let titles = |items: &[ZoteroItemMetadata]| -> Vec<String> {
            items.iter().map(|item| item.title.clone()).collect()
        };
        test_eq!(titles(&locked), titles(&unlocked));

        let mut items: Vec<ZoteroItem> = locked
            .into_iter()
            .map(|metadata| ZoteroItem {
                metadata,
                text: String::new(),
            })
            .collect();
        test_ok!(get_authors(&mut items, Some(&library_path)));
        assert!(items.iter().any(|item| item.metadata.authors.is_some()));

        // Zotero 10 uses WAL mode, where committed changes stay in the `-wal` file until a
        // checkpoint. The read must include them. Switching modes just wrote the main file, so the
        // read also has to wait out the recent-write guard rather than give up.
        zotero
            .execute_batch(
                "COMMIT; PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0;
                 UPDATE itemDataValues SET value = value || ' (in WAL)';",
            )
            .unwrap();
        let in_wal = parse_library_metadata(Some(&library_path), None, None).unwrap();
        test_eq!(in_wal.len(), unlocked.len());
        assert!(in_wal.iter().all(|item| item.title.ends_with(" (in WAL)")));
    }

    /// Test that on CI, the toy library is loaded instead of searching for a non-existent "real"
    /// library. The "toy" library is a real Zotero library copied over to the `assets/` directory,
    /// but only contains 10 papers, so that the other tests can run much faster.
    ///
    /// This is never meant to run on CI! Use this locally to ensure that the `get_lib_path`
    /// function correctly handles CI instead, by removing the `#[ignore]` and adding a `FAKE_CI`
    /// variable to your `.env`. The value of this does not matter, it just has to exist.
    #[test]
    #[ignore = "This test is meant to be run locally only"]
    fn test_toy_library_loaded_in_ci() {
        dotenv().ok();

        if env::var("FAKE_CI").is_ok() {
            let lib_path = temp_env::with_vars([("CI", Some("true"))], get_lib_path);

            assert!(lib_path.is_some());
            let lib_path = lib_path.unwrap();
            assert!(lib_path.to_str().unwrap().contains("zqa"));

            let library_items = parse_library_metadata(None, None, None);
            test_ok!(library_items);

            let items = library_items.unwrap();
            assert_ne!(items, [] as [ZoteroItemMetadata; 0]);
            assert_eq!(items.len(), 10);
        } else {
            panic!(concat!(
                "You have enabled `test_toy_library_loaded_in_ci`, but ",
                "have not set the `FAKE_CI` variable. This is not valid."
            ));
        }
    }

    #[tokio::test]
    #[allow(
        clippy::too_many_lines,
        reason = "the success and failure cases share the store setup"
    )]
    async fn test_parse_library() {
        // Check the titles/authors are in the expected order and pairs.
        // The parsing might change; we only care about keywords
        const EXPECTED_TITLES: [&str; 5] = [
            "Learning Rate Curriculum",
            "Online Learning Rate Adaptation",
            "Learning by Doing Something Else",
            "ART 2A",
            "Competitive plasticity",
        ];
        let expected_authors = [
            vec!["Croitoru", "Ristea", "Ionescu", "Sebe"],
            vec!["Baydin", "Cornish", "Rubio", "Schmidt", "Wood"],
            vec!["Schilling", "Vidal", "Ployhart", "Marangoni"],
            vec!["Carpenter", "Grossberg", "Rosen"],
            vec!["Rossum", "Pache"],
        ];

        dotenv().ok();
        let _ = setup_logger(log::LevelFilter::Info);

        let tmp = tempfile::tempdir().unwrap();
        let db_uri = tmp
            .path()
            .join("lancedb-table")
            .to_str()
            .unwrap()
            .to_string();

        // Pin the store to an isolated temp URI and read the toy library shipped in `assets/`, so
        // this test touches no process-global `LANCEDB_URI`/`CI` state (parallel-safe) and does not
        // depend on a real `~/Zotero` that may be locked by a running Zotero app.
        let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("assets")
            .join("Zotero");

        let embedding_config = EmbeddingProviderConfig::VoyageAI(VoyageAIConfig {
            embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            api_key: env::var("VOYAGE_AI_API_KEY").expect("VOYAGE_AI_API_KEY not set"),
            reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        });
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("library_key", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("pdf_text", arrow_schema::DataType::Utf8, false),
        ]));
        let store = LanceZoteroStore::from_schema(embedding_config, schema).with_uri(&db_uri);

        // Nothing reads events until parsing returns, so the channel has to hold all of them.
        let (event_tx, mut event_rx) = mpsc::channel(256);
        let items = parse_library(
            Some(&event_tx),
            &store,
            Some(&library_path),
            Some(0),
            Some(7),
        )
        .await;
        test_ok!(items);

        let mut items = items.unwrap();
        assert!(!items.is_empty());
        test_eq!(items.len(), 7);

        let Ok(EngineEvent::ProgressStart {
            id, total: Some(7), ..
        }) = event_rx.try_recv()
        else {
            panic!("parsing should start a progress bar for 7 items");
        };

        for expected in 1..=7 {
            let Ok(EngineEvent::ProgressUpdate {
                id: update_id,
                completed,
            }) = event_rx.try_recv()
            else {
                panic!("expected progress update {expected}");
            };

            test_eq!(update_id, id);
            test_eq!(completed, expected);
        }

        assert!(matches!(
            event_rx.try_recv(),
            Ok(EngineEvent::ProgressComplete { id: complete_id }) if complete_id == id
        ));

        // Every item parsed, so no failure summary follows.
        assert!(event_rx.try_recv().is_err());

        // Now fetch authors from the Zotero DB
        let authors_result = get_authors(&mut items, Some(&library_path));
        test_ok!(authors_result);

        let mut found_bits = 0;

        for item in &items {
            assert!(item.metadata.authors.is_some());

            let authors = item.metadata.authors.as_ref().unwrap();
            let idx = EXPECTED_TITLES
                .iter()
                .enumerate()
                .find(|(_, title)| item.metadata.title.contains(**title));

            if let Some((idx, _)) = idx {
                for expected_author in &expected_authors[idx] {
                    assert!(
                        authors.iter().any(|a| a.contains(expected_author)),
                        "Author {expected_author} not found in {authors:?}"
                    );
                }

                // At this point, all checks have passed, so mark it as found
                found_bits |= 1 << idx;
            }
        }

        test_eq!(found_bits, 0b11111);

        // Without an explicit sort, SQLite returns this paper's authors in a different order.
        let mut ordered = [make_zotero_item("8X6T78H3", "SCF7NST2", "")];
        test_ok!(get_authors(&mut ordered, Some(&library_path)));
        test_eq!(
            ordered[0].metadata.authors.as_deref().unwrap(),
            [
                "Mehendale, Shlok",
                "Challa, Aditya",
                "Yedida, Rahul",
                "Danda, Sravan",
                "Sarkar, Santonu",
                "Saha, Snehanshu"
            ]
        );

        // Without the `storage` directory every PDF is missing, so each item fails extraction.
        // Restore trashed items in the copy so 7 items fail and exercise the 5-sample cap.
        let no_pdfs_path = tmp.path().join("Zotero");
        std::fs::create_dir(&no_pdfs_path).unwrap();
        std::fs::copy(
            library_path.join("zotero.sqlite"),
            no_pdfs_path.join("zotero.sqlite"),
        )
        .unwrap();
        Connection::open(no_pdfs_path.join("zotero.sqlite"))
            .unwrap()
            .execute("DELETE FROM deletedItems", [])
            .unwrap();

        // A paper with no authors doesn't keep the others from getting theirs.
        let no_authors_key = items[0].metadata.parent_key.clone();
        Connection::open(no_pdfs_path.join("zotero.sqlite"))
            .unwrap()
            .execute(
                "DELETE FROM itemCreators WHERE itemID = (SELECT itemID FROM items WHERE key = ?1)",
                [&no_authors_key],
            )
            .unwrap();

        for item in &mut items {
            item.metadata.authors = None;
        }

        test_ok!(get_authors(&mut items, Some(&no_pdfs_path)));
        for item in &items {
            let has_authors = item.metadata.parent_key != no_authors_key;
            test_eq!(item.metadata.authors.is_some(), has_authors);
        }

        // Authors with only a last name, such as institutions, are listed without a comma.
        Connection::open(no_pdfs_path.join("zotero.sqlite"))
            .unwrap()
            .execute_batch(
                "UPDATE creators SET firstName = '' WHERE lastName = 'Mehendale';
                 UPDATE creators SET firstName = NULL WHERE lastName = 'Challa';",
            )
            .unwrap();
        test_ok!(get_authors(&mut ordered, Some(&no_pdfs_path)));
        test_eq!(
            ordered[0].metadata.authors.as_deref().unwrap()[..3],
            ["Mehendale", "Challa", "Yedida, Rahul"]
        );

        let expected_failed_titles: Vec<String> =
            parse_library_metadata(Some(&no_pdfs_path), Some(0), Some(7))
                .unwrap()
                .into_iter()
                .map(|item| item.title)
                .collect();

        let no_pdf_items = parse_library(
            Some(&event_tx),
            &store,
            Some(&no_pdfs_path),
            Some(0),
            Some(7),
        )
        .await;
        test_ok!(no_pdf_items);
        assert!(no_pdf_items.unwrap().is_empty());

        let warnings: Vec<_> = std::iter::from_fn(|| event_rx.try_recv().ok())
            .filter_map(|event| match event {
                EngineEvent::Warning { message } => Some(message),
                _ => None,
            })
            .collect();

        test_eq!(warnings.len(), 1);
        assert!(warnings[0].starts_with("7 items could not be parsed:"));
        assert!(
            warnings[0]
                .contains("7 failed because they had PDFs whose content couldn't be extracted.")
        );
        test_eq!(warnings[0].matches("\n\t\t").count(), 5);

        // Each sampled error names the item it came from.
        for sample in warnings[0].split("\n\t\t").skip(1) {
            assert!(
                expected_failed_titles
                    .iter()
                    .any(|title| sample.starts_with(&format!("{title}: "))),
                "sample does not start with an item title: {sample}"
            );
        }
    }
}
