//! Command handlers for library-related tasks

use std::fmt::Write;
use std::fs;
use std::io::ErrorKind;
use std::num::NonZeroUsize;

use tokio::sync::oneshot;
use zqa_rag::vector::checkhealth::HealthCheckStatus;
use zqa_rag::vector::doctor::doctor as rag_doctor;

use crate::cli::errors::CLIError;
use crate::common::Context;
use crate::io::{EngineEvent, StyledSpan, TextStyle};
use crate::state::get_state_dir;
use crate::store::common::ZoteroStore;
use crate::update_indices_or_warn;
use crate::utils::arrow::{ArrowError, library_to_arrow};
use crate::utils::library::{
    ZoteroItemMetadata, filter_new_library_items, find_changed_items, parse_library_items,
    parse_library_metadata, refresh_stale_metadata, remove_stale_library_items,
    save_items_with_same_text,
};

/// Emit table statistics for the current LanceDB database.
///
/// # Arguments
///
/// * `ctx` - The application context, including the store and event sender.
///
/// # Returns
///
/// `Ok(())` if event publication completed without error.
///
/// # Errors
///
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn handle_stats_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    match ctx.store.get_metadata().await {
        Ok(stats) => {
            ctx.emit(EngineEvent::Text {
                message: format!("{stats}\n"),
            })
            .await?;
        }
        Err(e) => {
            ctx.emit(EngineEvent::Error {
                message: format!("Could not get database statistics: {e}\n"),
            })
            .await?;
        }
    }

    Ok(())
}

/// Choose up to `limit` of the new `items` to attempt, starting after the last one that a limited
/// run attempted and wrapping around at the end.
///
/// Failed items stay in `items`, so always starting from the front would let them block the rest.
/// The last attempted key is kept in the state directory until a run reaches the end of `items`.
/// It is saved before the items are attempted, so a run that crashes doesn't block the next one.
///
/// # Arguments
///
/// * `items` - The Zotero items that are not in the store.
/// * `limit` - The maximum number of items to return.
///
/// # Returns
///
/// The items to attempt, ordered by library key from the starting point.
///
/// # Errors
///
/// * [`CLIError::StateDirError`] if the state directory cannot be located.
/// * [`CLIError::IOError`] if the cursor file cannot be read, written, or removed.
fn take_next_items(
    mut items: Vec<ZoteroItemMetadata>,
    limit: usize,
) -> Result<Vec<ZoteroItemMetadata>, CLIError> {
    let state_dir = get_state_dir()?;
    let cursor_path = state_dir.join("process_cursor");

    let last_key = match fs::read_to_string(&cursor_path) {
        Ok(key) => key,
        Err(e) if e.kind() == ErrorKind::NotFound => String::new(),
        Err(e) => return Err(e.into()),
    };

    // Indexed items drop out of `items` between runs, so a saved position would skip some.
    items.sort_unstable_by(|a, b| a.library_key.cmp(&b.library_key));
    let start = items.partition_point(|item| item.library_key <= last_key);
    let reaches_end = items.len() - start <= limit;

    items.rotate_left(start);
    items.truncate(limit);

    if reaches_end {
        match fs::remove_file(&cursor_path) {
            Err(e) if e.kind() != ErrorKind::NotFound => return Err(e.into()),
            _ => {}
        }
    } else if let Some(last) = items.last() {
        fs::create_dir_all(&state_dir)?;
        fs::write(&cursor_path, &last.library_key)?;
    }

    Ok(items)
}

/// Process the user's Zotero library into the LanceDB-backed retrieval store.
///
/// This parses the library, extracts text from each file, generates embeddings, and stores the
/// records in LanceDB. Items that could not be embedded are not stored, so a later `/process` picks
/// them up again. PDFs with no extractable text are not stored either, and a row that already
/// exists for one is deleted, since it can't answer a search but can crowd out papers that do.
/// Before parsing, rows whose attachment is no longer in the Zotero library are deleted (see
/// [`remove_stale_library_items`]), and rows whose metadata changed in Zotero are updated without
/// parsing the PDF again (see [`refresh_stale_metadata`]). PDFs that changed since they were stored
/// are parsed again, and embedded again only if their text is different (see [`find_changed_items`]
/// and [`save_items_with_same_text`]). Until that succeeds, their old rows are kept. Rows that were
/// updated or added are then added to the existing search indices.
///
/// If deleting rows, refreshing metadata, or updating the indices fails, a warning is emitted and
/// processing continues. If the library or the stored items can't be read, or the parsed items can't
/// be embedded or saved, an error is emitted and processing stops. A later run then retries the
/// items that were not saved.
///
/// # Arguments
///
/// * `limit` - The maximum number of new or changed items to attempt, or `None` for all of them.
/// * `ctx` - The application context, including the store, configuration, and event sender.
///
/// # Returns
///
/// `Ok(())` if processing completed or the user declined to continue.
///
/// # Errors
///
/// * [`CLIError::ChannelSendError`] if the event receiver is closed.
/// * [`CLIError::ChannelRecvError`] if the confirmation prompt reply channel is dropped.
/// * [`CLIError::ArrowError`] if PDF parsing fails with a worker-channel error.
/// * [`CLIError::StateDirError`] or [`CLIError::IOError`] if [`take_next_items`] fails.
#[allow(
    clippy::too_many_lines,
    reason = "linear pipeline of processing steps and event emissions"
)]
pub(crate) async fn handle_process_cmd(
    limit: Option<NonZeroUsize>,
    ctx: &mut Context,
) -> Result<(), CLIError> {
    const WARNING_THRESHOLD: usize = 100;

    let library_path = ctx.path_options.library_path.as_deref();
    let library_items = match parse_library_metadata(library_path, None, None) {
        Ok(items) => items,
        Err(parse_err) => {
            ctx.emit(EngineEvent::Error {
                message: format!("Could not parse library metadata: {parse_err}\n"),
            })
            .await?;
            return Ok(());
        }
    };

    let mut changed_keys = Vec::new();
    let item_metadata = if ctx.store.exists().await {
        match remove_stale_library_items(&ctx.store, &library_items).await {
            Ok(0) => {}
            Ok(removed) => {
                let message = if removed == 1 {
                    "Removed 1 item that is no longer in your Zotero library.\n".into()
                } else {
                    format!("Removed {removed} items that are no longer in your Zotero library.\n")
                };
                ctx.emit(EngineEvent::StatusUpdate { message }).await?;
            }
            Err(e) => {
                ctx.emit(EngineEvent::Warning {
                    message: format!(
                        "Could not remove items deleted from your Zotero library: {e}\n"
                    ),
                })
                .await?;
            }
        }

        // Reading these scans every row, so share them between the steps below. The refresh doesn't
        // change which items are stored.
        let stored = match ctx.store.existing_item_metadata().await {
            Ok(items) => items,
            Err(e) => {
                ctx.emit(EngineEvent::Error {
                    message: format!("Could not read the stored items: {e}\n"),
                })
                .await?;
                return Ok(());
            }
        };

        match refresh_stale_metadata(ctx.event_tx.as_ref(), &ctx.store, &stored, &library_items)
            .await
        {
            Ok(0) => {}
            // Updated rows drop out of the indices, so add them back now: the user can still decline
            // to parse the new items.
            Ok(_) => update_indices_or_warn(&ctx.store, ctx).await?,
            Err(e) => {
                ctx.emit(EngineEvent::Warning {
                    message: format!("Failed to update metadata from Zotero: {e}\n"),
                })
                .await?;
            }
        }

        let changed = find_changed_items(ctx.event_tx.as_ref(), &stored, &library_items).await;
        changed_keys = changed
            .iter()
            .map(|item| item.library_key.clone())
            .collect();

        let mut to_parse = filter_new_library_items(&stored, library_items);
        to_parse.extend(changed);
        to_parse
    } else {
        library_items
    };

    let total = item_metadata.len();
    let attempted = limit.map_or(total, |limit| limit.get().min(total));

    if attempted >= WARNING_THRESHOLD {
        let (tx, rx) = oneshot::channel();
        ctx.emit(EngineEvent::Confirm {
            message: format!(
                "Parsing {attempted} new or changed items may take a while. Continue?"
            ),
            reply: tx,
            default: true,
        })
        .await?;

        if !rx.await? {
            return Ok(());
        }
    }

    let item_metadata = take_next_items(item_metadata, attempted)?;
    let (items, no_text_keys) = parse_library_items(ctx.event_tx.as_ref(), item_metadata)
        .await
        .map_err(ArrowError::from)?;
    log::info!("Finished parsing library items.");

    let (items, same_text) = match save_items_with_same_text(&ctx.store, items, &changed_keys).await
    {
        Ok(t) => t,
        Err(e) => {
            ctx.emit(EngineEvent::Error {
                message: format!("Could not update items whose PDF changed: {e}\n"),
            })
            .await?;

            return Ok(());
        }
    };

    let (batch, failed_idx) = match library_to_arrow(&items, &ctx.store.get_embedding_config()) {
        Ok(t) => t,
        Err(e) => {
            ctx.emit(EngineEvent::Error {
                message: format!("Parsing library failed: {e}\n"),
            })
            .await?;

            return Ok(());
        }
    };

    let indexed = batch.num_rows();

    if let Err(e) = ctx.store.upsert_batches(vec![batch]).await {
        ctx.emit(EngineEvent::Error {
            message: format!("Parsing library failed: {e}\n"),
        })
        .await?;

        return Ok(());
    }

    // Upserting creates the table if there was none, so this can only run after it.
    if let Err(e) = ctx.store.delete_by_library_keys(&no_text_keys).await {
        ctx.emit(EngineEvent::Warning {
            message: format!("Could not remove stored items that have no text: {e}\n"),
        })
        .await?;
    }

    if indexed + same_text > 0 {
        update_indices_or_warn(&ctx.store, ctx).await?;
    }

    if !failed_idx.is_empty() {
        let num_failed = failed_idx.len();
        let mut summary = format!(
            "{num_failed} items could not be embedded and were not saved. A later run will retry them:"
        );
        let failed_items_sample = failed_idx
            .iter()
            .take(5)
            .map(|&idx| items[idx].metadata.title.as_str());

        for title in failed_items_sample {
            let _ = write!(summary, "\n\t{title}");
        }
        let _ = write!(summary, "\n\n");

        ctx.emit(EngineEvent::Warning { message: summary }).await?;
    }

    if attempted < total {
        ctx.emit(EngineEvent::StatusUpdate {
            message: format!(
                "Indexed {} of {total} new or changed items. Run '/process {attempted}' to continue.\n",
                indexed + same_text
            ),
        })
        .await?;
    } else if failed_idx.is_empty() {
        ctx.emit(EngineEvent::StatusUpdate {
            message: "Successfully parsed library!\n".into(),
        })
        .await?;
    }

    Ok(())
}

/// Remove duplicate rows from the LanceDB table.
///
/// # Arguments
///
/// * `ctx` - The application context, including the store and event sender.
///
/// # Returns
///
/// `Ok(())` if the deduplication result or error was passed to the event sender.
///
/// # Errors
///
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn handle_dedup_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    let result = ctx.store.dedup_by_title().await;

    match result {
        Ok(count) => {
            ctx.emit(EngineEvent::Text {
                message: format!("Deduped {count} rows\n"),
            })
            .await?;
        }
        Err(e) => {
            // Avoid terminating CLI
            ctx.emit(EngineEvent::Error {
                message: format!("Deduplication failed: {e}\n"),
            })
            .await?;
        }
    }

    Ok(())
}

/// Create or update the LanceDB indices used by retrieval.
///
/// # Arguments
///
/// * `ctx` - The application context, including the store and event sender.
///
/// # Returns
///
/// `Ok(())` if the index update and event publication completed without a channel error.
/// Index-creation failures are reported as error events.
///
/// # Errors
///
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn handle_index_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    ctx.emit(EngineEvent::StatusUpdate {
        message: "Updating indices. This may take a while depending on how many items need to be added.\n"
            .into(),
    })
    .await?;

    if let Err(e) = ctx.store.create_or_update_indices().await {
        ctx.emit(EngineEvent::Error {
            message: format!("Failed to update indexes: {e}\n"),
        })
        .await?;
        return Ok(());
    }

    ctx.emit(EngineEvent::StatusUpdate {
        message: "Done! You should verify the indices exist with /checkhealth.\n".into(),
    })
    .await?;

    Ok(())
}

/// Run health checks against the LanceDB database and emit the results.
///
/// # Arguments
///
/// * `ctx` - The application context, including the store and event sender.
///
/// # Returns
///
/// `Ok(())` if health-check event publication completed without error.
///
/// # Errors
///
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn handle_checkhealth_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    let report = ctx.store.health_check().await.report();
    let title = StyledSpan {
        text: "Vector Store Health Check Results\n".into(),
        style: TextStyle::Heading,
    };
    let lines = report.into_iter().map(|line| StyledSpan {
        text: format!("{}\n", line.text),
        style: match line.status {
            HealthCheckStatus::Pass => TextStyle::Success,
            HealthCheckStatus::Info => TextStyle::Plain,
            HealthCheckStatus::Warn => TextStyle::Warning,
            HealthCheckStatus::Fail => TextStyle::Error,
        },
    });

    ctx.emit(EngineEvent::StyledText {
        spans: std::iter::once(title).chain(lines).collect(),
    })
    .await?;

    Ok(())
}

/// Run database diagnostics and explain how to fix any issues found.
///
/// # Arguments
///
/// * `ctx` - The application context, including the store, configuration, and event sender.
///
/// # Returns
///
/// `Ok(())` if diagnostics completed successfully.
///
/// # Errors
///
/// * Returns a [`CLIError`] if the event receiver is closed.
///
/// Diagnostic failures are reported as error events.
pub(crate) async fn handle_doctor_cmd(ctx: &mut Context) -> Result<(), CLIError> {
    let diagnoses = match rag_doctor(ctx.store.backend()).await {
        Ok(diagnoses) => diagnoses,
        Err(e) => {
            ctx.emit(EngineEvent::Error {
                message: format!("{e}\n"),
            })
            .await?;

            return Ok(());
        }
    };

    let label = |label: &str, style, message: String| {
        [
            StyledSpan {
                text: label.into(),
                style,
            },
            StyledSpan {
                text: format!(" {message}\n"),
                style: TextStyle::Plain,
            },
        ]
    };
    let mut spans = Vec::new();

    for diagnosis in diagnoses {
        spans.extend(label("symptom:", TextStyle::Warning, diagnosis.symptom));

        if let Some(help) = diagnosis.help {
            spans.extend(label("help:", TextStyle::Success, help));
        }
    }

    spans.push(StyledSpan {
        text: "Analysis completed.\n".into(),
        style: TextStyle::Plain,
    });
    ctx.emit(EngineEvent::StyledText { spans }).await?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::num::NonZeroUsize;

    use arrow_array::cast::AsArray;
    use arrow_array::types::Float32Type;
    use zqa_macros::{test_eq, test_ok};
    use zqa_macros_proc::retry;
    use zqa_pdftools::parse::extract_text;
    use zqa_rag::vector::backends::backend::VectorBackend;

    use super::{handle_checkhealth_cmd, handle_index_cmd, handle_stats_cmd};
    use crate::common::test_support::{TestPaths, capture_events, make_zotero_item};
    use crate::io::EngineEvent;
    use crate::store::common::ZoteroStore;
    use crate::utils::arrow::{DbFields, library_to_arrow_with_embeddings};
    use crate::utils::library::{ZoteroItem, ZoteroItemMetadata, parse_library_metadata};

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_process_and_stats() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let library = paths.path_options.library_path.as_deref().unwrap();
        let cursor_path = paths.dir.path().join("process_cursor");
        let limit = NonZeroUsize::new(1);

        let mut keys: Vec<_> = parse_library_metadata(Some(library), None, None)
            .unwrap()
            .into_iter()
            .map(|item| item.library_key)
            .collect();
        keys.sort_unstable();

        // Without the `storage` directory, every PDF is missing, so every item fails.
        let broken_library = tempfile::tempdir().unwrap();
        std::fs::copy(
            library.join("zotero.sqlite"),
            broken_library.path().join("zotero.sqlite"),
        )
        .unwrap();

        let mut broken_ctx = paths.context(vec![]);
        broken_ctx.path_options.library_path = Some(broken_library.path().to_path_buf());

        // Failed items don't block the ones after them.
        for key in &keys[..keys.len() - 1] {
            test_ok!(paths.process(limit, &mut broken_ctx).await);
            test_eq!(&std::fs::read_to_string(&cursor_path).unwrap(), key);
        }

        // The cursor is removed at the end of the library, even though nothing was indexed.
        test_ok!(paths.process(limit, &mut broken_ctx).await);
        assert!(!cursor_path.exists());

        let mut ctx = paths.context(vec![]);

        let (result, events) =
            capture_events(&mut ctx, async |ctx| paths.process(limit, ctx).await).await;
        test_ok!(result);
        test_eq!(ctx.store.library_keys().await.unwrap().len(), 1);

        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message }
                if message.contains("Indexed 1 of 7 new or changed items. Run '/process 1' to continue.")
        )));

        let (result, events) =
            capture_events(&mut ctx, async |ctx| paths.process(None, ctx).await).await;
        test_ok!(result);
        assert!(!cursor_path.exists());

        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message } if message.contains("Successfully parsed library!")
        )));

        let (stats, events) = capture_events(&mut ctx, handle_stats_cmd).await;
        test_ok!(stats);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::Text { message }
                if message.contains("LanceDB metadata:") && message.contains("Number of rows: 7")
        )));

        let embedding_config = ctx.store.get_embedding_config();
        let stale_row = library_to_arrow_with_embeddings(
            &[make_zotero_item("STALEKEY", "STALEKEY", "text")],
            vec![vec![0.1; embedding_config.dims()]],
            &embedding_config,
        )
        .unwrap();
        ctx.store.upsert_batches(vec![stale_row]).await.unwrap();

        let (result, events) =
            capture_events(&mut ctx, async |ctx| paths.process(None, ctx).await).await;
        test_ok!(result);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message }
                if message.contains("Removed 1 item that is no longer in your Zotero library.")
        )));
        assert_eq!(ctx.store.library_keys().await.unwrap().len(), 7);

        let stale_rows = library_to_arrow_with_embeddings(
            &[
                make_zotero_item("STALEKEY1", "STALEKEY1", "text 1"),
                make_zotero_item("STALEKEY2", "STALEKEY2", "text 2"),
            ],
            vec![
                vec![0.1; embedding_config.dims()],
                vec![0.2; embedding_config.dims()],
            ],
            &embedding_config,
        )
        .unwrap();
        ctx.store.upsert_batches(vec![stale_rows]).await.unwrap();

        let (result, events) =
            capture_events(&mut ctx, async |ctx| paths.process(None, ctx).await).await;
        test_ok!(result);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message }
                if message.contains("Removed 2 items that are no longer in your Zotero library.")
        )));
        assert_eq!(ctx.store.library_keys().await.unwrap().len(), 7);

        // An item that was renamed and moved in Zotero gets its new metadata, but is not parsed
        // again.
        let current = parse_library_metadata(Some(library), None, None)
            .unwrap()
            .remove(0);
        let mut old_item = make_zotero_item(&current.library_key, "OLDPARENT", "stored text");
        old_item.metadata.title = "Old title".into();
        old_item.metadata.file_path = "old.pdf".into();
        old_item.metadata.file_hash = current.file_hash.clone();

        let old_row = library_to_arrow_with_embeddings(
            &[old_item],
            vec![vec![0.1; embedding_config.dims()]],
            &embedding_config,
        )
        .unwrap();
        ctx.store.upsert_batches(vec![old_row]).await.unwrap();
        test_ok!(paths.process(None, &mut ctx).await);

        let refreshed = ctx
            .store
            .get_items_by_keys(std::slice::from_ref(&current.library_key))
            .await
            .unwrap()
            .remove(0);
        assert!(!refreshed.metadata.is_stale(&current));
        test_eq!(refreshed.text, "stored text");

        // A stored row with no text is deleted if its PDF still has none.
        let no_text_item = parse_library_metadata(Some(broken_library.path()), None, None)
            .unwrap()
            .remove(0);
        std::fs::create_dir_all(no_text_item.file_path.parent().unwrap()).unwrap();
        std::fs::copy(library.join("../no_text.pdf"), &no_text_item.file_path).unwrap();
        let no_text_row = library_to_arrow_with_embeddings(
            &[make_zotero_item(&no_text_item.library_key, "PARENT", "")],
            vec![vec![0.0; embedding_config.dims()]],
            &embedding_config,
        )
        .unwrap();
        ctx.store.upsert_batches(vec![no_text_row]).await.unwrap();

        let (result, events) =
            capture_events(&mut broken_ctx, async |ctx| paths.process(None, ctx).await).await;
        test_ok!(result);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::Warning { message }
                if message.contains("1 failed because they had no extractable text.")
        )));

        let stored_keys = broken_ctx.store.library_keys().await.unwrap();
        test_eq!(stored_keys.len(), 6);
        assert!(!stored_keys.contains(&no_text_item.library_key));
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_process_changed_pdfs() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let toy_library = paths.path_options.library_path.as_deref().unwrap();
        let library = tempfile::tempdir().unwrap();
        let zotero_db = library.path().join("zotero.sqlite");
        std::fs::copy(toy_library.join("zotero.sqlite"), &zotero_db).unwrap();

        // Every item gets the same new PDF, whose hash and text are read from the toy library. The
        // cases differ in what is stored, and in what Zotero knows.
        let source = parse_library_metadata(Some(toy_library), None, None)
            .unwrap()
            .into_iter()
            .find(|item| item.library_key == "5KWS383N")
            .unwrap();
        let new_text = extract_text(source.file_path.to_str().unwrap())
            .unwrap()
            .text_content;
        let new_hash = source.file_hash.as_deref().unwrap();

        let items: Vec<_> = parse_library_metadata(Some(library.path()), None, None)
            .unwrap()
            .into_iter()
            .filter(|item| item.library_key != source.library_key)
            .take(5)
            .collect();

        for item in &items {
            std::fs::create_dir_all(item.file_path.parent().unwrap()).unwrap();
            std::fs::copy(&source.file_path, &item.file_path).unwrap();
        }

        let [
            new,
            same_text,
            no_zotero_hash,
            not_downloaded,
            no_stored_hash,
        ] = &items[..]
        else {
            panic!("expected 5 items");
        };
        rusqlite::Connection::open(&zotero_db)
            .unwrap()
            .execute(
                "UPDATE itemAttachments SET storageHash = NULL
                 WHERE itemID = (SELECT itemID FROM items WHERE key = ?1)",
                [&no_zotero_hash.library_key],
            )
            .unwrap();

        // Item, stored hash, stored text, expected hash, expected text, and whether it is embedded.
        let old = Some("old hash");
        let cases = [
            (new, old, "old text", Some(new_hash), &new_text[..], true),
            (same_text, old, &new_text, Some(new_hash), &new_text, false),
            (
                no_zotero_hash,
                old,
                "old text",
                Some(new_hash),
                &new_text,
                true,
            ),
            // The file on disk is still the one that was parsed, whatever Zotero says.
            (
                not_downloaded,
                Some(new_hash),
                "kept",
                Some(new_hash),
                "kept",
                false,
            ),
            // Nothing shows that this PDF changed, so the hash of the file on disk is adopted.
            (no_stored_hash, None, "kept", Some(new_hash), "kept", false),
        ];

        let mut ctx = paths.context(vec![]);
        ctx.path_options.library_path = Some(library.path().to_path_buf());
        let embedding_config = ctx.store.get_embedding_config();
        let stored: Vec<_> = cases
            .iter()
            .map(|(item, hash, text, ..)| ZoteroItem {
                metadata: ZoteroItemMetadata {
                    file_hash: hash.map(Into::into),
                    ..(*item).clone()
                },
                text: (*text).into(),
            })
            .collect();
        let old_embedding = vec![0.5; embedding_config.dims()];
        let rows = library_to_arrow_with_embeddings(
            &stored,
            vec![old_embedding.clone(); stored.len()],
            &embedding_config,
        )
        .unwrap();
        ctx.store.upsert_batches(vec![rows]).await.unwrap();

        test_ok!(paths.process(None, &mut ctx).await);

        let columns = [DbFields::LibraryKey, DbFields::Embeddings].map(Into::into);
        let batches = ctx.store.backend().get_items(&columns).await.unwrap();
        let embedded_keys: HashSet<&str> = batches
            .iter()
            .flat_map(|batch| {
                let keys = batch.column(0).as_string::<i32>();
                let embeddings = batch.column(1).as_fixed_size_list();

                (0..batch.num_rows())
                    .filter(|&row| {
                        let embedding = embeddings.value(row);
                        embedding.as_primitive::<Float32Type>().values()[..] != old_embedding[..]
                    })
                    .map(|row| keys.value(row))
            })
            .collect();

        for (item, _, _, hash, text, embedded) in cases {
            let key = &item.library_key;
            let row = ctx
                .store
                .get_items_by_keys(std::slice::from_ref(key))
                .await
                .unwrap()
                .remove(0);

            assert_eq!(row.metadata.file_hash.as_deref(), hash, "hash of {key}");
            assert!(row.text == text, "unexpected text for {key}");
            assert_eq!(embedded_keys.contains(key.as_str()), embedded, "{key}");
        }
    }

    #[tokio::test]
    async fn test_checkhealth_no_database() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut ctx = paths.context(vec![]);
        let (result, events) = capture_events(&mut ctx, handle_checkhealth_cmd).await;
        result.unwrap();

        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StyledText { .. } if event.to_string().contains("storage does not exist")
        )));
    }

    #[tokio::test]
    async fn test_index_no_database() {
        let paths = TestPaths::new();
        let mut ctx = paths.context(vec![]);
        let (result, events) = capture_events(&mut ctx, handle_index_cmd).await;
        test_ok!(result);

        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::Error { message } if message.contains("Failed to update indexes:")
        )));
        assert!(!events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message } if message.contains("Done!")
        )));
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_checkhealth_with_database() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut setup_ctx = paths.context(vec![]);
        let result = paths.process(None, &mut setup_ctx).await;
        test_ok!(result);

        let mut ctx = paths.context(vec![]);
        let (result, events) = capture_events(&mut ctx, handle_checkhealth_cmd).await;
        result.unwrap();

        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StyledText { .. } if event.to_string().contains("Vector Store Health Check Results")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StyledText { .. } if event.to_string().contains("storage exists")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StyledText { .. } if event.to_string().contains("Table is accessible")
        )));
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StyledText { .. } if event.to_string().contains("Table has")
        )));
    }
}
