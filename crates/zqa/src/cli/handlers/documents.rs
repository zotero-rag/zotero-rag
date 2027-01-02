//! Command handlers for document-related operations.

use std::path::Path;
use std::sync::Arc;

use tokio::sync::mpsc::UnboundedSender;
use zqa_rag::llm::tools::Tool;
use zqa_rag::providers::registry::provider_registry;

use crate::cli::commands::DocsCommand;
use crate::cli::errors::CLIError;
use crate::common::Context;
use crate::io::EngineEvent;
use crate::state::UsageMetadata;
use crate::tools::documents::{DocumentsToolFactory, parse_user_document};

/// Given a path to a file, attempt to return a relative path, or return the full canonical path
/// string. This returns a relative path if either `path` is relative, or if the specified `path` is
/// in the cwd or a subdirectory thereof.
///
/// # Arguments
///
/// * `path` - Path reference to the file.
///
/// # Errors
///
/// * `CLIError::IOError` if the path could not be canonicalized.
pub(crate) fn get_document_session_key(path: &Path) -> Result<String, CLIError> {
    if path.is_relative() {
        return Ok(path.to_string_lossy().into_owned());
    }

    let canonical_path = path.canonicalize()?;

    if let Ok(cwd) = std::env::current_dir()
        && let Ok(canonical_cwd) = cwd.canonicalize()
        && let Ok(relative_path) = canonical_path.strip_prefix(&canonical_cwd)
    {
        return Ok(relative_path.to_string_lossy().into_owned());
    }

    Ok(canonical_path.to_string_lossy().into_owned())
}

/// Build the tools for working with user-imported documents.
///
/// Always registers the tools even when no documents have been imported yet, so the request tool
/// list stays unchanged if a later turn uses `@import`. Until a document is imported,
/// `list_documents` returns an empty list.
///
/// # Arguments
///
/// * `ctx` - The application context, including imported documents and provider configuration.
/// * `status_tx` - The channel the tool wrappers send their status events on.
/// * `cost_tx` - The channel the tools send their priced usage on.
///
/// # Returns
///
/// A list of tools from [`crate::tools::documents::DocumentsToolFactory`].
///
/// # Errors
///
/// * `CLIError::ConfigError` if no embedding configuration is available.
/// * `CLIError::LLMError` if the configured generation provider cannot be constructed.
pub(super) fn get_user_document_tools(
    ctx: &mut Context,
    status_tx: UnboundedSender<EngineEvent>,
    cost_tx: UnboundedSender<UsageMetadata>,
) -> Result<Vec<Box<dyn Tool>>, CLIError> {
    let imports = ctx.state.imports.clone();
    let embedding_config = ctx.config.get_embedding_config().ok_or_else(|| {
        CLIError::ConfigError(
            "No embedding config found; mentioned documents won't be imported.".into(),
        )
    })?;
    let reranker_config = ctx.config.get_reranker_config();

    let client = ctx
        .config
        .get_generation_config()
        .map(|c| provider_registry().create_llm(&c))
        .transpose()?;

    Ok(
        DocumentsToolFactory::new(&imports, embedding_config, reranker_config, client, cost_tx)
            .build_tools(status_tx),
    )
}

/// Trailing sentence punctuation stripped from unquoted `@mention` paths when the exact path
/// does not exist on disk.
const TRAILING_MENTION_PUNCTUATION: &[char] = &['.', ',', '?', '!', ';', ':', ')', ']'];

/// Extract file paths referenced as `@path.pdf` or `@"path with spaces.pdf"`.
///
/// For unquoted mentions, if the exact extracted path is not an existing file, trailing sentence
/// punctuation is trimmed. Quoted mentions are kept intact.
///
/// # Arguments
///
/// * `query` - User query
///
/// # Returns
///
/// A list of file paths from the user's query.
pub(crate) fn get_document_mentions(query: &str) -> Vec<String> {
    let mut mentions = Vec::new();
    let mut cursor = 0;

    while let Some(at_offset) = query[cursor..].find('@') {
        let at_idx = cursor + at_offset;
        if at_idx > 0
            && query[..at_idx]
                .chars()
                .last()
                .is_some_and(|c| !c.is_whitespace())
        {
            cursor = at_idx + 1;
            continue;
        }

        let rest = &query[at_idx + 1..];
        // If the user has such a pathological filename that we'd need to look at escaping...
        // maybe PEBCAK.
        if let Some(rest) = rest.strip_prefix('"')
            && let Some(end_quote_idx) = rest.find('"')
        {
            let mention = &rest[..end_quote_idx];
            if !mention.is_empty() {
                mentions.push(mention.to_string());
            }

            // at_idx + 1 + 1 for the stripped " prefix.
            cursor = at_idx + 2 + end_quote_idx + 1;
        } else {
            let end_idx = rest.find(char::is_whitespace).unwrap_or(rest.len());
            let mut mention = &rest[..end_idx];
            if !mention.is_empty() && !Path::new(mention).is_file() {
                mention = mention.trim_end_matches(TRAILING_MENTION_PUNCTUATION);
            }
            if !mention.is_empty() {
                mentions.push(mention.to_string());
            }
            cursor = at_idx + 1 + end_idx;
        }
    }

    mentions
}

/// Import a document specified by a user-specified path into the current context.
///
/// # Arguments
///
/// * `ctx` - The application context whose imported documents will be updated.
/// * `path` - A [`Path`] reference to the file.
///
/// # Returns
///
/// The key in the `ctx.state.imports` map.
///
/// # Errors
///
/// * `CLIError::IOError` if the path could not be canonicalized.
/// * `CLIError::ConfigError` if importing failed; this is usually due to some config error.
pub(super) fn import_document(ctx: &mut Context, path: &Path) -> Result<String, CLIError> {
    let key = get_document_session_key(path)?;
    let imports = Arc::clone(&ctx.state.imports);

    if imports.read()?.contains_key(&key) {
        return Ok(key);
    }

    // Do expensive work before taking the write lock.
    let document = Arc::new(
        parse_user_document(path)
            .map_err(|e| CLIError::ConfigError(format!("Failed to import {key}: {e}")))?,
    );

    imports.write()?.insert(key.clone(), document);

    Ok(key)
}

/// Execute a `/docs` subcommand against the current session's imported documents.
///
/// # Arguments
///
/// * `subcmd` - The parsed document subcommand to execute.
/// * `ctx` - The application context, including imported documents and the event sender.
///
/// # Returns
///
/// `Ok(())` if the subcommand completed successfully.
///
/// # Errors
///
/// * Returns a [`CLIError`] if document state could not be accessed or the event receiver is
///   closed.
pub(crate) async fn handle_docs_cmd(
    subcmd: DocsCommand,
    ctx: &mut Context,
) -> Result<(), CLIError> {
    match subcmd {
        DocsCommand::Clear => {
            let mut imports = ctx.state.imports.write()?;
            imports.clear();
        }
        DocsCommand::Remove { key } => {
            let removed = ctx.state.imports.write()?.remove(&key).is_some();

            if removed {
                ctx.emit(EngineEvent::StatusUpdate {
                    message: format!("Removed document: {key}\n"),
                })
                .await?;
            } else {
                ctx.emit(EngineEvent::Error {
                    message: format!("Document not found: {key}\n"),
                })
                .await?;
            }
        }
        DocsCommand::List => {
            let keys: Vec<String> = ctx.state.imports.read()?.keys().cloned().collect();

            if keys.is_empty() {
                ctx.emit(EngineEvent::Text {
                    message: "No documents currently in state. Use @ in a message to add some.\n"
                        .into(),
                })
                .await?;
                return Ok(());
            }

            ctx.emit(EngineEvent::Text {
                message: format!("Available documents:\n{}\n", keys.join("\n")),
            })
            .await?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::sync::Arc;

    use tokio::sync::mpsc;
    use zqa_macros::{test_eq, test_ok};
    use zqa_pdftools::parse::ExtractedContent;

    use super::{
        get_document_mentions, get_document_session_key, get_user_document_tools, handle_docs_cmd,
    };
    use crate::cli::commands::DocsCommand;
    use crate::common::UserDocument;
    use crate::common::test_support::{capture_events, create_test_context};
    use crate::io::EngineEvent;

    #[test]
    fn test_get_user_document_tools_registered_without_imports() {
        let mut ctx = create_test_context(vec![]);
        let (status_tx, _status_rx) = mpsc::unbounded_channel();
        let (cost_tx, _cost_rx) = mpsc::unbounded_channel();

        let tools = get_user_document_tools(&mut ctx, status_tx, cost_tx);
        test_ok!(tools);

        let names: Vec<String> = tools.unwrap().iter().map(|tool| tool.name()).collect();
        test_eq!(names, vec!["list_documents", "user_document_tool"]);
    }

    #[test]
    fn test_get_document_mentions_unquoted() {
        let mentions = get_document_mentions("Compare @symbols.pdf with @subtables.pdf");
        test_eq!(mentions, vec!["symbols.pdf", "subtables.pdf"]);

        let punctuated = get_document_mentions(
            "Summarize @a.pdf, @b.pdf; @c.pdf: @d.pdf! @e.pdf? (see @f.pdf) [see @g.pdf].",
        );
        test_eq!(
            punctuated,
            vec![
                "a.pdf", "b.pdf", "c.pdf", "d.pdf", "e.pdf", "f.pdf", "g.pdf"
            ]
        );

        // An exact match on disk keeps its trailing punctuation, while a missing suffixed path
        // falls back to the trimmed filename.
        let tmp = tempfile::tempdir().unwrap();
        let with_dot = tmp.path().join("kept.pdf.");
        let plain = tmp.path().join("trimmed.pdf");
        fs::write(&with_dot, b"%PDF-1.4\n").unwrap();
        fs::write(&plain, b"%PDF-1.4\n").unwrap();

        let query = format!("Read @{} and @{}.", with_dot.display(), plain.display());
        let resolved = get_document_mentions(&query);
        test_eq!(
            resolved,
            vec![
                with_dot.to_string_lossy().into_owned(),
                plain.to_string_lossy().into_owned(),
            ]
        );
    }

    #[test]
    fn test_get_document_mentions_quoted_spaces() {
        let mentions = get_document_mentions("Summarize @\"image 1.pdf\" for me");
        test_eq!(mentions, vec!["image 1.pdf"]);

        let quoted_punct = get_document_mentions("Summarize @\"paper.pdf.\" for me");
        test_eq!(quoted_punct, vec!["paper.pdf."]);
    }

    #[test]
    fn test_get_document_mentions_ignores_email_like_text() {
        let mentions = get_document_mentions("email me at test@example.com about @symbols.pdf");
        test_eq!(mentions, vec!["symbols.pdf"]);
    }

    #[test]
    fn test_get_document_session_key_preserves_relative_input() {
        let original = std::path::Path::new("papers/image 1.pdf");
        let key = get_document_session_key(original);

        test_ok!(key);
        let key = key.unwrap();

        test_eq!(key, "papers/image 1.pdf");
    }

    #[tokio::test]
    async fn test_handle_docs_remove_reports_outcome() {
        let mut ctx = create_test_context(vec![]);
        ctx.state.imports.write().unwrap().insert(
            "paper.pdf".into(),
            Arc::new(UserDocument {
                filename: "paper.pdf".into(),
                contents: ExtractedContent {
                    text_content: String::new(),
                    page_count: 1,
                    sections: Vec::new(),
                },
                summary: String::new(),
            }),
        );

        let (result, events) = capture_events(&mut ctx, async |ctx| {
            handle_docs_cmd(
                DocsCommand::Remove {
                    key: "missing.pdf".into(),
                },
                ctx,
            )
            .await
        })
        .await;
        test_ok!(result);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::Error { message } if message.contains("Document not found: missing.pdf")
        )));
        assert!(ctx.state.imports.read().unwrap().contains_key("paper.pdf"));

        let (result, events) = capture_events(&mut ctx, async |ctx| {
            handle_docs_cmd(
                DocsCommand::Remove {
                    key: "paper.pdf".into(),
                },
                ctx,
            )
            .await
        })
        .await;
        test_ok!(result);
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::StatusUpdate { message } if message.contains("Removed document: paper.pdf")
        )));
        assert!(ctx.state.imports.read().unwrap().is_empty());
    }
}
