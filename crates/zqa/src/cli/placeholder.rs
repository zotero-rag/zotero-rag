//! Command and PDF completions shared by the chat composer and the readline helper.

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, RwLock};

use nucleo_matcher::pattern;
use rustyline::Helper;
use rustyline::completion::Completer;
use rustyline::highlight::Highlighter;
use rustyline::hint::{Hint, Hinter};
use rustyline::validate::{ValidationResult, Validator};

use crate::common::UserDocument;

/// A struct that will implement placeholder text using readline. The placeholder text itself is
/// configurable, and the various `impl`s necessary to interface with `rustyline` (the readline
/// implementation) handle the rest.
pub struct PlaceholderText {
    pub(crate) text: String,

    /// Documents in the [`crate::common::State`].
    pub(crate) documents: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,

    /// The `nucleo` matcher object. Instantiating this is fairly expensive since it pre-allocates
    /// memory; and the docs recommend persisting it for multiple queries.
    matcher: RefCell<nucleo_matcher::Matcher>,

    /// The currently shown filename hint text.
    shown_hint: RefCell<Option<String>>,
}

impl PlaceholderText {
    #[must_use]
    pub(crate) fn new(
        placeholder_text: String,
        documents: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
    ) -> Self {
        Self {
            text: placeholder_text,
            documents,
            matcher: RefCell::new(nucleo_matcher::Matcher::new(
                nucleo_matcher::Config::DEFAULT.match_paths(),
            )),
            shown_hint: RefCell::new(None),
        }
    }
}

/// The part of a PDF reference between the `@` and the caret.
#[derive(Clone, Copy)]
pub struct MentionSpan<'a> {
    /// UTF-8 byte offset immediately after the `@`, before any opening quote.
    pub start: usize,
    /// Filename fragment without the opening quote.
    pub query: &'a str,
    /// Whether the user started a quoted path.
    pub force_quotes: bool,
}

/// Command spellings to insert and the descriptions shown alongside them.
pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/batch check", "Check the status of submitted batches"),
    (
        "/batch create",
        "Embed your Zotero library using the batch API",
    ),
    ("/batch cancel", "Cancel a pending batch by ID"),
    ("/checkhealth", "Check the health of your LanceDB database"),
    ("/config", "Show the current configuration"),
    ("/docs clear", "Remove all documents from this session"),
    ("/docs list", "List the documents in this session"),
    ("/docs remove", "Remove a document from this session by key"),
    ("/dedup", "Remove duplicate items from the database"),
    ("/doctor", "Explain health check issues and how to fix them"),
    ("/exit", "Save the conversation and exit"),
    ("/help", "Show available commands and usage"),
    ("/index", "Create or update database indices"),
    ("/new", "Save this conversation and start a new one"),
    (
        "/process",
        "Index new Zotero items (optional: /process <limit>)",
    ),
    ("/quit", "Save the conversation and exit"),
    ("/resume", "Resume a saved conversation"),
    ("/search", "Search for papers without summarizing them"),
    ("/stats", "Show database table statistics"),
];

/// List PDF filenames in `directory` in a stable order for completion.
///
/// # Arguments
///
/// * `directory` - Directory to scan, without descending into subdirectories.
///
/// # Returns
///
/// The sorted filenames, without the directory prefix. Unreadable entries and names
/// that cannot be represented in the input are skipped.
///
/// # Errors
///
/// * `std::io::Error` if the directory cannot be opened.
pub fn pdf_filenames(directory: &Path) -> std::io::Result<Vec<String>> {
    let mut names = std::fs::read_dir(directory)?
        .filter_map(Result::ok)
        .filter(|entry| {
            let path = entry.path();
            path.extension()
                .is_some_and(|ext| ext.eq_ignore_ascii_case("pdf"))
                && path.is_file()
        })
        .filter_map(|entry| entry.file_name().into_string().ok())
        .collect::<Vec<_>>();

    names.sort_unstable();
    Ok(names)
}

/// Returns the name of the best-match PDF file in the current directory, if any exist.
/// Matching is performed between `query` and files in the current directory using a fuzzy matcher.
///
/// # Arguments
///
/// * `query` - The string to fuzzy match with.
///
/// # Returns
///
/// If matches are found, returns the best match; otherwise, returns `None`.
fn get_best_file_match(query: &str, matcher: &mut nucleo_matcher::Matcher) -> Option<String> {
    pattern::Pattern::new(
        query,
        pattern::CaseMatching::Smart,
        pattern::Normalization::Smart,
        pattern::AtomKind::Fuzzy,
    )
    .match_list(pdf_filenames(Path::new(".")).ok()?, matcher)
    .into_iter()
    .next()
    .map(|(name, _)| name)
}

/// Quote a filename when required by the document parser or requested by the user.
///
/// # Arguments
///
/// * `path` - The filename to insert after `@`.
/// * `force_quotes` - Whether to preserve an opening quote the user typed.
///
/// # Returns
///
/// The path without the `@`, wrapped in quotes if it contains whitespace or `force_quotes` is set.
#[must_use]
pub fn format_mention_completion(path: &str, force_quotes: bool) -> String {
    if force_quotes || path.contains(char::is_whitespace) {
        format!("\"{path}\"")
    } else {
        path.to_string()
    }
}

/// Find the unfinished `@` word at UTF-8 byte offset `pos` in `line`.
///
/// A mention starts the input or follows whitespace. Only quoted names can span words.
///
/// # Arguments
///
/// * `line` - The full draft, including any text after the caret.
/// * `pos` - The caret's UTF-8 byte offset in `line`.
///
/// # Returns
///
/// The mention up to the caret, or `None` if there is no active mention or `pos` is invalid.
#[must_use]
pub fn get_active_mention(line: &str, pos: usize) -> Option<MentionSpan<'_>> {
    let prefix = line.get(..pos)?;
    let at_pos = prefix.rfind('@')?;

    if at_pos > 0
        && prefix[..at_pos]
            .chars()
            .last()
            .is_some_and(|c| !c.is_whitespace())
    {
        return None;
    }

    let after_at = &prefix[at_pos + 1..];
    if let Some(query) = after_at.strip_prefix('"') {
        if query.contains('"') {
            return None;
        }

        Some(MentionSpan {
            start: at_pos + 1,
            query,
            force_quotes: true,
        })
    } else if after_at.contains(char::is_whitespace) {
        None
    } else {
        Some(MentionSpan {
            start: at_pos + 1,
            query: after_at,
            force_quotes: false,
        })
    }
}

/// Handles completions for the `PlaceholderText` Helper. Note that for showing dimmed
/// placeholders, we don't need to support completions at all.
impl Completer for PlaceholderText {
    type Candidate = String;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &rustyline::Context<'_>,
    ) -> rustyline::Result<(usize, Vec<Self::Candidate>)> {
        if line.starts_with("/docs remove ") {
            let candidates: Vec<String> = if let Ok(lock) = self.documents.read() {
                lock.keys().cloned().collect()
            } else {
                Vec::new()
            };

            return Ok(("/docs remove ".len(), candidates));
        }

        if line.starts_with('/') {
            let candidates: Vec<String> = SLASH_COMMANDS
                .iter()
                .filter(|(cmd, _)| cmd.starts_with(line))
                .map(|(cmd, _)| (*cmd).to_string())
                .collect();
            return Ok((0, candidates));
        }

        if let Some(mention) = get_active_mention(line, pos) {
            if let Ok(path_ref) = self.shown_hint.try_borrow()
                && let Some(path) = path_ref.as_deref()
            {
                return Ok((
                    mention.start,
                    vec![format_mention_completion(path, mention.force_quotes)],
                ));
            }

            let candidates = pdf_filenames(Path::new("."))
                .unwrap_or_default()
                .into_iter()
                .filter(|path| path.starts_with(mention.query))
                .map(|path| format_mention_completion(&path, mention.force_quotes))
                .collect();
            return Ok((mention.start, candidates));
        }

        Ok((0, Vec::new()))
    }
}

/// A hint displayed by [`PlaceholderText`] in the readline prompt.
///
/// Display-only hints (such as the empty-prompt placeholder and `@mention` previews) return
/// `None` from [`Hint::completion`] so pressing the right arrow key does not insert them into
/// the prompt. Slash-command suffix hints remain completable.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlaceholderHint {
    display: String,
    completable: bool,
}

impl PlaceholderHint {
    fn display_only(display: String) -> Self {
        Self {
            display,
            completable: false,
        }
    }

    fn completable(display: String) -> Self {
        Self {
            display,
            completable: true,
        }
    }
}

impl Hint for PlaceholderHint {
    fn display(&self) -> &str {
        &self.display
    }

    fn completion(&self) -> Option<&str> {
        self.completable.then_some(self.display.as_str())
    }
}

/// Handles displaying hints for the `PlaceholderText` helper, including the empty-prompt
/// placeholder, slash-command suffixes, and `@mention` previews.
impl Hinter for PlaceholderText {
    type Hint = PlaceholderHint;

    fn hint(&self, line: &str, pos: usize, _ctx: &rustyline::Context<'_>) -> Option<Self::Hint> {
        if line.is_empty() {
            self.shown_hint.replace(None);
            return Some(PlaceholderHint::display_only(self.text.clone()));
        }

        if line.starts_with('/') && pos == line.len() {
            self.shown_hint.replace(None);
            return SLASH_COMMANDS
                .iter()
                .find(|(cmd, _)| cmd.starts_with(line) && *cmd != line)
                .and_then(|(cmd, _)| cmd.strip_prefix(line))
                .map(|suffix| PlaceholderHint::completable(suffix.to_string()));
        }

        if let Some(mention) = get_active_mention(line, pos) {
            let best_match = self
                .matcher
                .try_borrow_mut()
                .ok()
                .and_then(|mut matcher| get_best_file_match(mention.query, &mut matcher));
            self.shown_hint.replace(best_match.clone());

            return best_match.map(|path| {
                PlaceholderHint::display_only(format!(
                    "{} (Tab to accept)",
                    format_mention_completion(&path, mention.force_quotes)
                ))
            });
        }

        self.shown_hint.replace(None);
        None
    }
}

/// Handles highlighting for the placeholder text. This relies on ANSI escape codes. For a
/// reference, see
/// [Wikipedia](https://en.wikipedia.org/wiki/ANSI_escape_code#Control_Sequence_Introducer_commands).
/// Alternatively, see `man 4 console_codes`, and search for "ECMA-48 CSI Sequences".
impl Highlighter for PlaceholderText {
    fn highlight_hint<'h>(&self, hint: &'h str) -> std::borrow::Cow<'h, str> {
        const DIM_TEXT: &str = "\x1b[2m";
        const RESET: &str = "\x1b[0m";

        format!("{DIM_TEXT}{hint}{RESET}").into()
    }
}

/// We do not have invalid scenarios for the simple placeholder text.
impl Validator for PlaceholderText {
    fn validate(
        &self,
        _ctx: &mut rustyline::validate::ValidationContext,
    ) -> rustyline::Result<rustyline::validate::ValidationResult> {
        Ok(ValidationResult::Valid(None))
    }
}

impl Helper for PlaceholderText {}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use serial_test::serial;
    use tempfile::TempDir;

    use super::*;

    fn create_temp_pdf(dir: &TempDir, name: &str) -> std::path::PathBuf {
        let path = dir.path().join(name);
        let mut file = File::create(&path).expect("Failed to create temp file");
        file.write_all(b"%PDF-1.4\n")
            .expect("Failed to write PDF content");
        path
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_exact_match() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        create_temp_pdf(&temp_dir, "document.pdf");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("document", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert_eq!(result, Some("document.pdf".to_string()));
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_fuzzy_match() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        create_temp_pdf(&temp_dir, "my_awesome_paper.pdf");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("paper", &mut matcher);
        let negated_like = get_best_file_match("!draft", &mut matcher);

        create_temp_pdf(&temp_dir, "!draft_$100.pdf");
        let literal_bang = get_best_file_match("!draft", &mut matcher);
        let literal_dollar = get_best_file_match("$100", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert_eq!(result, Some("my_awesome_paper.pdf".to_string()));
        assert_eq!(negated_like, None);
        assert_eq!(literal_bang, Some("!draft_$100.pdf".to_string()));
        assert_eq!(literal_dollar, Some("!draft_$100.pdf".to_string()));
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_no_pdfs() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("anything", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert_eq!(result, None);
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_multiple_pdfs() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        create_temp_pdf(&temp_dir, "paper_alpha.pdf");
        create_temp_pdf(&temp_dir, "paper_beta.pdf");
        create_temp_pdf(&temp_dir, "thesis.pdf");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("paper", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert!(result.is_some());
        let filename = result.unwrap();
        assert!(filename == "paper_alpha.pdf" || filename == "paper_beta.pdf");
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_ignores_non_pdfs() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        let txt_path = temp_dir.path().join("document.txt");
        File::create(&txt_path).expect("Failed to create txt file");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("document", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert_eq!(result, None);
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_case_insensitive_extension() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        create_temp_pdf(&temp_dir, "document.PDF");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("document", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert_eq!(result, Some("document.PDF".to_string()));
    }

    #[test]
    #[serial]
    fn test_get_best_file_match_empty_query() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");

        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");

        create_temp_pdf(&temp_dir, "document.pdf");

        let mut matcher =
            nucleo_matcher::Matcher::new(nucleo_matcher::Config::DEFAULT.match_paths());

        let result = get_best_file_match("", &mut matcher);

        std::env::set_current_dir(&original_cwd).ok();

        assert!(result.is_some());
    }

    #[test]
    fn test_format_mention_completion_quotes_spaces() {
        assert_eq!(
            format_mention_completion("image 1.pdf", false),
            "\"image 1.pdf\""
        );
    }

    #[test]
    fn test_get_active_mention_unquoted() {
        let mention = get_active_mention("Compare @symbols.pdf", "Compare @symbols.pdf".len())
            .expect("Expected active mention");
        assert_eq!(mention.start, 9);
        assert_eq!(mention.query, "symbols.pdf");
        assert!(!mention.force_quotes);
    }

    #[test]
    fn test_get_active_mention_quoted() {
        let line = "Compare @\"image 1.pdf";
        let mention = get_active_mention(line, line.len()).expect("Expected active mention");
        assert_eq!(mention.start, 9);
        assert_eq!(mention.query, "image 1.pdf");
        assert!(mention.force_quotes);
    }

    #[test]
    #[serial]
    fn test_placeholder_hints_and_completions() {
        let temp_dir = TempDir::new().expect("Failed to create temp dir");
        let original_cwd = std::env::current_dir().expect("Failed to get cwd");
        std::env::set_current_dir(temp_dir.path()).expect("Failed to change dir");
        create_temp_pdf(&temp_dir, "paper.pdf");

        let helper = PlaceholderText::new(
            "Type in a question or /help for options".into(),
            Arc::new(RwLock::new(HashMap::new())),
        );
        let history = rustyline::history::DefaultHistory::new();
        let ctx = rustyline::Context::new(&history);

        let empty_hint = helper.hint("", 0, &ctx).expect("empty prompt hint");
        assert_eq!(
            empty_hint.display(),
            "Type in a question or /help for options"
        );
        assert_eq!(empty_hint.completion(), None);

        // Caret at column 0 on a non-empty line must not draw the placeholder after user text.
        assert_eq!(helper.hint("foo bar", 0, &ctx), None);
        assert_eq!(helper.hint("/he", 0, &ctx), None);

        // Slash-command suffix hints stay completable at the end of the line.
        let slash_hint = helper.hint("/he", 3, &ctx).expect("slash command hint");
        assert_eq!(slash_hint.display(), "lp");
        assert_eq!(slash_hint.completion(), Some("lp"));

        // `@mention` hints are display-only so Right-arrow does not insert "(Tab to accept)".
        let mention_hint = helper.hint("@pap", 4, &ctx).expect("mention hint");
        assert_eq!(mention_hint.display(), "paper.pdf (Tab to accept)");
        assert_eq!(mention_hint.completion(), None);

        std::env::set_current_dir(&original_cwd).ok();
    }
}
