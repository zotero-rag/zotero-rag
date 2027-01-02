//! Tool for searching and retrieving from arXiv.

use std::collections::HashMap;
use std::fs;
use std::future::Future;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::pin::Pin;
use std::sync::{Arc, RwLock};
use std::time::Duration;

use reqwest::StatusCode;
use reqwest::header::USER_AGENT;
use schemars::{JsonSchema, schema_for};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::Mutex;
use tokio::time::Instant;
use zqa_rag::llm::tools::Tool;

use crate::common::UserDocument;
use crate::tools::documents::{DocumentError, QUERY_DOCUMENTS_TOOL_NAME, parse_user_document};

/// The name of [`ArxivSearchTool`], as the model sees it.
pub(crate) const ARXIV_SEARCH_TOOL_NAME: &str = "arxiv_search_tool";
/// The name of [`ArxivFetchTool`], as the model sees it.
pub(crate) const ARXIV_FETCH_TOOL_NAME: &str = "arxiv_fetch_tool";

/// Default limit sent to the search endpoint
const DEFAULT_ARXIV_LIMIT: usize = 10;
/// Largest PDF [`download_pdf`] accepts (20 MiB), in bytes.
const MAX_PDF_BYTES: usize = 20 * 1024 * 1024;
/// Maximum placed on the `limit` parameter.
const MAX_ARXIV_LIMIT: usize = 50;

/// The field arXiv sorts results by.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "camelCase")]
pub(crate) enum ArxivSortBy {
    #[default]
    Relevance,
    LastUpdatedDate,
    SubmittedDate,
}

/// The direction arXiv sorts results in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "lowercase")]
pub(crate) enum ArxivSortOrder {
    Ascending,
    #[default]
    Descending,
}

/// Default for [`ArxivSearchInput::sort_by`] as advertised in the tool schema.
fn default_sort_by() -> ArxivSortBy {
    ArxivSortBy::default()
}

/// Default for [`ArxivSearchInput::sort_order`] as advertised in the tool schema.
fn default_sort_order() -> ArxivSortOrder {
    ArxivSortOrder::default()
}

/// Default for [`ArxivSearchInput::limit`] as advertised in the tool schema.
fn default_limit() -> usize {
    DEFAULT_ARXIV_LIMIT
}

/// Input to the arXiv search tool.
#[derive(Serialize, Deserialize, JsonSchema)]
pub(crate) struct ArxivSearchInput {
    /// The concepts to search for. Each concept is a list of alternative phrases, such as synonyms
    /// and abbreviations. A paper matches a concept if its metadata has any of the phrases, word for
    /// word, and it must match every concept. E.g., `[["defect prediction", "fault prediction"],
    /// ["oversampling", "SMOTE", "class imbalance"]]`.
    pub(crate) query: Vec<Vec<String>>,
    /// Restrict to papers with an author of this name, e.g., `Yoshua Bengio`.
    pub(crate) author: Option<String>,
    /// Restrict to an arXiv category, e.g., `cs.LG`.
    pub(crate) category: Option<String>,
    /// Field to sort results by.
    #[schemars(default = "default_sort_by")]
    pub(crate) sort_by: Option<ArxivSortBy>,
    /// Direction to sort results in.
    #[schemars(default = "default_sort_order")]
    pub(crate) sort_order: Option<ArxivSortOrder>,
    /// Number of papers to return.
    #[schemars(default = "default_limit", range(min = 1, max = MAX_ARXIV_LIMIT))]
    pub(crate) limit: Option<usize>,
}

impl ArxivSearchInput {
    /// Build arXiv's `search_query` parameter from the input fields.
    ///
    /// Each concept in `query` becomes a parenthesized group of quoted `all:` phrases joined with
    /// `OR`, and `author` a quoted `au:` phrase. These are all joined with `AND`. Double quotes and
    /// parentheses are dropped from phrases because arXiv reads them as query syntax, and blank
    /// phrases and concepts are skipped.
    ///
    /// # Returns
    ///
    /// The search query, which is empty when every field is blank.
    fn search_query(&self) -> String {
        // Strip double quotes and parentheses, and return a single double-quoted search phrase.
        let phrase = |s: &str| {
            let words: Vec<&str> = s
                .split(['"', '(', ')'])
                .flat_map(str::split_whitespace)
                .collect();
            (!words.is_empty()).then(|| format!("\"{}\"", words.join(" ")))
        };

        let concepts = self.query.iter().filter_map(|alternatives| {
            let phrases: Vec<String> = alternatives
                .iter()
                .filter_map(|p| phrase(p))
                .map(|p| format!("all:{p}"))
                .collect();
            (!phrases.is_empty()).then(|| format!("({})", phrases.join(" OR ")))
        });
        let author = self
            .author
            .as_deref()
            .and_then(phrase)
            .map(|p| format!("au:{p}"));
        let category = self
            .category
            .as_deref()
            .map(str::trim)
            .filter(|c| !c.is_empty())
            .map(|c| format!("cat:{c}"));

        concepts
            .chain(author)
            .chain(category)
            .collect::<Vec<_>>()
            .join(" AND ")
    }
}

/// A paper returned by [`ArxivSearchTool`].
#[derive(Debug, PartialEq, Serialize)]
pub(crate) struct ArxivPaper {
    /// The arXiv ID, including the version, e.g., `2401.01234v2`.
    id: String,
    /// The paper's title.
    title: String,
    /// The authors of the paper, in order.
    authors: Vec<String>,
    /// When the first version was submitted, as an RFC 3339 timestamp, e.g., `2017-06-12T17:57:34Z`.
    published: String,
    /// The primary arXiv category, e.g., `cs.LG`.
    primary_category: Option<String>,
    /// The link to the PDF of the paper.
    pdf_url: String,
    /// The paper's abstract.
    #[serde(rename = "abstract")]
    summary: String,
}

/// The parts of an arXiv Atom feed that the tool reads.
#[derive(Deserialize)]
struct AtomFeed {
    #[serde(rename = "entry", default)]
    entries: Vec<AtomEntry>,
}

/// The feed arXiv sends with a 400 status, holding a single entry that explains the error.
#[derive(Deserialize)]
struct AtomErrorFeed {
    entry: AtomErrorEntry,
}

#[derive(Deserialize)]
struct AtomEntry {
    id: String,
    title: String,
    summary: String,
    published: String,
    #[serde(rename = "author", default)]
    authors: Vec<AtomAuthor>,
    #[serde(rename = "primary_category")]
    primary_category: Option<AtomCategory>,
}

#[derive(Deserialize)]
struct AtomAuthor {
    name: String,
}

/// The entry in an arXiv error feed. It carries the reason in its summary and has none of the
/// paper fields, such as `published`.
#[derive(Deserialize)]
struct AtomErrorEntry {
    summary: String,
}

#[derive(Deserialize)]
struct AtomCategory {
    #[serde(rename = "@term")]
    term: String,
}

/// Collapse runs of whitespace, including line breaks, into single spaces. Titles and error reasons
/// read as one line, so their line breaks carry no meaning.
fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

impl From<AtomEntry> for ArxivPaper {
    fn from(entry: AtomEntry) -> Self {
        let id = entry
            .id
            .rsplit_once("/abs/")
            .map_or(entry.id.as_str(), |(_, id)| id)
            .to_string();
        let pdf_url = format!("https://arxiv.org/pdf/{id}");

        Self {
            id,
            title: collapse_whitespace(&entry.title),
            authors: entry.authors.into_iter().map(|a| a.name).collect(),
            published: entry.published,
            primary_category: entry.primary_category.map(|c| c.term),
            pdf_url,
            // Each line break in an abstract is one the author wrote, such as a paragraph break, so
            // keep them and drop only the indentation arXiv adds after each one.
            summary: entry
                .summary
                .trim()
                .lines()
                .map(str::trim)
                .collect::<Vec<_>>()
                .join("\n"),
        }
    }
}

/// Parse the body of an arXiv API response.
///
/// arXiv reports a bad query as an HTTP 400 whose feed holds a single entry titled `Error`, with
/// the reason in its summary. Other failures, such as a 503 during an outage, usually have a body
/// that is not a feed at all. For any non-success `status`, the error message names the status and
/// adds the reason when the body has one, so the model can tell a bad query from an arXiv outage.
///
/// # Arguments
///
/// * `body` - The response body.
/// * `status` - The response's status code.
///
/// # Returns
///
/// The papers in the feed, in arXiv's order, or an error message for the model. A query with no
/// matches yields an empty list.
fn parse_feed(body: &str, status: StatusCode) -> Result<Vec<ArxivPaper>, String> {
    if !status.is_success() {
        let reason = quick_xml::de::from_str::<AtomErrorFeed>(body)
            .ok()
            .map(|feed| collapse_whitespace(&feed.entry.summary));

        return Err(match reason {
            Some(reason) => format!("arXiv returned {status}: {reason}"),
            None => format!("arXiv returned {status}"),
        });
    }

    let feed: AtomFeed = quick_xml::de::from_str(body)
        .map_err(|e| format!("Could not parse the arXiv response: {e}"))?;

    Ok(feed.entries.into_iter().map(ArxivPaper::from).collect())
}

/// Query parameters for the arXiv API.
#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ArxivQueryParams {
    #[serde(rename = "search_query")]
    search_query: String,
    #[serde(rename = "max_results")]
    max_results: usize,
    sort_by: ArxivSortBy,
    sort_order: ArxivSortOrder,
}

/// A tool to search arXiv for papers.
///
/// Requests from this process are sent one at a time and at least three seconds apart, as the arXiv
/// docs ask. This covers calls the model makes in parallel and tools built for different queries.
#[derive(Default)]
pub(crate) struct ArxivSearchTool {
    client: reqwest::Client,
}

impl ArxivSearchTool {
    /// Send one query to arXiv, waiting first if the previous request was too recent.
    ///
    /// # Arguments
    ///
    /// * `params` - The query to send.
    ///
    /// # Returns
    ///
    /// The status and body of the response, or an error message if the request failed.
    async fn fetch(&self, params: &ArxivQueryParams) -> Result<(StatusCode, String), String> {
        /// arXiv asks API clients to wait at least this long between requests.
        const ARXIV_REQUEST_INTERVAL: Duration = Duration::from_secs(3);
        /// When the last request was sent. Holding this lock for the whole request serializes calls.
        static LAST_REQUEST: Mutex<Option<Instant>> = Mutex::const_new(None);

        let mut last_request = LAST_REQUEST.lock().await;

        if let Some(last) = *last_request {
            tokio::time::sleep_until(last + ARXIV_REQUEST_INTERVAL).await;
        }

        // Set this before sending, so a request that is cancelled part way still counts.
        *last_request = Some(Instant::now());

        let response = self
            .client
            .get("https://export.arxiv.org/api/query")
            .header(USER_AGENT, concat!("zqa/", env!("CARGO_PKG_VERSION")))
            .query(params)
            .timeout(Duration::from_secs(30))
            .send()
            .await
            .map_err(|e| format!("Could not reach arXiv: {e}"))?;
        let status = response.status();
        let body = response
            .text()
            .await
            .map_err(|e| format!("Could not read the arXiv response: {e}"))?;

        Ok((status, body))
    }
}

impl Tool for ArxivSearchTool {
    fn name(&self) -> String {
        ARXIV_SEARCH_TOOL_NAME.into()
    }

    fn description(&self) -> String {
        format!(
            "Searches arXiv for papers, including ones that are not in the user's Zotero library, and \
             returns the top matches ({DEFAULT_ARXIV_LIMIT} by default, up to {MAX_ARXIV_LIMIT}) with \
             their abstracts. Optionally filter by author and arXiv category. Sort by submission date \
             to find recent work. Searches are rate-limited to one every few seconds, so cover synonyms \
             with alternative phrases in one call and not with several calls. To read a paper beyond \
             its abstract, pass its ID to `{ARXIV_FETCH_TOOL_NAME}`."
        )
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(ArxivSearchInput)
    }

    /// Search arXiv with the given arguments.
    ///
    /// # Arguments
    ///
    /// * `args` - A JSON value expected to deserialize into [`ArxivSearchInput`]. `limit` is
    ///   clamped to `1..=MAX_ARXIV_LIMIT`.
    ///
    /// # Returns
    ///
    /// A JSON object with a `results` key mapping to a list of [`ArxivPaper`]s. Returns an error
    /// string if the arguments are invalid or empty, the request fails, or arXiv rejects the query.
    fn call<'a>(
        &'a self,
        args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + 'a>> {
        Box::pin(async move {
            let input: ArxivSearchInput =
                serde_json::from_value(args).map_err(|e| format!("Invalid arguments: {e}"))?;

            // Rudimentary check for invalid categories
            if let Some(cat) = input.category.as_deref() && // meow :3
                cat.trim().contains(|c| ['(', ')'].contains(&c) || c.is_whitespace())
            {
                return Err(format!(
                    "Invalid category {cat}; use a single arXiv category such as `cs.LG` per query."
                ));
            }

            let search_query = input.search_query();

            if search_query.is_empty() {
                return Err("Provide at least one of `query`, `author`, or `category`.".into());
            }

            let limit = input
                .limit
                .unwrap_or(DEFAULT_ARXIV_LIMIT)
                .clamp(1, MAX_ARXIV_LIMIT);
            let params = ArxivQueryParams {
                search_query,
                max_results: limit,
                sort_by: input.sort_by.unwrap_or_default(),
                sort_order: input.sort_order.unwrap_or_default(),
            };

            let (status, body) = self.fetch(&params).await?;
            let papers = parse_feed(&body, status)?;

            Ok(json!({ "results": papers }))
        })
    }
}

/// Input to the arXiv fetch tool.
#[derive(Deserialize, JsonSchema)]
struct ArxivFetchInput {
    /// The arXiv IDs of the papers to fetch, as returned by the search tool, e.g.,
    /// `["2401.01234v2", "hep-th/9901001v1"]`.
    ids: Vec<String>,
}

/// Strip an optional `arXiv:` prefix from `id`, and check that the rest is safe to use in a URL and a
/// file name.
///
/// This only rejects characters that no arXiv ID has, along with path segments such as `..`. An ID
/// that passes may still not exist, which arXiv reports when the PDF is downloaded.
///
/// # Arguments
///
/// * `id` - The ID to check, e.g., `2401.01234v2`, `arXiv:2401.01234`, or `hep-th/9901001`.
///
/// # Returns
///
/// The ID without its prefix, or an error message for the model.
fn parse_arxiv_id(id: &str) -> Result<&str, String> {
    let trimmed = id.trim();
    let bare = match trimmed.split_once(':') {
        Some((prefix, rest)) if prefix.eq_ignore_ascii_case("arxiv") => rest,
        _ => trimmed,
    };
    let is_valid = bare.split('/').all(|segment| {
        segment.starts_with(|c: char| c.is_ascii_alphanumeric())
            && segment
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || ['.', '-'].contains(&c))
    });

    if is_valid {
        Ok(bare)
    } else {
        Err(format!(
            "Invalid arXiv ID {id}; use an ID such as `2401.01234v2` or `hep-th/9901001`."
        ))
    }
}

/// Download the PDF of an arXiv paper.
///
/// `arxiv.org` asks automated clients to go easy, so callers should download papers one at a time.
/// The download stops once the body passes [`MAX_PDF_BYTES`].
///
/// # Arguments
///
/// * `client` - The HTTP client to download with.
/// * `id` - An arXiv ID that passed [`parse_arxiv_id`].
///
/// # Returns
///
/// The bytes of the PDF. Returns an error message if the request fails or has a non-success status,
/// or if the body is too large or is not a PDF.
async fn download_pdf(client: &reqwest::Client, id: &str) -> Result<Vec<u8>, String> {
    let mut response = client
        .get(format!("https://arxiv.org/pdf/{id}"))
        .header(USER_AGENT, concat!("zqa/", env!("CARGO_PKG_VERSION")))
        .timeout(Duration::from_secs(120))
        .send()
        .await
        .map_err(|e| format!("Could not download the PDF of {id}: {e}"))?;
    let status = response.status();

    if !status.is_success() {
        return Err(format!("arXiv returned {status} for the PDF of {id}"));
    }

    let too_large = || {
        format!(
            "The PDF of {id} is larger than {} MiB",
            MAX_PDF_BYTES / (1024 * 1024)
        )
    };
    let content_length = response.content_length().unwrap_or(0);

    if content_length > MAX_PDF_BYTES as u64 {
        return Err(too_large());
    }

    #[allow(
        clippy::cast_possible_truncation,
        reason = "preceding check caps length, which fits in `usize`"
    )]
    let mut bytes = Vec::with_capacity(content_length as usize);

    // The header can be missing, so the limit is also checked as the body arrives.
    while let Some(chunk) = response
        .chunk()
        .await
        .map_err(|e| format!("Could not download the PDF of {id}: {e}"))?
    {
        if bytes.len() + chunk.len() > MAX_PDF_BYTES {
            return Err(too_large());
        }

        bytes.extend_from_slice(&chunk);
    }

    // An HTML page sent with a 200 status would otherwise be cached as the paper.
    if !bytes.starts_with(b"%PDF-") {
        return Err(format!("arXiv did not return a PDF for {id}"));
    }

    Ok(bytes)
}

/// A tool to download arXiv papers and add them to the session's documents, where
/// [`QueryDocumentsTool`](crate::tools::documents::QueryDocumentsTool) can read them.
///
/// PDFs are kept in `cache_dir`, so a paper is downloaded once across sessions. An ID without a
/// version keeps resolving to the cached PDF even if arXiv has since posted a newer version.
pub(crate) struct ArxivFetchTool {
    client: reqwest::Client,
    /// The session's documents, shared with the document tools. Papers are keyed `arxiv:<id>`.
    documents: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
    /// The directory PDFs are cached in. It is created on the first download.
    cache_dir: PathBuf,
    /// Held while a paper is fetched, so parallel calls download one paper at a time and don't
    /// fetch the same paper twice.
    fetch_lock: Mutex<()>,
}

impl ArxivFetchTool {
    /// Create a tool that adds papers to `documents` and caches their PDFs in `cache_dir`.
    pub(crate) fn new(
        documents: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
        cache_dir: PathBuf,
    ) -> Self {
        Self {
            client: reqwest::Client::new(),
            documents,
            cache_dir,
            fetch_lock: Mutex::new(()),
        }
    }

    /// Add one paper to the session's documents, downloading its PDF if it is not cached.
    ///
    /// # Arguments
    ///
    /// * `id` - The arXiv ID, as the model passed it.
    ///
    /// # Returns
    ///
    /// The paper's key in the session's documents, or an error message if the ID is invalid, or the
    /// PDF cannot be downloaded, cached, or parsed. A PDF whose text cannot be extracted is removed
    /// from the cache, so fetching the paper again downloads it again.
    async fn fetch(&self, id: &str) -> Result<String, String> {
        let id = parse_arxiv_id(id)?;
        let key = format!("arxiv:{id}");
        let _guard = self.fetch_lock.lock().await;

        let is_loaded = self
            .documents
            .read()
            .map_err(|e| format!("Failed to obtain RwLock in ArxivFetchTool: {e}"))?
            .contains_key(&key);

        if is_loaded {
            return Ok(key);
        }

        // Old-style IDs have a `/`. No ID has a `_`, so two IDs can't share a file.
        let path = self.cache_dir.join(format!("{}.pdf", id.replace('/', "_")));
        let is_cached = tokio::fs::try_exists(&path)
            .await
            .map_err(|e| format!("Could not check for {}: {e}", path.display()))?;
        let download = if is_cached {
            None
        } else {
            Some(download_pdf(&self.client, id).await?)
        };
        let cache_dir = self.cache_dir.clone();

        let document = tokio::task::spawn_blocking(move || {
            if let Some(bytes) = download {
                write_atomic(&cache_dir, &path, &bytes)
                    .map_err(|e| format!("Could not save {}: {e}", path.display()))?;
            }

            parse_user_document(&path).map_err(|e| {
                // The file may be damaged, so remove it to let the next call download a new copy.
                if matches!(e, DocumentError::TextExtractionFailed(_))
                    && let Err(e) = fs::remove_file(&path)
                {
                    log::warn!("Could not remove {}: {e}", path.display());
                }

                e.to_string()
            })
        })
        .await
        .map_err(|e| format!("Parsing the PDF of {id} failed: {e}"))??;

        self.documents
            .write()
            .map_err(|e| format!("Failed to obtain RwLock in ArxivFetchTool: {e}"))?
            .insert(key.clone(), Arc::new(document));

        Ok(key)
    }
}

/// Write `bytes` to `path`, which must be inside `dir`, creating `dir` if needed.
///
/// The bytes go to a temporary file that is then renamed, so an interrupted write never leaves a
/// partial file at `path`.
fn write_atomic(dir: &Path, path: &Path, bytes: &[u8]) -> io::Result<()> {
    fs::create_dir_all(dir)?;

    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(bytes)?;
    file.persist(path)?;

    Ok(())
}

impl Tool for ArxivFetchTool {
    fn name(&self) -> String {
        ARXIV_FETCH_TOOL_NAME.into()
    }

    fn description(&self) -> String {
        format!(
            "Downloads arXiv papers, given their IDs from `{ARXIV_SEARCH_TOOL_NAME}`, and adds them to \
             the session's documents. Returns the document names, not the contents; pass the names as \
             `filenames` to `{QUERY_DOCUMENTS_TOOL_NAME}` to read the papers. Fetch only the papers \
             you intend to read."
        )
    }

    fn parameters(&self) -> schemars::Schema {
        schema_for!(ArxivFetchInput)
    }

    /// Fetch the papers with the given IDs.
    ///
    /// # Arguments
    ///
    /// * `args` - A JSON value expected to deserialize into [`ArxivFetchInput`].
    ///
    /// # Returns
    ///
    /// A JSON object with a `documents` key listing the names of the papers that are now in the
    /// session, and an `errors` key with a message for each one that failed. Returns an error string
    /// only if the arguments are invalid.
    fn call<'a>(
        &'a self,
        args: serde_json::Value,
    ) -> Pin<Box<dyn Future<Output = Result<serde_json::Value, String>> + Send + 'a>> {
        Box::pin(async move {
            let input: ArxivFetchInput =
                serde_json::from_value(args).map_err(|e| format!("Invalid arguments: {e}"))?;

            let mut documents = Vec::new();
            let mut errors = Vec::new();

            for id in &input.ids {
                match self.fetch(id).await {
                    Ok(key) => documents.push(key),
                    Err(e) => {
                        log::debug!("Fetching arXiv paper {id} failed: {e}");
                        errors.push(e);
                    }
                }
            }

            Ok(json!({ "documents": documents, "errors": errors }))
        })
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn input(query: &[&[&str]], author: Option<&str>, category: Option<&str>) -> ArxivSearchInput {
        ArxivSearchInput {
            query: query
                .iter()
                .map(|alternatives| alternatives.iter().map(|&p| p.into()).collect())
                .collect(),
            author: author.map(Into::into),
            category: category.map(Into::into),
            sort_by: None,
            sort_order: None,
            limit: None,
        }
    }

    #[test]
    fn test_search_query() {
        let cases = [
            (
                input(&[&["deep  learning"]], None, None),
                "(all:\"deep learning\")",
            ),
            (
                input(
                    &[&["\"graph\" (networks)", " ", "GNN"], &["pooling"]],
                    Some(" Yann   LeCun "),
                    Some("cs.LG"),
                ),
                "(all:\"graph networks\" OR all:\"GNN\") AND (all:\"pooling\") AND au:\"Yann LeCun\" AND cat:cs.LG",
            ),
            (input(&[], Some("Hinton"), None), "au:\"Hinton\""),
            (input(&[&[" ", "\"\""], &[]], Some(" "), Some(" ")), ""),
        ];

        for (input, expected) in cases {
            assert_eq!(input.search_query(), expected);
        }
    }

    #[test]
    fn test_input_accepts_nulls() {
        let input: ArxivSearchInput = serde_json::from_value(json!({
            "query": [["transformers"]],
            "author": null,
            "category": null,
            "sort_by": null,
            "sort_order": null,
            "limit": null,
        }))
        .unwrap();

        assert_eq!(input.search_query(), "(all:\"transformers\")");
        assert_eq!(input.sort_by, None);
    }

    #[test]
    fn test_parse_feed() {
        let body = r#"<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/"
      xmlns:arxiv="http://arxiv.org/schemas/atom">
  <title>arXiv Query</title>
  <id>https://arxiv.org/api/abc</id>
  <opensearch:totalResults>2</opensearch:totalResults>
  <entry>
    <id>http://arxiv.org/abs/1706.03762v7</id>
    <updated>2023-08-02T00:41:18Z</updated>
    <published>2017-06-12T17:57:34Z</published>
    <title>Attention Is All
  You Need</title>
    <summary>  The dominant sequence transduction models.
  We propose the Transformer.
</summary>
    <author><name>Ashish Vaswani</name></author>
    <author><name>Noam Shazeer</name></author>
    <link href="http://arxiv.org/abs/1706.03762v7" rel="alternate" type="text/html"/>
    <link title="pdf" href="http://arxiv.org/pdf/1706.03762v7" rel="related" type="application/pdf"/>
    <arxiv:primary_category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.CL" scheme="http://arxiv.org/schemas/atom"/>
    <category term="cs.LG" scheme="http://arxiv.org/schemas/atom"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/hep-th/9901001v1</id>
    <published>1999-01-01T00:00:00Z</published>
    <title>Old-style ID</title>
    <summary>Abstract.</summary>
    <author><name>A. Physicist</name></author>
  </entry>
</feed>"#;

        let papers = parse_feed(body, StatusCode::OK).unwrap();

        assert_eq!(
            papers,
            vec![
                ArxivPaper {
                    id: "1706.03762v7".into(),
                    title: "Attention Is All You Need".into(),
                    authors: vec!["Ashish Vaswani".into(), "Noam Shazeer".into()],
                    published: "2017-06-12T17:57:34Z".into(),
                    primary_category: Some("cs.CL".into()),
                    pdf_url: "https://arxiv.org/pdf/1706.03762v7".into(),
                    summary:
                        "The dominant sequence transduction models.\nWe propose the Transformer."
                            .into(),
                },
                ArxivPaper {
                    id: "hep-th/9901001v1".into(),
                    title: "Old-style ID".into(),
                    authors: vec!["A. Physicist".into()],
                    published: "1999-01-01T00:00:00Z".into(),
                    primary_category: None,
                    pdf_url: "https://arxiv.org/pdf/hep-th/9901001v1".into(),
                    summary: "Abstract.".into(),
                },
            ]
        );

        let empty =
            r#"<feed xmlns="http://www.w3.org/2005/Atom"><title>arXiv Query</title></feed>"#;
        assert_eq!(parse_feed(empty, StatusCode::OK).unwrap(), vec![]);

        let error = r#"<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/api/errors#incorrect_id_format_for_1234</id>
    <title>Error</title>
    <summary>incorrect id format for 1234</summary>
  </entry>
</feed>"#;
        assert_eq!(
            parse_feed(error, StatusCode::BAD_REQUEST).unwrap_err(),
            "arXiv returned 400 Bad Request: incorrect id format for 1234"
        );

        let outage = "<html><body>Service Unavailable</body></html>";
        assert_eq!(
            parse_feed(outage, StatusCode::SERVICE_UNAVAILABLE).unwrap_err(),
            "arXiv returned 503 Service Unavailable"
        );
    }

    #[test]
    fn test_parse_arxiv_id() {
        let valid = [
            ("2401.01234v2", "2401.01234v2"),
            (" arXiv:2401.01234 ", "2401.01234"),
            ("hep-th/9901001", "hep-th/9901001"),
        ];

        for (id, expected) in valid {
            assert_eq!(parse_arxiv_id(id).unwrap(), expected);
        }

        for id in [
            "",
            "arxiv:",
            "../../etc/passwd",
            "a/../b",
            "/etc",
            "1?x=1",
            "a\\b",
        ] {
            assert!(parse_arxiv_id(id).is_err(), "{id} should be rejected");
        }
    }

    #[tokio::test]
    async fn test_fetch_tool_reads_cache_and_reports_errors() {
        let cache_dir = tempfile::tempdir().unwrap();
        let pdf = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("assets/Zotero/storage/ADNJBV9Y/CSEIT1831481-libre.pdf");
        fs::copy(pdf, cache_dir.path().join("hep-th_9901001.pdf")).unwrap();
        let damaged_pdf = cache_dir.path().join("2401.01234.pdf");
        fs::write(&damaged_pdf, "%PDF-1.5 damaged").unwrap();
        let blank_pdf = cache_dir.path().join("2401.00001.pdf");
        fs::write(&blank_pdf, crate::common::test_support::minimal_blank_pdf()).unwrap();

        let documents = Arc::default();
        let tool = ArxivFetchTool::new(Arc::clone(&documents), cache_dir.path().into());
        let result = tool
            .call(json!({ "ids": ["../secret", "2401.01234", "2401.00001", "hep-th/9901001"] }))
            .await
            .unwrap();

        assert_eq!(result["documents"], json!(["arxiv:hep-th/9901001"]));
        let errors = result["errors"].as_array().unwrap();
        assert_eq!(errors.len(), 3);
        assert!(errors.iter().any(|e| {
            e.as_str()
                .is_some_and(|s| s.contains("No extractable text"))
        }));
        assert!(!damaged_pdf.exists());
        assert!(blank_pdf.exists());
        assert!(!documents.read().unwrap().contains_key("arxiv:2401.00001"));
        assert_ne!(
            documents.read().unwrap()["arxiv:hep-th/9901001"]
                .contents
                .text_content,
            ""
        );
    }

    #[tokio::test]
    #[ignore = "calls the live arXiv API"]
    async fn test_call_live() {
        let tool = ArxivSearchTool::default();
        let args = json!({ "query": [["attention"]], "author": "Vaswani", "category": "cs.CL", "limit": 3 });
        let first = tool.call(args.clone()).await.unwrap();
        let second = tool.call(args).await.unwrap();

        assert_ne!(first["results"], json!([]));
        assert_eq!(first, second);

        let id = first["results"][0]["id"].as_str().unwrap();
        let cache_dir = tempfile::tempdir().unwrap();
        let documents = Arc::default();
        let tool = ArxivFetchTool::new(Arc::clone(&documents), cache_dir.path().join("arxiv"));
        let key = format!("arxiv:{id}");

        assert_eq!(
            tool.call(json!({ "ids": [id] })).await.unwrap(),
            json!({ "documents": [key], "errors": [] })
        );

        let documents = documents.read().unwrap();
        assert!(documents[&key].contents.page_count > 0);
        assert_ne!(documents[&key].contents.sections, vec![]);
    }
}
