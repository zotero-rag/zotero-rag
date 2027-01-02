use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, RwLock};

use clap::{Parser, Subcommand};
use log::LevelFilter;
use tokio::sync::mpsc;
use tokio::sync::mpsc::error::SendError;
use zqa_pdftools::parse::ExtractedContent;
use zqa_rag::llm::base::ChatHistoryItem;

use crate::config::Config;
use crate::io::EngineEvent;
use crate::state::UsageMetadata;
use crate::store::lance::LanceZoteroStore;

#[derive(Parser, Clone, Debug)]
#[command(version, about, long_about = None)]
pub struct Args {
    /// Log level. Options: debug, info, warn, error, off (default)
    #[arg(long, global = true, default_value = "off")]
    pub log_level: log::LevelFilter,

    /// Whether to also print out the extracted snippets of the retrieved papers. Note that these
    /// are printed out at the INFO log level, so if the log level is unset or lower than INFO, this
    /// effectively does nothing.
    #[arg(short, long, global = true, default_value_t = false)]
    pub print_summaries: bool,

    /// Run a single command non-interactively instead of starting the interactive prompt.
    #[command(subcommand)]
    pub command: Option<CliCommand>,
}

/// Commands that run once and exit, without starting the interactive prompt.
#[derive(Subcommand, Clone, Debug)]
pub enum CliCommand {
    /// Search for papers in your library without summarizing them, printing one title per line.
    Search {
        /// The search query. Multiple words are joined with spaces, so quoting is optional.
        #[arg(required = true)]
        query: Vec<String>,
    },
}

/// A user-imported document that is not from their Zotero library.
#[derive(Clone)]
pub(crate) struct UserDocument {
    /// The filename as on disk
    pub(crate) filename: String,
    /// The result of `extract_text`
    pub(crate) contents: ExtractedContent,
    /// The text before "Introduction"
    pub(crate) summary: String,
}

/// The application state. This is embedded in the context, and all state variables are
/// encapsulated in this struct to avoid polluting the `Context`.
#[derive(Default)]
pub(crate) struct State {
    /// The current conversation's chat history
    pub(crate) chat_history: Arc<Mutex<Vec<ChatHistoryItem>>>,
    /// Has the chat history been modified?
    pub(crate) dirty: AtomicBool,
    /// A title generated for the current conversation
    pub(crate) title: Arc<Mutex<Option<String>>>,
    /// The current conversation's usage
    pub(crate) usage: UsageMetadata,
    /// USD exchange rate for `Config::currency`, fetched on first use. `None` if no rate was
    /// available, in which case costs are shown in USD.
    pub(crate) exchange_rate: tokio::sync::OnceCell<Option<f64>>,
    /// Extracted content for imported documents
    pub(crate) imports: Arc<RwLock<HashMap<String, Arc<UserDocument>>>>,
}

/// Filesystem paths the application resolves at runtime.
///
/// In production these use their defaults; tests override them to point at isolated, per-test
/// locations. Keeping these off of process-global state lets the tests that touch the store
/// and library run in parallel without `#[serial]`.
#[derive(Clone, Debug, Default)]
pub(crate) struct PathOptions {
    /// Override for the Zotero library directory. When `None`, the path is resolved from the
    /// environment (the CI toy library, or the default Zotero location in the user's home directory).
    pub(crate) library_path: Option<PathBuf>,
}

/// Application state, configuration, storage, and an optional event sender.
pub(crate) struct Context {
    /// Application state
    pub(crate) state: State,
    /// Optional channel for transmitting events. If `None`, no events are published.
    pub(crate) event_tx: Option<mpsc::Sender<EngineEvent>>,
    /// Config from TOML and env
    pub(crate) config: Config,
    /// The store to use for storage and retrieval
    pub(crate) store: LanceZoteroStore,
    /// Runtime filesystem path overrides (library location, batch-iter file)
    pub(crate) path_options: PathOptions,
}

impl Context {
    /// Emit an event to the channel, if it exists.
    ///
    /// # Arguments
    ///
    /// * `event` - The event to publish.
    ///
    /// # Returns
    ///
    /// `Ok(())` if the event is sent, or if no sender is configured and the event is dropped.
    ///
    /// # Errors
    ///
    /// * `SendError<EngineEvent>` - If the receiver is closed; the error retains the event.
    pub(crate) async fn emit(&self, event: EngineEvent) -> Result<(), Box<SendError<EngineEvent>>> {
        let Some(tx) = &self.event_tx else {
            return Ok(());
        };
        tx.send(event).await.map_err(Box::new)
    }

    /// Emit a sequence of events, stopping at the first failed send.
    ///
    /// Like [`Self::emit`], this drops all events if no sender is configured.
    ///
    /// # Arguments
    ///
    /// * `events` - The sequence of events to publish.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all events are sent, or if no sender is configured.
    ///
    /// # Errors
    ///
    /// * `SendError<EngineEvent>` - If the receiver is closed; the error retains the event.
    pub(crate) fn emit_multiple(
        &self,
        events: impl IntoIterator<Item = EngineEvent>,
    ) -> impl Future<Output = Result<(), Box<SendError<EngineEvent>>>> + '_ {
        // Collecting before the async block keeps the caller's iterator out of the future. A lazy
        // iterator whose closures borrow would otherwise be held across `send().await`, and rustc
        // can't prove such futures are `Send` (rust-lang/rust#110338).
        let events: Vec<_> = events.into_iter().collect();

        async move {
            let Some(tx) = &self.event_tx else {
                return Ok(());
            };

            for event in events {
                tx.send(event).await.map_err(Box::new)?;
            }

            Ok(())
        }
    }
}

/// Initialize the `fern` logger, writing to `stderr` so logs never mix with command output.
///
/// # Arguments
///
/// * `log_level` - The log level to use.
///
/// # Errors
///
/// `log::SetLoggerError` if the logger could not be initialized.
pub fn setup_logger(log_level: LevelFilter) -> Result<(), log::SetLoggerError> {
    // Set up logging via fern
    fern::Dispatch::new()
        // Perform allocation-free log formatting
        .format(|out, message, record| {
            out.finish(format_args!(
                "[{} {} {}] {}",
                humantime::format_rfc3339_millis(std::time::SystemTime::now()),
                record.level(),
                record.target(),
                message
            ));
        })
        .level(log_level)
        .level_for("rustyline", log::LevelFilter::Off)
        .chain(std::io::stderr())
        .apply()
}

#[cfg(test)]
mod tests {
    use clap::Parser;
    use tokio::sync::mpsc;
    use zqa_macros::test_eq;

    use super::test_support::{capture_events, create_test_context, respond_to_events};
    use super::{Args, CliCommand};
    use crate::io::EngineEvent;

    #[tokio::test]
    async fn test_capture_events_drains_and_restores_sender() {
        let mut ctx = create_test_context(vec![]);
        let (tx, mut rx) = mpsc::channel(1);
        ctx.event_tx = Some(tx);

        let (result, events) = capture_events(&mut ctx, async |ctx| {
            for index in 0..3 {
                ctx.emit(EngineEvent::Text {
                    message: index.to_string(),
                })
                .await
                .unwrap();
            }

            42
        })
        .await;

        test_eq!(result, 42);
        test_eq!(events.len(), 3);

        for (index, event) in events.into_iter().enumerate() {
            let EngineEvent::Text { message } = event else {
                panic!("expected a text event");
            };

            test_eq!(message, index.to_string());
        }

        assert!(rx.try_recv().is_err());
        ctx.emit(EngineEvent::Text {
            message: "restored".into(),
        })
        .await
        .unwrap();
        assert!(
            matches!(rx.try_recv().unwrap(), EngineEvent::Text { message } if message == "restored")
        );
    }

    #[tokio::test]
    async fn test_respond_to_events_answers_requests() {
        let mut ctx = create_test_context(vec![]);
        let result = respond_to_events(
            &mut ctx,
            async |ctx| {
                let (reply, answer) = tokio::sync::oneshot::channel();
                ctx.emit(EngineEvent::Confirm {
                    message: "Continue?".into(),
                    default: true,
                    reply,
                })
                .await
                .unwrap();
                let confirmed = answer.await.unwrap();
                let (reply, answer) = tokio::sync::oneshot::channel();
                ctx.emit(EngineEvent::Choose {
                    message: "Select an option".into(),
                    options: vec!["First".into(), "Second".into()],
                    default: 0,
                    reply,
                })
                .await
                .unwrap();
                (confirmed, answer.await.unwrap())
            },
            |event| match event {
                EngineEvent::Confirm { reply, .. } => reply.send(false).unwrap(),
                EngineEvent::Choose { reply, .. } => reply.send(1).unwrap(),
                _ => panic!("expected an input request"),
            },
        )
        .await;

        test_eq!(result, (false, 1));
        assert!(ctx.event_tx.is_none());
    }

    #[tokio::test]
    async fn test_emit_without_sender() {
        let ctx = create_test_context(vec![]);

        let result = ctx
            .emit(EngineEvent::Text {
                message: "No receiver configured".into(),
            })
            .await;

        assert!(result.is_ok());
    }

    #[tokio::test]
    async fn test_emit_to_active_receiver() {
        let mut ctx = create_test_context(vec![]);
        let (tx, mut rx) = mpsc::channel(1);
        ctx.event_tx = Some(tx);

        ctx.emit(EngineEvent::Text {
            message: "Delivered event".into(),
        })
        .await
        .unwrap();

        assert!(matches!(
            rx.try_recv().unwrap(),
            EngineEvent::Text { message } if message == "Delivered event"
        ));
    }

    #[tokio::test]
    async fn test_emit_to_closed_receiver_retains_event() {
        let mut ctx = create_test_context(vec![]);
        let (tx, rx) = mpsc::channel(1);
        ctx.event_tx = Some(tx);
        drop(rx);

        let error = ctx
            .emit(EngineEvent::Text {
                message: "Undelivered event".into(),
            })
            .await
            .unwrap_err();

        assert!(matches!(
            error.0,
            EngineEvent::Text { message } if message == "Undelivered event"
        ));
    }

    #[test]
    fn test_parse_search_subcommand() {
        let args = Args::parse_from(["zqa", "search", "attention", "is", "all"]);
        assert!(
            matches!(args.command, Some(CliCommand::Search { query }) if query == ["attention", "is", "all"])
        );

        assert!(Args::parse_from(["zqa"]).command.is_none());
        assert!(Args::try_parse_from(["zqa", "search"]).is_err());
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::fmt::Write as _;
    use std::future::Future;
    use std::num::NonZeroUsize;
    use std::path::PathBuf;
    use std::sync::Arc;

    use tempfile::TempDir;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;
    use tokio::sync::mpsc;
    use zqa_rag::constants::{
        DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
    };

    use super::{Context, PathOptions};
    use crate::LanceZoteroStore;
    use crate::cli::errors::CLIError;
    use crate::cli::handlers::library::handle_process_cmd;
    use crate::common::State;
    use crate::config::{Config, MockConfig, VoyageAIConfig};
    use crate::io::EngineEvent;
    use crate::utils::library::{ZoteroItem, ZoteroItemMetadata};

    /// Build a Zotero item with placeholder metadata.
    pub(crate) fn make_zotero_item(library_key: &str, parent_key: &str, text: &str) -> ZoteroItem {
        ZoteroItem {
            metadata: ZoteroItemMetadata {
                library_key: library_key.into(),
                title: format!("Paper {library_key}"),
                file_path: format!("/tmp/{library_key}.pdf").into(),
                authors: None,
                parent_key: parent_key.into(),
                file_hash: None,
                attachment_title: None,
            },
            text: text.into(),
        }
    }

    /// Run an output-only handler and collect the events it sends, in order.
    ///
    /// Events are drained while the handler runs, so a full channel won't block the test.
    /// After the handler finishes, any queued events are collected and the previous sender is
    /// restored. This helper doesn't answer input requests or wait for detached background tasks.
    ///
    /// # Arguments
    ///
    /// * `ctx` - The test context whose event sender will be temporarily replaced.
    /// * `action` - The handler or async closure to run with that context.
    ///
    /// # Returns
    ///
    /// The handler's result and its captured events, including events sent before an error.
    pub(crate) async fn capture_events<T>(
        ctx: &mut Context,
        action: impl AsyncFnOnce(&mut Context) -> T,
    ) -> (T, Vec<EngineEvent>) {
        let mut events = Vec::new();
        let result = respond_to_events(ctx, action, |event| events.push(event)).await;
        (result, events)
    }

    /// Run a handler while a test consumer handles its output and input requests.
    ///
    /// The consumer runs concurrently with the handler and receives queued events before this
    /// function returns. Input events must be answered or their reply senders dropped by the
    /// consumer. The previous context sender is restored when the handler finishes.
    /// Detached background tasks are not awaited.
    ///
    /// # Arguments
    ///
    /// * `ctx` - The context whose event sender will be temporarily replaced.
    /// * `action` - The handler or async closure to run.
    /// * `on_event` - The consumer that receives each event in order.
    ///
    /// # Returns
    ///
    /// The handler's result, after all queued events have been consumed.
    pub(crate) async fn respond_to_events<T>(
        ctx: &mut Context,
        action: impl AsyncFnOnce(&mut Context) -> T,
        mut on_event: impl FnMut(EngineEvent),
    ) -> T {
        let (tx, mut rx) = mpsc::channel(1);
        let previous_sender = ctx.event_tx.replace(tx);
        let result = {
            let action = action(ctx);
            tokio::pin!(action);

            loop {
                tokio::select! {
                    result = &mut action => break result,
                    Some(event) = rx.recv() => on_event(event),
                }
            }
        };

        while let Ok(event) = rx.try_recv() {
            on_event(event);
        }

        ctx.event_tx = previous_sender;
        result
    }

    /// Create a config with the mock LLM provider.
    pub(crate) fn get_config(mock_config: MockConfig) -> Config {
        let mut config = Config {
            voyageai: Some(VoyageAIConfig {
                reranker: Some(DEFAULT_VOYAGE_RERANK_MODEL.into()),
                embedding_model: Some(DEFAULT_VOYAGE_EMBEDDING_MODEL.into()),
                embedding_dims: Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize),
                api_key: Some(String::new()),
            }),
            mock: Some(mock_config),
            ..Default::default()
        };

        temp_env::with_var_unset("MAX_CONCURRENT_REQUESTS", || config.read_env()).unwrap();
        config
    }

    /// Create a context with mock LLM responses and no event sender.
    /// Tests that inspect output can install an event sender on the returned context.
    pub(crate) fn create_test_context(llm_responses: Vec<String>) -> Context {
        let config = get_config(MockConfig {
            responses: llm_responses,
        });

        let embedding_config = config.get_embedding_config().unwrap();

        Context {
            state: State::default(),
            event_tx: None,
            store: LanceZoteroStore::from_embedding_config(embedding_config),
            config,
            path_options: PathOptions::default(),
        }
    }

    /// Isolated, per-test filesystem locations that mirror the `temp_db` pattern used in the
    /// `zqa-rag` LanceDB tests: a unique temporary database directory, the toy Zotero library
    /// shipped under `assets/`, and a temporary batch-iter file.
    ///
    /// The [`TempDir`] guard is owned by this struct and must be kept alive for the duration of the
    /// test; dropping it deletes the temporary database. Multiple contexts built from the same
    /// `TestPaths` share one database, mirroring the setup/act split that many tests use (populate
    /// with one context, then assert with another).
    pub(crate) struct TestPaths {
        pub(crate) dir: TempDir,
        pub(crate) db_uri: String,
        pub(crate) path_options: PathOptions,
    }

    impl TestPaths {
        pub(crate) fn new() -> Self {
            let dir = tempfile::tempdir().unwrap();
            let db_uri = dir
                .path()
                .join("lancedb-table")
                .to_str()
                .unwrap()
                .to_string();
            let library_path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("assets")
                .join("Zotero");

            Self {
                dir,
                db_uri,
                path_options: PathOptions {
                    library_path: Some(library_path),
                },
            }
        }

        /// Build a [`Context`] bound to these isolated paths, seeded with the given mock LLM
        /// responses. Reuses [`create_test_context`](create_test_context) for config/schema
        /// setup, then points the store at the temp database and installs the isolated [`PathOptions`].
        pub(crate) fn context(&self, llm_responses: Vec<String>) -> Context {
            let mut ctx = create_test_context(llm_responses);
            ctx.store = ctx.store.with_uri(&self.db_uri);
            ctx.path_options = self.path_options.clone();
            ctx
        }

        /// Run `/process` with the temporary directory as the state directory, so that tests leave
        /// the developer's own processing cursor alone.
        pub(crate) async fn process(
            &self,
            limit: Option<NonZeroUsize>,
            ctx: &mut Context,
        ) -> Result<(), CLIError> {
            temp_env::async_with_vars(
                [("ZQA_STATE_DIR", Some(self.dir.path()))],
                handle_process_cmd(limit, ctx),
            )
            .await
        }

        /// Build a [`Context`] bound to these isolated paths that uses the developer's own config
        /// and API keys, so queries call real providers and cost money. Only `#[ignore]`d tests
        /// should use this.
        ///
        /// # Panics
        ///
        /// * If the config can't be loaded, or has no section for its embedding provider.
        pub(crate) fn live_context(&self) -> Context {
            dotenv::dotenv().ok();
            let config = crate::load_config().unwrap();

            Context {
                state: State::default(),
                event_tx: None,
                store: LanceZoteroStore::from_config(&config)
                    .unwrap()
                    .with_uri(&self.db_uri),
                config,
                path_options: self.path_options.clone(),
            }
        }
    }

    /// Read one HTTP/1.1 request from `stream`, returning its request path and UTF-8 body.
    async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, String) {
        let mut buf = Vec::new();
        let mut tmp = [0_u8; 4096];
        let header_end = loop {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF before HTTP headers");
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos + 4;
            }
        };

        let headers = std::str::from_utf8(&buf[..header_end]).unwrap();
        let path = headers
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("")
            .to_string();
        let content_length: usize = headers
            .lines()
            .find_map(|line| {
                let (name, value) = line.split_once(':')?;
                name.eq_ignore_ascii_case("content-length")
                    .then(|| value.trim().parse().unwrap())
            })
            .unwrap_or(0);

        while buf.len() - header_end < content_length {
            let n = stream.read(&mut tmp).await.unwrap();
            assert!(n > 0, "unexpected EOF before HTTP body");
            buf.extend_from_slice(&tmp[..n]);
        }

        let body =
            String::from_utf8(buf[header_end..header_end + content_length].to_vec()).unwrap();
        (path, body)
    }

    /// Spawn a local HTTP/1.1 mock server on an ephemeral loopback port.
    ///
    /// Each accepted connection reads one request, passes `(path, body)` to `handler`, and writes
    /// the returned `(status, json_body)` back with `Connection: close`.
    ///
    /// # Arguments
    ///
    /// * `handler` - Async handler receiving `(path, body)` and returning `(http_status, body)`.
    ///
    /// # Returns
    ///
    /// * The server's base URL (e.g., `http://127.0.0.1:12345`).
    /// * A [`tokio::task::JoinHandle`] for the accept loop task; abort it when the test finishes.
    pub(crate) async fn spawn_mock_http_server<F, Fut>(
        handler: F,
    ) -> (String, tokio::task::JoinHandle<()>)
    where
        F: Fn(String, String) -> Fut + Send + Sync + 'static,
        Fut: Future<Output = (&'static str, String)> + Send + 'static,
    {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}", listener.local_addr().unwrap());
        let handler = Arc::new(handler);

        let handle = tokio::spawn(async move {
            while let Ok((mut stream, _)) = listener.accept().await {
                let handler = Arc::clone(&handler);
                tokio::spawn(async move {
                    let (path, body) = read_http_request(&mut stream).await;
                    let (status, response_body) = handler(path, body).await;
                    let response = format!(
                        "HTTP/1.1 {status}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{response_body}",
                        response_body.len()
                    );
                    let _ = stream.write_all(response.as_bytes()).await;
                });
            }
        });

        (base_url, handle)
    }

    /// Build a minimal valid single-page PDF with no text content.
    pub(crate) fn minimal_blank_pdf() -> Vec<u8> {
        let objects = [
            "1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n",
            "2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n",
            "3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] >>\nendobj\n",
        ];
        let mut out = String::from("%PDF-1.4\n");
        let mut offsets = Vec::with_capacity(objects.len());
        for obj in objects {
            offsets.push(out.len());
            out.push_str(obj);
        }
        let xref_offset = out.len();
        write!(out, "xref\n0 {}\n0000000000 65535 f \n", objects.len() + 1).unwrap();
        for offset in offsets {
            writeln!(out, "{offset:010} 00000 n ").unwrap();
        }
        write!(
            out,
            "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n",
            objects.len() + 1
        )
        .unwrap();
        out.into_bytes()
    }
}
