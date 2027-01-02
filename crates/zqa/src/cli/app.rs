use std::io::{self, BufRead, Write};
use std::sync::Arc;

use rpassword::read_password;
use rustyline::error::ReadlineError;
use tokio::sync::mpsc;
use zqa_rag::pricing::get_usd_exchange_rate;

use crate::cli::commands::{Command, parse_command};
use crate::cli::errors::CLIError;
use crate::cli::handlers::batch::handle_batch_cmd;
use crate::cli::handlers::cli::{
    handle_config_cmd, handle_help_cmd, handle_new_conversation_cmd, handle_quit_cmd,
};
use crate::cli::handlers::conversation::{handle_resume_cmd, save_current_conversation};
use crate::cli::handlers::documents::handle_docs_cmd;
use crate::cli::handlers::library::{
    handle_checkhealth_cmd, handle_dedup_cmd, handle_doctor_cmd, handle_index_cmd,
    handle_process_cmd, handle_stats_cmd,
};
use crate::cli::handlers::query::{handle_query_cmd, handle_search_cmd, search_titles};
use crate::cli::placeholder::PlaceholderText;
use crate::cli::readline::get_readline_config;
use crate::common::{CliCommand, Context};
use crate::io::{EngineEvent, TerminalProgress};
use crate::state::UsageMetadata;
use crate::utils::terminal::{DIM_TEXT, RESET};

/// Handle a single command or query from the user.
///
/// # Arguments
///
/// * `command` - The command string entered by the user.
/// * `ctx` - A `Context` object that contains CLI args
///
/// # Returns
///
/// `Ok(true)` if the CLI should continue running, `Ok(false)` if it should exit.
pub(crate) async fn dispatch_command(command: &str, ctx: &mut Context) -> Result<bool, CLIError> {
    let command =
        parse_command(command.trim()).map_err(|e| CLIError::CommandError(e.to_string()))?;

    match command {
        Command::Batch(subcmd) => handle_batch_cmd(subcmd, ctx).await,
        Command::CheckHealth => handle_checkhealth_cmd(ctx).await,
        Command::Config => handle_config_cmd(ctx).await,
        Command::Dedup => handle_dedup_cmd(ctx).await,
        Command::Docs(subcmd) => handle_docs_cmd(subcmd, ctx).await,
        Command::Doctor => handle_doctor_cmd(ctx).await,
        Command::DoNothing => {
            return Ok(true);
        }
        Command::Help => handle_help_cmd(ctx).await,
        Command::Index => handle_index_cmd(ctx).await,
        Command::NewConversation => handle_new_conversation_cmd(ctx).await,
        Command::Process { limit } => handle_process_cmd(limit, ctx).await,
        Command::Quit => {
            return handle_quit_cmd(ctx).await.and(Ok(false));
        }
        Command::Query { text } => handle_query_cmd(text, ctx).await,
        Command::Resume => handle_resume_cmd(ctx).await,
        Command::Search { query } => {
            handle_search_cmd(query, ctx).await?;
            ctx.emit(EngineEvent::Text {
                message: "\n".into(),
            })
            .await?;
            Ok(())
        }
        Command::Stats => handle_stats_cmd(ctx).await,
    }
    .and(Ok(true))
}

/// Given a positive number, returns a thousands separator-formatted string representation
///
/// # Arguments:
///
/// * `num` - The number to format
///
/// # Returns
///
/// The thousands-separated string
///
/// NOTE: `format_count` in `zqa-gui`'s `main.rs` formats counts the same way for the GUI usage
/// line. Maintainers should keep the two in sync.
fn format_number(num: u32) -> String {
    num.to_string()
        .as_bytes()
        .rchunks(3)
        .rev()
        .map(std::str::from_utf8)
        .collect::<Result<Vec<&str>, _>>()
        .unwrap_or_default()
        .join(",")
}

/// Write a dimmed footer of the turn's token usage and the current session's total cost so far.
///
/// # Arguments
///
/// * `output` - A `Write` destination.
/// * `usage` - Usage statistics for the current turn.
/// * `ctx` - The app context.
///
/// # Errors
///
/// * [`CLIError::IOError`] if any writes fail.
async fn write_usage_footer(
    output: &mut impl Write,
    usage: &UsageMetadata,
    ctx: &Context,
) -> Result<(), CLIError> {
    write!(output, "\n{DIM_TEXT}-----\n")?;
    writeln!(output, "Turn's token usage:")?;
    writeln!(
        output,
        "\tInput tokens: {}",
        format_number(usage.input_tokens)
    )?;
    write!(
        output,
        "\tOutput tokens: {}\n\n",
        format_number(usage.output_tokens)
    )?;

    if ctx.state.usage.estimated_cost > 0 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "exact below 2^53 microdollars, about $9B"
        )]
        let cost = ctx.state.usage.estimated_cost as f64 / 1_000_000.0;

        let rate = *ctx
            .state
            .exchange_rate
            .get_or_init(|| get_usd_exchange_rate(&ctx.config.currency))
            .await;
        let (cost, currency) = match rate {
            Some(rate) => (cost * rate, ctx.config.currency.to_ascii_uppercase()),
            None => (cost, String::from("USD")),
        };

        writeln!(
            output,
            "\tSession cost: {cost:.4} {currency} ({})",
            ctx.config.get_generation_model_name().unwrap_or_default()
        )?;
    }

    write!(output, "\n{RESET}")?;

    Ok(())
}

/// Run one REPL command, rendering its events while it runs.
///
/// Events are rendered as they arrive, so a prompt is answered from `input` while the command
/// waits on it. Events still queued when the command finishes are rendered before this returns.
/// Progress bars the command left unfinished are then cleared, so they can't draw over the error
/// that may follow. They are also cleared when rendering an event fails, before that error is
/// returned. If the command fails, its error is written to `err` and the REPL keeps running.
///
/// # Arguments
///
/// * `command` - The command string entered by the user.
/// * `ctx` - Application state, configuration, storage, and the event sender.
/// * `rx` - The receiver for events sent through `ctx`.
/// * `input` - Input for event-prompt replies.
/// * `output` - Output for model text, status updates, and prompts.
/// * `err` - Output for warnings and errors.
/// * `pbar_manager` - The progress bars that progress events update.
///
/// # Returns
///
/// `Ok(true)` if the REPL should keep running, `Ok(false)` if the command asked it to exit.
///
/// # Errors
///
/// * `CLIError::IOError` - If rendering an event, writing the command's error, or reading a prompt
///   reply fails.
async fn run_command<R: BufRead, O: Write, E: Write>(
    command: &str,
    ctx: &mut Context,
    rx: &mut mpsc::Receiver<EngineEvent>,
    input: &mut R,
    output: &mut O,
    err: &mut E,
    pbar_manager: &mut TerminalProgress,
) -> Result<bool, CLIError> {
    let (result, command_usage) = render_while(
        dispatch_command(command, ctx),
        rx,
        input,
        output,
        err,
        pbar_manager,
    )
    .await?;

    if let Some(usage) = command_usage {
        write_usage_footer(output, &usage, ctx).await?;
    }

    match result {
        Ok(keep_running) => Ok(keep_running),
        Err(e) => {
            writeln!(err, "{e}")?;
            Ok(true)
        }
    }
}

/// Run `future` to completion while rendering the events it sends on `rx`.
///
/// Events are rendered as they arrive, so a prompt the future is waiting on gets its reply from
/// `input`. Events still queued when the future finishes are rendered before this returns. The
/// progress bars are then cleared, including when rendering an event fails.
///
/// # Arguments
///
/// * `future` - The work whose events to render, such as a dispatched command.
/// * `rx` - The receiver for events sent by `future`.
/// * `input` - Input for event-prompt replies.
/// * `output` - Output for model text, status updates, and prompts.
/// * `err` - Output for warnings and errors.
/// * `pbar_manager` - The progress bars that progress events update.
///
/// # Returns
///
/// The output of `future`, and the sum of its `TokenUsage` events, or `None` if it sent none.
///
/// # Errors
///
/// * `CLIError::IOError` - If rendering an event or reading a prompt reply fails. `future` is
///   dropped unfinished in that case.
pub(crate) async fn render_while<T, R: BufRead, O: Write, E: Write>(
    future: impl Future<Output = T>,
    rx: &mut mpsc::Receiver<EngineEvent>,
    input: &mut R,
    output: &mut O,
    err: &mut E,
    pbar_manager: &mut TerminalProgress,
) -> Result<(T, Option<UsageMetadata>), CLIError> {
    let mut usage: Option<UsageMetadata> = None;

    tokio::pin!(future);

    // A labeled block keeps `future` in this function's state; an inner `async` block would
    // nest it and push the `cli` future past clippy's `large_futures` limit.
    let rendered = 'render: {
        let result = loop {
            tokio::select! {
                result = &mut future => break result,
                Some(event) = rx.recv() => {
                    if let EngineEvent::TokenUsage { usage: delta } = &event {
                        *usage.get_or_insert_default() += *delta;
                    }

                    if let Err(e) = event.handle_event(input, output, err, read_password, pbar_manager) {
                        break 'render Err(e);
                    }
                }
            }
        };

        while let Ok(event) = rx.try_recv() {
            if let EngineEvent::TokenUsage { usage: delta } = &event {
                *usage.get_or_insert_default() += *delta;
            }

            if let Err(e) = event.handle_event(input, output, err, read_password, pbar_manager) {
                break 'render Err(e);
            }
        }

        Ok(result)
    };

    pbar_manager.clear_all();

    Ok((rendered?, usage))
}

/// Run a single command given on the command line, without starting the REPL.
///
/// The command's result goes to `out`, one item per line. Everything else it reports, such as
/// timing and warnings, is sent as events on `ctx`, so the caller must render those while this
/// runs. The `zqa search` path renders them to `stderr`, which keeps `out` scriptable.
///
/// # Arguments
///
/// * `command` - The subcommand parsed from the command-line arguments.
/// * `ctx` - Application state, configuration, storage, and the event sender.
/// * `out` - Output for the command's result.
///
/// # Errors
///
/// * `CLIError::CommandError` - If a search query is blank.
/// * `CLIError::LanceError` - If the query cannot be embedded or the table cannot be searched.
/// * `CLIError::LLMError` - If the configured reranker cannot be created or reranking fails.
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
/// * `CLIError::IOError` - If writing to `out` fails for any reason other than a closed pipe.
pub(crate) async fn run_subcommand<O: Write>(
    command: CliCommand,
    ctx: &mut Context,
    out: &mut O,
) -> Result<(), CLIError> {
    match command {
        CliCommand::Search { query } => {
            let titles = search_titles(&query.join(" "), ctx).await?;
            let written = titles
                .iter()
                .try_for_each(|title| writeln!(out, "{title}"))
                .and_then(|()| out.flush());

            match written {
                // A reader that stops early, as in `zqa search foo | head -3`, closes the pipe
                // once it has all the output it wants.
                Err(e) if e.kind() == io::ErrorKind::BrokenPipe => {}
                result => result?,
            }
        }
    }

    Ok(())
}

/// Handle one readline outcome in the REPL loop.
///
/// `UnexpectedEof` while reading a prompt inside a command cancels only that command so an
/// unsaved conversation is not lost. `ReadlineError::Interrupted` delegates to `/quit`, staying in
/// the REPL if saving fails. `ReadlineError::Eof` and other readline errors save the conversation
/// before exiting and return `Ok(false)` even if saving fails so a closed `stdin` cannot spin
/// forever.
///
/// # Arguments
///
/// * `readline` - The result returned by `rustyline::Editor::readline`.
/// * `ctx` - Application state, configuration, storage, and the event sender.
/// * `rx` - The receiver for events sent through `ctx`.
/// * `input` - Input for event-prompt replies.
/// * `output` - Output for model text, status updates, and prompts.
/// * `err` - Output for warnings and errors.
/// * `pbar_manager` - The progress bars that progress events update.
///
/// # Returns
///
/// `Ok(true)` if the REPL should keep running, or `Ok(false)` if it should exit.
///
/// # Errors
///
/// * [`CLIError::IOError`] if rendering an event, writing a notice, or reading a prompt reply
///   fails (other than `UnexpectedEof` from an inner prompt, which cancels the command).
/// * [`CLIError::LockPoisoningError`] or [`CLIError::ChannelSendError`] if saving the conversation
///   on EOF or another readline error fails to lock state or emit an error event.
async fn handle_readline<R: BufRead, O: Write, E: Write>(
    readline: Result<String, ReadlineError>,
    ctx: &mut Context,
    rx: &mut mpsc::Receiver<EngineEvent>,
    input: &mut R,
    output: &mut O,
    err: &mut E,
    pbar_manager: &mut TerminalProgress,
) -> Result<bool, CLIError> {
    match readline {
        Ok(command) => {
            match run_command(&command, ctx, rx, input, output, err, pbar_manager).await {
                Ok(keep_running) => Ok(keep_running),
                Err(CLIError::IOError(e)) if e.kind() == io::ErrorKind::UnexpectedEof => {
                    writeln!(err, "\nCommand cancelled.")?;
                    Ok(true)
                }
                Err(e) => Err(e),
            }
        }
        Err(ReadlineError::Signal(rustyline::error::Signal::Resize)) => {
            // Handle SIGWINCH; we should just rewrite the prompt and continue
            Ok(true)
        }
        Err(ReadlineError::Interrupted) => {
            // Ctrl-C saves and exits like `/quit`, and stays in the REPL if saving fails.
            run_command("/quit", ctx, rx, input, output, err, pbar_manager).await
        }
        Err(_) => {
            // Ctrl-D and readline failures save the conversation before exiting, and still exit if
            // saving fails so a closed stdin cannot spin forever.
            let (save_result, _) = render_while(
                save_current_conversation(ctx),
                rx,
                input,
                output,
                err,
                pbar_manager,
            )
            .await?;
            let _ = save_result?;
            Ok(false)
        }
    }
}

/// The core CLI implementation that implements a REPL for user commands.
///
/// # Arguments
///
/// * `ctx` - Application state, configuration, storage, and the event sender.
/// * `rx` - A channel that receives `EngineEvent`s.
/// * `input` - Input for event-prompt replies.
/// * `output` - Output for model text, status updates, and prompts.
/// * `err` - Output for warnings and errors.
///
/// # Errors
///
/// * `CLIError::ReadlineError` - If we could not get the history file path, a `readline` editor could not be created,
///   or the history could not be saved.
/// * `CLIError::IOError` - If rendering an event, flushing output, or reading a prompt reply fails.
/// * `CLIError::StateDirError` - If the state dir could not be obtained.
pub(crate) async fn cli<R: BufRead, O: Write, E: Write>(
    mut ctx: Context,
    mut rx: mpsc::Receiver<EngineEvent>,
    mut input: R,
    mut output: O,
    mut err: E,
) -> Result<(), CLIError> {
    // First, get the path to the history file used by the `readline` implementation.
    let user_dirs = directories::UserDirs::new().ok_or(CLIError::ReadlineError(
        "Could not get user directories".into(),
    ))?;
    let home_dir = user_dirs.home_dir();
    let history_path = home_dir.join(".zqa_history");

    // Create the `readline` "editor" with our `PlaceholderText` helper
    let mut rl =
        rustyline::Editor::<PlaceholderText, rustyline::history::DefaultHistory>::with_config(
            get_readline_config(),
        )
        .map_err(|e| CLIError::ReadlineError(e.to_string()))?;

    if rl.load_history(&history_path).is_err() {
        log::debug!("No previous history.");
    }

    rl.set_helper(Some(PlaceholderText::new(
        "Type in a question or /help for options".to_string(),
        Arc::clone(&ctx.state.imports),
    )));

    let mut pbar_manager = TerminalProgress::new();

    loop {
        let readline = rl.readline(">>> ");

        if let Ok(command) = &readline
            && !command.trim().is_empty()
            && let Err(e) = rl.add_history_entry(command.trim())
        {
            log::debug!("Failed to write history entry: {e}");
        }

        if !handle_readline(
            readline,
            &mut ctx,
            &mut rx,
            &mut input,
            &mut output,
            &mut err,
            &mut pbar_manager,
        )
        .await?
        {
            break;
        }
    }

    rl.save_history(&history_path)
        .map_err(|e| CLIError::ReadlineError(e.to_string()))?;

    Ok(())
}

#[cfg(test)]
mod tests {

    use std::io;
    use std::sync::{Arc, atomic};

    use serde_json::json;
    use serial_test::serial;
    use temp_env;
    use tokio::sync::mpsc;
    use zqa_macros::{test_contains, test_eq, test_ok};
    use zqa_macros_proc::retry;
    use zqa_rag::constants::{
        DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
    };
    use zqa_rag::embedding::common::EmbeddingProviderConfig;
    use zqa_rag::llm::base::{ChatHistoryContent, ChatHistoryItem, MessageRole};
    use zqa_rag::llm::tools::Tool;
    use zqa_rag::reranking::common::RerankProviderConfig;

    use super::{dispatch_command, handle_readline, run_command, run_subcommand};
    use crate::cli::errors::CLIError;
    use crate::common::test_support::{
        TestPaths, capture_events, create_test_context, respond_to_events,
    };
    use crate::common::{CliCommand, Context};
    use crate::io::{EngineEvent, TerminalProgress};
    use crate::state::UsageMetadata;
    use crate::store::common::ZoteroStore;
    use crate::store::lance::LanceZoteroStore;
    use crate::tools::arxiv::{ARXIV_FETCH_TOOL_NAME, ARXIV_SEARCH_TOOL_NAME};
    use crate::tools::documents::QUERY_DOCUMENTS_TOOL_NAME;
    use crate::tools::retrieval::RetrievalTool;

    fn make_retrieval_tool(
        paths: &TestPaths,
        cost_tx: mpsc::UnboundedSender<UsageMetadata>,
    ) -> RetrievalTool<LanceZoteroStore> {
        let api_key = std::env::var("VOYAGE_AI_API_KEY").unwrap_or_default();
        let config = zqa_rag::config::VoyageAIConfig {
            api_key,
            embedding_model: DEFAULT_VOYAGE_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            reranker: DEFAULT_VOYAGE_RERANK_MODEL.into(),
            max_concurrent_requests: zqa_rag::constants::DEFAULT_MAX_CONCURRENT_REQUESTS,
            max_retries: zqa_rag::constants::DEFAULT_MAX_RETRIES,
        };
        let schema = Arc::new(arrow_schema::Schema::new(vec![
            arrow_schema::Field::new("library_key", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("title", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("file_path", arrow_schema::DataType::Utf8, false),
            arrow_schema::Field::new("pdf_text", arrow_schema::DataType::Utf8, false),
        ]));
        let embedding_config = EmbeddingProviderConfig::VoyageAI(config.clone());
        let store =
            LanceZoteroStore::from_schema(embedding_config.clone(), schema).with_uri(&paths.db_uri);

        RetrievalTool::new(
            Arc::new(store),
            embedding_config,
            Some(RerankProviderConfig::VoyageAI(config)),
            paths.path_options.library_path.clone(),
            cost_tx,
        )
    }

    #[tokio::test]
    #[serial]
    async fn test_dispatch_new_command_resets_conversation_state() {
        let temp_dir = tempfile::tempdir().unwrap();
        let state_dir = temp_dir.path().to_str().unwrap().to_string();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.as_str()))], async {
            let mut ctx = create_test_context(vec![]);
            *ctx.state.title.lock().unwrap() = Some("Existing conversation".to_string());
            ctx.state
                .chat_history
                .lock()
                .unwrap()
                .push(ChatHistoryItem {
                    role: MessageRole::User,
                    content: vec![ChatHistoryContent::Text("Summarize this paper".into())],
                    native: None,
                });
            ctx.state.dirty.store(true, atomic::Ordering::Relaxed);

            let result = dispatch_command("/new", &mut ctx).await;
            test_ok!(result);
            assert!(result.unwrap());

            assert!(!ctx.state.dirty.load(atomic::Ordering::Relaxed));
            assert!(ctx.state.chat_history.lock().unwrap().is_empty());
            test_eq!(*ctx.state.title.lock().unwrap(), None);
        })
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn test_dispatch_resume_command_handles_no_saved_conversations() {
        let temp_dir = tempfile::tempdir().unwrap();
        let state_dir = temp_dir.path().to_str().unwrap().to_string();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.as_str()))], async {
            let mut ctx = create_test_context(vec![]);

            let (result, events) =
                capture_events(&mut ctx, async |ctx| dispatch_command("/resume", ctx).await).await;
            test_ok!(result);
            assert!(result.unwrap());
            assert!(events.iter().any(|event| matches!(
                event,
                EngineEvent::Text { message } if message.contains("No saved conversations found.")
            )));
        })
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn test_run_command_quit_then_resume_reloads_conversation() {
        let temp_dir = tempfile::tempdir().unwrap();
        let state_dir = temp_dir.path().to_str().unwrap().to_string();

        Box::pin(temp_env::async_with_vars(
            [("ZQA_STATE_DIR", Some(state_dir.as_str()))],
            async {
                let history = vec![ChatHistoryItem {
                    role: MessageRole::User,
                    content: vec![ChatHistoryContent::Text("Summarize this paper".into())],
                    native: None,
                }];
                let usage = UsageMetadata {
                    input_tokens: 1000,
                    output_tokens: 500,
                    estimated_cost: 1_234_500,
                    ..UsageMetadata::default()
                };
                let mut output = Vec::new();
                let mut err = Vec::new();

                let mut ctx = create_test_context(vec![]);
                let (tx, mut rx) = mpsc::channel(256);
                ctx.event_tx = Some(tx);
                *ctx.state.title.lock().unwrap() = Some("Existing conversation".to_string());
                *ctx.state.chat_history.lock().unwrap() = history.clone();
                ctx.state.usage = usage;
                ctx.state.dirty.store(true, atomic::Ordering::Relaxed);

                let keep_running = run_command(
                    "/quit",
                    &mut ctx,
                    &mut rx,
                    &mut io::empty(),
                    &mut output,
                    &mut err,
                    &mut TerminalProgress::new(),
                )
                .await;
                test_ok!(keep_running);
                assert!(!keep_running.unwrap());

                // A fresh context stands in for the next process: nothing is loaded until `/resume`.
                let mut ctx = create_test_context(vec![]);
                let (tx, mut rx) = mpsc::channel(256);
                ctx.event_tx = Some(tx);

                let keep_running = run_command(
                    "/resume",
                    &mut ctx,
                    &mut rx,
                    &mut "1\n".as_bytes(),
                    &mut output,
                    &mut err,
                    &mut TerminalProgress::new(),
                )
                .await;
                test_ok!(keep_running);
                assert!(keep_running.unwrap());

                // A command's `TokenUsage` events produce one footer with the turn's tokens and the
                // conversation's saved cost.
                ctx.state.exchange_rate.set(None).unwrap();
                let turn_usage = UsageMetadata {
                    input_tokens: 42,
                    output_tokens: 7,
                    ..UsageMetadata::default()
                };
                ctx.event_tx
                    .as_ref()
                    .unwrap()
                    .send(EngineEvent::TokenUsage { usage: turn_usage })
                    .await
                    .unwrap();

                let mut footer_output = Vec::new();
                let keep_running = run_command(
                    "/help",
                    &mut ctx,
                    &mut rx,
                    &mut io::empty(),
                    &mut footer_output,
                    &mut Vec::new(),
                    &mut TerminalProgress::new(),
                )
                .await;
                test_ok!(keep_running);

                let footer_output = String::from_utf8(footer_output).unwrap();
                test_eq!(footer_output.matches("Turn's token usage:").count(), 1);
                test_contains!(footer_output, "Input tokens: 42\n");
                test_contains!(footer_output, "Output tokens: 7\n");
                test_contains!(footer_output, "Session cost: 1.2345 USD");

                // A prompt that fails to read still clears the bars left on screen.
                let mut pbar_manager = TerminalProgress::new();
                EngineEvent::ProgressStart {
                    id: "unfinished".into(),
                    label: "Parsing".into(),
                    total: None,
                }
                .handle_event(
                    &mut io::empty(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                    super::read_password,
                    &mut pbar_manager,
                )
                .unwrap();
                let unfinished = pbar_manager.pbar_map["unfinished"].clone();

                let keep_running = run_command(
                    "/resume",
                    &mut ctx,
                    &mut rx,
                    &mut io::empty(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut pbar_manager,
                )
                .await;
                assert!(keep_running.is_err());
                assert!(pbar_manager.pbar_map.is_empty());
                assert!(unfinished.is_finished());

                // Ctrl-D at an inner prompt cancels only that command and keeps the REPL running.
                let mut cancel_err = Vec::new();
                let keep_running = handle_readline(
                    Ok("/resume".into()),
                    &mut ctx,
                    &mut rx,
                    &mut io::empty(),
                    &mut Vec::new(),
                    &mut cancel_err,
                    &mut pbar_manager,
                )
                .await;
                test_ok!(keep_running);
                assert!(keep_running.unwrap());
                test_contains!(String::from_utf8(cancel_err).unwrap(), "Command cancelled.");

                // Ctrl-C keeps the REPL open if saving the dirty conversation fails, then exits
                // once saving succeeds.
                ctx.state.dirty.store(true, atomic::Ordering::Relaxed);
                let blocker = temp_dir.path().join("blocker");
                std::fs::write(&blocker, b"not a directory").unwrap();
                let mut interrupt_err = Vec::new();
                let keep_running = Box::pin(temp_env::async_with_vars(
                    [("ZQA_STATE_DIR", Some(blocker.to_str().unwrap()))],
                    handle_readline(
                        Err(rustyline::error::ReadlineError::Interrupted),
                        &mut ctx,
                        &mut rx,
                        &mut io::empty(),
                        &mut Vec::new(),
                        &mut interrupt_err,
                        &mut pbar_manager,
                    ),
                ))
                .await;
                test_ok!(keep_running);
                assert!(keep_running.unwrap());
                test_contains!(
                    String::from_utf8(interrupt_err).unwrap(),
                    "could not save the current conversation"
                );
                test_eq!(ctx.state.chat_history.lock().unwrap().len(), history.len());

                let keep_running = handle_readline(
                    Err(rustyline::error::ReadlineError::Interrupted),
                    &mut ctx,
                    &mut rx,
                    &mut io::empty(),
                    &mut Vec::new(),
                    &mut Vec::new(),
                    &mut pbar_manager,
                )
                .await;
                test_ok!(keep_running);
                assert!(!keep_running.unwrap());

                // Ctrl-D at the prompt saves a dirty conversation before exiting.
                let eof_state_dir = tempfile::tempdir().unwrap();
                ctx.state.dirty.store(true, atomic::Ordering::Relaxed);
                let keep_running = Box::pin(temp_env::async_with_vars(
                    [(
                        "ZQA_STATE_DIR",
                        Some(eof_state_dir.path().to_str().unwrap()),
                    )],
                    async {
                        let res = handle_readline(
                            Err(rustyline::error::ReadlineError::Eof),
                            &mut ctx,
                            &mut rx,
                            &mut io::empty(),
                            &mut Vec::new(),
                            &mut Vec::new(),
                            &mut pbar_manager,
                        )
                        .await;
                        let saved = crate::state::get_conversation_history().unwrap().unwrap();
                        (res, saved)
                    },
                ))
                .await;
                test_ok!(keep_running.0);
                assert!(!keep_running.0.unwrap());
                test_eq!(keep_running.1.len(), 1);
                assert!(!ctx.state.dirty.load(atomic::Ordering::Relaxed));

                // Ctrl-D still exits when saving fails so closed stdin cannot loop forever.
                ctx.state.dirty.store(true, atomic::Ordering::Relaxed);
                let mut eof_err = Vec::new();
                let keep_running = Box::pin(temp_env::async_with_vars(
                    [("ZQA_STATE_DIR", Some(blocker.to_str().unwrap()))],
                    handle_readline(
                        Err(rustyline::error::ReadlineError::Eof),
                        &mut ctx,
                        &mut rx,
                        &mut io::empty(),
                        &mut Vec::new(),
                        &mut eof_err,
                        &mut pbar_manager,
                    ),
                ))
                .await;
                test_ok!(keep_running);
                assert!(!keep_running.unwrap());
                test_contains!(
                    String::from_utf8(eof_err).unwrap(),
                    "Error saving conversation:"
                );

                let output = String::from_utf8(output).unwrap();
                test_contains!(output, "Existing conversation (1 message)");
                test_contains!(output, "Resumed: Existing conversation");
                test_eq!(String::from_utf8(err).unwrap(), "");
                test_eq!(*ctx.state.chat_history.lock().unwrap(), history);
                test_eq!(
                    *ctx.state.title.lock().unwrap(),
                    Some("Existing conversation".to_string())
                );
                test_eq!(ctx.state.usage, usage);
            },
        ))
        .await;
    }

    /// A writer whose reader has closed the pipe, as `head` does once it has read enough lines.
    struct ClosedPipe;

    impl io::Write for ClosedPipe {
        fn write(&mut self, _: &[u8]) -> io::Result<usize> {
            Err(io::ErrorKind::BrokenPipe.into())
        }

        fn flush(&mut self) -> io::Result<()> {
            Err(io::ErrorKind::BrokenPipe.into())
        }
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_dispatch_dedup_command() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut ctx = paths.context(vec![]);

        let process_result = paths.process(None, &mut ctx).await;
        test_ok!(process_result);

        let (dedup_result, events) =
            capture_events(&mut ctx, async |ctx| dispatch_command("/dedup", ctx).await).await;
        test_ok!(dedup_result);
        assert!(dedup_result.unwrap());
        assert!(events.iter().any(|event| matches!(
            event,
            EngineEvent::Text { message } if message.contains("Deduped ")
        )));

        let (search_result, events) = capture_events(&mut ctx, async |ctx| {
            dispatch_command("/search machine learning", ctx).await
        })
        .await;
        test_ok!(search_result);
        assert!(search_result.unwrap());
        // The REPL keeps a blank line after the results.
        assert!(matches!(
            events.last(),
            Some(EngineEvent::Text { message }) if message == "\n"
        ));

        // A reader that closes the pipe early ends the output without an error.
        let (subcommand_result, _) = capture_events(&mut ctx, async |ctx| {
            let query = vec!["machine".into(), "learning".into()];
            run_subcommand(CliCommand::Search { query }, ctx, &mut ClosedPipe).await
        })
        .await;
        test_ok!(subcommand_result);
    }

    #[tokio::test]
    async fn test_run_subcommand_rejects_blank_search() {
        let mut ctx = create_test_context(vec![]);
        let mut out = Vec::new();

        let result = run_subcommand(
            CliCommand::Search {
                query: vec!["  ".into()],
            },
            &mut ctx,
            &mut out,
        )
        .await;
        assert!(matches!(result, Err(CLIError::CommandError(_))));
        assert_eq!(String::from_utf8(out).unwrap(), "");
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_call_returns_results_key() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut setup_ctx = paths.context(vec![]);

        // Create test database with assets data
        let setup_result = paths.process(None, &mut setup_ctx).await;
        test_ok!(setup_result);

        // Now test the retrieval tool
        let (cost_tx, mut cost_rx) = mpsc::unbounded_channel();
        let tool = make_retrieval_tool(&paths, cost_tx);

        let result = tool.call(json!({"query": "machine learning"})).await;
        test_ok!(result);

        let value = result.unwrap();
        assert!(
            value.get("results").is_some(),
            "Expected 'results' key in output, got: {value}"
        );

        // Each search reports its embedding and reranking usage exactly once.
        let usage = cost_rx
            .try_recv()
            .expect("the search should report its usage");
        assert!(
            usage.estimated_cost > 0,
            "Expected a nonzero estimated cost, got: {usage:?}"
        );
        assert!(
            cost_rx.try_recv().is_err(),
            "Expected a single usage update"
        );
    }

    /// Index the toy library, then run `commands` in one session against real providers, printing
    /// each event as it arrives.
    ///
    /// The database and state directory are temporary. Tests that call this must be `#[serial]`,
    /// since it sets `ZQA_STATE_DIR`.
    ///
    /// # Arguments
    ///
    /// * `commands` - What a user would type at the prompt, in order: questions or slash commands.
    ///
    /// # Returns
    ///
    /// The session's context, and the events from `commands`, without those from indexing.
    ///
    /// # Panics
    ///
    /// * If the developer's config can't be loaded, or indexing or a command fails.
    /// * If a command asks for input, since nothing here can answer it.
    async fn run_live_session(commands: &[&str]) -> (Context, Vec<EngineEvent>) {
        let paths = TestPaths::new();
        let state_dir = tempfile::tempdir().unwrap();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.path()))], async {
            let mut ctx = paths.live_context();
            let mut events = Vec::new();

            dispatch_command("/process", &mut ctx).await.unwrap();
            assert!(ctx.store.exists().await, "indexing the toy library failed");

            for command in commands {
                println!(">>> {command}");
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| dispatch_command(command, ctx).await,
                    |event| {
                        print!("{event}");
                        assert!(
                            !matches!(
                                event,
                                EngineEvent::Confirm { .. }
                                    | EngineEvent::Choose { .. }
                                    | EngineEvent::Line { .. }
                                    | EngineEvent::Secret { .. }
                            ),
                            "`{command}` asked for input"
                        );
                        events.push(event);
                    },
                )
                .await;
                test_ok!(result);
            }

            (ctx, events)
        })
        .await
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial]
    #[ignore = "Manual test for debugging a session; calls real providers"]
    async fn test_live_session() {
        // NOTE: Maintainers: edit these commands to see what a session does, and run this with
        // `cargo test -p zqa test_live_session -- --ignored --nocapture`.
        run_live_session(&[
            "What does my library say about oversampling in defect prediction?",
            "/docs list",
        ])
        .await;
    }

    #[tokio::test(flavor = "multi_thread")]
    #[serial]
    #[ignore = "calls real providers and the live arXiv API"]
    async fn test_live_arxiv_paper_is_fetched_and_read() {
        let (ctx, events) = run_live_session(&[
            "Find the arXiv paper \"Attention Is All You Need\", which is not in my library. \
             Using its full text, what label smoothing value was used in training?",
        ])
        .await;

        // The position of the first successful response from a tool. The model may call other tools
        // in between, or retry one that failed.
        let first_success = |tool: &str| {
            events.iter().position(|event| {
                matches!(event, EngineEvent::ToolResponse { name, response: Ok(_), .. } if name == tool)
            })
        };
        let search = first_success(ARXIV_SEARCH_TOOL_NAME).expect("no arXiv search succeeded");
        let fetch = first_success(ARXIV_FETCH_TOOL_NAME).expect("no arXiv fetch succeeded");
        // The document tool also returns `Ok` when reading a document fails, so look for passages.
        let read = events
            .iter()
            .position(|event| {
                let EngineEvent::ToolResponse {
                    name,
                    response: Ok(response),
                    ..
                } = event
                else {
                    return false;
                };

                name == QUERY_DOCUMENTS_TOOL_NAME
                    && response["results"].as_array().is_some_and(|results| {
                        results.iter().any(|result| {
                            result["filename"]
                                .as_str()
                                .is_some_and(|name| name.starts_with("arxiv:1706.03762"))
                                && result["chunks"] != json!([])
                        })
                    })
            })
            .expect("no passages were read from the paper");

        assert!(
            search < fetch && fetch < read,
            "expected search < fetch < read, got {search}, {fetch}, {read}"
        );
        assert!(
            ctx.state
                .imports
                .read()
                .unwrap()
                .keys()
                .any(|key| key.starts_with("arxiv:1706.03762"))
        );
    }
}
