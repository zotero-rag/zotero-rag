#![warn(clippy::all, clippy::pedantic)]
#![allow(clippy::doc_markdown)]
#![allow(clippy::cast_precision_loss)]
#![allow(clippy::cast_possible_wrap)]

use std::io::{IsTerminal, Write, stderr, stdout};
use std::path::Path;

use clap::Parser;

pub mod cli;
pub mod common;
pub mod config;
mod currency_tables;
pub mod io;
pub mod session;
pub mod state;
pub mod store;
pub mod tools;
pub mod utils;

// Re-export commonly used items
use cli::app::{cli, render_while, run_subcommand};
use common::{Args, Context, setup_logger};
use config::Config;
use state::{is_first_run, mark_first_run_complete, oobe};
pub use store::lance::LanceZoteroStore;
use tokio::sync::{mpsc, oneshot};
use zqa_rag::config::{LLMClientConfig, OllamaConfig};
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::reranking::common::RerankProviderConfig;

use crate::cli::errors::CLIError;
use crate::common::{PathOptions, State};
use crate::io::{EngineEvent, TerminalProgress};
use crate::state::StateError;
use crate::utils::terminal::{RESET, YELLOW, YELLOW_BOLD};

/// Run first-run setup, then load the config it wrote into `ctx`.
///
/// Setup asks its questions as prompt events on `ctx`, so the caller must render events and reply
/// while this runs. If the user declines setup, nothing is written and the config is reloaded
/// unchanged. The store is left as it is; [`start`] builds it from the new config afterwards.
///
/// # Arguments
///
/// * `ctx` - The context whose event sender carries the prompts, and that receives the new config.
///
/// # Errors
///
/// * Returns a [`CLIError`] if setup fails or the new config can't be loaded. `ctx` keeps its
///   previous config in that case.
pub(crate) async fn run_setup(ctx: &mut Context) -> Result<(), CLIError> {
    oobe(ctx).await?;

    ctx.config = load_config()?;

    Ok(())
}

/// Load configuration from an optional TOML file path and apply environment variable overrides.
///
/// # Arguments
///
/// * `config_path` - Path to the TOML config file, if one was resolved. Missing files are ignored
///   and default configuration is used.
///
/// # Errors
///
/// * [`CLIError::ConfigError`] if `config_path` exists but cannot be read or parsed, or if an
///   environment variable override cannot be parsed.
fn load_config_from_path(config_path: Option<&Path>) -> Result<Config, CLIError> {
    // Load the configs in priority order: TOML < env < CLI args
    let mut config = Config::default();

    if let Some(path) = config_path
        && path.exists()
    {
        config = Config::from_file(path)?;
    }

    // Overwrite with env
    config.read_env()?;

    Ok(config)
}

/// Load the application configuration from the TOML config file (if present) and the
/// environment, in priority order: TOML < env.
///
/// # Errors
///
/// * [`CLIError::ConfigError`] if the config file exists but cannot be read or parsed, or if an
///   environment variable override cannot be parsed.
pub fn load_config() -> Result<Config, CLIError> {
    let config_path = config::get_config_path().ok();
    load_config_from_path(config_path.as_deref())
}

/// List a notice for each role in `config` whose provider needs an API key and has none.
///
/// Generation gets a warning, since commands such as `/search` still work without it. Embedding
/// and reranking get errors, since most commands need them. Reranking is checked only when a
/// reranker provider is set: omitting `reranker_provider` opts out of reranking.
///
/// # Arguments
///
/// * `config` - The config to check.
///
/// # Returns
///
/// The `Warning` and `Error` events to show, in role order. Empty if every key is set.
///
/// NOTE: For maintainers: keep these per-provider API key checks in sync with
/// `Session::validate_provider_role` in `crates/zqa/src/session.rs` when adding a new provider.
fn missing_api_key_events(config: &Config) -> Vec<EngineEvent> {
    let mut events = Vec::new();

    if config.get_generation_config().is_none_or(|c| {
        (match c {
            LLMClientConfig::Anthropic(cfg) => cfg.api_key,
            LLMClientConfig::OpenAI(cfg) => cfg.api_key,
            LLMClientConfig::Gemini(cfg) => cfg.api_key,
            LLMClientConfig::OpenRouter(cfg) => cfg.api_key,
            LLMClientConfig::Ollama(_) => String::from("foo"), // Doesn't need one
            _ => unimplemented!("unsupported generation provider: {}", c.provider_id()),
        })
        .is_empty()
    }) {
        events.push(EngineEvent::Warning {
            message: "No API key is set for generation models. Some commands will not work. Set up a config at ~/.config/zqa/config.toml or in a `.env` file.\n".into(),
        });
    }

    if config.get_embedding_config().is_none_or(|c| {
        (match c {
            EmbeddingProviderConfig::OpenAI(cfg) => cfg.api_key,
            EmbeddingProviderConfig::Cohere(cfg) => cfg.api_key,
            EmbeddingProviderConfig::VoyageAI(cfg) => cfg.api_key,
            EmbeddingProviderConfig::Gemini(cfg) => cfg.api_key,
            // Ollama doesn't need an API key so we force a false condition
            EmbeddingProviderConfig::Ollama(_) => String::from("foo"),
            _ => unimplemented!("unsupported embedding provider: {}", c.provider_id()),
        })
        .is_empty()
    }) {
        events.push(EngineEvent::Error {
            message: "No API key is set for embedding models. Most commands will not work. Set up a config at ~/.config/zqa/config.toml or in a `.env` file.\n".into(),
        });
    }

    if config.reranker_provider.is_some()
        && config.get_reranker_config().is_none_or(|c| {
            (match c {
                RerankProviderConfig::VoyageAI(cfg) => cfg.api_key,
                RerankProviderConfig::Cohere(cfg) => cfg.api_key,
                _ => unimplemented!("unsupported reranking provider: {}", c.provider_id()),
            })
            .is_empty()
        })
    {
        events.push(EngineEvent::Error {
            message: "No API key is set for reranking. Most commands will not work. Set up a config at ~/.config/zqa/config.toml; if you want to opt out of reranking, omit `reranker_provider` instead.\n".into(),
        });
    }

    events
}

/// Build the store for `config`, or a placeholder if `config` can't build one yet.
///
/// First-run setup can complete a config that has no section for its embedding provider, so a store
/// is only required once [`start`] has finished. Startup itself doesn't use the store, and until
/// then the context holds an Ollama one, which needs no API key to build. Frontends build the real
/// store from the final config after `start` returns, even if it returned an error. Admittedly, not
/// the slickest way to do this, but oh well.
///
/// # Arguments
///
/// * `config` - The config loaded before startup.
///
/// # Returns
///
/// The store for `config`, or the Ollama placeholder if `config` has no section for its embedding
/// provider or configures invalid embedding dimensions (zero or exceeding Arrow's `i32` limit).
pub(crate) fn store_or_placeholder(config: &Config) -> LanceZoteroStore {
    LanceZoteroStore::from_config(config).unwrap_or_else(|_| {
        LanceZoteroStore::from_embedding_config(EmbeddingProviderConfig::Ollama(
            OllamaConfig::default(),
        ))
    })
}

/// Build the store for the final config, and migrate it if an earlier version of `zqa` created it.
///
/// If the migration succeeds but the search indices cannot be updated, this sends an
/// [`EngineEvent::Warning`] and still returns the store.
///
/// # Arguments
///
/// * `context` - The context after startup, whose config and library path are used.
///
/// # Returns
///
/// The store, ready for commands.
///
/// # Errors
///
/// * [`CLIError::ConfigError`] if the config has no section for its embedding provider or its
///   embedding dimensions are zero or exceed Arrow's `i32` limit.
/// * [`CLIError::MigrationError`] if the store could not be migrated. Commands must not run on it.
/// * [`CLIError::ChannelSendError`] if the event receiver is closed.
pub(crate) async fn open_store(context: &Context) -> Result<LanceZoteroStore, CLIError> {
    let store = LanceZoteroStore::from_config(&context.config)?;
    let migrated = store
        .migrate(context.path_options.library_path.as_deref())
        .await
        .map_err(|e| CLIError::MigrationError(e.to_string()))?;

    if migrated {
        update_indices_or_warn(&store, context).await?;
    }

    Ok(store)
}

/// Add rows that were just written to `store` to its search indices.
///
/// The rows are already saved and searches still find them without the indices, only more slowly. If
/// the update fails, this sends an [`EngineEvent::Warning`] so that the caller can carry on.
///
/// # Arguments
///
/// * `store` - The store whose indices to update.
/// * `context` - The context whose event sender receives the warning.
///
/// # Errors
///
/// * [`CLIError::ChannelSendError`] if the event receiver is closed.
pub(crate) async fn update_indices_or_warn(
    store: &LanceZoteroStore,
    context: &Context,
) -> Result<(), CLIError> {
    if let Err(e) = store.update_indices().await {
        context
            .emit(EngineEvent::Warning {
                message: format!(
                    "Could not update the search indexes, so searches may be slower. Run /index to try again. {e}\n"
                ),
            })
            .await?;
    }

    Ok(())
}

/// Run the startup steps every frontend needs before its first command.
///
/// In order, this:
///
/// 1. Checks for the first-run marker. If that fails, the user picks whether to retry, continue as
///    if this weren't a first run (optionally seeing the full error), or quit.
/// 2. Runs first-run setup if this is the first run, and creates the `first_run` marker only after
///    setup finishes or is declined. A setup failure is reported as an `Error` event, leaves the
///    marker absent so setup is offered again on the next start, and continues with the config
///    `ctx` already has.
/// 3. Reports each missing API key as a `Warning` or `Error` event. This comes after setup so a
///    first run isn't warned about keys it is about to ask for.
/// 4. Reports pending embedding batches as a `StatusUpdate`, logging and continuing if the batch
///    directory cannot be read.
///
/// When `interactive` is `false`, steps 1 and 2 are skipped. Nothing marks the first run as done
/// then, so setup is still offered the next time an interactive frontend starts.
///
/// Every message and prompt is an event on `ctx`, so the caller must render events and reply while
/// this runs.
///
/// # Arguments
///
/// * `ctx` - The context whose event sender carries the notices and prompts. Setup replaces its
///   config and store.
/// * `interactive` - Whether someone can answer prompts, such as the CLI reading from a terminal.
///
/// # Returns
///
/// `Ok(true)` to continue to the first command, or `Ok(false)` if the user chose to quit.
///
/// # Errors
///
/// * Returns a [`CLIError`] if an event can't be sent or a prompt is dropped without a reply.
pub(crate) async fn start(ctx: &mut Context, interactive: bool) -> Result<bool, CLIError> {
    let first_run = interactive
        && loop {
            let error = match is_first_run() {
                Ok(first_run) => break first_run,
                Err(error) => error,
            };

            let (reply, answer) = oneshot::channel();
            ctx.emit(EngineEvent::Choose {
                message: format!("Error setting up: {error}."),
                options: vec![
                    "Retry".into(),
                    "Ignore".into(),
                    "Show error and ignore".into(),
                    "Quit".into(),
                ],
                reply,
                default: 0,
            })
            .await?;

            // Every choice except retrying continues as if this isn't a first run.
            match answer.await.map_err(StateError::from)? {
                0 => {}
                1 => break false,
                2 => {
                    ctx.emit(EngineEvent::Error {
                        message: format!("{error:?}\n"),
                    })
                    .await?;
                    break false;
                }
                _ => return Ok(false),
            }
        };

    if first_run {
        match run_setup(ctx).await {
            Ok(()) => {
                if let Err(e) = mark_first_run_complete() {
                    ctx.emit(EngineEvent::Error {
                        message: format!("Error saving first-run state: {e}\n"),
                    })
                    .await?;
                }
            }
            Err(e) => {
                ctx.emit(EngineEvent::Error {
                    message: format!("Error during setup: {e}\n"),
                })
                .await?;
            }
        }
    }

    ctx.emit_multiple(missing_api_key_events(&ctx.config))
        .await?;

    // Count log files without asking providers, since waiting on those requests would slow startup.
    let pending = match cli::handlers::batch::batch_seq_ids() {
        Ok(ids) => ids.len(),
        Err(e) => {
            log::warn!("Could not check pending embedding batches: {e}");
            0
        }
    };
    if pending > 0 {
        ctx.emit(EngineEvent::StatusUpdate {
            message: format!(
                "You have {pending} embedding batch{} pending. Use /batch check to check their status.\n\n",
                if pending > 1 { "es" } else { "" }
            ),
        })
        .await?;
    }

    Ok(true)
}

/// Main entry point for the zqa application.
///
/// This function handles configuration loading, first-run setup, and launches the CLI. When a
/// subcommand such as `search` is given, it skips first-run setup, runs that command, and exits.
/// The command's result goes to `stdout` and everything else it reports goes to `stderr`.
///
/// # Errors
///
/// Returns an error if the CLI encounters an unrecoverable error during execution.
///
/// # Panics
///
/// * If the logger could not be set up
/// * If the input could not be read from `stdin`.
pub async fn run() -> Result<(), Box<dyn std::error::Error>> {
    let config = load_config()?;
    let args = Args::parse();

    // Avoid RUST_LOG from interfering by not instantiating the logger if it's disabled.
    setup_logger(args.log_level).expect("Failed to set up logger.");

    log::debug!(
        "You are running {} version {}. Log level: {}",
        env!("CARGO_CRATE_NAME"),
        env!("CARGO_PKG_VERSION"),
        args.log_level
    );

    if args.log_level < log::LevelFilter::Info && args.print_summaries {
        let warning = "`--print-summaries` requires `--log-level=info`. This will have no effect.";

        if args.log_level <= log::LevelFilter::Warn {
            log::warn!("{warning}");
        } else {
            eprintln!("{YELLOW_BOLD}warn: {RESET}{YELLOW}{warning}{RESET}");
        }
    }

    log::debug!(
        "Loaded configuration: generation_provider={:?}, embedding_provider={:?}, reranker_provider={:?}, tool_iteration_limit={}",
        config.model_provider,
        config.embedding_provider,
        config.reranker_provider,
        config.tool_iteration_limit
    );

    let store = store_or_placeholder(&config);

    let (event_tx, mut event_rx) = mpsc::channel(256);
    let mut context = Context {
        state: State::default(),
        event_tx: Some(event_tx),
        config,
        store,
        path_options: PathOptions::default(),
    };

    // First-run setup prompts on stdin, so only the interactive prompt runs it. A subcommand's
    // `stdout` carries only its result, so its startup notices go to `stderr`.
    let interactive = args.command.is_none() && std::io::stdin().is_terminal();
    let mut startup_out: Box<dyn Write> = if args.command.is_none() {
        Box::new(stdout())
    } else {
        Box::new(stderr())
    };
    let (keep_running, _) = render_while(
        start(&mut context, interactive),
        &mut event_rx,
        &mut std::io::stdin().lock(),
        &mut startup_out,
        &mut stderr(),
        &mut TerminalProgress::new(),
    )
    .await?;

    if !keep_running? {
        std::process::exit(1);
    }

    // Replace the placeholder from `store_or_placeholder` with the store for the final config.
    let (store, _) = render_while(
        open_store(&context),
        &mut event_rx,
        &mut std::io::stdin().lock(),
        &mut startup_out,
        &mut stderr(),
        &mut TerminalProgress::new(),
    )
    .await?;
    context.store = store?;

    if let Some(command) = args.command {
        // Render the command's events to `stderr`, so `stdout` carries only its result.
        let (result, _) = render_while(
            run_subcommand(command, &mut context, &mut stdout()),
            &mut event_rx,
            &mut std::io::stdin().lock(),
            &mut stderr(),
            &mut stderr(),
            &mut TerminalProgress::new(),
        )
        .await?;
        result?;

        return Ok(());
    }

    cli(
        context,
        event_rx,
        std::io::stdin().lock(),
        stdout(),
        stderr(),
    )
    .await?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;

    use serial_test::serial;
    use zqa_rag::capabilities::ModelProvider;

    use super::{load_config_from_path, missing_api_key_events, start};
    use crate::cli::errors::CLIError;
    use crate::common::test_support::{capture_events, create_test_context, respond_to_events};
    use crate::config::Config;
    use crate::io::EngineEvent;
    use crate::store::lance::LanceZoteroStore;

    #[test]
    #[serial]
    fn load_config_returns_error_on_invalid_env_var() {
        temp_env::with_var("MAX_CONCURRENT_REQUESTS", Some("not-a-number"), || {
            let err = load_config_from_path(None).unwrap_err();
            assert!(matches!(err, CLIError::ConfigError(_)));
        });
    }

    #[test]
    fn unset_api_keys_are_reported_without_panicking() {
        let unset = ["ANTHROPIC_API_KEY", "VOYAGE_AI_API_KEY"];

        temp_env::with_vars_unset(unset, || {
            // The default provider in tests is the mock, which needs no key.
            let config = Config {
                model_provider: ModelProvider::Anthropic,
                ..Default::default()
            };

            assert!(LanceZoteroStore::from_config(&config).is_ok());
            assert!(matches!(
                missing_api_key_events(&config).as_slice(),
                [
                    EngineEvent::Warning { .. },
                    EngineEvent::Error { .. },
                    EngineEvent::Error { .. }
                ]
            ));
        });
    }

    #[tokio::test]
    #[serial]
    async fn start_skips_setup_without_a_terminal() {
        let temp_dir = tempfile::tempdir().unwrap();
        let state_dir = temp_dir.path().to_str().unwrap().to_string();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.as_str()))], async {
            // The startup key check doesn't know the mock provider, so use a real one.
            let mut ctx = create_test_context(vec![]);
            ctx.config.model_provider = ModelProvider::Anthropic;

            let (result, events) =
                capture_events(&mut ctx, async |ctx| start(ctx, false).await).await;

            assert!(result.unwrap());
            assert!(!events.iter().any(|event| matches!(
                event,
                EngineEvent::Confirm { .. }
                    | EngineEvent::Choose { .. }
                    | EngineEvent::Line { .. }
                    | EngineEvent::Secret { .. }
            )));

            // The first run stays pending, so the next interactive start still offers setup.
            assert!(!temp_dir.path().join("first_run").exists());

            // Non-numeric batch log names are ignored, matching `/batch check`.
            let batch_dir = temp_dir.path().join("batches");
            fs::create_dir_all(&batch_dir).unwrap();
            fs::write(batch_dir.join("batch_old.log"), "").unwrap();
            fs::write(batch_dir.join("batch_2.log"), "").unwrap();

            let (result, events) =
                capture_events(&mut ctx, async |ctx| start(ctx, false).await).await;
            assert!(result.unwrap());
            assert!(events.iter().any(|event| matches!(
                event,
                EngineEvent::StatusUpdate { message }
                    if message.contains("You have 1 embedding batch pending.")
            )));

            // An unreadable batches path does not abort startup.
            fs::remove_dir_all(&batch_dir).unwrap();
            fs::write(&batch_dir, "not a directory").unwrap();

            let (result, events) =
                capture_events(&mut ctx, async |ctx| start(ctx, false).await).await;
            assert!(result.unwrap());
            assert!(!events.iter().any(|event| matches!(
                event,
                EngineEvent::StatusUpdate { message } if message.contains("embedding batch")
            )));
        })
        .await;
    }

    #[tokio::test]
    #[serial]
    async fn start_writes_first_run_only_after_setup_finishes_or_is_declined() {
        let temp_state = tempfile::tempdir().unwrap();
        let temp_home = tempfile::tempdir().unwrap();

        temp_env::async_with_vars(
            [
                ("ZQA_STATE_DIR", Some(temp_state.path().to_str().unwrap())),
                ("HOME", Some(temp_home.path().to_str().unwrap())),
                ("MAX_CONCURRENT_REQUESTS", None),
            ],
            async {
                let mut ctx = create_test_context(vec![]);
                ctx.config.model_provider = ModelProvider::Anthropic;

                // Interrupting setup mid-way (dropping the API key prompt) leaves `first_run`
                // absent so setup is offered again on the next start.
                let mut saw_error = false;
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| start(ctx, true).await,
                    |event| match event {
                        EngineEvent::Confirm { reply, .. } => reply.send(true).unwrap(),
                        EngineEvent::Choose { default, reply, .. } => reply.send(default).unwrap(),
                        EngineEvent::Secret { reply, .. } => drop(reply),
                        EngineEvent::Error { message }
                            if message.contains("Error during setup") =>
                        {
                            saw_error = true;
                        }
                        _ => {}
                    },
                )
                .await;
                assert!(result.unwrap());
                assert!(saw_error);
                assert!(!temp_state.path().join("first_run").exists());

                // The next start offers setup again; declining it writes the marker.
                let mut offered = false;
                let result = respond_to_events(
                    &mut ctx,
                    async |ctx| start(ctx, true).await,
                    |event| {
                        if let EngineEvent::Confirm { reply, .. } = event {
                            offered = true;
                            reply.send(false).unwrap();
                        }
                    },
                )
                .await;
                assert!(result.unwrap());
                assert!(offered);
                assert!(temp_state.path().join("first_run").exists());

                // Once marked complete, subsequent starts skip setup.
                let (result, events) =
                    capture_events(&mut ctx, async |ctx| start(ctx, true).await).await;
                assert!(result.unwrap());
                assert!(
                    !events
                        .iter()
                        .any(|event| matches!(event, EngineEvent::Confirm { .. }))
                );
            },
        )
        .await;
    }
}
