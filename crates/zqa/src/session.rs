//! A minimal, embeddable driver for the zqa command handlers.
//!
//! [`Session`] owns a [`Context`] and forwards command strings to the same
//! [`dispatch_command`](crate::cli::app) the REPL uses, sending [`EngineEvent`]s to a
//! caller-supplied channel. It exists so out-of-crate front-ends (such as `zqa-gui`) can reuse
//! the full retrieval/generation pipeline without depending on the crate internals
//! ([`Context`], [`State`], the handler functions) being `pub`.

use std::sync::{Arc, Mutex, Weak};

use chrono::Local;
use tokio::sync::mpsc;
use zqa_rag::llm::base::ChatHistoryItem;

use crate::cli::app::dispatch_command;
use crate::cli::errors::CLIError;
use crate::cli::handlers::conversation::resume_conversation;
use crate::common::{Context, PathOptions, State};
use crate::config::Config;
use crate::io::EngineEvent;
use crate::state::SavedChatHistory;
use crate::store::lance::LanceZoteroStore;
use crate::{open_store, start, store_or_placeholder};

/// An embeddable driver around the zqa command handlers.
///
/// A `Session` holds the same [`Context`] the CLI builds, so it carries conversation
/// state, config, and the vector store across successive [`dispatch`](Session::dispatch)
/// calls. Commands emit events via the [`mpsc::Sender<EngineEvent>`] supplied during construction.
pub struct Session {
    ctx: Context,
}

/// An opaque identity for a session's current conversation, from [`Session::conversation_id`].
///
/// Two IDs are equal only if they were taken while the same conversation was active. Holding an ID
/// keeps a small allocation reserved, so a conversation started later never compares equal to it.
#[derive(Clone, Debug)]
pub struct ConversationId(Weak<Mutex<Vec<ChatHistoryItem>>>);

impl PartialEq for ConversationId {
    fn eq(&self, other: &Self) -> bool {
        Weak::ptr_eq(&self.0, &other.0)
    }
}

impl Eq for ConversationId {}

impl Session {
    /// Build a session from a config and an optional event sender.
    ///
    /// # Arguments
    ///
    /// * `config` - The loaded application configuration (see [`crate::load_config`]).
    /// * `event_tx` - Where commands send their events. `None` discards every event, and commands
    ///   that prompt get no reply.
    ///
    /// `config` may lack a section for its embedding provider, since first-run setup can add one.
    /// Call [`Self::start`] before dispatching commands: it builds the store, and fails if `config`
    /// still can't.
    #[must_use]
    pub fn new(config: Config, event_tx: Option<mpsc::Sender<EngineEvent>>) -> Self {
        let store = store_or_placeholder(&config);
        let ctx = Context {
            state: State::default(),
            event_tx,
            config,
            store,
            path_options: PathOptions::default(),
        };

        Self { ctx }
    }

    /// Run the startup steps that come before the first command.
    ///
    /// These are the first-run check, first-run setup, the missing API key notices and the pending
    /// batch notice; see the crate's `start` function for their order. The CLI and the GUI share the
    /// first-run marker in the state directory, so setup runs once, in whichever starts first.
    /// Prompts and notices are sent as events, so keep receiving and answering events while the
    /// returned future runs, as with [`Self::dispatch`]. After setup, the session uses the config it
    /// wrote.
    ///
    /// Unless the user chose to quit, the store is then built from the final config, even if a
    /// startup step failed. A startup error other than [`CLIError::ConfigError`] or
    /// [`CLIError::MigrationError`] therefore leaves the session ready for commands.
    ///
    /// # Returns
    ///
    /// `Ok(true)` to continue, or `Ok(false)` if the user chose to quit when the first-run check
    /// failed.
    ///
    /// # Errors
    ///
    /// * Returns a [`CLIError`] if an event can't be sent, a prompt is dropped without a reply, or
    ///   the pending batches can't be counted.
    /// * Returns [`CLIError::ConfigError`] if the config still has no section for its embedding
    ///   provider or has invalid embedding dimensions (zero or exceeding Arrow's `i32` limit) after
    ///   setup. The session has no usable store then, so it should not run commands.
    /// * Returns [`CLIError::MigrationError`] if a store from an earlier version could not be migrated.
    ///   The session should not run commands then either.
    pub async fn start(&mut self) -> Result<bool, CLIError> {
        let started = start(&mut self.ctx, true).await;
        if matches!(started, Ok(false)) {
            return started;
        }

        // Replace the placeholder from `store_or_placeholder` with the store for the final config.
        self.ctx.store = open_store(&self.ctx).await?;

        started
    }

    /// Dispatch a single command string (e.g. `"/help"` or a bare query) through the
    /// same pipeline as the REPL.
    ///
    /// Keep receiving events while the returned future runs: the command waits whenever the
    /// event channel is full or a prompt has not been answered.
    ///
    /// # Arguments
    ///
    /// * `command` - The command or query to run. Its events are sent to the session's event
    ///   sender as they are produced.
    ///
    /// # Returns
    ///
    /// `Ok(true)` if the session should keep running, `Ok(false)` if the command
    /// requested exit (e.g. `/quit`).
    ///
    /// # Errors
    ///
    /// * Returns a [`CLIError`] if the command cannot be parsed or a handler fails unrecoverably.
    pub fn dispatch(
        &mut self,
        command: &str,
    ) -> impl Future<Output = Result<bool, CLIError>> + Send {
        dispatch_command(command, &mut self.ctx)
    }

    /// Resume a saved conversation without interactive input.
    ///
    /// The current conversation is saved before state is replaced. If that save fails, the current
    /// conversation remains active.
    ///
    /// # Arguments
    ///
    /// * `conversation` - The saved conversation to resume.
    ///
    /// # Errors
    ///
    /// * Returns a [`CLIError`] if the current conversation cannot be saved or conversation state
    ///   cannot be locked.
    pub fn resume_conversation(
        &mut self,
        conversation: &SavedChatHistory,
    ) -> impl Future<Output = Result<(), CLIError>> + Send {
        resume_conversation(&mut self.ctx, conversation)
    }

    /// Replace the session's active configuration and rebuild its vector store.
    ///
    /// Environment variable overrides are applied to `config` (matching [`crate::load_config`]),
    /// all active providers (generation, embedding, and reranker when enabled) are checked for
    /// required sections and API keys, the LanceDB store is rebuilt while preserving the current
    /// database URI, and the cached currency exchange rate is cleared so cost estimates pick up
    /// any currency change. If validation or building the store fails, the session keeps its
    /// previous configuration and store.
    ///
    /// # Arguments
    ///
    /// * `config` - The base configuration (typically loaded from `config.toml`).
    ///
    /// # Errors
    ///
    /// * Returns [`CLIError::ConfigError`] if environment overrides cannot be parsed, any active
    ///   provider lacks a required section or API key, or the configured embedding dimensions are
    ///   zero or exceed Arrow's `i32` limit.
    pub fn reload_config(&mut self, mut config: Config) -> Result<(), CLIError> {
        config.read_env()?;

        if config == self.ctx.config {
            return Ok(());
        }

        Self::validate_active_providers(&config)?;

        let db_uri = self.ctx.store.db_uri();
        let store = LanceZoteroStore::from_config(&config)?.with_uri(db_uri);

        self.ctx.config = config;
        self.ctx.store = store;
        self.ctx.state.exchange_rate = tokio::sync::OnceCell::new();

        Ok(())
    }

    /// Check that every active role in `config` has a section and (where required) an API key
    /// before swapping it into the session. The `into_rag_config` conversions accept a missing key,
    /// so without this check the first request to the provider would fail.
    fn validate_active_providers(config: &Config) -> Result<(), CLIError> {
        use zqa_rag::providers::ProviderId;

        Self::validate_provider_role(
            config,
            "generation",
            ProviderId::from(&config.model_provider),
        )?;
        Self::validate_provider_role(
            config,
            "embedding",
            ProviderId::from(&config.embedding_provider),
        )?;

        if let Some(reranker) = config.reranker_provider {
            Self::validate_provider_role(config, "reranker", ProviderId::from(&reranker))?;
        }

        Ok(())
    }

    /// Verify that `provider` has a config section and, unless it is keyless, an API key.
    ///
    /// NOTE: For maintainers: keep this per-provider API key mapping in sync with
    /// `missing_api_key_events` in `crates/zqa/src/lib.rs` when adding a new provider.
    fn validate_provider_role(
        config: &Config,
        role: &str,
        provider: zqa_rag::providers::ProviderId,
    ) -> Result<(), CLIError> {
        use zqa_rag::providers::ProviderId;

        #[cfg(test)]
        if provider == ProviderId::Mock {
            return Ok(());
        }

        if provider == ProviderId::Ollama {
            if config.ollama.is_none() {
                return Err(CLIError::ConfigError(format!(
                    "No [ollama] section configured for {role} provider."
                )));
            }

            return Ok(());
        }

        let key_slot = match provider {
            ProviderId::Anthropic => config.anthropic.as_ref().map(|c| &c.api_key),
            ProviderId::OpenAI => config.openai.as_ref().map(|c| &c.api_key),
            ProviderId::Gemini => config.gemini.as_ref().map(|c| &c.api_key),
            ProviderId::OpenRouter => config.openrouter.as_ref().map(|c| &c.api_key),
            ProviderId::VoyageAI => config.voyageai.as_ref().map(|c| &c.api_key),
            ProviderId::Cohere => config.cohere.as_ref().map(|c| &c.api_key),
            _ => None,
        };

        let Some(api_key) = key_slot else {
            return Err(CLIError::ConfigError(format!(
                "No [{}] section configured for {role} provider.",
                provider.as_str()
            )));
        };

        if api_key.as_deref().is_none_or(str::is_empty) {
            return Err(CLIError::ConfigError(format!(
                "No API key configured for {role} provider '{}'.",
                provider.as_str()
            )));
        }

        Ok(())
    }

    /// Identify the current conversation.
    ///
    /// The ID changes whenever the session switches conversations, as `/resume` and `/new` do, even
    /// when `/resume` picks the conversation that is already open. Commands that only add to the
    /// current conversation, including a title generated in the background, keep it. A front-end
    /// can compare IDs from before and after a command to learn whether it switched conversations,
    /// without copying the history.
    #[must_use]
    pub fn conversation_id(&self) -> ConversationId {
        ConversationId(Arc::downgrade(&self.ctx.state.chat_history))
    }

    /// Take a snapshot of the current conversation: its history, title and total usage.
    ///
    /// The snapshot is a copy, so later commands don't change it. The snapshot's `date` is the time
    /// it was taken, since the session does not track when a conversation started, and its `title`
    /// is empty until one is generated.
    ///
    /// # Errors
    ///
    /// * Returns a [`CLIError`] if the conversation state cannot be locked.
    pub fn conversation(&self) -> Result<SavedChatHistory, CLIError> {
        Ok(SavedChatHistory {
            history: self.ctx.state.chat_history.lock()?.clone(),
            date: Local::now(),
            title: self.ctx.state.title.lock()?.clone().unwrap_or_default(),
            usage: self.ctx.state.usage,
        })
    }
}

#[cfg(test)]
mod tests {
    use chrono::Local;
    use serial_test::serial;
    use zqa_rag::capabilities::ModelProvider;

    use super::Session;
    use crate::cli::errors::CLIError;
    use crate::common::test_support::create_test_context;
    use crate::state::{SavedChatHistory, UsageMetadata};

    #[tokio::test]
    #[serial]
    async fn start_fails_when_the_final_config_cannot_build_a_store() {
        // An existing first-run marker skips setup, so startup sends no prompts.
        let temp_dir = tempfile::tempdir().unwrap();
        std::fs::write(temp_dir.path().join("first_run"), "").unwrap();
        let state_dir = temp_dir.path().to_str().unwrap().to_string();

        temp_env::async_with_vars([("ZQA_STATE_DIR", Some(state_dir.as_str()))], async {
            // The startup key check doesn't know the mock provider, so use a real one.
            let mut ctx = create_test_context(vec![]);
            ctx.config.model_provider = ModelProvider::Anthropic;
            ctx.config.voyageai = None;
            let mut session = Session { ctx };

            assert!(matches!(
                session.start().await,
                Err(CLIError::ConfigError(_))
            ));
        })
        .await;
    }

    #[tokio::test]
    async fn conversation_id_changes_only_when_switching() {
        let mut session = Session {
            ctx: create_test_context(vec![]),
        };
        let before = session.conversation_id();

        session.dispatch("/help").await.unwrap();
        assert_eq!(session.conversation_id(), before);

        // Resuming changes the ID even though the saved conversation matches the open one.
        let current = SavedChatHistory {
            history: Vec::new(),
            date: Local::now(),
            title: String::new(),
            usage: UsageMetadata::default(),
        };
        session.resume_conversation(&current).await.unwrap();
        assert_ne!(session.conversation_id(), before);
    }

    #[test]
    #[serial]
    fn reload_config_updates_config_and_preserves_store_uri() {
        let mut ctx = create_test_context(vec![]);
        ctx.store = ctx.store.with_uri("custom/test-uri");
        let mut session = Session { ctx };

        let mut updated = crate::config::Config {
            model_provider: ModelProvider::OpenAI,
            embedding_provider: zqa_rag::capabilities::EmbeddingProvider::Ollama,
            reranker_provider: None,
            currency: "EUR".into(),
            openai: Some(crate::config::OpenAIConfig {
                api_key: Some("test-key".into()),
                ..Default::default()
            }),
            ..Default::default()
        };
        updated.voyageai = None;

        temp_env::with_var_unset("MAX_CONCURRENT_REQUESTS", || session.reload_config(updated))
            .unwrap();

        assert_eq!(session.ctx.config.model_provider, ModelProvider::OpenAI);
        assert_eq!(session.ctx.config.currency, "EUR");
        assert_eq!(session.ctx.store.db_uri(), "custom/test-uri");

        // A config missing its active embedding section fails without replacing the session config.
        let invalid = crate::config::Config {
            model_provider: ModelProvider::Ollama,
            embedding_provider: zqa_rag::capabilities::EmbeddingProvider::VoyageAI,
            reranker_provider: None,
            voyageai: None,
            ..Default::default()
        };
        assert!(matches!(
            session.reload_config(invalid),
            Err(CLIError::ConfigError(_))
        ));
        assert_eq!(session.ctx.config.model_provider, ModelProvider::OpenAI);

        // Missing or blank API keys on embedding, generation, or reranker roles fail.
        temp_env::with_vars(
            [
                ("VOYAGE_AI_API_KEY", None::<&str>),
                ("ANTHROPIC_API_KEY", None::<&str>),
                ("COHERE_API_KEY", None::<&str>),
            ],
            || {
                let missing_embedding_key = crate::config::Config {
                    model_provider: ModelProvider::Ollama,
                    embedding_provider: zqa_rag::capabilities::EmbeddingProvider::VoyageAI,
                    reranker_provider: None,
                    voyageai: Some(crate::config::VoyageAIConfig {
                        api_key: None,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                assert!(matches!(
                    session.reload_config(missing_embedding_key),
                    Err(CLIError::ConfigError(_))
                ));

                let missing_generation_key = crate::config::Config {
                    model_provider: ModelProvider::Anthropic,
                    embedding_provider: zqa_rag::capabilities::EmbeddingProvider::Ollama,
                    reranker_provider: None,
                    anthropic: Some(crate::config::AnthropicConfig {
                        api_key: Some(String::new()),
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                assert!(matches!(
                    session.reload_config(missing_generation_key),
                    Err(CLIError::ConfigError(_))
                ));

                let missing_reranker_key = crate::config::Config {
                    model_provider: ModelProvider::Ollama,
                    embedding_provider: zqa_rag::capabilities::EmbeddingProvider::Ollama,
                    reranker_provider: Some(zqa_rag::capabilities::RerankerProvider::Cohere),
                    cohere: Some(crate::config::CohereConfig {
                        api_key: None,
                        ..Default::default()
                    }),
                    ..Default::default()
                };
                assert!(matches!(
                    session.reload_config(missing_reranker_key),
                    Err(CLIError::ConfigError(_))
                ));
            },
        );
    }
}
