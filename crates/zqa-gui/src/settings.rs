//! Settings pane synchronized bidirectionally with `~/.config/zqa/config.toml`.
//!
//! Edits in the UI stage into an in-memory draft of the file-backed [`Config`] (without
//! environment variable overrides, so `.env` secrets are never written back to `config.toml`).
//! Saving writes the file atomically and sends [`EngineCommand::ReloadConfig`] so the live
//! engine picks up the changes immediately.
//!
//! In the other direction, a periodic watcher and explicit reloads compare the raw bytes of
//! `config.toml` against the last snapshot this pane read or wrote. External edits apply
//! automatically when the draft is clean; when the draft has unsaved changes, a conflict banner
//! and a save-time confirmation prompt let the user reload from disk or overwrite it.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Duration;

use gpui_kit::component::alert::Alert;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::group_box::GroupBoxVariant;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::setting::{
    NumberFieldOptions, SettingField, SettingGroup, SettingItem, SettingPage, Settings,
};
use gpui_kit::component::{
    ActiveTheme as _, AxisExt as _, Disableable as _, Icon, IconName, Sizable as _, h_flex, v_flex,
};
use gpui_kit::prelude::*;
use gpui_kit::{
    Context, Entity, PromptButton, PromptLevel, Render, SharedString, Subscription,
    TestSupportExt as _, Window, div, px,
};
use tokio::sync::mpsc::UnboundedSender;
use zqa::config::{
    AnthropicConfig, CohereConfig, Config, GeminiConfig, OllamaConfig, OpenAIConfig,
    OpenRouterConfig, VoyageAIConfig,
};
use zqa_rag::capabilities::{EmbeddingProvider, ModelProvider, RerankerProvider};
use zqa_rag::constants::{
    DEFAULT_ANTHROPIC_MAX_TOKENS, DEFAULT_ANTHROPIC_MODEL, DEFAULT_ANTHROPIC_MODEL_SMALL,
    DEFAULT_COHERE_EMBEDDING_DIM, DEFAULT_COHERE_EMBEDDING_MODEL, DEFAULT_COHERE_RERANK_MODEL,
    DEFAULT_GEMINI_EMBEDDING_DIM, DEFAULT_GEMINI_EMBEDDING_MODEL, DEFAULT_GEMINI_MODEL,
    DEFAULT_GEMINI_MODEL_SMALL, DEFAULT_MAX_CONCURRENT_REQUESTS, DEFAULT_MAX_RETRIES,
    DEFAULT_MAX_TOOL_ITERATIONS, DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBEDDING_DIM,
    DEFAULT_OLLAMA_EMBEDDING_MODEL, DEFAULT_OLLAMA_MAX_TOKENS, DEFAULT_OLLAMA_MODEL,
    DEFAULT_OLLAMA_MODEL_SMALL, DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL,
    DEFAULT_OPENAI_MAX_TOKENS, DEFAULT_OPENAI_MODEL, DEFAULT_OPENAI_MODEL_SMALL,
    DEFAULT_OPENROUTER_MAX_TOKENS, DEFAULT_OPENROUTER_MODEL, DEFAULT_OPENROUTER_MODEL_SMALL,
    DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
};
use zqa_rag::llm::base::ReasoningEffort;

use crate::bridge::EngineCommand;

/// How often the settings pane checks `config.toml` for external edits.
pub(crate) const SYNC_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Snapshot of `config.toml` read from disk.
#[derive(Clone, Debug, PartialEq, Eq)]
struct DiskSnapshot {
    /// Raw file bytes, or `None` when `config.toml` does not exist yet.
    bytes: Option<Vec<u8>>,
    /// Parsed config, or [`Config::default`] when the file does not exist.
    config: Config,
}

/// Keyed state held by custom text/secret/optional-numeric setting inputs.
struct KeyedInputState {
    input: Entity<InputState>,
    /// The last value synced from `SettingsPane::draft` (or reported back by `InputEvent::Change`),
    /// used to distinguish genuine external changes from in-flight user keystrokes.
    last_synced_value: String,
    _subscription: Subscription,
}

/// Native settings pane backed by `config.toml`.
pub(crate) struct SettingsPane {
    /// Path to `config.toml`, or `None` when the user home directory could not be resolved
    /// (or in isolated UI tests without a config file).
    config_path: Option<PathBuf>,
    /// Last config loaded from or written to disk (file-backed, without env overrides).
    saved_config: Config,
    /// In-memory config currently shown in the form.
    draft: Config,
    /// Raw bytes of `config.toml` from the last read or write; `None` if the file did not exist.
    last_disk_bytes: Option<Vec<u8>>,
    /// Raw text for optional numeric inputs that currently fail parsing, keyed by field ID.
    invalid_numeric_inputs: HashMap<&'static str, String>,
    /// External disk change detected while the user had unsaved edits.
    external_conflict: Option<DiskSnapshot>,
    /// Disk bytes the user chose to overwrite via "Keep my edits", so the same disk state does
    /// not re-trigger the conflict banner or confirmation prompt.
    acknowledged_conflict_bytes: Option<Option<Vec<u8>>>,
    /// Error reading, parsing, or writing `config.toml`.
    disk_error: Option<SharedString>,
    /// Error reported by the engine when applying the updated config.
    engine_error: Option<SharedString>,
    /// Short feedback label shown in the footer after a save or reload.
    status_note: Option<SharedString>,
    /// Prevents stacking multiple save/reload confirmation prompts.
    confirmation_open: bool,
    /// Channel used to notify the engine when settings are saved or reloaded from disk.
    cmd_tx: UnboundedSender<EngineCommand>,
}

impl SettingsPane {
    /// Build a settings pane bound to `config_path` and start polling it for external edits.
    ///
    /// # Arguments
    ///
    /// * `config_path` - Path to `config.toml`. Pass `None` to run in memory without touching
    ///   disk.
    /// * `cmd_tx` - Engine command channel used to push config reloads after saving or syncing.
    /// * `cx` - GPUI context for the new entity.
    pub(crate) fn new(
        config_path: Option<PathBuf>,
        cmd_tx: UnboundedSender<EngineCommand>,
        cx: &mut Context<Self>,
    ) -> Self {
        let (saved_config, last_disk_bytes, disk_error) = match &config_path {
            Some(path) => match read_disk_snapshot(path) {
                Ok(snapshot) => (snapshot.config, snapshot.bytes, None),
                Err(error) => (Config::default(), None, Some(error)),
            },
            None => (Config::default(), None, None),
        };

        let draft = saved_config.clone();

        if let Some(path) = config_path.clone() {
            cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(SYNC_POLL_INTERVAL).await;

                    let poll_path = path.clone();
                    let read_result = cx
                        .background_executor()
                        .spawn(async move { read_raw_bytes(&poll_path) })
                        .await;

                    let alive = this.update(cx, |pane, cx| {
                        pane.apply_polled_bytes(read_result, cx);
                    });
                    if alive.is_err() {
                        break;
                    }
                }
            })
            .detach();
        }

        Self {
            config_path,
            saved_config,
            draft,
            last_disk_bytes,
            invalid_numeric_inputs: HashMap::new(),
            external_conflict: None,
            acknowledged_conflict_bytes: None,
            disk_error,
            engine_error: None,
            status_note: None,
            confirmation_open: false,
            cmd_tx,
        }
    }

    /// Whether the draft differs from the last saved/loaded config or holds invalid input text.
    pub(crate) fn is_dirty(&self) -> bool {
        self.draft != self.saved_config || !self.invalid_numeric_inputs.is_empty()
    }

    #[cfg(test)]
    pub(crate) fn draft(&self) -> &Config {
        &self.draft
    }

    #[cfg(test)]
    pub(crate) fn set_draft_for_test(
        &mut self,
        mutate: impl FnOnce(&mut Config),
        cx: &mut Context<Self>,
    ) {
        self.update_draft(mutate, cx);
    }

    /// Whether any field currently has a validation error that blocks saving.
    fn has_validation_errors(&self) -> bool {
        !self.invalid_numeric_inputs.is_empty() || !is_valid_currency(&self.draft.currency)
    }

    /// Record the result of an engine-side config reload.
    pub(crate) fn handle_engine_reload_result(
        &mut self,
        result: Result<(), String>,
        cx: &mut Context<Self>,
    ) {
        self.engine_error = result.err().map(SharedString::from);
        cx.notify();
    }

    /// Check `config.toml` on disk and sync it into the pane when it changed externally.
    ///
    /// Clean drafts reload automatically and notify the engine. Dirty drafts keep the user's
    /// edits and surface a conflict banner until the user reloads or chooses to overwrite.
    pub(crate) fn sync_from_disk(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.config_path.as_ref() else {
            return;
        };

        let raw_bytes = read_raw_bytes(path);
        self.apply_polled_bytes(raw_bytes, cx);
    }

    /// Reconcile bytes read from `config.toml` against the pane's last known disk snapshot.
    fn apply_polled_bytes(
        &mut self,
        read_result: Result<Option<Vec<u8>>, SharedString>,
        cx: &mut Context<Self>,
    ) {
        let raw_bytes = match read_result {
            Ok(bytes) => bytes,
            Err(error) => {
                if self.disk_error.as_ref() != Some(&error) {
                    self.disk_error = Some(error);
                    cx.notify();
                }

                return;
            }
        };

        if raw_bytes == self.last_disk_bytes {
            if self.disk_error.is_some() || self.external_conflict.is_some() {
                self.disk_error = None;
                self.external_conflict = None;
                cx.notify();
            }

            return;
        }

        let snapshot = match parse_disk_snapshot(raw_bytes) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                if self.disk_error.as_ref() != Some(&error) {
                    self.disk_error = Some(error);
                    cx.notify();
                }

                return;
            }
        };

        // Parse succeeded, so clear any stale parse error.
        let cleared_error = self.disk_error.take().is_some();

        // If the parsed config matches what we already have on disk (for example, whitespace or
        // comment edits), advance the fingerprint silently without disturbing the user.
        if snapshot.config == self.saved_config {
            self.last_disk_bytes = snapshot.bytes;
            self.external_conflict = None;
            self.acknowledged_conflict_bytes = None;

            if cleared_error {
                cx.notify();
            }

            return;
        }

        if !self.is_dirty() {
            self.apply_disk_snapshot(snapshot, Some("Reloaded from config.toml"), cx);
            return;
        }

        // The user already dismissed the conflict for this exact disk content.
        if self.acknowledged_conflict_bytes.as_ref() == Some(&snapshot.bytes) {
            if cleared_error {
                cx.notify();
            }

            return;
        }

        let changed_conflict = self.external_conflict.as_ref() != Some(&snapshot);
        self.external_conflict = Some(snapshot);
        self.acknowledged_conflict_bytes = None;

        if changed_conflict || cleared_error {
            cx.notify();
        }
    }

    /// Validate and save the current draft to `config.toml`, prompting if the file changed
    /// externally since it was loaded.
    pub(crate) fn request_save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_dirty() || self.has_validation_errors() || self.confirmation_open {
            return;
        }

        let Some(path) = self.config_path.clone() else {
            self.disk_error = Some("Could not determine the config.toml path.".into());
            cx.notify();
            return;
        };

        // Re-check disk right before writing so edits made within the last poll interval are
        // still caught.
        let disk_bytes = match read_raw_bytes(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.disk_error = Some(error);
                cx.notify();
                return;
            }
        };

        let disk_changed = disk_bytes != self.last_disk_bytes
            && self.acknowledged_conflict_bytes.as_ref() != Some(&disk_bytes);

        if disk_changed {
            self.confirmation_open = true;
            let answer = window.prompt(
                PromptLevel::Warning,
                "config.toml changed on disk",
                Some(
                    "The configuration file was modified outside zqa-gui since it was loaded. \
                     Overwrite it with your changes, or reload from disk?",
                ),
                &[
                    PromptButton::cancel("Cancel"),
                    PromptButton::new("Reload from disk"),
                    PromptButton::new("Overwrite"),
                ],
                cx,
            );
            cx.spawn(async move |this, cx| {
                let answer = answer.await;
                let _ = this.update(cx, |pane, cx| {
                    pane.confirmation_open = false;

                    match answer {
                        Ok(1) => pane.reload_from_disk_now(cx),
                        Ok(2) => pane.write_draft_to_disk(cx),
                        _ => pane.sync_from_disk(cx),
                    }

                    cx.notify();
                });
            })
            .detach();

            return;
        }

        self.write_draft_to_disk(cx);
    }

    /// Reload `config.toml` on explicit user request, confirming if unsaved edits would be lost.
    fn request_reload(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.confirmation_open {
            return;
        }

        if !self.is_dirty() {
            self.reload_from_disk_now(cx);
            return;
        }

        self.confirmation_open = true;
        let answer = window.prompt(
            PromptLevel::Warning,
            "Discard unsaved settings?",
            Some(
                "Reloading from config.toml will discard the unsaved changes in the settings pane.",
            ),
            &[
                PromptButton::cancel("Cancel"),
                PromptButton::new("Reload from disk"),
            ],
            cx,
        );
        cx.spawn(async move |this, cx| {
            let answer = answer.await;
            let _ = this.update(cx, |pane, cx| {
                pane.confirmation_open = false;

                if answer == Ok(1) {
                    pane.reload_from_disk_now(cx);
                }

                cx.notify();
            });
        })
        .detach();
    }

    /// Discard unsaved edits and restore the last loaded/saved config.
    fn discard_changes(&mut self, cx: &mut Context<Self>) {
        self.draft = self.saved_config.clone();
        self.invalid_numeric_inputs.clear();
        self.acknowledged_conflict_bytes = None;
        self.status_note = None;

        if let Some(conflict) = self.external_conflict.take() {
            self.apply_disk_snapshot(conflict, Some("Reloaded from config.toml"), cx);
            return;
        }

        cx.notify();
    }

    /// Keep local unsaved edits and suppress the conflict banner for the current disk snapshot.
    fn keep_local_edits(&mut self, cx: &mut Context<Self>) {
        if let Some(conflict) = self.external_conflict.take() {
            self.acknowledged_conflict_bytes = Some(conflict.bytes);
            self.status_note = Some("Keeping local edits (Save to overwrite config.toml)".into());
            cx.notify();
        }
    }

    /// Immediately read `config.toml` from disk, replacing both `saved_config` and `draft`.
    fn reload_from_disk_now(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.config_path.as_ref() else {
            return;
        };

        match read_disk_snapshot(path) {
            Ok(snapshot) => {
                self.apply_disk_snapshot(snapshot, Some("Reloaded from config.toml"), cx);
            }
            Err(error) => {
                self.disk_error = Some(error);
                cx.notify();
            }
        }
    }

    /// Send a config reload command to the live engine, surfacing an error if the engine thread
    /// has already stopped.
    fn notify_engine_reload(&mut self, config: Config) {
        if self
            .cmd_tx
            .send(EngineCommand::ReloadConfig(Box::new(config)))
            .is_err()
        {
            self.engine_error = Some(
                "The engine session is no longer running; restart zqa-gui for changes to take effect."
                    .into(),
            );
        } else {
            self.engine_error = None;
        }
    }

    /// Adopt a parsed disk snapshot and push it to the live engine.
    fn apply_disk_snapshot(
        &mut self,
        snapshot: DiskSnapshot,
        note: Option<&'static str>,
        cx: &mut Context<Self>,
    ) {
        self.saved_config = snapshot.config.clone();
        self.draft = snapshot.config.clone();
        self.last_disk_bytes = snapshot.bytes;
        self.invalid_numeric_inputs.clear();
        self.external_conflict = None;
        self.acknowledged_conflict_bytes = None;
        self.disk_error = None;
        self.status_note = note.map(SharedString::from);

        self.notify_engine_reload(snapshot.config);
        cx.notify();
    }

    /// Atomically write the current draft to `config.toml` and notify the engine.
    fn write_draft_to_disk(&mut self, cx: &mut Context<Self>) {
        let Some(path) = self.config_path.as_ref() else {
            self.disk_error = Some("Could not determine the config.toml path.".into());
            cx.notify();
            return;
        };

        self.draft.currency = self.draft.currency.trim().to_ascii_uppercase();
        trim_provider_strings(&mut self.draft);

        if let Err(error) = self.draft.write_to_file(path) {
            self.disk_error = Some(format!("Failed to save config.toml: {error}").into());
            cx.notify();
            return;
        }

        let written_bytes = match read_raw_bytes(path) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.disk_error = Some(error);
                cx.notify();
                return;
            }
        };

        self.saved_config = self.draft.clone();
        self.last_disk_bytes = written_bytes;
        self.external_conflict = None;
        self.acknowledged_conflict_bytes = None;
        self.disk_error = None;
        self.status_note = Some("Saved to config.toml".into());

        self.notify_engine_reload(self.draft.clone());
        cx.notify();
    }

    /// Update the draft config and clear stale save status notes.
    fn update_draft(&mut self, mutate: impl FnOnce(&mut Config), cx: &mut Context<Self>) {
        mutate(&mut self.draft);
        self.status_note = None;
        cx.notify();
    }

    /// Format the configured path for display, collapsing the user's home directory to `~`.
    fn display_path(&self) -> SharedString {
        let Some(path) = self.config_path.as_ref() else {
            return "config.toml (in memory)".into();
        };

        zqa::config::shorten_home_path(path).into()
    }

    /// Build all settings pages covering every configurable option in `config.toml`.
    fn build_pages(&self, cx: &Context<Self>) -> Vec<SettingPage> {
        let entity = cx.entity();

        vec![
            Self::general_page(&entity),
            Self::anthropic_page(&entity),
            Self::openai_page(&entity),
            Self::gemini_page(&entity),
            Self::ollama_page(&entity),
            Self::openrouter_page(&entity),
            Self::voyageai_page(&entity),
            Self::cohere_page(&entity),
        ]
    }

    fn general_page(entity: &Entity<Self>) -> SettingPage {
        let model_options = vec![
            ("anthropic".into(), "Anthropic".into()),
            ("openai".into(), "OpenAI".into()),
            ("gemini".into(), "Gemini".into()),
            ("ollama".into(), "Ollama".into()),
            ("openrouter".into(), "OpenRouter".into()),
        ];
        let embedding_options = vec![
            ("voyageai".into(), "Voyage AI".into()),
            ("openai".into(), "OpenAI".into()),
            ("gemini".into(), "Gemini".into()),
            ("cohere".into(), "Cohere".into()),
            ("ollama".into(), "Ollama".into()),
        ];
        let reranker_options = vec![
            ("".into(), "Disabled".into()),
            ("voyageai".into(), "Voyage AI".into()),
            ("cohere".into(), "Cohere".into()),
        ];

        let active_providers = SettingGroup::new()
            .title("Active providers")
            .description("Select which provider handles each stage of the pipeline.")
            .footer(|_, _| {
                "Changing the embedding provider, model, or dimensions changes vector outputs; \
                 rebuild your LanceDB index if they no longer match."
            })
            .items([
                SettingItem::new(
                    "Generation provider",
                    SettingField::dropdown(
                        model_options,
                        {
                            let entity = entity.clone();
                            move |cx| entity.read(cx).draft.model_provider.as_str().into()
                        },
                        {
                            let entity = entity.clone();
                            move |value: SharedString, cx| {
                                if let Some(provider) = parse_model_provider(value.as_ref()) {
                                    entity.update(cx, |pane, cx| {
                                        pane.update_draft(
                                            |cfg| {
                                                cfg.model_provider = provider;
                                                ensure_model_provider_section(cfg, provider);
                                            },
                                            cx,
                                        );
                                    });
                                }
                            }
                        },
                    )
                    .default_value("anthropic"),
                )
                .description("LLM provider used to answer questions.")
                .keywords(["model_provider", "llm", "generation"]),
                SettingItem::new(
                    "Embedding provider",
                    SettingField::dropdown(
                        embedding_options,
                        {
                            let entity = entity.clone();
                            move |cx| entity.read(cx).draft.embedding_provider.as_str().into()
                        },
                        {
                            let entity = entity.clone();
                            move |value: SharedString, cx| {
                                if let Some(provider) = parse_embedding_provider(value.as_ref()) {
                                    entity.update(cx, |pane, cx| {
                                        pane.update_draft(
                                            |cfg| {
                                                cfg.embedding_provider = provider;
                                                ensure_embedding_provider_section(cfg, provider);
                                            },
                                            cx,
                                        );
                                    });
                                }
                            }
                        },
                    )
                    .default_value("voyageai"),
                )
                .description("Provider used to embed library papers and queries.")
                .keywords(["embedding_provider", "vectors", "lancedb"]),
                SettingItem::new(
                    "Reranker provider",
                    SettingField::dropdown(
                        reranker_options,
                        {
                            let entity = entity.clone();
                            move |cx| {
                                entity
                                    .read(cx)
                                    .draft
                                    .reranker_provider
                                    .map_or("", |provider| provider.as_str())
                                    .into()
                            }
                        },
                        {
                            let entity = entity.clone();
                            move |value: SharedString, cx| {
                                let provider = parse_reranker_provider(value.as_ref());
                                entity.update(cx, |pane, cx| {
                                    pane.update_draft(
                                        |cfg| {
                                            cfg.reranker_provider = provider;
                                            if let Some(provider) = provider {
                                                ensure_reranker_provider_section(cfg, provider);
                                            }
                                        },
                                        cx,
                                    );
                                });
                            }
                        },
                    )
                    .default_value("voyageai"),
                )
                .description("Cross-encoder provider used to rerank search hits. Choose Disabled to skip reranking.")
                .keywords(["reranker_provider", "rerank"]),
            ]);

        let concurrency_desc = append_env_hint(
            "Maximum concurrent embedding requests.",
            &["MAX_CONCURRENT_REQUESTS"],
        );
        let requests_and_costs = SettingGroup::new().title("Requests & costs").items([
            SettingItem::new(
                "Max concurrent requests",
                SettingField::number_input(
                    NumberFieldOptions {
                        min: 1.0,
                        max: 100.0,
                        step: 1.0,
                    },
                    {
                        let entity = entity.clone();
                        move |cx| entity.read(cx).draft.max_concurrent_requests as f64
                    },
                    {
                        let entity = entity.clone();
                        move |value: f64, cx| {
                            let parsed = round_positive_usize(value);
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(|cfg| cfg.max_concurrent_requests = parsed, cx);
                            });
                        }
                    },
                )
                .default_value(DEFAULT_MAX_CONCURRENT_REQUESTS as f64),
            )
            .description(concurrency_desc)
            .keywords(["max_concurrent_requests", "concurrency", "rate limit"]),
            SettingItem::new(
                "Max retries",
                SettingField::number_input(
                    NumberFieldOptions {
                        min: 0.0,
                        max: 20.0,
                        step: 1.0,
                    },
                    {
                        let entity = entity.clone();
                        move |cx| entity.read(cx).draft.max_retries as f64
                    },
                    {
                        let entity = entity.clone();
                        move |value: f64, cx| {
                            let parsed = round_nonneg_usize(value);
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(|cfg| cfg.max_retries = parsed, cx);
                            });
                        }
                    },
                )
                .default_value(DEFAULT_MAX_RETRIES as f64),
            )
            .description("Maximum retries with backoff for failed API requests.")
            .keywords(["max_retries", "retry", "network"]),
            SettingItem::new(
                "Tool iteration limit",
                SettingField::number_input(
                    NumberFieldOptions {
                        min: 1.0,
                        max: 100.0,
                        step: 1.0,
                    },
                    {
                        let entity = entity.clone();
                        move |cx| entity.read(cx).draft.tool_iteration_limit as f64
                    },
                    {
                        let entity = entity.clone();
                        move |value: f64, cx| {
                            let parsed = round_positive_usize(value);
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(|cfg| cfg.tool_iteration_limit = parsed, cx);
                            });
                        }
                    },
                )
                .default_value(DEFAULT_MAX_TOOL_ITERATIONS as f64),
            )
            .description("Maximum tool-call round trips per user message.")
            .keywords(["tool_iteration_limit", "tools", "iterations"]),
            SettingItem::new(
                "Currency",
                text_field(
                    entity,
                    FieldMeta {
                        id: "settings-currency",
                        aria_label: "Currency",
                        placeholder: "USD".into(),
                    },
                    false,
                    |cfg| cfg.currency.clone(),
                    |cfg, value| cfg.currency = value,
                    Some(|cfg| {
                        (!is_valid_currency(&cfg.currency))
                            .then(|| "Use a 3-letter ISO 4217 code (e.g. USD, EUR).".into())
                    }),
                    Some(ResetSpec {
                        is_dirty: |cfg| cfg.currency != "USD",
                        reset: |cfg| cfg.currency = String::from("USD"),
                    }),
                ),
            )
            .description(
                "ISO 4217 code used to display cost estimates (falls back to USD if unsupported).",
            )
            .keywords(["currency", "cost", "usd", "eur"]),
        ]);

        SettingPage::new("General")
            .icon(IconName::Settings2)
            .description("Active pipeline providers, concurrency limits, and cost display.")
            .default_open(true)
            .groups([active_providers, requests_and_costs])
    }

    fn anthropic_page(entity: &Entity<Self>) -> SettingPage {
        let models = SettingGroup::new().title("Models & authentication").items([
            SettingItem::new(
                "API key",
                secret_field(
                    entity,
                    "settings-anthropic-api-key",
                    "Anthropic API key",
                    &["ANTHROPIC_API_KEY"],
                    |cfg| {
                        cfg.anthropic
                            .as_ref()
                            .and_then(|c| c.api_key.clone())
                            .unwrap_or_default()
                    },
                    |cfg, value| {
                        cfg.anthropic
                            .get_or_insert_with(AnthropicConfig::default)
                            .api_key = non_empty(value);
                    },
                ),
            )
            .description(append_env_hint(
                "Leave blank to read from ANTHROPIC_API_KEY.",
                &["ANTHROPIC_API_KEY"],
            ))
            .keywords(["anthropic", "api_key", "key"]),
            SettingItem::new(
                "Model",
                optional_text_field(
                    entity,
                    "settings-anthropic-model",
                    "Anthropic model",
                    DEFAULT_ANTHROPIC_MODEL,
                    |cfg| cfg.anthropic.as_ref().and_then(|c| c.model.clone()),
                    |cfg, value| {
                        cfg.anthropic
                            .get_or_insert_with(AnthropicConfig::default)
                            .model = value;
                    },
                    DEFAULT_ANTHROPIC_MODEL,
                ),
            )
            .description(append_env_hint(
                "Primary generation model.",
                &["ANTHROPIC_MODEL"],
            ))
            .keywords(["anthropic", "model", "claude"]),
            SettingItem::new(
                "Small model",
                optional_text_field(
                    entity,
                    "settings-anthropic-model-small",
                    "Anthropic small model",
                    DEFAULT_ANTHROPIC_MODEL_SMALL,
                    |cfg| cfg.anthropic.as_ref().and_then(|c| c.model_small.clone()),
                    |cfg, value| {
                        cfg.anthropic
                            .get_or_insert_with(AnthropicConfig::default)
                            .model_small = value;
                    },
                    DEFAULT_ANTHROPIC_MODEL_SMALL,
                ),
            )
            .description(append_env_hint(
                "Smaller model used for conversation titles.",
                &["ANTHROPIC_MODEL_SMALL"],
            ))
            .keywords(["anthropic", "model_small", "haiku", "title"]),
            SettingItem::new(
                "Max tokens",
                SettingField::number_input(
                    NumberFieldOptions {
                        min: 1.0,
                        max: 1_000_000.0,
                        step: 1024.0,
                    },
                    {
                        let entity = entity.clone();
                        move |cx| {
                            f64::from(
                                entity
                                    .read(cx)
                                    .draft
                                    .anthropic
                                    .as_ref()
                                    .map_or(DEFAULT_ANTHROPIC_MAX_TOKENS, |c| c.max_tokens),
                            )
                        }
                    },
                    {
                        let entity = entity.clone();
                        move |value: f64, cx| {
                            let parsed = round_positive_u32(value);
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(
                                    |cfg| {
                                        cfg.anthropic
                                            .get_or_insert_with(AnthropicConfig::default)
                                            .max_tokens = parsed;
                                    },
                                    cx,
                                );
                            });
                        }
                    },
                )
                .default_value(f64::from(DEFAULT_ANTHROPIC_MAX_TOKENS)),
            )
            .description("Maximum output tokens per response.")
            .keywords(["anthropic", "max_tokens", "tokens"]),
        ]);

        let reasoning = SettingGroup::new().title("Reasoning").items([
            SettingItem::new(
                "Reasoning effort",
                SettingField::dropdown(
                    reasoning_effort_options(),
                    {
                        let entity = entity.clone();
                        move |cx| {
                            entity
                                .read(cx)
                                .draft
                                .anthropic
                                .as_ref()
                                .and_then(|c| c.reasoning_effort)
                                .map(|effort| effort.to_string())
                                .unwrap_or_default()
                                .into()
                        }
                    },
                    {
                        let entity = entity.clone();
                        move |value: SharedString, cx| {
                            let effort = parse_reasoning_effort(value.as_ref());
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(
                                    |cfg| {
                                        cfg.anthropic
                                            .get_or_insert_with(AnthropicConfig::default)
                                            .reasoning_effort = effort;
                                    },
                                    cx,
                                );
                            });
                        }
                    },
                )
                .default_value(""),
            )
            .description("Adaptive thinking effort for Claude Opus 4.6+ and Claude 5 models.")
            .keywords(["anthropic", "reasoning_effort", "thinking"]),
            SettingItem::new(
                "Reasoning budget",
                optional_u32_field(
                    entity,
                    "settings-anthropic-reasoning-budget",
                    "Anthropic reasoning budget",
                    "Disabled",
                    |cfg| cfg.anthropic.as_ref().and_then(|c| c.reasoning_budget),
                    |cfg, value| {
                        cfg.anthropic
                            .get_or_insert_with(AnthropicConfig::default)
                            .reasoning_budget = value;
                    },
                    None,
                ),
            )
            .description("Token budget for manual extended thinking (Opus 4.5 and earlier). Leave blank to disable.")
            .keywords(["anthropic", "reasoning_budget", "thinking"]),
        ]);

        SettingPage::new("Anthropic")
            .icon(IconName::Bot)
            .description("Claude generation models, API key, and thinking settings ([anthropic]).")
            .groups([models, reasoning])
    }

    fn openai_page(entity: &Entity<Self>) -> SettingPage {
        let generation = SettingGroup::new()
            .title("Generation & authentication")
            .items([
                SettingItem::new(
                    "API key",
                    secret_field(
                        entity,
                        "settings-openai-api-key",
                        "OpenAI API key",
                        &["OPENAI_API_KEY"],
                        |cfg| {
                            cfg.openai
                                .as_ref()
                                .and_then(|c| c.api_key.clone())
                                .unwrap_or_default()
                        },
                        |cfg, value| {
                            cfg.openai.get_or_insert_with(OpenAIConfig::default).api_key =
                                non_empty(value);
                        },
                    ),
                )
                .description(append_env_hint(
                    "Leave blank to read from OPENAI_API_KEY.",
                    &["OPENAI_API_KEY"],
                ))
                .keywords(["openai", "api_key", "key"]),
                SettingItem::new(
                    "Model",
                    optional_text_field(
                        entity,
                        "settings-openai-model",
                        "OpenAI model",
                        DEFAULT_OPENAI_MODEL,
                        |cfg| cfg.openai.as_ref().and_then(|c| c.model.clone()),
                        |cfg, value| {
                            cfg.openai.get_or_insert_with(OpenAIConfig::default).model = value;
                        },
                        DEFAULT_OPENAI_MODEL,
                    ),
                )
                .description(append_env_hint(
                    "Primary generation model.",
                    &["OPENAI_MODEL"],
                ))
                .keywords(["openai", "model", "gpt"]),
                SettingItem::new(
                    "Small model",
                    optional_text_field(
                        entity,
                        "settings-openai-model-small",
                        "OpenAI small model",
                        DEFAULT_OPENAI_MODEL_SMALL,
                        |cfg| cfg.openai.as_ref().and_then(|c| c.model_small.clone()),
                        |cfg, value| {
                            cfg.openai
                                .get_or_insert_with(OpenAIConfig::default)
                                .model_small = value;
                        },
                        DEFAULT_OPENAI_MODEL_SMALL,
                    ),
                )
                .description(append_env_hint(
                    "Smaller model used for conversation titles.",
                    &["OPENAI_MODEL_SMALL"],
                ))
                .keywords(["openai", "model_small", "title"]),
                SettingItem::new(
                    "Max tokens",
                    SettingField::number_input(
                        NumberFieldOptions {
                            min: 1.0,
                            max: 1_000_000.0,
                            step: 1024.0,
                        },
                        {
                            let entity = entity.clone();
                            move |cx| {
                                f64::from(
                                    entity
                                        .read(cx)
                                        .draft
                                        .openai
                                        .as_ref()
                                        .map_or(DEFAULT_OPENAI_MAX_TOKENS, |c| c.max_tokens),
                                )
                            }
                        },
                        {
                            let entity = entity.clone();
                            move |value: f64, cx| {
                                let parsed = round_positive_u32(value);
                                entity.update(cx, |pane, cx| {
                                    pane.update_draft(
                                        |cfg| {
                                            cfg.openai
                                                .get_or_insert_with(OpenAIConfig::default)
                                                .max_tokens = parsed;
                                        },
                                        cx,
                                    );
                                });
                            }
                        },
                    )
                    .default_value(f64::from(DEFAULT_OPENAI_MAX_TOKENS)),
                )
                .description("Maximum output tokens per response.")
                .keywords(["openai", "max_tokens", "tokens"]),
            ]);

        let embeddings = SettingGroup::new().title("Embeddings").items([
            SettingItem::new(
                "Embedding model",
                optional_text_field(
                    entity,
                    "settings-openai-embedding-model",
                    "OpenAI embedding model",
                    DEFAULT_OPENAI_EMBEDDING_MODEL,
                    |cfg| cfg.openai.as_ref().and_then(|c| c.embedding_model.clone()),
                    |cfg, value| {
                        cfg.openai
                            .get_or_insert_with(OpenAIConfig::default)
                            .embedding_model = value;
                    },
                    DEFAULT_OPENAI_EMBEDDING_MODEL,
                ),
            )
            .description(append_env_hint(
                "Model used when OpenAI is the embedding provider.",
                &["OPENAI_EMBEDDING_MODEL"],
            ))
            .keywords(["openai", "embedding_model", "embeddings"]),
            SettingItem::new(
                "Embedding dimensions",
                optional_usize_field(
                    entity,
                    "settings-openai-embedding-dims",
                    "OpenAI embedding dimensions",
                    &DEFAULT_OPENAI_EMBEDDING_DIM.to_string(),
                    |cfg| cfg.openai.as_ref().and_then(|c| c.embedding_dims),
                    |cfg, value| {
                        cfg.openai
                            .get_or_insert_with(OpenAIConfig::default)
                            .embedding_dims = value;
                    },
                    Some(DEFAULT_OPENAI_EMBEDDING_DIM as usize),
                ),
            )
            .description(append_env_hint(
                "Output vector width.",
                &["OPENAI_EMBEDDING_DIMS"],
            ))
            .keywords(["openai", "embedding_dims", "dimensions"]),
        ]);

        let reasoning = SettingGroup::new()
            .title("Reasoning")
            .items([SettingItem::new(
                "Reasoning effort",
                SettingField::dropdown(
                    reasoning_effort_options(),
                    {
                        let entity = entity.clone();
                        move |cx| {
                            entity
                                .read(cx)
                                .draft
                                .openai
                                .as_ref()
                                .and_then(|c| c.reasoning_effort.clone())
                                .unwrap_or_default()
                                .into()
                        }
                    },
                    {
                        let entity = entity.clone();
                        move |value: SharedString, cx| {
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(
                                    |cfg| {
                                        cfg.openai
                                            .get_or_insert_with(OpenAIConfig::default)
                                            .reasoning_effort = non_empty(value.to_string());
                                    },
                                    cx,
                                );
                            });
                        }
                    },
                )
                .default_value(""),
            )
            .description("Reasoning effort sent to OpenAI reasoning models.")
            .keywords(["openai", "reasoning_effort", "reasoning"])]);

        SettingPage::new("OpenAI")
            .icon(IconName::Cpu)
            .description("OpenAI generation, embeddings, and reasoning settings ([openai]).")
            .groups([generation, embeddings, reasoning])
    }

    fn gemini_page(entity: &Entity<Self>) -> SettingPage {
        let generation = SettingGroup::new()
            .title("Generation & authentication")
            .items([
                SettingItem::new(
                    "API key",
                    secret_field(
                        entity,
                        "settings-gemini-api-key",
                        "Gemini API key",
                        &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                        |cfg| {
                            cfg.gemini
                                .as_ref()
                                .and_then(|c| c.api_key.clone())
                                .unwrap_or_default()
                        },
                        |cfg, value| {
                            cfg.gemini.get_or_insert_with(GeminiConfig::default).api_key =
                                non_empty(value);
                        },
                    ),
                )
                .description(append_env_hint(
                    "Leave blank to read from GEMINI_API_KEY or GOOGLE_API_KEY.",
                    &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                ))
                .keywords(["gemini", "google", "api_key", "key"]),
                SettingItem::new(
                    "Model",
                    optional_text_field(
                        entity,
                        "settings-gemini-model",
                        "Gemini model",
                        DEFAULT_GEMINI_MODEL,
                        |cfg| cfg.gemini.as_ref().and_then(|c| c.model.clone()),
                        |cfg, value| {
                            cfg.gemini.get_or_insert_with(GeminiConfig::default).model = value;
                        },
                        DEFAULT_GEMINI_MODEL,
                    ),
                )
                .description(append_env_hint(
                    "Primary generation model.",
                    &["GEMINI_MODEL"],
                ))
                .keywords(["gemini", "model"]),
                SettingItem::new(
                    "Small model",
                    optional_text_field(
                        entity,
                        "settings-gemini-model-small",
                        "Gemini small model",
                        DEFAULT_GEMINI_MODEL_SMALL,
                        |cfg| cfg.gemini.as_ref().and_then(|c| c.model_small.clone()),
                        |cfg, value| {
                            cfg.gemini
                                .get_or_insert_with(GeminiConfig::default)
                                .model_small = value;
                        },
                        DEFAULT_GEMINI_MODEL_SMALL,
                    ),
                )
                .description(append_env_hint(
                    "Smaller model used for conversation titles.",
                    &["GEMINI_MODEL_SMALL"],
                ))
                .keywords(["gemini", "model_small", "flash", "title"]),
            ]);

        let embeddings = SettingGroup::new().title("Embeddings").items([
            SettingItem::new(
                "Embedding model",
                optional_text_field(
                    entity,
                    "settings-gemini-embedding-model",
                    "Gemini embedding model",
                    DEFAULT_GEMINI_EMBEDDING_MODEL,
                    |cfg| cfg.gemini.as_ref().and_then(|c| c.embedding_model.clone()),
                    |cfg, value| {
                        cfg.gemini
                            .get_or_insert_with(GeminiConfig::default)
                            .embedding_model = value;
                    },
                    DEFAULT_GEMINI_EMBEDDING_MODEL,
                ),
            )
            .description(append_env_hint(
                "Model used when Gemini is the embedding provider.",
                &["GEMINI_EMBEDDING_MODEL"],
            ))
            .keywords(["gemini", "embedding_model", "embeddings"]),
            SettingItem::new(
                "Embedding dimensions",
                optional_usize_field(
                    entity,
                    "settings-gemini-embedding-dims",
                    "Gemini embedding dimensions",
                    &DEFAULT_GEMINI_EMBEDDING_DIM.to_string(),
                    |cfg| cfg.gemini.as_ref().and_then(|c| c.embedding_dims),
                    |cfg, value| {
                        cfg.gemini
                            .get_or_insert_with(GeminiConfig::default)
                            .embedding_dims = value;
                    },
                    Some(DEFAULT_GEMINI_EMBEDDING_DIM as usize),
                ),
            )
            .description("Output vector width.")
            .keywords(["gemini", "embedding_dims", "dimensions"]),
        ]);

        let reasoning = SettingGroup::new()
            .title("Reasoning")
            .items([SettingItem::new(
                "Reasoning effort",
                SettingField::dropdown(
                    reasoning_effort_options(),
                    {
                        let entity = entity.clone();
                        move |cx| {
                            entity
                                .read(cx)
                                .draft
                                .gemini
                                .as_ref()
                                .and_then(|c| c.reasoning_effort)
                                .map(|effort| effort.to_string())
                                .unwrap_or_default()
                                .into()
                        }
                    },
                    {
                        let entity = entity.clone();
                        move |value: SharedString, cx| {
                            let effort = parse_reasoning_effort(value.as_ref());
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(
                                    |cfg| {
                                        cfg.gemini
                                            .get_or_insert_with(GeminiConfig::default)
                                            .reasoning_effort = effort;
                                    },
                                    cx,
                                );
                            });
                        }
                    },
                )
                .default_value(""),
            )
            .description("Mapped to a Gemini thinking level.")
            .keywords(["gemini", "reasoning_effort", "thinking"])]);

        SettingPage::new("Gemini")
            .icon(IconName::Globe)
            .description("Google Gemini generation, embeddings, and thinking settings ([gemini]).")
            .groups([generation, embeddings, reasoning])
    }

    fn ollama_page(entity: &Entity<Self>) -> SettingPage {
        let server_and_generation = SettingGroup::new().title("Server & generation").items([
            SettingItem::new(
                "Base URL",
                optional_text_field(
                    entity,
                    "settings-ollama-base-url",
                    "Ollama base URL",
                    DEFAULT_OLLAMA_BASE_URL,
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.base_url.clone()),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .base_url = value;
                    },
                    DEFAULT_OLLAMA_BASE_URL,
                ),
            )
            .description(append_env_hint(
                "Local Ollama or Anthropic-compatible server URL.",
                &["OLLAMA_BASE_URL"],
            ))
            .keywords(["ollama", "base_url", "url", "lm studio", "local"]),
            SettingItem::new(
                "Model",
                optional_text_field(
                    entity,
                    "settings-ollama-model",
                    "Ollama model",
                    DEFAULT_OLLAMA_MODEL,
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.model.clone()),
                    |cfg, value| {
                        cfg.ollama.get_or_insert_with(OllamaConfig::default).model = value;
                    },
                    DEFAULT_OLLAMA_MODEL,
                ),
            )
            .description(append_env_hint(
                "Primary local generation model.",
                &["OLLAMA_MODEL"],
            ))
            .keywords(["ollama", "model"]),
            SettingItem::new(
                "Small model",
                optional_text_field(
                    entity,
                    "settings-ollama-model-small",
                    "Ollama small model",
                    DEFAULT_OLLAMA_MODEL_SMALL,
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.model_small.clone()),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .model_small = value;
                    },
                    DEFAULT_OLLAMA_MODEL_SMALL,
                ),
            )
            .description(append_env_hint(
                "Smaller model used for conversation titles.",
                &["OLLAMA_MODEL_SMALL"],
            ))
            .keywords(["ollama", "model_small", "title"]),
            SettingItem::new(
                "Max tokens",
                optional_u32_field(
                    entity,
                    "settings-ollama-max-tokens",
                    "Ollama max tokens",
                    &DEFAULT_OLLAMA_MAX_TOKENS.to_string(),
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.max_tokens),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .max_tokens = value;
                    },
                    Some(DEFAULT_OLLAMA_MAX_TOKENS),
                ),
            )
            .description("Maximum output tokens per response. Leave blank for default.")
            .keywords(["ollama", "max_tokens", "tokens"]),
        ]);

        let embeddings = SettingGroup::new().title("Embeddings").items([
            SettingItem::new(
                "Embedding model",
                optional_text_field(
                    entity,
                    "settings-ollama-embedding-model",
                    "Ollama embedding model",
                    DEFAULT_OLLAMA_EMBEDDING_MODEL,
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.embedding_model.clone()),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .embedding_model = value;
                    },
                    DEFAULT_OLLAMA_EMBEDDING_MODEL,
                ),
            )
            .description(append_env_hint(
                "Local embedding model.",
                &["OLLAMA_EMBEDDING_MODEL"],
            ))
            .keywords(["ollama", "embedding_model", "embeddings"]),
            SettingItem::new(
                "Embedding dimensions",
                optional_usize_field(
                    entity,
                    "settings-ollama-embedding-dims",
                    "Ollama embedding dimensions",
                    &DEFAULT_OLLAMA_EMBEDDING_DIM.to_string(),
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.embedding_dims),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .embedding_dims = value;
                    },
                    Some(DEFAULT_OLLAMA_EMBEDDING_DIM),
                ),
            )
            .description(append_env_hint(
                "Output vector width.",
                &["OLLAMA_EMBEDDING_DIMS"],
            ))
            .keywords(["ollama", "embedding_dims", "dimensions"]),
        ]);

        let reasoning = SettingGroup::new()
            .title("Reasoning")
            .items([SettingItem::new(
                "Reasoning budget",
                optional_u32_field(
                    entity,
                    "settings-ollama-reasoning-budget",
                    "Ollama reasoning budget",
                    "Disabled",
                    |cfg| cfg.ollama.as_ref().and_then(|c| c.reasoning_budget),
                    |cfg, value| {
                        cfg.ollama
                            .get_or_insert_with(OllamaConfig::default)
                            .reasoning_budget = value;
                    },
                    None,
                ),
            )
            .description("Token budget for extended thinking. Leave blank to disable.")
            .keywords(["ollama", "reasoning_budget", "thinking"])]);

        SettingPage::new("Ollama")
            .icon(IconName::SquareTerminal)
            .description("Local Ollama and LM Studio server settings ([ollama]).")
            .groups([server_and_generation, embeddings, reasoning])
    }

    fn openrouter_page(entity: &Entity<Self>) -> SettingPage {
        let models = SettingGroup::new().title("Models & authentication").items([
            SettingItem::new(
                "API key",
                secret_field(
                    entity,
                    "settings-openrouter-api-key",
                    "OpenRouter API key",
                    &["OPENROUTER_API_KEY"],
                    |cfg| {
                        cfg.openrouter
                            .as_ref()
                            .and_then(|c| c.api_key.clone())
                            .unwrap_or_default()
                    },
                    |cfg, value| {
                        cfg.openrouter
                            .get_or_insert_with(OpenRouterConfig::default)
                            .api_key = non_empty(value);
                    },
                ),
            )
            .description(append_env_hint(
                "Leave blank to read from OPENROUTER_API_KEY.",
                &["OPENROUTER_API_KEY"],
            ))
            .keywords(["openrouter", "api_key", "key"]),
            SettingItem::new(
                "Model",
                optional_text_field(
                    entity,
                    "settings-openrouter-model",
                    "OpenRouter model",
                    DEFAULT_OPENROUTER_MODEL,
                    |cfg| cfg.openrouter.as_ref().and_then(|c| c.model.clone()),
                    |cfg, value| {
                        cfg.openrouter
                            .get_or_insert_with(OpenRouterConfig::default)
                            .model = value;
                    },
                    DEFAULT_OPENROUTER_MODEL,
                ),
            )
            .description(append_env_hint(
                "Primary generation model slug.",
                &["OPENROUTER_MODEL"],
            ))
            .keywords(["openrouter", "model"]),
            SettingItem::new(
                "Small model",
                optional_text_field(
                    entity,
                    "settings-openrouter-model-small",
                    "OpenRouter small model",
                    DEFAULT_OPENROUTER_MODEL_SMALL,
                    |cfg| cfg.openrouter.as_ref().and_then(|c| c.model_small.clone()),
                    |cfg, value| {
                        cfg.openrouter
                            .get_or_insert_with(OpenRouterConfig::default)
                            .model_small = value;
                    },
                    DEFAULT_OPENROUTER_MODEL_SMALL,
                ),
            )
            .description(append_env_hint(
                "Smaller model used for conversation titles.",
                &["OPENROUTER_MODEL_SMALL"],
            ))
            .keywords(["openrouter", "model_small", "title"]),
            SettingItem::new(
                "Max tokens",
                optional_u32_field(
                    entity,
                    "settings-openrouter-max-tokens",
                    "OpenRouter max tokens",
                    &DEFAULT_OPENROUTER_MAX_TOKENS.to_string(),
                    |cfg| cfg.openrouter.as_ref().and_then(|c| c.max_tokens),
                    |cfg, value| {
                        cfg.openrouter
                            .get_or_insert_with(OpenRouterConfig::default)
                            .max_tokens = value;
                    },
                    None,
                ),
            )
            .description("Maximum output tokens per response. Leave blank for default.")
            .keywords(["openrouter", "max_tokens", "tokens"]),
        ]);

        let reasoning = SettingGroup::new().title("Reasoning").items([
            SettingItem::new(
                "Reasoning effort",
                SettingField::dropdown(
                    reasoning_effort_options(),
                    {
                        let entity = entity.clone();
                        move |cx| {
                            entity
                                .read(cx)
                                .draft
                                .openrouter
                                .as_ref()
                                .and_then(|c| c.reasoning_effort.clone())
                                .unwrap_or_default()
                                .into()
                        }
                    },
                    {
                        let entity = entity.clone();
                        move |value: SharedString, cx| {
                            entity.update(cx, |pane, cx| {
                                pane.update_draft(
                                    |cfg| {
                                        cfg.openrouter
                                            .get_or_insert_with(OpenRouterConfig::default)
                                            .reasoning_effort = non_empty(value.to_string());
                                    },
                                    cx,
                                );
                            });
                        }
                    },
                )
                .default_value(""),
            )
            .description("Reasoning effort passed to OpenRouter.")
            .keywords(["openrouter", "reasoning_effort", "reasoning"]),
            SettingItem::new(
                "Reasoning budget",
                optional_u32_field(
                    entity,
                    "settings-openrouter-reasoning-budget",
                    "OpenRouter reasoning budget",
                    "Disabled",
                    |cfg| cfg.openrouter.as_ref().and_then(|c| c.reasoning_budget),
                    |cfg, value| {
                        cfg.openrouter
                            .get_or_insert_with(OpenRouterConfig::default)
                            .reasoning_budget = value;
                    },
                    None,
                ),
            )
            .description("Token budget for extended thinking. Leave blank to disable.")
            .keywords(["openrouter", "reasoning_budget", "thinking"]),
        ]);

        SettingPage::new("OpenRouter")
            .icon(IconName::Network)
            .description("OpenRouter routed models and reasoning settings ([openrouter]).")
            .groups([models, reasoning])
    }

    fn voyageai_page(entity: &Entity<Self>) -> SettingPage {
        let group = SettingGroup::new().title("Embeddings & reranking").items([
            SettingItem::new(
                "API key",
                secret_field(
                    entity,
                    "settings-voyageai-api-key",
                    "Voyage AI API key",
                    &["VOYAGE_AI_API_KEY"],
                    |cfg| {
                        cfg.voyageai
                            .as_ref()
                            .and_then(|c| c.api_key.clone())
                            .unwrap_or_default()
                    },
                    |cfg, value| {
                        cfg.voyageai
                            .get_or_insert_with(VoyageAIConfig::default)
                            .api_key = non_empty(value);
                    },
                ),
            )
            .description(append_env_hint(
                "Leave blank to read from VOYAGE_AI_API_KEY.",
                &["VOYAGE_AI_API_KEY"],
            ))
            .keywords(["voyageai", "voyage", "api_key", "key"]),
            SettingItem::new(
                "Embedding model",
                optional_text_field(
                    entity,
                    "settings-voyageai-embedding-model",
                    "Voyage AI embedding model",
                    DEFAULT_VOYAGE_EMBEDDING_MODEL,
                    |cfg| {
                        cfg.voyageai
                            .as_ref()
                            .and_then(|c| c.embedding_model.clone())
                    },
                    |cfg, value| {
                        cfg.voyageai
                            .get_or_insert_with(VoyageAIConfig::default)
                            .embedding_model = value;
                    },
                    DEFAULT_VOYAGE_EMBEDDING_MODEL,
                ),
            )
            .description(append_env_hint(
                "Embedding model name.",
                &["VOYAGE_AI_MODEL"],
            ))
            .keywords(["voyageai", "embedding_model", "embeddings"]),
            SettingItem::new(
                "Embedding dimensions",
                optional_usize_field(
                    entity,
                    "settings-voyageai-embedding-dims",
                    "Voyage AI embedding dimensions",
                    &DEFAULT_VOYAGE_EMBEDDING_DIM.to_string(),
                    |cfg| cfg.voyageai.as_ref().and_then(|c| c.embedding_dims),
                    |cfg, value| {
                        cfg.voyageai
                            .get_or_insert_with(VoyageAIConfig::default)
                            .embedding_dims = value;
                    },
                    Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize),
                ),
            )
            .description("Output vector width.")
            .keywords(["voyageai", "embedding_dims", "dimensions"]),
            SettingItem::new(
                "Reranker model",
                optional_text_field(
                    entity,
                    "settings-voyageai-reranker",
                    "Voyage AI reranker model",
                    DEFAULT_VOYAGE_RERANK_MODEL,
                    |cfg| cfg.voyageai.as_ref().and_then(|c| c.reranker.clone()),
                    |cfg, value| {
                        cfg.voyageai
                            .get_or_insert_with(VoyageAIConfig::default)
                            .reranker = value;
                    },
                    DEFAULT_VOYAGE_RERANK_MODEL,
                ),
            )
            .description(append_env_hint(
                "Reranker model name.",
                &["VOYAGE_AI_RERANKER"],
            ))
            .keywords(["voyageai", "reranker", "rerank"]),
        ]);

        SettingPage::new("Voyage AI")
            .icon(IconName::BookOpen)
            .description("Voyage AI embedding and reranking settings ([voyageai]).")
            .group(group)
    }

    fn cohere_page(entity: &Entity<Self>) -> SettingPage {
        let group = SettingGroup::new().title("Embeddings & reranking").items([
            SettingItem::new(
                "API key",
                secret_field(
                    entity,
                    "settings-cohere-api-key",
                    "Cohere API key",
                    &["COHERE_API_KEY"],
                    |cfg| {
                        cfg.cohere
                            .as_ref()
                            .and_then(|c| c.api_key.clone())
                            .unwrap_or_default()
                    },
                    |cfg, value| {
                        cfg.cohere.get_or_insert_with(CohereConfig::default).api_key =
                            non_empty(value);
                    },
                ),
            )
            .description(append_env_hint(
                "Leave blank to read from COHERE_API_KEY.",
                &["COHERE_API_KEY"],
            ))
            .keywords(["cohere", "api_key", "key"]),
            SettingItem::new(
                "Embedding model",
                optional_text_field(
                    entity,
                    "settings-cohere-embedding-model",
                    "Cohere embedding model",
                    DEFAULT_COHERE_EMBEDDING_MODEL,
                    |cfg| cfg.cohere.as_ref().and_then(|c| c.embedding_model.clone()),
                    |cfg, value| {
                        cfg.cohere
                            .get_or_insert_with(CohereConfig::default)
                            .embedding_model = value;
                    },
                    DEFAULT_COHERE_EMBEDDING_MODEL,
                ),
            )
            .description(append_env_hint("Embedding model name.", &["COHERE_MODEL"]))
            .keywords(["cohere", "embedding_model", "embeddings"]),
            SettingItem::new(
                "Embedding dimensions",
                optional_usize_field(
                    entity,
                    "settings-cohere-embedding-dims",
                    "Cohere embedding dimensions",
                    &DEFAULT_COHERE_EMBEDDING_DIM.to_string(),
                    |cfg| cfg.cohere.as_ref().and_then(|c| c.embedding_dims),
                    |cfg, value| {
                        cfg.cohere
                            .get_or_insert_with(CohereConfig::default)
                            .embedding_dims = value;
                    },
                    Some(DEFAULT_COHERE_EMBEDDING_DIM as usize),
                ),
            )
            .description("Output vector width.")
            .keywords(["cohere", "embedding_dims", "dimensions"]),
            SettingItem::new(
                "Reranker model",
                optional_text_field(
                    entity,
                    "settings-cohere-reranker",
                    "Cohere reranker model",
                    DEFAULT_COHERE_RERANK_MODEL,
                    |cfg| cfg.cohere.as_ref().and_then(|c| c.reranker.clone()),
                    |cfg, value| {
                        cfg.cohere
                            .get_or_insert_with(CohereConfig::default)
                            .reranker = value;
                    },
                    DEFAULT_COHERE_RERANK_MODEL,
                ),
            )
            .description(append_env_hint(
                "Reranker model name.",
                &["COHERE_RERANKER"],
            ))
            .keywords(["cohere", "reranker", "rerank"]),
        ]);

        SettingPage::new("Cohere")
            .icon(IconName::GalleryVerticalEnd)
            .description("Cohere embedding and reranking settings ([cohere]).")
            .group(group)
    }

    /// Render any active conflict, disk error, or engine reload warning banners.
    fn render_banners(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let mut container = v_flex().flex_shrink_0().gap_2().px_4();
        let has_any = self.external_conflict.is_some()
            || self.disk_error.is_some()
            || self.engine_error.is_some();

        if has_any {
            container = container.pt_3().pb_1();
        }

        if self.external_conflict.is_some() {
            container = container.child(
                h_flex()
                    .id("settings-conflict-banner")
                    .test_support()
                    .w_full()
                    .items_center()
                    .justify_between()
                    .gap_3()
                    .px_3()
                    .py_2()
                    .rounded(cx.theme().radius)
                    .border_1()
                    .border_color(cx.theme().warning.opacity(0.45))
                    .bg(cx.theme().warning.opacity(0.1))
                    .child(
                        h_flex()
                            .flex_1()
                            .min_w_0()
                            .items_center()
                            .gap_2()
                            .child(
                                Icon::new(IconName::TriangleAlert)
                                    .small()
                                    .text_color(cx.theme().warning),
                            )
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .text_size(px(12.))
                                    .text_color(cx.theme().foreground)
                                    .whitespace_normal()
                                    .child(
                                        "config.toml changed on disk while you have unsaved edits.",
                                    ),
                            ),
                    )
                    .child(
                        h_flex()
                            .flex_shrink_0()
                            .gap_2()
                            .child(
                                Button::new("settings-conflict-reload")
                                    .outline()
                                    .small()
                                    .label("Reload from disk")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.reload_from_disk_now(cx);
                                    })),
                            )
                            .child(
                                Button::new("settings-conflict-keep")
                                    .ghost()
                                    .small()
                                    .label("Keep my edits")
                                    .on_click(cx.listener(|this, _, _, cx| {
                                        this.keep_local_edits(cx);
                                    })),
                            ),
                    ),
            );
        }

        if let Some(error) = &self.disk_error {
            container = container.child(
                div()
                    .id("settings-disk-error")
                    .test_support()
                    .w_full()
                    .child(
                        Alert::error("settings-disk-error-alert", error.clone())
                            .small()
                            .title("Configuration file error"),
                    ),
            );
        }

        if let Some(error) = &self.engine_error {
            container = container.child(
                div()
                    .id("settings-engine-error")
                    .test_support()
                    .w_full()
                    .child(
                        Alert::warning("settings-engine-error-alert", error.clone())
                            .small()
                            .title("Saved to config.toml, but the live session could not reload"),
                    ),
            );
        }

        container
    }

    /// Render the bottom bar with file path, sync status, and Reload / Discard / Save actions.
    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let dirty = self.is_dirty();
        let has_errors = self.has_validation_errors();
        let can_save = dirty && !has_errors && self.config_path.is_some();

        let (status_color, status_text): (_, SharedString) = if has_errors {
            (cx.theme().danger, "Fix invalid fields before saving".into())
        } else if dirty {
            (cx.theme().warning, "Unsaved changes".into())
        } else if let Some(note) = &self.status_note {
            (cx.theme().success, note.clone())
        } else {
            (cx.theme().muted_foreground, "Synced with disk".into())
        };

        h_flex()
            .id("settings-footer")
            .test_support()
            .flex_shrink_0()
            .w_full()
            .items_center()
            .justify_between()
            .gap_3()
            .px_4()
            .py_2()
            .border_t_1()
            .border_color(cx.theme().border)
            .child(
                h_flex()
                    .flex_1()
                    .min_w_0()
                    .items_center()
                    .gap_2()
                    .child(
                        div()
                            .text_size(px(11.))
                            .font_family(cx.theme().mono_font_family.clone())
                            .text_color(cx.theme().muted_foreground)
                            .truncate()
                            .child(self.display_path()),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(cx.theme().muted_foreground)
                            .child("|"),
                    )
                    .child(
                        div()
                            .id("settings-status")
                            .text_size(px(11.))
                            .text_color(status_color)
                            .truncate()
                            .child(status_text),
                    ),
            )
            .child(
                h_flex()
                    .flex_shrink_0()
                    .items_center()
                    .gap_2()
                    .when(self.config_path.is_some(), |this| {
                        this.child(
                            Button::new("settings-reload")
                                .ghost()
                                .small()
                                .icon(IconName::RotateCw)
                                .label("Reload")
                                .tooltip("Reload settings from config.toml")
                                .on_click(cx.listener(|this, _, window, cx| {
                                    this.request_reload(window, cx);
                                })),
                        )
                    })
                    .child(
                        Button::new("settings-discard")
                            .outline()
                            .small()
                            .label("Discard")
                            .disabled(!dirty)
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.discard_changes(cx);
                            })),
                    )
                    .child(
                        Button::new("settings-save")
                            .primary()
                            .small()
                            .label("Save")
                            .tooltip(
                                "Save settings to config.toml (reformats file; comments are not preserved)",
                            )
                            .disabled(!can_save)
                            .on_click(cx.listener(|this, _, window, cx| {
                                this.request_save(window, cx);
                            })),
                    ),
            )
    }
}

impl Render for SettingsPane {
    fn render(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let pages = self.build_pages(cx);

        v_flex()
            .id("settings-pane")
            .test_support()
            .flex_1()
            .min_h_0()
            .w_full()
            .border_t_1()
            .border_color(cx.theme().border)
            .child(self.render_banners(cx))
            .child(
                div().flex_1().min_h_0().w_full().child(
                    Settings::new("zqa-settings")
                        .with_group_variant(GroupBoxVariant::Outline)
                        .sidebar_width(px(176.))
                        .sidebar_size_range(px(140.)..px(230.))
                        .pages(pages),
                ),
            )
            .child(self.render_footer(cx))
    }
}

/// Identifying metadata for a custom settings input field.
struct FieldMeta {
    id: &'static str,
    aria_label: &'static str,
    placeholder: SharedString,
}

/// Custom reset callbacks for a single text setting field.
struct ResetSpec {
    is_dirty: fn(&Config) -> bool,
    reset: fn(&mut Config),
}

/// Build a custom single-line text or masked secret input field for [`Settings`].
fn text_field(
    entity: &Entity<SettingsPane>,
    meta: FieldMeta,
    masked: bool,
    get: impl Fn(&Config) -> String + 'static,
    set: impl Fn(&mut Config, String) + 'static,
    validate: Option<fn(&Config) -> Option<SharedString>>,
    reset: Option<ResetSpec>,
) -> SettingField<SharedString> {
    let FieldMeta {
        id,
        aria_label,
        placeholder,
    } = meta;
    let entity_render = entity.clone();
    let get = std::rc::Rc::new(get);
    let set = std::rc::Rc::new(set);

    let mut field = SettingField::render(move |options, window, cx| {
        let current = get(&entity_render.read(cx).draft);
        let validation_error = validate.and_then(|check| check(&entity_render.read(cx).draft));
        let placeholder_str = placeholder.clone();

        let state_entity =
            window.use_keyed_state(SharedString::from(format!("zqa-text-{id}")), cx, {
                let entity = entity_render.clone();
                let set = set.clone();
                let current = current.clone();
                let placeholder_str = placeholder_str.clone();
                move |window, cx| {
                    let input = cx.new(|cx| {
                        InputState::new(window, cx)
                            .default_value(current.clone())
                            .placeholder(placeholder_str)
                            .masked(masked)
                    });
                    let subscription = cx.subscribe(&input, {
                        let entity = entity.clone();
                        let set = set.clone();
                        move |state: &mut KeyedInputState, input, event: &InputEvent, cx| {
                            if matches!(event, InputEvent::Change) {
                                let value = input.read(cx).value().to_string();
                                state.last_synced_value.clone_from(&value);
                                entity.update(cx, |pane, cx| {
                                    pane.update_draft(|cfg| set(cfg, value), cx);
                                });
                            }
                        }
                    });

                    KeyedInputState {
                        input,
                        last_synced_value: current,
                        _subscription: subscription,
                    }
                }
            });

        // Sync displayed value only when `draft` actually changed externally (reload, discard,
        // reset), never clobbering an in-flight user keystroke whose `Change` event hasn't
        // flushed yet.
        state_entity.update(cx, |state, cx| {
            if state.last_synced_value != current {
                state.last_synced_value.clone_from(&current);
                if state.input.read(cx).value().as_ref() != current.as_str() {
                    state.input.update(cx, |input, cx| {
                        input.set_value(current.clone(), window, cx);
                    });
                }
            }
        });

        let input_entity = state_entity.read(cx).input.clone();
        let mut input = Input::new(&input_entity)
            .id(id)
            .aria_label(aria_label)
            .disabled(options.is_disabled())
            .with_size(options.size())
            .when(masked, Input::mask_toggle);

        if validation_error.is_some() {
            input = input.border_color(cx.theme().danger);
        }

        v_flex()
            .gap_1()
            .map(|this| {
                if options.layout().is_horizontal() {
                    this.w_56()
                } else {
                    this.w_full()
                }
            })
            .child(input)
            .when_some(validation_error, |this, message| {
                this.child(
                    div()
                        .text_size(px(11.))
                        .text_color(cx.theme().danger)
                        .child(message),
                )
            })
    });

    if let Some(spec) = reset {
        let entity_dirty = entity.clone();
        let entity_reset = entity.clone();
        field = field.on_reset(
            move |cx| (spec.is_dirty)(&entity_dirty.read(cx).draft),
            move |_, cx| {
                entity_reset.update(cx, |pane, cx| {
                    pane.update_draft(spec.reset, cx);
                });
            },
        );
    }

    field
}

/// Build a masked API key input field. Deliberately not resettable by page-level Reset so
/// resetting model defaults cannot accidentally wipe credentials.
fn secret_field(
    entity: &Entity<SettingsPane>,
    id: &'static str,
    aria_label: &'static str,
    env_vars: &[&'static str],
    get: impl Fn(&Config) -> String + 'static,
    set: impl Fn(&mut Config, String) + 'static,
) -> SettingField<SharedString> {
    let placeholder = active_env_var(env_vars).map_or(
        "Not set (uses env var if set)",
        |_| "Using value from environment",
    );

    text_field(
        entity,
        FieldMeta {
            id,
            aria_label,
            placeholder: placeholder.into(),
        },
        true,
        get,
        set,
        None,
        None,
    )
}

/// Build an optional text field where blank text maps to `None` and falls back to `default`.
fn optional_text_field(
    entity: &Entity<SettingsPane>,
    id: &'static str,
    aria_label: &'static str,
    placeholder: &'static str,
    get: impl Fn(&Config) -> Option<String> + Clone + 'static,
    set: impl Fn(&mut Config, Option<String>) + Clone + 'static,
    default_value: &'static str,
) -> SettingField<SharedString> {
    let get_for_reset = get.clone();
    let set_for_reset = set.clone();
    let entity_dirty = entity.clone();
    let entity_reset = entity.clone();

    text_field(
        entity,
        FieldMeta {
            id,
            aria_label,
            placeholder: placeholder.into(),
        },
        false,
        move |cfg| get(cfg).unwrap_or_default(),
        move |cfg, value| set(cfg, non_empty(value)),
        None,
        None,
    )
    .on_reset(
        move |cx| {
            get_for_reset(&entity_dirty.read(cx).draft).is_some_and(|val| val != default_value)
        },
        move |_, cx| {
            entity_reset.update(cx, |pane, cx| {
                pane.update_draft(|cfg| set_for_reset(cfg, Some(default_value.into())), cx);
            });
        },
    )
}

/// Build an optional positive `u32` text field where blank maps to `None` and invalid text
/// surfaces an inline error without clobbering the user's typing.
fn optional_u32_field(
    entity: &Entity<SettingsPane>,
    id: &'static str,
    aria_label: &'static str,
    placeholder: &str,
    get: impl Fn(&Config) -> Option<u32> + Clone + 'static,
    set: impl Fn(&mut Config, Option<u32>) + Clone + 'static,
    default_value: Option<u32>,
) -> SettingField<SharedString> {
    optional_uint_field(
        entity,
        FieldMeta {
            id,
            aria_label,
            placeholder: placeholder.to_owned().into(),
        },
        move |cfg| get(cfg).map(u64::from),
        move |cfg, value| set(cfg, value.and_then(|v| u32::try_from(v).ok())),
        default_value.map(u64::from),
        u64::from(u32::MAX),
    )
}

/// Build an optional positive `usize` text field where blank maps to `None`.
fn optional_usize_field(
    entity: &Entity<SettingsPane>,
    id: &'static str,
    aria_label: &'static str,
    placeholder: &str,
    get: impl Fn(&Config) -> Option<usize> + Clone + 'static,
    set: impl Fn(&mut Config, Option<usize>) + Clone + 'static,
    default_value: Option<usize>,
) -> SettingField<SharedString> {
    optional_uint_field(
        entity,
        FieldMeta {
            id,
            aria_label,
            placeholder: placeholder.to_owned().into(),
        },
        move |cfg| get(cfg).map(|v| v as u64),
        move |cfg, value| set(cfg, value.and_then(|v| usize::try_from(v).ok())),
        default_value.map(|v| v as u64),
        usize::MAX as u64,
    )
}

/// Shared implementation for optional positive integer fields (`u32` and `usize`).
fn optional_uint_field(
    entity: &Entity<SettingsPane>,
    meta: FieldMeta,
    get: impl Fn(&Config) -> Option<u64> + Clone + 'static,
    set: impl Fn(&mut Config, Option<u64>) + Clone + 'static,
    default_value: Option<u64>,
    max_value: u64,
) -> SettingField<SharedString> {
    let FieldMeta {
        id,
        aria_label,
        placeholder: placeholder_str,
    } = meta;
    let entity_render = entity.clone();
    let get_render = get.clone();
    let set_render = set.clone();

    let field = SettingField::render(move |options, window, cx| {
        let pane = entity_render.read(cx);
        let invalid_text = pane.invalid_numeric_inputs.get(id).cloned();
        let current = invalid_text
            .clone()
            .unwrap_or_else(|| get_render(&pane.draft).map_or(String::new(), |v| v.to_string()));
        let has_error = invalid_text.is_some();

        let state_entity =
            window.use_keyed_state(SharedString::from(format!("zqa-uint-{id}")), cx, {
                let entity = entity_render.clone();
                let set = set_render.clone();
                let current = current.clone();
                let placeholder_str = placeholder_str.clone();
                move |window, cx| {
                    let input = cx.new(|cx| {
                        InputState::new(window, cx)
                            .default_value(current.clone())
                            .placeholder(placeholder_str)
                    });
                    let subscription = cx.subscribe(&input, {
                        let entity = entity.clone();
                        let set = set.clone();
                        move |state: &mut KeyedInputState, input, event: &InputEvent, cx| {
                            if !matches!(event, InputEvent::Change) {
                                return;
                            }

                            let raw = input.read(cx).value().to_string();
                            state.last_synced_value.clone_from(&raw);

                            entity.update(cx, |pane, cx| {
                                let trimmed = raw.trim();

                                if trimmed.is_empty() {
                                    pane.invalid_numeric_inputs.remove(id);
                                    pane.update_draft(|cfg| set(cfg, None), cx);
                                } else if let Ok(parsed) = trimmed.parse::<u64>()
                                    && parsed > 0
                                    && parsed <= max_value
                                {
                                    pane.invalid_numeric_inputs.remove(id);
                                    pane.update_draft(|cfg| set(cfg, Some(parsed)), cx);
                                } else {
                                    pane.invalid_numeric_inputs.insert(id, raw);
                                    pane.status_note = None;
                                    cx.notify();
                                }
                            });
                        }
                    });

                    KeyedInputState {
                        input,
                        last_synced_value: current,
                        _subscription: subscription,
                    }
                }
            });

        state_entity.update(cx, |state, cx| {
            if state.last_synced_value != current {
                state.last_synced_value.clone_from(&current);
                if state.input.read(cx).value().as_ref() != current.as_str() {
                    state.input.update(cx, |input, cx| {
                        input.set_value(current.clone(), window, cx);
                    });
                }
            }
        });

        let input_entity = state_entity.read(cx).input.clone();
        let mut input = Input::new(&input_entity)
            .id(id)
            .aria_label(aria_label)
            .disabled(options.is_disabled())
            .with_size(options.size());

        if has_error {
            input = input.border_color(cx.theme().danger);
        }

        v_flex()
            .gap_1()
            .map(|this| {
                if options.layout().is_horizontal() {
                    this.w_32()
                } else {
                    this.w_full()
                }
            })
            .child(input)
            .when(has_error, |this| {
                this.child(
                    div()
                        .text_size(px(11.))
                        .text_color(cx.theme().danger)
                        .child("Enter a positive integer."),
                )
            })
    });

    let entity_dirty = entity.clone();
    let entity_reset = entity.clone();
    field.on_reset(
        move |cx| {
            let pane = entity_dirty.read(cx);
            pane.invalid_numeric_inputs.contains_key(id) || get(&pane.draft) != default_value
        },
        move |_, cx| {
            entity_reset.update(cx, |pane, cx| {
                pane.invalid_numeric_inputs.remove(id);
                pane.update_draft(|cfg| set(cfg, default_value), cx);
            });
        },
    )
}

/// Options for reasoning effort dropdowns, including an empty "Model default" choice.
fn reasoning_effort_options() -> Vec<(SharedString, SharedString)> {
    vec![
        ("".into(), "Model default".into()),
        ("none".into(), "None".into()),
        ("minimal".into(), "Minimal".into()),
        ("low".into(), "Low".into()),
        ("medium".into(), "Medium".into()),
        ("high".into(), "High".into()),
        ("xhigh".into(), "Extra high".into()),
        ("max".into(), "Max".into()),
    ]
}

fn parse_reasoning_effort(value: &str) -> Option<ReasoningEffort> {
    if value.is_empty() {
        return None;
    }

    ReasoningEffort::try_from(value.to_owned()).ok()
}

fn parse_model_provider(value: &str) -> Option<ModelProvider> {
    match value {
        "anthropic" => Some(ModelProvider::Anthropic),
        "openai" => Some(ModelProvider::OpenAI),
        "gemini" => Some(ModelProvider::Gemini),
        "ollama" => Some(ModelProvider::Ollama),
        "openrouter" => Some(ModelProvider::OpenRouter),
        _ => None,
    }
}

fn parse_embedding_provider(value: &str) -> Option<EmbeddingProvider> {
    match value {
        "voyageai" => Some(EmbeddingProvider::VoyageAI),
        "openai" => Some(EmbeddingProvider::OpenAI),
        "gemini" => Some(EmbeddingProvider::Gemini),
        "cohere" => Some(EmbeddingProvider::Cohere),
        "ollama" => Some(EmbeddingProvider::Ollama),
        _ => None,
    }
}

fn parse_reranker_provider(value: &str) -> Option<RerankerProvider> {
    match value {
        "voyageai" => Some(RerankerProvider::VoyageAI),
        "cohere" => Some(RerankerProvider::Cohere),
        _ => None,
    }
}

fn ensure_model_provider_section(config: &mut Config, provider: ModelProvider) {
    match provider {
        ModelProvider::Anthropic => {
            config
                .anthropic
                .get_or_insert_with(AnthropicConfig::default);
        }
        ModelProvider::OpenAI => {
            config.openai.get_or_insert_with(OpenAIConfig::default);
        }
        ModelProvider::Gemini => {
            config.gemini.get_or_insert_with(GeminiConfig::default);
        }
        ModelProvider::Ollama => {
            config.ollama.get_or_insert_with(OllamaConfig::default);
        }
        ModelProvider::OpenRouter => {
            config
                .openrouter
                .get_or_insert_with(OpenRouterConfig::default);
        }
        _ => {}
    }
}

fn ensure_embedding_provider_section(config: &mut Config, provider: EmbeddingProvider) {
    match provider {
        EmbeddingProvider::VoyageAI => {
            config.voyageai.get_or_insert_with(VoyageAIConfig::default);
        }
        EmbeddingProvider::OpenAI => {
            config.openai.get_or_insert_with(OpenAIConfig::default);
        }
        EmbeddingProvider::Gemini => {
            config.gemini.get_or_insert_with(GeminiConfig::default);
        }
        EmbeddingProvider::Cohere => {
            config.cohere.get_or_insert_with(CohereConfig::default);
        }
        EmbeddingProvider::Ollama => {
            config.ollama.get_or_insert_with(OllamaConfig::default);
        }
        _ => {}
    }
}

fn ensure_reranker_provider_section(config: &mut Config, provider: RerankerProvider) {
    match provider {
        RerankerProvider::VoyageAI => {
            config.voyageai.get_or_insert_with(VoyageAIConfig::default);
        }
        RerankerProvider::Cohere => {
            config.cohere.get_or_insert_with(CohereConfig::default);
        }
        _ => {}
    }
}

fn non_empty(value: String) -> Option<String> {
    if value.is_empty() { None } else { Some(value) }
}

fn trim_opt(slot: &mut Option<String>) {
    if let Some(value) = slot.as_deref() {
        let trimmed = value.trim();
        if trimmed.is_empty() {
            *slot = None;
        } else if trimmed.len() != value.len() {
            *slot = Some(trimmed.to_owned());
        }
    }
}

/// Trim surrounding whitespace from optional provider strings before writing `config.toml`.
fn trim_provider_strings(config: &mut Config) {
    if let Some(cfg) = &mut config.anthropic {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.model);
        trim_opt(&mut cfg.model_small);
    }

    if let Some(cfg) = &mut config.openai {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.model);
        trim_opt(&mut cfg.model_small);
        trim_opt(&mut cfg.embedding_model);
        trim_opt(&mut cfg.reasoning_effort);
    }

    if let Some(cfg) = &mut config.gemini {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.model);
        trim_opt(&mut cfg.model_small);
        trim_opt(&mut cfg.embedding_model);
    }

    if let Some(cfg) = &mut config.ollama {
        trim_opt(&mut cfg.base_url);
        trim_opt(&mut cfg.model);
        trim_opt(&mut cfg.model_small);
        trim_opt(&mut cfg.embedding_model);
    }

    if let Some(cfg) = &mut config.openrouter {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.model);
        trim_opt(&mut cfg.model_small);
        trim_opt(&mut cfg.reasoning_effort);
    }

    if let Some(cfg) = &mut config.voyageai {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.embedding_model);
        trim_opt(&mut cfg.reranker);
    }

    if let Some(cfg) = &mut config.cohere {
        trim_opt(&mut cfg.api_key);
        trim_opt(&mut cfg.embedding_model);
        trim_opt(&mut cfg.reranker);
    }
}

fn is_valid_currency(currency: &str) -> bool {
    let trimmed = currency.trim();
    trimmed.len() == 3 && trimmed.bytes().all(|b| b.is_ascii_alphabetic())
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "NumberField clamps to 1.0..=100.0 and we round before converting"
)]
fn round_positive_usize(value: f64) -> usize {
    (value.round().max(1.0)) as usize
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "NumberField clamps to 0.0..=20.0 and we round before converting"
)]
fn round_nonneg_usize(value: f64) -> usize {
    (value.round().max(0.0)) as usize
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "value is explicitly clamped to 1.0..=u32::MAX and rounded before converting"
)]
fn round_positive_u32(value: f64) -> u32 {
    (value.round().clamp(1.0, f64::from(u32::MAX))) as u32
}

/// Return the first environment variable in `vars` that is currently set to a non-empty value.
fn active_env_var<'a>(vars: &[&'a str]) -> Option<&'a str> {
    vars.iter()
        .copied()
        .find(|var| std::env::var(var).is_ok_and(|v| !v.is_empty()))
}

/// Append a short notice when one of `env_vars` overrides this setting in the current environment.
fn append_env_hint(description: &str, env_vars: &[&str]) -> String {
    match active_env_var(env_vars) {
        Some(var) => format!("{description} Currently overridden by {var} in your environment."),
        None => description.to_owned(),
    }
}

/// Read the raw bytes of `path`, returning `Ok(None)` when the file does not exist.
fn read_raw_bytes(path: &Path) -> Result<Option<Vec<u8>>, SharedString> {
    match std::fs::read(path) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!("Could not read {}: {error}", path.display()).into()),
    }
}

/// Parse a [`DiskSnapshot`] from raw file bytes (`None` means the file does not exist).
fn parse_disk_snapshot(bytes: Option<Vec<u8>>) -> Result<DiskSnapshot, SharedString> {
    let Some(bytes) = bytes else {
        return Ok(DiskSnapshot {
            bytes: None,
            config: Config::default(),
        });
    };

    let content = std::str::from_utf8(&bytes)
        .map_err(|error| SharedString::from(format!("config.toml is not valid UTF-8: {error}")))?;
    let config = Config::from_toml_str(content)
        .map_err(|error| SharedString::from(format!("Could not parse config.toml: {error}")))?;

    Ok(DiskSnapshot {
        bytes: Some(bytes),
        config,
    })
}

/// Read and parse `config.toml` from `path` in one step.
fn read_disk_snapshot(path: &Path) -> Result<DiskSnapshot, SharedString> {
    let bytes = read_raw_bytes(path)?;
    parse_disk_snapshot(bytes)
}

#[cfg(test)]
mod tests {
    use zqa_macros::test_eq;
    use zqa_rag::capabilities::{EmbeddingProvider, ModelProvider, RerankerProvider};
    use zqa_rag::llm::base::ReasoningEffort;

    use super::{
        is_valid_currency, parse_embedding_provider, parse_model_provider, parse_reasoning_effort,
        parse_reranker_provider, reasoning_effort_options,
    };

    #[test]
    fn provider_parsers_cover_all_production_variants() {
        for provider in [
            ModelProvider::Anthropic,
            ModelProvider::OpenAI,
            ModelProvider::Gemini,
            ModelProvider::Ollama,
            ModelProvider::OpenRouter,
        ] {
            test_eq!(parse_model_provider(provider.as_str()), Some(provider));
        }

        for provider in [
            EmbeddingProvider::VoyageAI,
            EmbeddingProvider::OpenAI,
            EmbeddingProvider::Gemini,
            EmbeddingProvider::Cohere,
            EmbeddingProvider::Ollama,
        ] {
            test_eq!(parse_embedding_provider(provider.as_str()), Some(provider));
        }

        for provider in [RerankerProvider::VoyageAI, RerankerProvider::Cohere] {
            test_eq!(parse_reranker_provider(provider.as_str()), Some(provider));
        }
        test_eq!(parse_reranker_provider(""), None);
    }

    #[test]
    fn reasoning_effort_options_cover_all_variants() {
        let options = reasoning_effort_options();
        test_eq!(parse_reasoning_effort(""), None);

        for effort in [
            ReasoningEffort::None,
            ReasoningEffort::Minimal,
            ReasoningEffort::Low,
            ReasoningEffort::Medium,
            ReasoningEffort::High,
            ReasoningEffort::Xhigh,
            ReasoningEffort::Max,
        ] {
            let wire = effort.to_string();
            assert!(
                options.iter().any(|(value, _)| value.as_ref() == wire),
                "missing dropdown option for {wire}"
            );
            test_eq!(parse_reasoning_effort(&wire), Some(effort));
        }
    }

    #[test]
    fn currency_validation_requires_three_ascii_letters() {
        assert!(is_valid_currency("USD"));
        assert!(is_valid_currency("eur"));
        assert!(is_valid_currency(" GBP "));
        assert!(!is_valid_currency(""));
        assert!(!is_valid_currency("US"));
        assert!(!is_valid_currency("USDD"));
        assert!(!is_valid_currency("U$D"));
    }
}
