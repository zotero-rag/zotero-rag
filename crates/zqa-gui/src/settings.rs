//! Settings pane synchronized bidirectionally with `~/.config/zqa/config.toml`.
//!
//! Edits in the UI stage into an in-memory draft of the file-backed [`Config`] (without
//! environment variable overrides, so `.env` secrets are never written back to `config.toml`).
//! Saving writes the file atomically and sends [`EngineCommand::ReloadConfig`] so the live
//! engine picks up the changes immediately.
//!
//! In the other direction, a periodic background poll and explicit reloads compare the raw bytes
//! of `config.toml` against the last snapshot this pane read or wrote. External edits apply
//! automatically when the draft is clean; when the draft has unsaved changes, a conflict banner
//! and a save-time confirmation prompt let the user reload from disk or overwrite it.

use std::cell::Cell;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::time::Duration;

use gpui_kit::component::alert::Alert;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::group_box::GroupBoxVariant;
use gpui_kit::component::input::{Input, InputEvent, InputState};
use gpui_kit::component::setting::{
    NumberFieldOptions, SelectIndex, SettingField, SettingGroup, SettingItem, SettingPage, Settings,
};
use gpui_kit::component::{
    ActiveTheme as _, AxisExt as _, Disableable as _, Icon, IconName, Sizable as _, h_flex, v_flex,
};
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, Bounds, Context, Element, ElementId, Entity, GlobalElementId,
    InspectorElementId, LayoutId, Pixels, PromptButton, PromptLevel, Render, SharedString,
    Subscription, TestSupportExt as _, Window, div, px,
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
use zqa_rag::providers::ProviderId;

use crate::bridge::EngineCommand;

/// How often the settings pane checks `config.toml` for external edits.
pub(crate) const SYNC_POLL_INTERVAL: Duration = Duration::from_secs(1);

/// Rem size for the settings subtree. gpui-kit sizes setting labels at `0.875rem`, so this puts
/// them at the 13px the rest of the app uses for body text.
const SETTINGS_REM_SIZE: Pixels = px(15.);

/// Description for groups holding settings that decide the vectors stored for the library.
const EMBEDDING_GROUP_NOTE: &str = "You'll be asked to confirm before saving changes that may \
     require re-embedding your library.";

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

/// Identifying metadata and layout options for a custom settings input field.
struct FieldMeta {
    id: &'static str,
    aria_label: SharedString,
    placeholder: SharedString,
    masked: bool,
    compact: bool,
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
    /// Monotonic counter bumped whenever the pane saves, reloads, or syncs disk state synchronously,
    /// so an older in-flight background poll read is dropped instead of reverting a newer save.
    disk_generation: u64,
    /// Raw text for optional numeric inputs that currently fail parsing, keyed by field ID.
    invalid_numeric_inputs: HashMap<&'static str, String>,
    /// External disk change detected while the user had unsaved edits.
    external_conflict: Option<DiskSnapshot>,
    /// Disk snapshot the user chose to overwrite via "Keep my edits", so the same disk state does
    /// not re-trigger the conflict banner or confirmation prompt while remaining available for
    /// startup engine reconciliation.
    acknowledged_conflict: Option<DiskSnapshot>,
    /// Error reading, parsing, or writing `config.toml`.
    disk_error: Option<SharedString>,
    /// Error reported by the engine when applying the updated config.
    engine_error: Option<SharedString>,
    /// Short feedback label shown in the footer after a save or reload.
    status_note: Option<SharedString>,
    /// Prevents stacking multiple save/reload confirmation prompts.
    confirmation_open: bool,
    /// Index of the settings page last shown. gpui-kit drops its own selection state when the pane
    /// is hidden, so this restores the page when the pane opens again.
    active_page: Rc<Cell<usize>>,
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

                    let Ok(generation) = this.read_with(cx, |pane, _| pane.disk_generation) else {
                        break;
                    };
                    let poll_path = path.clone();
                    let read_result = cx
                        .background_executor()
                        .spawn(async move { read_raw_bytes(&poll_path) })
                        .await;

                    let alive = this.update(cx, |pane, cx| {
                        pane.apply_polled_bytes(read_result, Some(generation), cx);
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
            disk_generation: 0,
            invalid_numeric_inputs: HashMap::new(),
            external_conflict: None,
            acknowledged_conflict: None,
            disk_error,
            engine_error: None,
            status_note: None,
            confirmation_open: false,
            active_page: Rc::new(Cell::new(0)),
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

    #[cfg(test)]
    pub(crate) fn active_page(&self) -> usize {
        self.active_page.get()
    }

    #[cfg(test)]
    pub(crate) fn disk_generation_for_test(&self) -> u64 {
        self.disk_generation
    }

    #[cfg(test)]
    pub(crate) fn apply_polled_bytes_for_test(
        &mut self,
        bytes: Option<Vec<u8>>,
        expected_generation: u64,
        cx: &mut Context<Self>,
    ) {
        self.apply_polled_bytes(Ok(bytes), Some(expected_generation), cx);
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
    ///
    /// # Returns
    ///
    /// `true` when a new disk snapshot was adopted and pushed to the engine.
    pub(crate) fn sync_from_disk(&mut self, cx: &mut Context<Self>) -> bool {
        let Some(path) = self.config_path.as_ref() else {
            return false;
        };

        self.disk_generation = self.disk_generation.wrapping_add(1);
        let raw_bytes = read_raw_bytes(path);
        self.apply_polled_bytes(raw_bytes, None, cx)
    }

    /// Reconcile the newly started engine with `config.toml` without clobbering any dirty draft.
    ///
    /// If the engine loaded an older snapshot before `SettingsPane::new` read `config.toml`,
    /// `sync_from_disk` alone sees unchanged pane bytes and sends nothing. Pushing the latest
    /// valid on-disk config ensures the engine matches what is on disk (including an active or
    /// acknowledged conflict snapshot when the user already has unsaved edits).
    pub(crate) fn reconcile_after_engine_start(&mut self, cx: &mut Context<Self>) {
        if self.config_path.is_none() {
            return;
        }

        let reloaded_engine = self.sync_from_disk(cx);

        if !reloaded_engine && self.disk_error.is_none() {
            let disk_config = self
                .external_conflict
                .as_ref()
                .or(self.acknowledged_conflict.as_ref())
                .map_or(&self.saved_config, |snapshot| &snapshot.config)
                .clone();
            self.notify_engine_reload(disk_config);
            cx.notify();
        }
    }

    /// Reconcile bytes read from `config.toml` against the pane's last known disk snapshot.
    ///
    /// Returns `true` when a new snapshot was adopted and pushed to the engine.
    fn apply_polled_bytes(
        &mut self,
        read_result: Result<Option<Vec<u8>>, SharedString>,
        expected_generation: Option<u64>,
        cx: &mut Context<Self>,
    ) -> bool {
        if expected_generation.is_some_and(|generation| generation != self.disk_generation) {
            return false;
        }

        let raw_bytes = match read_result {
            Ok(bytes) => bytes,
            Err(error) => {
                if self.disk_error.as_ref() != Some(&error) {
                    self.disk_error = Some(error);
                    cx.notify();
                }

                return false;
            }
        };

        if raw_bytes == self.last_disk_bytes {
            let had_state = self.disk_error.is_some()
                || self.external_conflict.is_some()
                || self.acknowledged_conflict.is_some();

            if had_state {
                self.disk_error = None;
                self.external_conflict = None;
                self.acknowledged_conflict = None;
                cx.notify();
            }

            return false;
        }

        let snapshot = match parse_disk_snapshot(raw_bytes) {
            Ok(snapshot) => snapshot,
            Err(error) => {
                if self.disk_error.as_ref() != Some(&error) {
                    self.disk_error = Some(error);
                    cx.notify();
                }

                return false;
            }
        };

        let cleared_error = self.disk_error.take().is_some();

        // Advance the fingerprint silently for comment-only or whitespace edits.
        if snapshot.config == self.saved_config {
            self.last_disk_bytes = snapshot.bytes;
            self.disk_generation = self.disk_generation.wrapping_add(1);
            self.external_conflict = None;
            self.acknowledged_conflict = None;

            if cleared_error {
                cx.notify();
            }

            return false;
        }

        if !self.is_dirty() {
            self.apply_disk_snapshot(snapshot, Some("Reloaded from config.toml"), cx);
            return true;
        }

        if self
            .acknowledged_conflict
            .as_ref()
            .is_some_and(|acknowledged| acknowledged.bytes == snapshot.bytes)
        {
            if cleared_error {
                cx.notify();
            }

            return false;
        }

        let changed_conflict = self.external_conflict.as_ref() != Some(&snapshot);
        self.external_conflict = Some(snapshot);
        self.acknowledged_conflict = None;

        if changed_conflict || cleared_error {
            cx.notify();
        }

        false
    }

    /// Validate and save the current draft to `config.toml`.
    ///
    /// A draft that changes the embedding provider, model, or dimensions asks for confirmation
    /// first, since the vectors already stored for the library no longer match. Saving then goes
    /// through [`Self::save_after_embedding_check`], which may prompt again if the file changed on
    /// disk.
    pub(crate) fn request_save(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if !self.is_dirty() || self.has_validation_errors() || self.confirmation_open {
            return;
        }

        if embedding_identity(&self.draft) == embedding_identity(&self.saved_config) {
            self.save_after_embedding_check(window, cx);
            return;
        }

        self.confirmation_open = true;
        let answer = window.prompt(
            PromptLevel::Warning,
            "Change embedding settings?",
            Some(
                "Your library is stored as vectors from the current embedding model. After this \
                 change, searches fail or return poor matches until the library is re-embedded, \
                 which means clearing the vector database and running /process again.",
            ),
            &[
                PromptButton::cancel("Cancel"),
                PromptButton::new("Save anyway"),
            ],
            cx,
        );
        cx.spawn_in(window, async move |this, cx| {
            let answer = answer.await;
            let _ = this.update_in(cx, |pane, window, cx| {
                pane.confirmation_open = false;

                if answer == Ok(1) {
                    pane.save_after_embedding_check(window, cx);
                }

                cx.notify();
            });
        })
        .detach();
    }

    /// Save the current draft to `config.toml`, prompting if the file changed externally since it
    /// was loaded. Callers have already validated the draft and confirmed any embedding change.
    fn save_after_embedding_check(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let Some(path) = self.config_path.clone() else {
            self.disk_error = Some("Could not determine the config.toml path.".into());
            cx.notify();
            return;
        };

        let disk_bytes = match read_raw_bytes(&path) {
            Ok(bytes) => bytes,
            Err(error) => {
                self.disk_error = Some(error);
                cx.notify();
                return;
            }
        };

        let disk_changed = disk_bytes != self.last_disk_bytes
            && !self
                .acknowledged_conflict
                .as_ref()
                .is_some_and(|acknowledged| acknowledged.bytes == disk_bytes);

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
                        _ => {
                            pane.sync_from_disk(cx);
                        }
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
        self.status_note = None;

        if let Some(conflict) = self
            .external_conflict
            .take()
            .or_else(|| self.acknowledged_conflict.take())
        {
            self.apply_disk_snapshot(conflict, Some("Reloaded from config.toml"), cx);
            return;
        }

        cx.notify();
    }

    /// Keep local unsaved edits and suppress the conflict banner for the current disk snapshot.
    fn keep_local_edits(&mut self, cx: &mut Context<Self>) {
        if let Some(conflict) = self.external_conflict.take() {
            self.acknowledged_conflict = Some(conflict);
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
        self.disk_generation = self.disk_generation.wrapping_add(1);
        self.invalid_numeric_inputs.clear();
        self.external_conflict = None;
        self.acknowledged_conflict = None;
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
        self.disk_generation = self.disk_generation.wrapping_add(1);
        self.external_conflict = None;
        self.acknowledged_conflict = None;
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

    /// Build all settings pages covering every configurable option in `config.toml`.
    fn build_pages(&self, cx: &Context<Self>) -> Vec<SettingPage> {
        let entity = cx.entity();

        [
            Self::general_page(&entity),
            Self::anthropic_page(&entity),
            Self::openai_page(&entity),
            Self::gemini_page(&entity),
            Self::ollama_page(&entity),
            Self::openrouter_page(&entity),
            Self::voyageai_page(&entity),
            Self::cohere_page(&entity),
        ]
        .into_iter()
        .enumerate()
        .map(|(page_ix, page)| page.build(page_ix, &self.active_page))
        .collect()
    }

    fn general_page(entity: &Entity<Self>) -> PageBuilder {
        let active_providers = SettingGroup::new()
            .title("Active providers")
            .description("Select which provider handles each stage of the pipeline.");
        let active_provider_items = vec![
            SettingItem::new(
                    "Generation provider",
                    dropdown_field(
                        entity,
                        &[
                            ("anthropic", "Anthropic"),
                            ("openai", "OpenAI"),
                            ("gemini", "Gemini"),
                            ("ollama", "Ollama"),
                            ("openrouter", "OpenRouter"),
                        ],
                        "anthropic",
                        |cfg| cfg.model_provider.as_str().into(),
                        |cfg, value| {
                            if let Some(provider) = parse_model_provider(value) {
                                cfg.model_provider = provider;
                                ensure_provider_section(cfg, ProviderId::from(&provider));
                            }
                        },
                    ),
                )
                .description("LLM provider used to answer questions.")
                .keywords(["model_provider", "llm", "generation"]),
                SettingItem::new(
                    "Reranker provider",
                    dropdown_field(
                        entity,
                        &[("", "Disabled"), ("voyageai", "Voyage AI"), ("cohere", "Cohere")],
                        "voyageai",
                        |cfg| {
                            cfg.reranker_provider
                                .map_or("", |provider| provider.as_str())
                                .into()
                        },
                        |cfg, value| {
                            cfg.reranker_provider = parse_reranker_provider(value);
                            if let Some(provider) = cfg.reranker_provider {
                                ensure_provider_section(cfg, ProviderId::from(&provider));
                            }
                        },
                    ),
                )
                .description(
                    "Cross-encoder provider used to rerank search hits. Choose Disabled to skip reranking.",
                )
                .keywords(["reranker_provider", "rerank"]),
            ];

        let requests_and_costs = SettingGroup::new().title("Requests & costs");
        let requests_and_costs_items = vec![
            SettingItem::new(
                "Max concurrent requests",
                number_field(
                    entity,
                    NumberFieldOptions {
                        min: 1.0,
                        max: 100.0,
                        step: 1.0,
                    },
                    DEFAULT_MAX_CONCURRENT_REQUESTS as f64,
                    |cfg| cfg.max_concurrent_requests as f64,
                    |cfg, value| cfg.max_concurrent_requests = round_positive_usize(value),
                ),
            )
            .description(append_env_hint(
                "Maximum concurrent embedding requests.",
                &["MAX_CONCURRENT_REQUESTS"],
            ))
            .keywords(["max_concurrent_requests", "concurrency", "rate limit"]),
            SettingItem::new(
                "Max retries",
                number_field(
                    entity,
                    NumberFieldOptions {
                        min: 0.0,
                        max: 20.0,
                        step: 1.0,
                    },
                    DEFAULT_MAX_RETRIES as f64,
                    |cfg| cfg.max_retries as f64,
                    |cfg, value| cfg.max_retries = round_nonneg_usize(value),
                ),
            )
            .description("Maximum retries with backoff for failed API requests.")
            .keywords(["max_retries", "retry", "network"]),
            SettingItem::new(
                "Tool iteration limit",
                number_field(
                    entity,
                    NumberFieldOptions {
                        min: 1.0,
                        max: 100.0,
                        step: 1.0,
                    },
                    DEFAULT_MAX_TOOL_ITERATIONS as f64,
                    |cfg| cfg.tool_iteration_limit as f64,
                    |cfg, value| cfg.tool_iteration_limit = round_positive_usize(value),
                ),
            )
            .description("Maximum tool-call round trips per user message.")
            .keywords(["tool_iteration_limit", "tools", "iterations"]),
            SettingItem::new("Currency", {
                let entity_dirty = entity.clone();
                let entity_reset = entity.clone();

                text_field(
                    entity,
                    FieldMeta {
                        id: "settings-currency",
                        aria_label: "Currency".into(),
                        placeholder: "USD".into(),
                        masked: false,
                        compact: false,
                    },
                    |cfg| cfg.currency.clone(),
                    |cfg, value| cfg.currency = value,
                    Some(|cfg| {
                        (!is_valid_currency(&cfg.currency))
                            .then(|| "Use a 3-letter ISO 4217 code (e.g. USD, EUR).".into())
                    }),
                )
                .on_reset(
                    move |cx| entity_dirty.read(cx).draft.currency != "USD",
                    move |_, cx| {
                        entity_reset.update(cx, |pane, cx| {
                            pane.update_draft(|cfg| cfg.currency = String::from("USD"), cx);
                        });
                    },
                )
            })
            .description(
                "ISO 4217 code used to display cost estimates in the CLI (falls back to USD if unsupported).",
            )
            .keywords(["currency", "cost", "usd", "eur"]),
        ];

        let advanced = SettingGroup::new()
            .title("Advanced")
            .description(EMBEDDING_GROUP_NOTE);
        let advanced_items = vec![
            SettingItem::new(
                "Embedding provider",
                dropdown_field(
                    entity,
                    &[
                        ("voyageai", "Voyage AI"),
                        ("openai", "OpenAI"),
                        ("gemini", "Gemini"),
                        ("cohere", "Cohere"),
                        ("ollama", "Ollama"),
                    ],
                    "voyageai",
                    |cfg| cfg.embedding_provider.as_str().into(),
                    |cfg, value| {
                        if let Some(provider) = parse_embedding_provider(value) {
                            cfg.embedding_provider = provider;
                            ensure_provider_section(cfg, ProviderId::from(&provider));
                        }
                    },
                ),
            )
            .description("Provider used to embed library papers and queries.")
            .keywords(["embedding_provider", "vectors", "embeddings"]),
        ];

        PageBuilder::new(
            "General",
            IconName::Settings2,
            "Active pipeline providers, concurrency limits, and cost display.",
        )
        .group(active_providers, active_provider_items)
        .group(requests_and_costs, requests_and_costs_items)
        .group(advanced, advanced_items)
    }

    fn anthropic_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "Anthropic",
            "anthropic",
            |c| c.anthropic.as_ref(),
            |c| &mut c.anthropic,
        );

        let models = SettingGroup::new().title("Models & authentication");
        let models_items = vec![
            f.api_key(
                "settings-anthropic-api-key",
                &["ANTHROPIC_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.model(
                "settings-anthropic-model",
                &["ANTHROPIC_MODEL"],
                DEFAULT_ANTHROPIC_MODEL,
                |c| &c.model,
                |c| &mut c.model,
            ),
            f.model_small(
                "settings-anthropic-model-small",
                &["ANTHROPIC_MODEL_SMALL"],
                DEFAULT_ANTHROPIC_MODEL_SMALL,
                |c| &c.model_small,
                |c| &mut c.model_small,
            ),
            f.max_tokens_u32(
                DEFAULT_ANTHROPIC_MAX_TOKENS,
                |c| c.max_tokens,
                |c| &mut c.max_tokens,
            ),
        ];

        let reasoning = SettingGroup::new().title("Reasoning");
        let reasoning_items = vec![
            f.reasoning_effort(
                "Adaptive thinking effort for Claude Opus 4.6+ and Claude 5 models.",
                |c| &c.reasoning_effort,
                |c| &mut c.reasoning_effort,
            ),
            f.reasoning_budget(
                "settings-anthropic-reasoning-budget",
                "Token budget for manual extended thinking (Opus 4.5 and earlier). Leave blank to disable.",
                |c| c.reasoning_budget,
                |c| &mut c.reasoning_budget,
            ),
        ];

        PageBuilder::new(
            "Anthropic",
            Icon::default().data(include_bytes!("../assets/providers/anthropic.svg")),
            "Claude generation models, API key, and thinking settings ([anthropic]).",
        )
        .group(models, models_items)
        .group(reasoning, reasoning_items)
    }

    fn openai_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "OpenAI",
            "openai",
            |c| c.openai.as_ref(),
            |c| &mut c.openai,
        );

        let generation = SettingGroup::new().title("Generation & authentication");
        let generation_items = vec![
            f.api_key(
                "settings-openai-api-key",
                &["OPENAI_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.model(
                "settings-openai-model",
                &["OPENAI_MODEL"],
                DEFAULT_OPENAI_MODEL,
                |c| &c.model,
                |c| &mut c.model,
            ),
            f.model_small(
                "settings-openai-model-small",
                &["OPENAI_MODEL_SMALL"],
                DEFAULT_OPENAI_MODEL_SMALL,
                |c| &c.model_small,
                |c| &mut c.model_small,
            ),
            f.max_tokens_u32(
                DEFAULT_OPENAI_MAX_TOKENS,
                |c| c.max_tokens,
                |c| &mut c.max_tokens,
            ),
        ];

        let embeddings = SettingGroup::new()
            .title("Embeddings")
            .description(EMBEDDING_GROUP_NOTE);
        let embeddings_items = vec![
            f.embedding_model(
                "settings-openai-embedding-model",
                &["OPENAI_EMBEDDING_MODEL"],
                DEFAULT_OPENAI_EMBEDDING_MODEL,
                |c| &c.embedding_model,
                |c| &mut c.embedding_model,
            ),
            f.embedding_dims(
                "settings-openai-embedding-dims",
                &["OPENAI_EMBEDDING_DIMS"],
                DEFAULT_OPENAI_EMBEDDING_DIM as usize,
                |c| c.embedding_dims,
                |c| &mut c.embedding_dims,
            ),
        ];

        let reasoning = SettingGroup::new().title("Reasoning");
        let reasoning_items = vec![f.reasoning_effort(
            "Reasoning effort sent to OpenAI reasoning models.",
            |c| &c.reasoning_effort,
            |c| &mut c.reasoning_effort,
        )];

        PageBuilder::new(
            "OpenAI",
            Icon::default().data(include_bytes!("../assets/providers/openai.svg")),
            "OpenAI generation, embeddings, and reasoning settings ([openai]).",
        )
        .group(generation, generation_items)
        .group(embeddings, embeddings_items)
        .group(reasoning, reasoning_items)
    }

    fn gemini_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "Gemini",
            "gemini",
            |c| c.gemini.as_ref(),
            |c| &mut c.gemini,
        );

        let generation = SettingGroup::new().title("Generation & authentication");
        let generation_items = vec![
            f.api_key(
                "settings-gemini-api-key",
                &["GEMINI_API_KEY", "GOOGLE_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.model(
                "settings-gemini-model",
                &["GEMINI_MODEL"],
                DEFAULT_GEMINI_MODEL,
                |c| &c.model,
                |c| &mut c.model,
            ),
            f.model_small(
                "settings-gemini-model-small",
                &["GEMINI_MODEL_SMALL"],
                DEFAULT_GEMINI_MODEL_SMALL,
                |c| &c.model_small,
                |c| &mut c.model_small,
            ),
        ];

        let embeddings = SettingGroup::new()
            .title("Embeddings")
            .description(EMBEDDING_GROUP_NOTE);
        let embeddings_items = vec![
            f.embedding_model(
                "settings-gemini-embedding-model",
                &["GEMINI_EMBEDDING_MODEL"],
                DEFAULT_GEMINI_EMBEDDING_MODEL,
                |c| &c.embedding_model,
                |c| &mut c.embedding_model,
            ),
            f.embedding_dims(
                "settings-gemini-embedding-dims",
                &[],
                DEFAULT_GEMINI_EMBEDDING_DIM as usize,
                |c| c.embedding_dims,
                |c| &mut c.embedding_dims,
            ),
        ];

        let reasoning = SettingGroup::new().title("Reasoning");
        let reasoning_items = vec![f.reasoning_effort(
            "Mapped to a Gemini thinking level.",
            |c| &c.reasoning_effort,
            |c| &mut c.reasoning_effort,
        )];

        PageBuilder::new(
            "Gemini",
            Icon::default().data(include_bytes!("../assets/providers/gemini.svg")),
            "Google Gemini generation, embeddings, and thinking settings ([gemini]).",
        )
        .group(generation, generation_items)
        .group(embeddings, embeddings_items)
        .group(reasoning, reasoning_items)
    }

    fn ollama_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "Ollama",
            "ollama",
            |c| c.ollama.as_ref(),
            |c| &mut c.ollama,
        );

        let server_and_generation = SettingGroup::new().title("Server & generation");
        let server_and_generation_items = vec![
            f.opt_text(
                TextFieldSpec {
                    id: "settings-ollama-base-url",
                    title: "Base URL",
                    description: "Local Ollama or Anthropic-compatible server URL.",
                    env_vars: &["OLLAMA_BASE_URL"],
                    default: DEFAULT_OLLAMA_BASE_URL,
                    keywords: &["base_url", "url", "lm studio", "local"],
                },
                |c| &c.base_url,
                |c| &mut c.base_url,
            ),
            f.model(
                "settings-ollama-model",
                &["OLLAMA_MODEL"],
                DEFAULT_OLLAMA_MODEL,
                |c| &c.model,
                |c| &mut c.model,
            ),
            f.model_small(
                "settings-ollama-model-small",
                &["OLLAMA_MODEL_SMALL"],
                DEFAULT_OLLAMA_MODEL_SMALL,
                |c| &c.model_small,
                |c| &mut c.model_small,
            ),
            f.max_tokens_opt(
                "settings-ollama-max-tokens",
                DEFAULT_OLLAMA_MAX_TOKENS,
                Some(DEFAULT_OLLAMA_MAX_TOKENS),
                |c| c.max_tokens,
                |c| &mut c.max_tokens,
            ),
        ];

        let embeddings = SettingGroup::new()
            .title("Embeddings")
            .description(EMBEDDING_GROUP_NOTE);
        let embeddings_items = vec![
            f.embedding_model(
                "settings-ollama-embedding-model",
                &["OLLAMA_EMBEDDING_MODEL"],
                DEFAULT_OLLAMA_EMBEDDING_MODEL,
                |c| &c.embedding_model,
                |c| &mut c.embedding_model,
            ),
            f.embedding_dims(
                "settings-ollama-embedding-dims",
                &["OLLAMA_EMBEDDING_DIMS"],
                DEFAULT_OLLAMA_EMBEDDING_DIM,
                |c| c.embedding_dims,
                |c| &mut c.embedding_dims,
            ),
        ];

        let reasoning = SettingGroup::new().title("Reasoning");
        let reasoning_items = vec![f.reasoning_budget(
            "settings-ollama-reasoning-budget",
            "Token budget for extended thinking. Leave blank to disable.",
            |c| c.reasoning_budget,
            |c| &mut c.reasoning_budget,
        )];

        PageBuilder::new(
            "Ollama",
            Icon::default().data(include_bytes!("../assets/providers/ollama.svg")),
            "Local Ollama and LM Studio server settings ([ollama]).",
        )
        .group(server_and_generation, server_and_generation_items)
        .group(embeddings, embeddings_items)
        .group(reasoning, reasoning_items)
    }

    fn openrouter_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "OpenRouter",
            "openrouter",
            |c| c.openrouter.as_ref(),
            |c| &mut c.openrouter,
        );

        let models = SettingGroup::new().title("Models & authentication");
        let models_items = vec![
            f.api_key(
                "settings-openrouter-api-key",
                &["OPENROUTER_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.model(
                "settings-openrouter-model",
                &["OPENROUTER_MODEL"],
                DEFAULT_OPENROUTER_MODEL,
                |c| &c.model,
                |c| &mut c.model,
            ),
            f.model_small(
                "settings-openrouter-model-small",
                &["OPENROUTER_MODEL_SMALL"],
                DEFAULT_OPENROUTER_MODEL_SMALL,
                |c| &c.model_small,
                |c| &mut c.model_small,
            ),
            f.max_tokens_opt(
                "settings-openrouter-max-tokens",
                DEFAULT_OPENROUTER_MAX_TOKENS,
                None,
                |c| c.max_tokens,
                |c| &mut c.max_tokens,
            ),
        ];

        let reasoning = SettingGroup::new().title("Reasoning");
        let reasoning_items = vec![
            f.reasoning_effort(
                "Reasoning effort passed to OpenRouter.",
                |c| &c.reasoning_effort,
                |c| &mut c.reasoning_effort,
            ),
            f.reasoning_budget(
                "settings-openrouter-reasoning-budget",
                "Token budget for extended thinking. Leave blank to disable.",
                |c| c.reasoning_budget,
                |c| &mut c.reasoning_budget,
            ),
        ];

        PageBuilder::new(
            "OpenRouter",
            Icon::default().data(include_bytes!("../assets/providers/openrouter.svg")),
            "OpenRouter routed models and reasoning settings ([openrouter]).",
        )
        .group(models, models_items)
        .group(reasoning, reasoning_items)
    }

    fn voyageai_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "Voyage AI",
            "voyageai",
            |c| c.voyageai.as_ref(),
            |c| &mut c.voyageai,
        );

        let group = SettingGroup::new()
            .title("Embeddings & reranking")
            .description(EMBEDDING_GROUP_NOTE);
        let group_items = vec![
            f.api_key(
                "settings-voyageai-api-key",
                &["VOYAGE_AI_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.embedding_model(
                "settings-voyageai-embedding-model",
                &["VOYAGE_AI_MODEL"],
                DEFAULT_VOYAGE_EMBEDDING_MODEL,
                |c| &c.embedding_model,
                |c| &mut c.embedding_model,
            ),
            f.embedding_dims(
                "settings-voyageai-embedding-dims",
                &[],
                DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                |c| c.embedding_dims,
                |c| &mut c.embedding_dims,
            ),
            f.reranker(
                "settings-voyageai-reranker",
                &["VOYAGE_AI_RERANKER"],
                DEFAULT_VOYAGE_RERANK_MODEL,
                |c| &c.reranker,
                |c| &mut c.reranker,
            ),
        ];

        PageBuilder::new(
            "Voyage AI",
            Icon::default().data(include_bytes!("../assets/providers/voyage.svg")),
            "Voyage AI embedding and reranking settings ([voyageai]).",
        )
        .group(group, group_items)
    }

    fn cohere_page(entity: &Entity<Self>) -> PageBuilder {
        let f = ProviderFields::new(
            entity,
            "Cohere",
            "cohere",
            |c| c.cohere.as_ref(),
            |c| &mut c.cohere,
        );

        let group = SettingGroup::new()
            .title("Embeddings & reranking")
            .description(EMBEDDING_GROUP_NOTE);
        let group_items = vec![
            f.api_key(
                "settings-cohere-api-key",
                &["COHERE_API_KEY"],
                |c| &c.api_key,
                |c| &mut c.api_key,
            ),
            f.embedding_model(
                "settings-cohere-embedding-model",
                &["COHERE_MODEL"],
                DEFAULT_COHERE_EMBEDDING_MODEL,
                |c| &c.embedding_model,
                |c| &mut c.embedding_model,
            ),
            f.embedding_dims(
                "settings-cohere-embedding-dims",
                &[],
                DEFAULT_COHERE_EMBEDDING_DIM as usize,
                |c| c.embedding_dims,
                |c| &mut c.embedding_dims,
            ),
            f.reranker(
                "settings-cohere-reranker",
                &["COHERE_RERANKER"],
                DEFAULT_COHERE_RERANK_MODEL,
                |c| &c.reranker,
                |c| &mut c.reranker,
            ),
        ];

        PageBuilder::new(
            "Cohere",
            Icon::default().data(include_bytes!("../assets/providers/cohere.svg")),
            "Cohere embedding and reranking settings ([cohere]).",
        )
        .group(group, group_items)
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

    /// Render the bottom bar with the save status and Reload / Discard / Save actions.
    ///
    /// The status is empty while the draft matches disk with nothing new to report, so the bar
    /// shows text only for unsaved edits, invalid fields, or the result of the last save or reload.
    fn render_footer(&self, cx: &mut Context<Self>) -> impl IntoElement {
        let dirty = self.is_dirty();
        let has_errors = self.has_validation_errors();
        let can_save = dirty && !has_errors && self.config_path.is_some();

        let status = if has_errors {
            Some((cx.theme().danger, "Fix invalid fields before saving".into()))
        } else if dirty {
            Some((cx.theme().warning, "Unsaved changes".into()))
        } else {
            self.status_note
                .clone()
                .map(|note: SharedString| (cx.theme().success, note))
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
                div()
                    .id("settings-status")
                    .flex_1()
                    .min_w_0()
                    .text_size(px(12.))
                    .truncate()
                    .when_some(status, |this, (color, text)| {
                        this.text_color(color).child(text)
                    }),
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
                div().flex_1().min_h_0().w_full().child(RemScope::new(
                    SETTINGS_REM_SIZE,
                    Settings::new("zqa-settings")
                        .with_group_variant(GroupBoxVariant::Outline)
                        .sidebar_width(px(220.))
                        .sidebar_size_range(px(160.)..px(260.))
                        .default_selected_index(SelectIndex {
                            page_ix: self.active_page.get(),
                            group_ix: None,
                        })
                        .pages(pages),
                )),
            )
            .child(self.render_footer(cx))
    }
}

/// A settings page assembled before it is handed to gpui-kit.
///
/// gpui-kit's own "Reset all" control is a small ghost icon. This builder turns it off and renders
/// a red "Reset to defaults" button in the page header instead, which resets the same fields. It
/// also records which page is on screen, since gpui-kit exposes no getter for its selection.
struct PageBuilder {
    title: &'static str,
    /// Sidebar icon. Provider pages use the monochrome logos in `assets/providers/`, which draw
    /// with `currentColor` so they follow the sidebar text color in both themes.
    icon: Icon,
    description: &'static str,
    groups: Vec<(SettingGroup, Vec<SettingItem>)>,
}

impl PageBuilder {
    fn new(title: &'static str, icon: impl Into<Icon>, description: &'static str) -> Self {
        Self {
            title,
            icon: icon.into(),
            description,
            groups: Vec::new(),
        }
    }

    fn group(mut self, group: SettingGroup, items: Vec<SettingItem>) -> Self {
        self.groups.push((group, items));
        self
    }

    /// Build the gpui-kit page.
    ///
    /// # Arguments
    ///
    /// * `page_ix` - Position of this page in the settings sidebar.
    /// * `active_page` - Updated to `page_ix` whenever this page renders, which gpui-kit does only
    ///   for the selected page.
    ///
    /// # Returns
    ///
    /// The page, with the reset button in its title row.
    fn build(self, page_ix: usize, active_page: &Rc<Cell<usize>>) -> SettingPage {
        let resettable: Rc<[SettingItem]> = self
            .groups
            .iter()
            .flat_map(|(_, items)| items.iter().cloned())
            .collect();
        let active_page = active_page.clone();

        SettingPage::new(self.title)
            .icon(self.icon)
            .description(self.description)
            .resettable(false)
            .title_suffix(move |_, cx| {
                active_page.set(page_ix);
                let any_dirty = resettable.iter().any(|item| item_is_resettable(item, cx));
                let items = resettable.clone();

                div().ml_2().when(any_dirty, |this| {
                    this.child(
                        Button::new("settings-reset-page")
                            .danger()
                            .outline()
                            .xsmall()
                            .icon(IconName::Undo2)
                            .label("Reset to defaults")
                            .on_click(move |_, window, cx| {
                                for item in items.iter() {
                                    reset_item(item, window, cx);
                                }
                            }),
                    )
                })
            })
            .groups(
                self.groups
                    .into_iter()
                    .map(|(group, items)| group.items(items)),
            )
    }
}

/// Whether resetting `item` would change it. gpui-kit keeps this check crate-private, so it is
/// rebuilt here from the public field trait.
fn item_is_resettable(item: &SettingItem, cx: &App) -> bool {
    match item {
        SettingItem::Item { field, .. } => field.is_resettable(cx),
        SettingItem::Element { .. } => false,
    }
}

/// Reset `item` to its default. Fields that already match their default or have none (such as
/// API keys) are left alone.
fn reset_item(item: &SettingItem, window: &mut Window, cx: &mut App) {
    if let SettingItem::Item { field, .. } = item
        && field.is_resettable(cx)
    {
        field.reset(window, cx);
    }
}

/// The embedding provider, model, and output dimensions used to compare vector compatibility.
/// Model aliases that share an embedding space compare equal without changing the saved config.
///
/// The values are resolved the way the engine resolves them: environment overrides apply first
/// (on a copy, so `config` itself stays file-backed), then a missing or blank model or width falls
/// back to the provider's default. A file value that only spells out the default, or that an
/// environment variable overrides anyway, therefore compares equal to leaving it unset. If the
/// environment holds an unparsable override, the file values are compared as they are; the engine
/// reports that error when it reloads.
fn embedding_identity(config: &Config) -> (EmbeddingProvider, String, usize) {
    let mut effective = config.clone();
    if effective.read_env().is_err() {
        effective = config.clone();
    }

    // NOTE: Maintainers, add a new `EmbeddingProvider` variant here as well. Without an arm, the
    // provider's model and dimensions are never compared, so changing them saves without asking.
    let (model, dims, default_model, default_dims) = match effective.embedding_provider {
        EmbeddingProvider::VoyageAI => {
            let c = effective.voyageai.unwrap_or_default();
            (
                c.embedding_model,
                c.embedding_dims,
                DEFAULT_VOYAGE_EMBEDDING_MODEL,
                DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
            )
        }
        EmbeddingProvider::OpenAI => {
            let c = effective.openai.unwrap_or_default();
            (
                c.embedding_model,
                c.embedding_dims,
                DEFAULT_OPENAI_EMBEDDING_MODEL,
                DEFAULT_OPENAI_EMBEDDING_DIM as usize,
            )
        }
        EmbeddingProvider::Gemini => {
            let c = effective.gemini.unwrap_or_default();
            (
                c.embedding_model,
                c.embedding_dims,
                DEFAULT_GEMINI_EMBEDDING_MODEL,
                DEFAULT_GEMINI_EMBEDDING_DIM as usize,
            )
        }
        EmbeddingProvider::Cohere => {
            let c = effective.cohere.unwrap_or_default();
            (
                c.embedding_model,
                c.embedding_dims,
                DEFAULT_COHERE_EMBEDDING_MODEL,
                DEFAULT_COHERE_EMBEDDING_DIM as usize,
            )
        }
        EmbeddingProvider::Ollama => {
            let c = effective.ollama.unwrap_or_default();
            (
                c.embedding_model,
                c.embedding_dims,
                DEFAULT_OLLAMA_EMBEDDING_MODEL,
                DEFAULT_OLLAMA_EMBEDDING_DIM,
            )
        }
        _ => (None, None, "", 0),
    };

    let model = model
        .as_deref()
        .map(str::trim)
        .filter(|m| !m.is_empty())
        .unwrap_or(default_model);

    // Google confirms these share an embedding space:
    // https://ai.google.dev/gemini-api/docs/models/gemini-embedding-2-preview
    let model = match (effective.embedding_provider, model) {
        (EmbeddingProvider::Gemini, "gemini-embedding-2-preview") => "gemini-embedding-2",
        _ => model,
    };

    (
        effective.embedding_provider,
        model.to_owned(),
        dims.unwrap_or(default_dims),
    )
}

/// Lays out and paints its child with a different rem size.
///
/// gpui-kit components size their text and spacing in rems, and the window's rem is the theme's
/// 16px font size. The rest of zqa-gui uses fixed pixel sizes tuned to a smaller scale, so the
/// settings page wraps itself in this element to match without changing the global theme. The
/// override has to cover both layout and paint: text is measured during layout, and some
/// components (such as the settings page list) lay out their children during prepaint.
struct RemScope {
    rem_size: Pixels,
    child: AnyElement,
}

impl RemScope {
    fn new(rem_size: Pixels, child: impl IntoElement) -> Self {
        Self {
            rem_size,
            child: child.into_any_element(),
        }
    }
}

impl Element for RemScope {
    type RequestLayoutState = ();
    type PrepaintState = ();

    fn id(&self) -> Option<ElementId> {
        None
    }

    fn source_location(&self) -> Option<&'static std::panic::Location<'static>> {
        None
    }

    fn request_layout(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        window: &mut Window,
        cx: &mut App,
    ) -> (LayoutId, Self::RequestLayoutState) {
        let layout_id = window.with_rem_size(Some(self.rem_size), |window| {
            self.child.request_layout(window, cx)
        });

        (layout_id, ())
    }

    fn prepaint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.with_rem_size(Some(self.rem_size), |window| {
            self.child.prepaint(window, cx);
        });
    }

    fn paint(
        &mut self,
        _id: Option<&GlobalElementId>,
        _inspector_id: Option<&InspectorElementId>,
        _bounds: Bounds<Pixels>,
        _request_layout: &mut Self::RequestLayoutState,
        _prepaint: &mut Self::PrepaintState,
        window: &mut Window,
        cx: &mut App,
    ) {
        window.with_rem_size(Some(self.rem_size), |window| {
            self.child.paint(window, cx);
        });
    }
}

/// Specification for an optional string field inside a provider config section.
struct TextFieldSpec {
    id: &'static str,
    title: &'static str,
    description: &'static str,
    env_vars: &'static [&'static str],
    default: &'static str,
    keywords: &'static [&'static str],
}

/// Specification for an optional positive integer field inside a provider config section.
struct UintFieldSpec {
    id: &'static str,
    title: &'static str,
    description: &'static str,
    env_vars: &'static [&'static str],
    placeholder: SharedString,
    reset_default: Option<u64>,
    keywords: &'static [&'static str],
}

/// Uniform access for optional unsigned integer config slots (`Option<u32>` and `Option<usize>`).
trait OptUintSlot: Copy + 'static {
    const MAX: u64;

    fn to_u64(self) -> Option<u64>;
    fn from_u64(value: Option<u64>) -> Self;
}

impl OptUintSlot for Option<u32> {
    const MAX: u64 = u32::MAX as u64;

    fn to_u64(self) -> Option<u64> {
        self.map(u64::from)
    }

    fn from_u64(value: Option<u64>) -> Self {
        value.and_then(|v| u32::try_from(v).ok())
    }
}

impl OptUintSlot for Option<usize> {
    const MAX: u64 = usize::MAX as u64;

    fn to_u64(self) -> Option<u64> {
        self.map(|v| v as u64)
    }

    fn from_u64(value: Option<u64>) -> Self {
        value.and_then(|v| usize::try_from(v).ok())
    }
}

/// Uniform access for reasoning effort config slots (`Option<ReasoningEffort>` and `Option<String>`).
trait ReasoningEffortSlot: 'static {
    fn as_dropdown_value(&self) -> SharedString;
    fn set_from_dropdown(&mut self, value: &str);
}

impl ReasoningEffortSlot for Option<ReasoningEffort> {
    fn as_dropdown_value(&self) -> SharedString {
        self.map(|effort| effort.to_string())
            .unwrap_or_default()
            .into()
    }

    fn set_from_dropdown(&mut self, value: &str) {
        *self = parse_reasoning_effort(value);
    }
}

impl ReasoningEffortSlot for Option<String> {
    fn as_dropdown_value(&self) -> SharedString {
        self.as_deref()
            .map_or_else(SharedString::default, SharedString::new)
    }

    fn set_from_dropdown(&mut self, value: &str) {
        *self = non_empty(value.to_owned());
    }
}

/// Typed builder for setting items backed by one optional provider section `P` on [`Config`].
struct ProviderFields<P: Default + 'static> {
    entity: Entity<SettingsPane>,
    name: &'static str,
    key: &'static str,
    section: fn(&Config) -> Option<&P>,
    section_mut: fn(&mut Config) -> &mut Option<P>,
}

impl<P: Default + 'static> ProviderFields<P> {
    fn new(
        entity: &Entity<SettingsPane>,
        name: &'static str,
        key: &'static str,
        section: fn(&Config) -> Option<&P>,
        section_mut: fn(&mut Config) -> &mut Option<P>,
    ) -> Self {
        Self {
            entity: entity.clone(),
            name,
            key,
            section,
            section_mut,
        }
    }

    fn keywords(&self, extra: &[&'static str]) -> Vec<SharedString> {
        std::iter::once(self.key)
            .chain(extra.iter().copied())
            .map(SharedString::from)
            .collect()
    }

    fn opt_string_field(
        &self,
        meta: FieldMeta,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingField<SharedString> {
        let section = self.section;
        let section_mut = self.section_mut;

        text_field(
            &self.entity,
            meta,
            move |cfg| {
                section(cfg)
                    .and_then(|s| get(s).clone())
                    .unwrap_or_default()
            },
            move |cfg, value| {
                *get_mut(section_mut(cfg).get_or_insert_with(P::default)) = non_empty(value);
            },
            None,
        )
    }

    fn api_key(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        let placeholder = active_env_var(env_vars)
            .map_or_else(|| "Not set".to_owned(), |var| format!("Using {var}"));
        let env_list = env_vars.join(" or ");
        let desc = append_env_hint(&format!("Leave blank to read from {env_list}."), env_vars);

        SettingItem::new(
            "API key",
            self.opt_string_field(
                FieldMeta {
                    id,
                    aria_label: format!("{} API key", self.name).into(),
                    placeholder: placeholder.into(),
                    masked: true,
                    compact: false,
                },
                get,
                get_mut,
            ),
        )
        .description(desc)
        .keywords(self.keywords(&["api_key", "key"]))
    }

    fn opt_text(
        &self,
        spec: TextFieldSpec,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        let section = self.section;
        let section_mut = self.section_mut;
        let default = spec.default;
        let entity_dirty = self.entity.clone();
        let entity_reset = self.entity.clone();

        SettingItem::new(
            spec.title,
            self.opt_string_field(
                FieldMeta {
                    id: spec.id,
                    aria_label: provider_aria_label(self.name, spec.title),
                    placeholder: default.into(),
                    masked: false,
                    compact: false,
                },
                get,
                get_mut,
            )
            .on_reset(
                move |cx| {
                    section(&entity_dirty.read(cx).draft)
                        .and_then(|s| get(s).as_deref())
                        .is_some_and(|val| val != default)
                },
                move |_, cx| {
                    entity_reset.update(cx, |pane, cx| {
                        pane.update_draft(
                            |cfg| {
                                *get_mut(section_mut(cfg).get_or_insert_with(P::default)) =
                                    Some(default.into());
                            },
                            cx,
                        );
                    });
                },
            ),
        )
        .description(append_env_hint(spec.description, spec.env_vars))
        .keywords(self.keywords(spec.keywords))
    }

    fn model(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        default: &'static str,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        self.opt_text(
            TextFieldSpec {
                id,
                title: "Model",
                description: "Primary generation model.",
                env_vars,
                default,
                keywords: &["model"],
            },
            get,
            get_mut,
        )
    }

    fn model_small(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        default: &'static str,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        self.opt_text(
            TextFieldSpec {
                id,
                title: "Small model",
                description: "Smaller model used for conversation titles.",
                env_vars,
                default,
                keywords: &["model_small", "title"],
            },
            get,
            get_mut,
        )
    }

    fn embedding_model(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        default: &'static str,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        self.opt_text(
            TextFieldSpec {
                id,
                title: "Embedding model",
                description: "Embedding model name.",
                env_vars,
                default,
                keywords: &["embedding_model", "embeddings"],
            },
            get,
            get_mut,
        )
    }

    fn reranker(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        default: &'static str,
        get: fn(&P) -> &Option<String>,
        get_mut: fn(&mut P) -> &mut Option<String>,
    ) -> SettingItem {
        self.opt_text(
            TextFieldSpec {
                id,
                title: "Reranker model",
                description: "Reranker model name.",
                env_vars,
                default,
                keywords: &["reranker", "rerank"],
            },
            get,
            get_mut,
        )
    }

    fn embedding_dims(
        &self,
        id: &'static str,
        env_vars: &'static [&'static str],
        default: usize,
        get: fn(&P) -> Option<usize>,
        get_mut: fn(&mut P) -> &mut Option<usize>,
    ) -> SettingItem {
        self.opt_uint(
            UintFieldSpec {
                id,
                title: "Embedding dimensions",
                description: "Output vector width.",
                env_vars,
                placeholder: default.to_string().into(),
                reset_default: Some(default as u64),
                keywords: &["embedding_dims", "dimensions"],
            },
            get,
            get_mut,
        )
    }

    fn max_tokens_u32(
        &self,
        default: u32,
        get: fn(&P) -> u32,
        get_mut: fn(&mut P) -> &mut u32,
    ) -> SettingItem {
        let section = self.section;
        let section_mut = self.section_mut;

        SettingItem::new(
            "Max tokens",
            number_field(
                &self.entity,
                NumberFieldOptions {
                    min: 1.0,
                    max: 1_000_000.0,
                    step: 1024.0,
                },
                f64::from(default),
                move |cfg| f64::from(section(cfg).map_or(default, get)),
                move |cfg, value| {
                    *get_mut(section_mut(cfg).get_or_insert_with(P::default)) =
                        round_positive_u32(value);
                },
            ),
        )
        .description("Maximum output tokens per response.")
        .keywords(self.keywords(&["max_tokens", "tokens"]))
    }

    fn max_tokens_opt(
        &self,
        id: &'static str,
        placeholder: u32,
        reset_default: Option<u32>,
        get: fn(&P) -> Option<u32>,
        get_mut: fn(&mut P) -> &mut Option<u32>,
    ) -> SettingItem {
        self.opt_uint(
            UintFieldSpec {
                id,
                title: "Max tokens",
                description: "Maximum output tokens per response. Leave blank for default.",
                env_vars: &[],
                placeholder: placeholder.to_string().into(),
                reset_default: reset_default.map(u64::from),
                keywords: &["max_tokens", "tokens"],
            },
            get,
            get_mut,
        )
    }

    fn reasoning_budget(
        &self,
        id: &'static str,
        description: &'static str,
        get: fn(&P) -> Option<u32>,
        get_mut: fn(&mut P) -> &mut Option<u32>,
    ) -> SettingItem {
        self.opt_uint(
            UintFieldSpec {
                id,
                title: "Reasoning budget",
                description,
                env_vars: &[],
                placeholder: "Disabled".into(),
                reset_default: None,
                keywords: &["reasoning_budget", "thinking"],
            },
            get,
            get_mut,
        )
    }

    fn opt_uint<S: OptUintSlot>(
        &self,
        spec: UintFieldSpec,
        get: fn(&P) -> S,
        get_mut: fn(&mut P) -> &mut S,
    ) -> SettingItem {
        let section = self.section;
        let section_mut = self.section_mut;

        SettingItem::new(
            spec.title,
            optional_uint_field(
                &self.entity,
                FieldMeta {
                    id: spec.id,
                    aria_label: provider_aria_label(self.name, spec.title),
                    placeholder: spec.placeholder,
                    masked: false,
                    compact: true,
                },
                move |cfg| section(cfg).and_then(|s| get(s).to_u64()),
                move |cfg, value| {
                    *get_mut(section_mut(cfg).get_or_insert_with(P::default)) = S::from_u64(value);
                },
                spec.reset_default,
                S::MAX,
            ),
        )
        .description(append_env_hint(spec.description, spec.env_vars))
        .keywords(self.keywords(spec.keywords))
    }

    fn reasoning_effort<S: ReasoningEffortSlot>(
        &self,
        description: &'static str,
        get: fn(&P) -> &S,
        get_mut: fn(&mut P) -> &mut S,
    ) -> SettingItem {
        let section = self.section;
        let section_mut = self.section_mut;

        SettingItem::new(
            "Reasoning effort",
            dropdown_field(
                &self.entity,
                REASONING_EFFORT_OPTIONS,
                "",
                move |cfg| {
                    section(cfg)
                        .map(|s| get(s).as_dropdown_value())
                        .unwrap_or_default()
                },
                move |cfg, value| {
                    get_mut(section_mut(cfg).get_or_insert_with(P::default))
                        .set_from_dropdown(value);
                },
            ),
        )
        .description(description)
        .keywords(self.keywords(&["reasoning_effort", "reasoning", "thinking"]))
    }
}

/// Build a provider-qualified accessible label, lowercasing only the leading character of `title`
/// so acronyms such as `"Base URL"` stay intact.
fn provider_aria_label(provider: &str, title: &str) -> SharedString {
    let mut chars = title.chars();
    match chars.next() {
        Some(first) => format!("{provider} {}{}", first.to_lowercase(), chars.as_str()).into(),
        None => SharedString::new(provider),
    }
}

/// Build a dropdown [`SettingField`] backed by `SettingsPane::draft`.
fn dropdown_field(
    entity: &Entity<SettingsPane>,
    options: &[(&'static str, &'static str)],
    default_value: &'static str,
    get: impl Fn(&Config) -> SharedString + 'static,
    set: impl Fn(&mut Config, &str) + 'static,
) -> SettingField<SharedString> {
    let options = options
        .iter()
        .map(|&(value, label)| (SharedString::from(value), SharedString::from(label)))
        .collect();
    let entity_get = entity.clone();
    let entity_set = entity.clone();

    SettingField::dropdown(
        options,
        move |cx| get(&entity_get.read(cx).draft),
        move |value: SharedString, cx| {
            entity_set.update(cx, |pane, cx| {
                pane.update_draft(|cfg| set(cfg, value.as_ref()), cx);
            });
        },
    )
    .default_value(default_value)
}

/// Build a required numeric stepper [`SettingField`] backed by `SettingsPane::draft`.
fn number_field(
    entity: &Entity<SettingsPane>,
    options: NumberFieldOptions,
    default_value: f64,
    get: impl Fn(&Config) -> f64 + 'static,
    set: impl Fn(&mut Config, f64) + 'static,
) -> SettingField<f64> {
    let entity_get = entity.clone();
    let entity_set = entity.clone();

    // gpui-kit's stepper is `w_32` (128px) in horizontal layouts, which cuts off five-digit values
    // such as 64000 once the step buttons take their share.
    SettingField::number_input(
        options,
        move |cx| get(&entity_get.read(cx).draft),
        move |value: f64, cx| {
            entity_set.update(cx, |pane, cx| {
                pane.update_draft(|cfg| set(cfg, value), cx);
            });
        },
    )
    .min_w_40()
    .default_value(default_value)
}

/// Shared renderer for custom single-line text, masked secret, and validated numeric inputs.
fn keyed_input_field(
    entity: &Entity<SettingsPane>,
    meta: FieldMeta,
    read_state: impl Fn(&SettingsPane) -> (String, Option<SharedString>) + 'static,
    on_change: impl Fn(&mut SettingsPane, String, &mut Context<SettingsPane>) + 'static,
) -> SettingField<SharedString> {
    let FieldMeta {
        id,
        aria_label,
        placeholder,
        masked,
        compact,
    } = meta;
    let entity_render = entity.clone();
    let on_change = Rc::new(on_change);

    SettingField::render(move |options, window, cx| {
        let (current, error) = read_state(entity_render.read(cx));

        let state_entity =
            window.use_keyed_state(SharedString::from(format!("zqa-input-{id}")), cx, {
                let entity = entity_render.clone();
                let on_change = on_change.clone();
                let current = current.clone();
                let placeholder = placeholder.clone();
                move |window, cx| {
                    let input = cx.new(|cx| {
                        InputState::new(window, cx)
                            .default_value(current.clone())
                            .placeholder(placeholder)
                            .masked(masked)
                    });
                    let subscription = cx.subscribe(&input, {
                        let entity = entity.clone();
                        let on_change = on_change.clone();
                        move |state: &mut KeyedInputState, input, event: &InputEvent, cx| {
                            if matches!(event, InputEvent::Change) {
                                let raw = input.read(cx).value().to_string();
                                state.last_synced_value.clone_from(&raw);
                                entity.update(cx, |pane, cx| on_change(pane, raw, cx));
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

        // Sync displayed value only when `draft` changed externally (reload, discard, reset),
        // never clobbering an in-flight user keystroke whose `Change` event has not flushed yet.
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

        // An empty secret field shows a placeholder, such as the environment variable the key comes
        // from; a reveal toggle there suggests a hidden value the user cannot see.
        let input_entity = state_entity.read(cx).input.clone();
        let mut input = Input::new(&input_entity)
            .id(id)
            .aria_label(aria_label.clone())
            .disabled(options.is_disabled())
            .with_size(options.size())
            .when(masked && !current.is_empty(), Input::mask_toggle);

        if error.is_some() {
            input = input.border_color(cx.theme().danger);
        }

        v_flex()
            .gap_1()
            .map(|this| match (options.layout().is_horizontal(), compact) {
                (true, true) => this.w_40(),
                (true, false) => this.w_64(),
                (false, _) => this.w_full(),
            })
            .child(input)
            .when_some(error, |this, message| {
                this.child(
                    div()
                        .text_size(px(11.))
                        .text_color(cx.theme().danger)
                        .child(message),
                )
            })
    })
}

/// Build a custom single-line text or masked secret input field for [`Settings`].
fn text_field(
    entity: &Entity<SettingsPane>,
    meta: FieldMeta,
    get: impl Fn(&Config) -> String + 'static,
    set: impl Fn(&mut Config, String) + 'static,
    validate: Option<fn(&Config) -> Option<SharedString>>,
) -> SettingField<SharedString> {
    keyed_input_field(
        entity,
        meta,
        move |pane| {
            let current = get(&pane.draft);
            let error = validate.and_then(|check| check(&pane.draft));
            (current, error)
        },
        move |pane, value, cx| pane.update_draft(|cfg| set(cfg, value), cx),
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
    let id = meta.id;
    let get_render = get.clone();
    let set_render = set.clone();
    let entity_dirty = entity.clone();
    let entity_reset = entity.clone();

    keyed_input_field(
        entity,
        meta,
        move |pane| match pane.invalid_numeric_inputs.get(id) {
            Some(invalid) => (invalid.clone(), Some("Enter a positive integer.".into())),
            None => (
                get_render(&pane.draft).map_or(String::new(), |v| v.to_string()),
                None,
            ),
        },
        move |pane, raw, cx| {
            let trimmed = raw.trim();

            if trimmed.is_empty() {
                pane.invalid_numeric_inputs.remove(id);
                pane.update_draft(|cfg| set_render(cfg, None), cx);
            } else if let Ok(parsed) = trimmed.parse::<u64>()
                && parsed > 0
                && parsed <= max_value
            {
                pane.invalid_numeric_inputs.remove(id);
                pane.update_draft(|cfg| set_render(cfg, Some(parsed)), cx);
            } else {
                pane.invalid_numeric_inputs.insert(id, raw);
                pane.status_note = None;
                cx.notify();
            }
        },
    )
    .on_reset(
        move |cx| {
            let pane = entity_dirty.read(cx);
            pane.invalid_numeric_inputs.contains_key(id)
                || get(&pane.draft).is_some_and(|value| Some(value) != default_value)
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
const REASONING_EFFORT_OPTIONS: &[(&str, &str)] = &[
    ("", "Model default"),
    ("none", "None"),
    ("minimal", "Minimal"),
    ("low", "Low"),
    ("medium", "Medium"),
    ("high", "High"),
    ("xhigh", "Extra high"),
    ("max", "Max"),
];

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

/// Materialize the provider table on `config` if absent so active provider selections have a
/// backing section in `config.toml`.
fn ensure_provider_section(config: &mut Config, provider: ProviderId) {
    match provider {
        ProviderId::Anthropic => {
            config
                .anthropic
                .get_or_insert_with(AnthropicConfig::default);
        }
        ProviderId::OpenAI => {
            config.openai.get_or_insert_with(OpenAIConfig::default);
        }
        ProviderId::Gemini => {
            config.gemini.get_or_insert_with(GeminiConfig::default);
        }
        ProviderId::Ollama => {
            config.ollama.get_or_insert_with(OllamaConfig::default);
        }
        ProviderId::OpenRouter => {
            config
                .openrouter
                .get_or_insert_with(OpenRouterConfig::default);
        }
        ProviderId::VoyageAI => {
            config.voyageai.get_or_insert_with(VoyageAIConfig::default);
        }
        ProviderId::Cohere => {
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
    use gpui_kit::component::Root;
    use gpui_kit::prelude::*;
    use gpui_kit::test::TestWindowExt;
    use gpui_kit::{Context, Entity, IntoElement, Render, TestAppContext, Window, px, size};
    use tokio::sync::mpsc;
    use zqa::config::VoyageAIConfig;
    use zqa_macros::test_eq;
    use zqa_rag::capabilities::{EmbeddingProvider, ModelProvider, RerankerProvider};
    use zqa_rag::constants::DEFAULT_VOYAGE_EMBEDDING_DIM;
    use zqa_rag::llm::base::ReasoningEffort;

    use super::{
        REASONING_EFFORT_OPTIONS, SettingsPane, is_valid_currency, parse_embedding_provider,
        parse_model_provider, parse_reasoning_effort, parse_reranker_provider, v_flex,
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
                REASONING_EFFORT_OPTIONS
                    .iter()
                    .any(|&(value, _)| value == wire),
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

    #[gpui_kit::test]
    fn provider_reset_treats_unset_optional_fields_as_default(cx: &mut TestAppContext) {
        struct SettingsHost(Entity<SettingsPane>);

        impl Render for SettingsHost {
            fn render(
                &mut self,
                _window: &mut Window,
                _cx: &mut Context<Self>,
            ) -> impl IntoElement {
                v_flex().size_full().child(self.0.clone())
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        std::fs::write(&config_path, "[anthropic]\napi_key = \"sk-test\"\n").unwrap();

        cx.update(gpui_kit::init);
        let (cmd_tx, _cmd_rx) = mpsc::unbounded_channel();
        let mut pane = None;
        let (_, cx) = cx.add_window_view(|window, cx| {
            let view = cx.new(|cx| SettingsPane::new(Some(config_path.clone()), cmd_tx, cx));
            pane = Some(view.clone());
            let host = cx.new(|_| SettingsHost(view));
            Root::new(host, window, cx)
        });
        let pane = pane.unwrap();
        cx.simulate_resize(size(px(1080.), px(760.)));
        cx.run_until_parked();

        // Untouched provider pages (missing sections and unset optional fields) must not show
        // "Reset to defaults".
        for page_id in ["0-1", "0-2", "0-3", "0-4", "0-5", "0-6", "0-7"] {
            cx.update(|window, cx| {
                window.click(page_id, cx);
                window.render_frame(cx);
                assert!(
                    window.try_find("settings-reset-page").is_none(),
                    "untouched provider page {page_id} should not be resettable"
                );
            });
        }

        // A present provider section whose optional numeric field is None or equals the default
        // is still not resettable.
        pane.update(cx, |pane, cx| {
            pane.set_draft_for_test(
                |cfg| {
                    cfg.voyageai = Some(VoyageAIConfig {
                        api_key: None,
                        embedding_model: None,
                        embedding_dims: None,
                        reranker: None,
                    });
                },
                cx,
            );
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.click("0-6", cx);
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });

        pane.update(cx, |pane, cx| {
            pane.set_draft_for_test(
                |cfg| {
                    cfg.voyageai.as_mut().unwrap().embedding_dims =
                        Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize);
                },
                cx,
            );
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });

        // A non-default optional numeric value is resettable, and resetting leaves untouched None
        // sibling fields alone.
        pane.update(cx, |pane, cx| {
            pane.set_draft_for_test(
                |cfg| cfg.voyageai.as_mut().unwrap().embedding_dims = Some(512),
                cx,
            );
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_some());
            window.click("settings-reset-page", cx);
        });
        cx.run_until_parked();
        pane.read_with(cx, |pane, _| {
            let voyage = pane.draft().voyageai.as_ref().unwrap();
            test_eq!(
                voyage.embedding_dims,
                Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize)
            );
            test_eq!(voyage.embedding_model, None);
            test_eq!(voyage.reranker, None);
        });
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });

        // An optional numeric field whose default is None (reasoning_budget) is resettable when
        // set, and resets back to None.
        pane.update(cx, |pane, cx| {
            pane.set_draft_for_test(
                |cfg| cfg.anthropic.as_mut().unwrap().reasoning_budget = Some(1024),
                cx,
            );
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.click("0-1", cx);
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_some());
            window.click("settings-reset-page", cx);
        });
        cx.run_until_parked();
        pane.read_with(cx, |pane, _| {
            test_eq!(
                pane.draft().anthropic.as_ref().unwrap().reasoning_budget,
                None
            );
        });
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });

        // Invalid numeric text in an unset field is still resettable.
        cx.update(|window, cx| {
            window
                .within("settings-anthropic-reasoning-budget")
                .click("input-state", cx);
            window
                .within("settings-anthropic-reasoning-budget")
                .input("abc", cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_some());
            window.click("settings-reset-page", cx);
        });
        cx.run_until_parked();
        pane.read_with(cx, |pane, _| {
            test_eq!(
                pane.draft().anthropic.as_ref().unwrap().reasoning_budget,
                None
            );
            assert!(pane.invalid_numeric_inputs.is_empty());
        });
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });
    }
}
