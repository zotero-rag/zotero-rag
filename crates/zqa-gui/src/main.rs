//! Native GUI front-end for zqa, built on GPUI Kit.
//!
//! The window is a chat-style harness over the same engine the CLI drives: [`bridge`] runs the tokio-based
//! pipeline on a dedicated thread and streams output back as [`UiEvent`]s, which this view folds into a
//! transcript of turns.
//!
//! Layout follows the usual desktop AI-harness pattern: a translucent sidebar (window vibrancy shows through
//! on macOS) with session and library commands, and an opaque main pane holding the conversation. There is
//! no system title bar; the top strip of each pane drags the window instead.
mod bridge;
mod prompt_card;
mod prompts;
mod settings;
mod suggestions;

use std::collections::{HashMap, VecDeque};
use std::ops::Range;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use bridge::{EngineCommand, UiEvent, spawn_engine};
use futures::StreamExt;
use futures::channel::mpsc::UnboundedReceiver;
use gpui_kit::assets::Assets;
use gpui_kit::base::{ScrollBounce, TextSelection};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::input::{InputEvent, Textarea, TextareaState};
use gpui_kit::component::progress::Progress;
use gpui_kit::component::scroll::ScrollableElement as _;
use gpui_kit::component::{
    ActiveTheme as _, GlobalState, Icon, IconName, IconNamed as _, InteractiveElementExt as _,
    Root, Sizable as _, TITLE_BAR_HEIGHT, Theme, ThemeMode, TitleBar, h_flex, resolve_icon_path,
    v_flex,
};
use gpui_kit::prelude::*;
use gpui_kit::{
    AnyElement, App, Context, Decorations, Div, Easing, Entity, Focusable as _, FollowMode,
    FontWeight, HighlightStyle, IntoElement, KeyBinding, ListAlignment, ListState, MouseButton,
    MouseMoveEvent, Pixels, PromptButton, PromptLevel, Rems, Render, RenderOnce, SharedString,
    Stateful, StyledText, Subscription, TestSupportExt as _, TimedTransformation, Transformation,
    Window, WindowBackgroundAppearance, WindowBounds, actions, div, list, px, rems, size, svg,
    transparent_black,
};
use prompt_card::{PromptCard, PromptEvent};
use prompts::PromptRequest;
use serde_json::Value;
use settings::SettingsPane;
use suggestions::Suggestions;
use tokio::sync::mpsc::UnboundedSender;
use zqa::io::{EngineEvent, StyledSpan, TextStyle};
use zqa::state::{SavedChatHistory, UsageMetadata};

/// Width of the left sidebar.
const SIDEBAR_WIDTH: Pixels = px(232.);
/// Left inset of the sidebar brand row; macOS traffic lights sit over it.
const TRAFFIC_LIGHT_INSET: Pixels = if cfg!(target_os = "macos") {
    px(80.)
} else {
    px(3.)
};
/// Width of the centered conversation column.
const CONTENT_WIDTH: Rems = rems(46.);
/// Scrollbar estimate for unmeasured rows, including the gap between messages.
const ESTIMATED_ROW_HEIGHT: Pixels = px(48.);
/// Width of the first column when a styled row's line has a tab, wide enough for the longest
/// command in `/help` (`/batch cancel <id>`).
const STYLED_FIRST_COLUMN_WIDTH: Rems = rems(11.);
/// The error shown on a tool panel whose command ended before the tool reported a result.
const INTERRUPTED_TOOL_CALL: &str = "The command ended before this tool finished.";

// Window actions
actions!(window, [CloseWindow, QuitApp, SaveSettings]);

/// What a sidebar item does when clicked.
#[derive(Clone)]
enum SidebarAction {
    /// Send a command string to the engine.
    Run(&'static str),
    /// Resume a conversation from a saved chat history. This also saves the current history
    /// to disk.
    ResumeConversation(Arc<SavedChatHistory>),
    /// Switch the main pane between the conversation and the settings pane.
    ToggleSettings,
}

/// One rendered block in the transcript.
#[derive(Debug)]
enum ChatRow {
    /// A command or question sent by the user.
    User(SharedString),
    /// Reasoning output from the engine.
    Reasoning(SharedString),
    /// A tool call, shown as a collapsible panel.
    ToolCall(ToolCallRow),
    /// Answer-style stdout. Grows in place while a command streams.
    Answer(String),
    /// A block of text whose parts are styled differently, such as `/help` with its headings. The
    /// ranges are byte ranges into the text for each span that isn't plain; see
    /// [`ZqaApp::layout_spans`].
    Styled(String, Vec<(Range<usize>, TextStyle)>),
    /// Engine status lines (timings, warnings) written to stderr.
    Status(String),
    /// A command that failed.
    Failed(SharedString),
}

impl ChatRow {
    /// Skip blank reasoning so a run of invisible rows cannot defeat viewport-based layout.
    fn reasoning(text: &str) -> Option<Self> {
        let text = text.trim();
        (!text.is_empty()).then(|| Self::Reasoning(text.into()))
    }
}

/// A tool call in the transcript. The panel shows the tool's name and status, and expands to show
/// its arguments and response when clicked.
///
/// TODO: The expanded panel shows raw JSON, which can be hard to read. We should consider a better
/// formatting solution here, maybe with a trait.
#[derive(Debug)]
struct ToolCallRow {
    /// The engine's ID for the call, which pairs a `ToolResponse` with its `ToolCall`.
    id: SharedString,
    /// The name of the tool that was called.
    name: SharedString,
    /// The arguments the model passed to the tool.
    args: Value,
    /// `None` while the tool is running, then the tool's result or its error message.
    response: Option<Result<Value, String>>,
    /// Whether the panel is expanded to show `args` and `response`.
    expanded: bool,
}

impl ToolCallRow {
    /// Record the tool's response and mark the row for remeasurement if the panel is expanded.
    ///
    /// Replacing the running placeholder can change the row's height even while it is offscreen.
    ///
    /// # Arguments
    ///
    /// * `response` - The tool's result or error message.
    /// * `ix` - This call's index in `ZqaApp::rows`.
    /// * `transcript` - The list state for those rows. If the list does not yet include `ix`,
    ///   there is no cached height to invalidate.
    fn finish(&mut self, response: Result<Value, String>, ix: usize, transcript: &ListState) {
        self.response = Some(response);

        if self.expanded && ix < transcript.item_count() {
            transcript.remeasure_items(ix..ix + 1);
        }
    }
}

/// A task the engine reported with `ProgressStart`, shown above the "Working..." line until it
/// completes or the command ends.
#[derive(Debug, PartialEq)]
struct ProgressTask {
    /// The engine's ID for the task, which its updates and completion refer to.
    id: String,
    /// What the task is doing, such as "Parsing library".
    label: SharedString,
    /// The amount of work in the task. `None` means the amount is unknown, so the task shows a
    /// spinner instead of a bar.
    total: Option<u64>,
    /// The work completed so far, in the same units as `total`.
    completed: u64,
}

/// One line of a [`ChatRow::Styled`] row, as byte ranges into the row's text. See
/// [`ZqaApp::styled_lines`].
#[derive(Debug, PartialEq)]
enum StyledLine {
    /// A line with no tab, drawn as-is.
    Text(Range<usize>),
    /// A line with a tab, drawn as a fixed-width first column and the rest of the line.
    Columns(Range<usize>, Range<usize>),
}

struct ChatRows(Vec<ChatRow>);

impl ChatRows {
    /// Convert complete chat history into renderable transcript rows.
    fn from_history(history: &[zqa_rag::llm::base::ChatHistoryItem]) -> Self {
        let mut rows = Vec::new();
        let mut tool_calls: HashMap<SharedString, (SharedString, Value)> = HashMap::new();

        for item in history {
            for content in &item.content {
                match content {
                    zqa_rag::llm::base::ChatHistoryContent::Text(text) => {
                        rows.push(match item.role {
                            zqa_rag::llm::base::MessageRole::User => {
                                ChatRow::User(text.trim_end().into())
                            }
                            zqa_rag::llm::base::MessageRole::Assistant => {
                                if text.trim().is_empty() {
                                    continue;
                                }

                                ChatRow::Answer(text.to_string())
                            }
                            zqa_rag::llm::base::MessageRole::Tool => {
                                ChatRow::Status(text.to_string())
                            }
                        });
                    }
                    zqa_rag::llm::base::ChatHistoryContent::Reasoning(text) => {
                        rows.extend(ChatRow::reasoning(text));
                    }
                    zqa_rag::llm::base::ChatHistoryContent::ToolCallRequest(request) => {
                        tool_calls.insert(
                            request.id.as_str().into(),
                            (request.tool_name.as_str().into(), request.args.clone()),
                        );
                    }
                    zqa_rag::llm::base::ChatHistoryContent::ToolCallResponse(response) => {
                        if let Some((name, args)) = tool_calls.remove(response.id.as_str()) {
                            rows.push(ChatRow::ToolCall(ToolCallRow {
                                id: response.id.as_str().into(),
                                name,
                                args,
                                response: Some(response.result.clone()),
                                expanded: false,
                            }));
                        }
                    }
                }
            }
        }

        Self(rows)
    }
}

impl From<&SavedChatHistory> for ChatRows {
    fn from(value: &SavedChatHistory) -> Self {
        Self::from_history(&value.history)
    }
}

/// What the engine is doing right now, mirrored into the header.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Phase {
    /// The engine is running its startup checks, which may prompt for first-run setup.
    Starting,
    Ready,
    Running,
    Resuming,
    Stopping,
    ShuttingDown,
    Ended,
}

impl Phase {
    /// Whether the engine can accept a new command in this state.
    fn accepts_commands(self) -> bool {
        matches!(self, Phase::Ready)
    }
}

/// Which pane the main area currently shows.
#[derive(Clone, Copy, PartialEq)]
enum Pane {
    Chat,
    Settings,
}

/// Channels connecting the GUI view to the background engine thread.
struct EngineChannels {
    cmd_tx: UnboundedSender<EngineCommand>,
    cancel_tx: UnboundedSender<()>,
    event_rx: UnboundedReceiver<UiEvent>,
}

/// The single-window application view.
struct ZqaApp {
    /// The query/command input box state.
    /// TODO: A nicety for users would be to go back to a conversation and have their
    /// input remembered.
    input_state: Entity<TextareaState>,
    suggestions: Option<Suggestions>,
    /// `TextareaState::replace` queues a change event even for a completed suggestion.
    accepting_suggestion: bool,
    /// Requests waiting behind the visible question card.
    pending_prompts: VecDeque<PromptRequest>,
    active_prompt: Option<Entity<PromptCard>>,
    prompt_subscription: Option<Subscription>,
    /// Transcript blocks, oldest first.
    rows: Vec<ChatRow>,
    /// Variable-height rows followed by the active progress indicators.
    transcript: ListState,
    /// Saved conversations loaded from the zqa state directory.
    conversation_history: Result<Vec<Arc<SavedChatHistory>>, zqa::state::StateError>,
    /// What the engine thread is doing right now.
    phase: Phase,
    exit_confirmation_open: bool,
    /// Whether a `/new` reset is in flight; the transcript clears only when the engine confirms it, so a failed
    /// save cannot lose the visible copy.
    pending_reset: bool,
    /// The current conversation's total token usage, shown under the input box. `TokenUsage` events
    /// carry one query's usage each and are added to this; it resets on `/new` and is replaced by the
    /// saved total when a conversation is resumed from the sidebar.
    usage: UsageMetadata,
    /// Tasks that have started and not completed, in the order they started. Cleared when a
    /// command ends, since the engine may not complete a task that a cancelled command started.
    progress: Vec<ProgressTask>,
    /// Which pane the main area shows.
    pane: Pane,
    /// Settings view synchronized with `config.toml`.
    settings: Entity<SettingsPane>,
    /// Whether the dark theme is active; toggled from the header.
    dark_theme: bool,
    /// Whether a left press on a drag surface is pending; consumed by the next mouse move to start a window drag.
    drag_armed: bool,
    /// Channel carrying commands to the engine thread.
    cmd_tx: UnboundedSender<EngineCommand>,
    /// Channel signalling the engine to cancel the in-flight command.
    cancel_tx: UnboundedSender<()>,
    /// Kept alive so the input subscription is not dropped.
    _subscriptions: Vec<Subscription>,
}

impl ZqaApp {
    fn new(
        channels: EngineChannels,
        dark_theme: bool,
        conversation_history: Result<Vec<Arc<SavedChatHistory>>, zqa::state::StateError>,
        config_path: Option<PathBuf>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) -> Self {
        let EngineChannels {
            cmd_tx,
            cancel_tx,
            event_rx,
        } = channels;
        let settings = cx.new(|cx| SettingsPane::new(config_path, cmd_tx.clone(), cx));
        let settings_observer = cx.observe(&settings, |_, _, cx| cx.notify());

        // A chat input: grows from one line up to six; Enter submits and Shift+Enter
        // inserts a newline (`submit_on_enter`).
        let input_state = cx.new(|cx| {
            TextareaState::new(window, cx)
                .auto_grow(1, 6)
                .submit_on_enter(true)
                .placeholder("Ask a question, or type /help")
        });

        Self::focus_input(&input_state, window, cx);
        let app = cx.entity().downgrade();
        window.on_window_should_close(cx, move |window, cx| {
            let _ = app.update(cx, |app, cx| app.request_exit(window, cx));
            false
        });

        let subscription = cx.subscribe_in(
            &input_state,
            window,
            |this, _, ev: &InputEvent, window, cx| match ev {
                InputEvent::PressEnter { shift: false, .. } => this.submit(window, cx),
                InputEvent::Change => {
                    if !std::mem::take(&mut this.accepting_suggestion) {
                        this.refresh_suggestions(cx);
                    }
                }
                InputEvent::Blur => this.dismiss_suggestions(cx),
                InputEvent::Focus | InputEvent::PressEnter { shift: true, .. } => {}
            },
        );
        let selection_observer = cx.observe(&input_state, |this, input, cx| {
            if let Some(menu) = &this.suggestions
                && menu.caret_moved(input.read(cx))
            {
                this.refresh_suggestions(cx);
            }
        });

        // Drain engine output on GPUI's executor and fold it into the transcript.
        cx.spawn_in(window, async move |this, cx| {
            let mut event_rx = event_rx;

            while let Some(event) = event_rx.next().await {
                let update = this.update_in(cx, |app, window, cx| {
                    match event {
                        UiEvent::Engine(event) => app.handle_engine_event(event, window, cx),
                        UiEvent::ShutdownComplete(Ok(())) | UiEvent::Done(Ok(false)) => {
                            window.remove_window();
                            cx.quit();
                        }
                        UiEvent::ShutdownComplete(Err(message)) => {
                            app.phase = Phase::Ready;
                            app.pane = Pane::Chat;
                            app.rows.push(ChatRow::Failed(message.into()));
                            Self::focus_input(&app.input_state, window, cx);
                        }
                        UiEvent::Started => {
                            app.clear_prompts();
                            app.progress.clear();
                            app.settings
                                .update(cx, |pane, cx| pane.reconcile_after_engine_start(cx));
                            Self::focus_input(&app.input_state, window, cx);

                            if app.phase == Phase::Starting {
                                app.phase = Phase::Ready;
                            }
                        }
                        UiEvent::ConfigReloaded(result) => {
                            app.settings.update(cx, |pane, cx| {
                                pane.handle_engine_reload_result(result, cx);
                            });
                        }
                        UiEvent::Done(result) => {
                            app.clear_prompts();
                            app.progress.clear();
                            Self::interrupt_tool_calls(&mut app.rows, &app.transcript);
                            Self::focus_input(&app.input_state, window, cx);

                            if app.phase != Phase::ShuttingDown {
                                app.phase = Phase::Ready;
                            }

                            let refresh_history = app.pending_reset && result.is_ok();
                            Self::finish_command(&mut app.rows, &mut app.pending_reset, result);
                            if refresh_history {
                                app.transcript.reset(0);
                                app.usage = UsageMetadata::default();
                                app.conversation_history = Self::load_conversation_history();
                            }
                        }
                        UiEvent::ConversationResumed(result) => {
                            app.clear_prompts();
                            app.progress.clear();
                            Self::focus_input(&app.input_state, window, cx);

                            if app.phase != Phase::ShuttingDown {
                                app.phase = Phase::Ready;
                            }

                            match result {
                                Ok(conversation) => {
                                    app.rows = ChatRows::from(conversation.as_ref()).0;
                                    app.transcript.reset_with_uniform_height(
                                        app.rows.len(),
                                        ESTIMATED_ROW_HEIGHT,
                                    );
                                    app.usage = conversation.usage;
                                    app.pane = Pane::Chat;
                                    app.conversation_history = Self::load_conversation_history();
                                }
                                Err(message) => app.rows.push(ChatRow::Failed(message.into())),
                            }
                        }
                        UiEvent::Cancelled => {
                            app.clear_prompts();
                            app.progress.clear();
                            Self::interrupt_tool_calls(&mut app.rows, &app.transcript);
                            Self::focus_input(&app.input_state, window, cx);

                            if app.phase != Phase::ShuttingDown {
                                app.phase = Phase::Ready;
                            }

                            // A cancelled reset may or may not have taken effect engine-side; keeping the transcript
                            // is the conservative reading.
                            app.pending_reset = false;
                            Self::fold_stderr(&mut app.rows, "(cancelled)");
                        }
                    }
                    app.transcript.scroll_to_end();
                    cx.notify();
                });
                if update.is_err() {
                    break;
                }
            }

            // The loop ends when every event sender is dropped, i.e. the engine thread has
            // exited. Reflect that in the UI so input is disabled rather than silently
            // accepted into a dead channel.
            let _ = this.update(cx, |app, cx| {
                app.clear_prompts();
                app.progress.clear();
                app.phase = Phase::Ended;
                cx.notify();
            });
        })
        .detach();

        let transcript = ListState::new(0, ListAlignment::Top, px(300.));
        transcript.set_follow_mode(FollowMode::Tail);

        Self {
            input_state,
            suggestions: None,
            accepting_suggestion: false,
            pending_prompts: VecDeque::new(),
            active_prompt: None,
            prompt_subscription: None,
            rows: Vec::new(),
            transcript,
            conversation_history,
            phase: Phase::Starting,
            exit_confirmation_open: false,
            pending_reset: false,
            usage: UsageMetadata::default(),
            progress: Vec::new(),
            pane: Pane::Chat,
            settings,
            dark_theme,
            drag_armed: false,
            cmd_tx,
            cancel_tx,
            _subscriptions: vec![subscription, selection_observer, settings_observer],
        }
    }

    /// Add a collapsed panel for a tool call that has started running.
    fn start_tool_call(rows: &mut Vec<ChatRow>, id: String, name: String, args: Value) {
        rows.push(ChatRow::ToolCall(ToolCallRow {
            id: id.into(),
            name: name.into(),
            args,
            response: None,
            expanded: false,
        }));
    }

    /// Record a tool's response on the panel its `ToolCall` opened.
    ///
    /// The engine sends the response with the call's ID, so the panel is found by ID; parallel tool
    /// calls can finish in any order. A response with no matching running call still gets its own
    /// panel, with no arguments, so the result is not lost.
    fn finish_tool_call(
        rows: &mut Vec<ChatRow>,
        transcript: &ListState,
        id: String,
        name: String,
        response: Result<Value, String>,
    ) {
        for (ix, row) in rows.iter_mut().enumerate().rev() {
            if let ChatRow::ToolCall(call) = row
                && call.id == id
                && call.response.is_none()
            {
                call.finish(response, ix, transcript);
                return;
            }
        }

        rows.push(ChatRow::ToolCall(ToolCallRow {
            id: id.into(),
            name: name.into(),
            args: Value::Null,
            response: Some(response),
            expanded: false,
        }));
    }

    /// Finish the tool panels that are still running when a command ends.
    ///
    /// A cancelled command, or one that fails while a tool runs, never sends a `ToolResponse` for
    /// the calls in flight, so their panels would keep spinning. This marks them failed with a
    /// message saying the command ended first. Panels that already have a response are unchanged.
    ///
    /// # Arguments
    ///
    /// * `rows` - The transcript rows to update.
    /// * `transcript` - The list that caches their heights.
    fn interrupt_tool_calls(rows: &mut [ChatRow], transcript: &ListState) {
        for (ix, row) in rows.iter_mut().enumerate() {
            if let ChatRow::ToolCall(call) = row
                && call.response.is_none()
            {
                call.finish(Err(INTERRUPTED_TOOL_CALL.into()), ix, transcript);
            }
        }
    }

    /// Keep input requests in arrival order without blocking the GUI event consumer.
    fn queue_prompt(&mut self, event: EngineEvent, window: &mut Window, cx: &mut Context<Self>) {
        if !matches!(self.phase, Phase::Running | Phase::Starting) {
            return;
        }

        match PromptRequest::from_event(event) {
            Ok(request) => self.pending_prompts.push_back(request),
            Err(error) => {
                self.rows.push(ChatRow::Failed(error.to_string().into()));
                self.request_stop(cx);
                return;
            }
        }

        self.pane = Pane::Chat;
        self.show_next_prompt(window, cx);
    }

    /// Focus the next live request. Each card owns a fresh editor so secret input and undo
    /// history cannot leak into a subsequent prompt or the chat composer.
    fn show_next_prompt(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.active_prompt.is_some() {
            return;
        }

        while let Some(request) = self.pending_prompts.pop_front() {
            if request.is_closed() {
                continue;
            }

            let card = cx.new(|cx| PromptCard::new(request, window, cx));
            self.prompt_subscription = Some(cx.subscribe_in(
                &card,
                window,
                |this, card, event: &PromptEvent, window, cx| {
                    if this.active_prompt.as_ref() != Some(card) {
                        return;
                    }

                    match event {
                        PromptEvent::Submitted => {
                            this.active_prompt = None;
                            this.prompt_subscription = None;
                            this.show_next_prompt(window, cx);

                            if this.active_prompt.is_none() {
                                Self::focus_input(&this.input_state, window, cx);
                            }
                        }
                        PromptEvent::Cancelled => this.request_stop(cx),
                    }

                    cx.notify();
                },
            ));
            window.focus(&card.read(cx).focus_handle(cx), cx);
            self.active_prompt = Some(card);
            break;
        }
    }

    /// Discard unanswered requests and their editors when the command ends or is cancelled.
    fn clear_prompts(&mut self) {
        self.prompt_subscription = None;
        self.active_prompt = None;
        self.pending_prompts.clear();
    }

    fn handle_engine_event(
        &mut self,
        event: EngineEvent,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        // Several events can arrive before layout. The last row may grow and new rows
        // may replace progress indicators, then scroll offscreen before GPUI draws them.
        let tail = self.rows.len().saturating_sub(1);
        let count = self.transcript.item_count();
        if tail < count {
            self.transcript.remeasure_items(tail..count);
        }

        match event {
            EngineEvent::Text { message } => {
                Self::fold_stdout(&mut self.rows, &message);
            }
            EngineEvent::Reasoning { message } => {
                self.rows.extend(ChatRow::reasoning(&message));
            }
            EngineEvent::StyledText { spans } => {
                Self::fold_styled(&mut self.rows, &spans);
            }
            EngineEvent::StatusUpdate { message } => {
                Self::fold_stderr(&mut self.rows, &message);
            }
            EngineEvent::Warning { message } => {
                Self::fold_styled(
                    &mut self.rows,
                    &[StyledSpan {
                        text: message,
                        style: TextStyle::Warning,
                    }],
                );
            }
            EngineEvent::Error { message } => {
                self.rows.push(ChatRow::Failed(message.into()));
            }
            EngineEvent::ToolCall { id, name, args } => {
                Self::start_tool_call(&mut self.rows, id, name, args);
            }
            EngineEvent::ToolResponse { id, name, response } => {
                Self::finish_tool_call(&mut self.rows, &self.transcript, id, name, response);
            }
            EngineEvent::TokenUsage { usage } => {
                self.usage += usage;
            }
            EngineEvent::ProgressStart { id, label, total } => {
                Self::start_progress(&mut self.progress, id, label, total);
            }
            EngineEvent::ProgressUpdate { id, completed } => {
                if let Some(task) = self.progress.iter_mut().find(|task| task.id == id) {
                    task.completed = completed;
                }
            }
            EngineEvent::ProgressComplete { id } => {
                self.progress.retain(|task| task.id != id);
            }
            request @ (EngineEvent::Confirm { .. }
            | EngineEvent::Choose { .. }
            | EngineEvent::Line { .. }
            | EngineEvent::Secret { .. }) => {
                self.queue_prompt(request, window, cx);
            }
            _ => {
                // EngineEvent is non_exhaustive across crate boundaries.
            }
        }
    }

    /// Add a task that has started. A task that reuses a running task's ID replaces it, as in the
    /// CLI, so a restarted task doesn't show twice.
    fn start_progress(
        tasks: &mut Vec<ProgressTask>,
        id: String,
        label: String,
        total: Option<u64>,
    ) {
        tasks.retain(|task| task.id != id);
        tasks.push(ProgressTask {
            id,
            label: label.into(),
            total,
            completed: 0,
        });
    }

    /// Load saved conversations for the sidebar.
    ///
    /// # Returns
    ///
    /// Saved conversations in reverse chronological order, or a displayable error.
    fn load_conversation_history() -> Result<Vec<Arc<SavedChatHistory>>, zqa::state::StateError> {
        zqa::state::get_conversation_history().map(|history| {
            history
                .unwrap_or_default()
                .into_iter()
                .map(Arc::new)
                .collect()
        })
    }

    /// Fold a chunk of command stdout into the transcript.
    ///
    /// Chunks append to the trailing answer row so one command renders as a single bubble; a whitespace-only
    /// chunk before any answer text is dropped rather than opening an empty row.
    fn fold_stdout(rows: &mut Vec<ChatRow>, text: &str) {
        if let Some(ChatRow::Answer(existing)) = rows.last_mut() {
            existing.push_str(text);
            return;
        }
        if !text.trim().is_empty() {
            rows.push(ChatRow::Answer(text.to_string()));
        }
    }

    /// Fold a styled block of text into the transcript.
    ///
    /// A block that is all `Secondary` text, such as a timing, joins the muted status lines like
    /// other engine status does. Anything else becomes its own [`ChatRow::Styled`] row.
    fn fold_styled(rows: &mut Vec<ChatRow>, spans: &[StyledSpan]) {
        if spans
            .iter()
            .all(|span| matches!(span.style, TextStyle::Secondary))
        {
            let text: String = spans.iter().map(|span| span.text.as_str()).collect();
            Self::fold_stderr(rows, &text);
            return;
        }

        let (text, styles) = Self::layout_spans(spans);
        if !text.is_empty() {
            rows.push(ChatRow::Styled(text, styles));
        }
    }

    /// Join `spans` into one string and record where each non-plain span lies in it.
    ///
    /// Trailing whitespace is trimmed, as for answer rows, and ranges are cut to the trimmed text.
    /// Plain spans get no range, since they use the row's default style.
    ///
    /// # Returns
    ///
    /// The joined text, and the byte range and style of each non-plain span, in order.
    fn layout_spans(spans: &[StyledSpan]) -> (String, Vec<(Range<usize>, TextStyle)>) {
        let mut text = String::new();
        let mut styles = Vec::new();

        for span in spans {
            let start = text.len();
            text.push_str(&span.text);

            if !matches!(span.style, TextStyle::Plain) {
                styles.push((start..text.len(), span.style));
            }
        }

        text.truncate(text.trim_end().len());
        let len = text.len();
        let styles = styles
            .into_iter()
            .map(|(range, style)| (range.start..range.end.min(len), style))
            .filter(|(range, _)| !range.is_empty())
            .collect();

        (text, styles)
    }

    /// Fold stderr lines (timings, warnings) into the transcript.
    ///
    /// Consecutive lines merge into one muted block; stdout arriving between them splits them again, which
    /// preserves chronological order.
    fn fold_stderr(rows: &mut Vec<ChatRow>, text: &str) {
        for line in text.lines().filter(|line| !line.trim().is_empty()) {
            match rows.last_mut() {
                Some(ChatRow::Status(existing)) => {
                    existing.push('\n');
                    existing.push_str(line);
                }
                _ => rows.push(ChatRow::Status(line.to_string())),
            }
        }
    }

    /// Record a dispatched command in the transcript state.
    ///
    /// `/new` is a reset rather than a conversational turn: it is not echoed as a user bubble, and it only
    /// arms the deferred reset that [`Self::finish_command`] commits or drops.
    fn record_command(rows: &mut Vec<ChatRow>, pending_reset: &mut bool, command: &str) {
        if command == "/new" {
            *pending_reset = true;
        } else {
            rows.push(ChatRow::User(command.into()));
        }
    }

    /// Apply a finished command's result to the transcript and any pending reset.
    ///
    /// A pending `/new` reset is committed only on success: if the engine could not save the old conversation,
    /// the failure surfaces as a [`ChatRow::Failed`] next to the retained transcript instead of silently
    /// discarding it.
    fn finish_command(
        rows: &mut Vec<ChatRow>,
        pending_reset: &mut bool,
        result: Result<bool, String>,
    ) {
        if result.is_ok() && *pending_reset {
            rows.clear();
        }
        *pending_reset = false;
        if let Err(msg) = result {
            rows.push(ChatRow::Failed(msg.into()));
        }
    }

    /// Send a command to the engine thread.
    ///
    /// # Arguments
    ///
    /// * `command` - The raw input text; trimmed before dispatch.
    ///
    /// # Returns
    ///
    /// Whether the command was dispatched; false when it is empty or the engine is busy or ended.
    fn dispatch(&mut self, command: String, cx: &mut Context<Self>) -> bool {
        let command = command.trim().to_string();
        if command.is_empty() || !self.phase.accepts_commands() {
            return false;
        }

        // `/new` starts a fresh engine conversation, so the visible transcript restarts with it. The reset
        // is deferred until the engine confirms it, and the command itself is not echoed; see [`record_command`]
        // and [`finish_command`].
        Self::record_command(&mut self.rows, &mut self.pending_reset, &command);

        self.suggestions = None;
        self.phase = Phase::Running;
        let _ = self.cmd_tx.send(EngineCommand::Dispatch(command));
        self.transcript.scroll_to_end();
        cx.notify();
        true
    }

    /// Read the input box, dispatch its contents, and reset the input.
    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let command = self.input_state.read(cx).value().to_string();
        if !self.dispatch(command, cx) {
            return;
        }

        self.input_state
            .update(cx, |state, cx| state.set_value("", window, cx));
        Self::focus_input(&self.input_state, window, cx);
    }

    /// Focus the chat input.
    fn focus_input(state: &Entity<TextareaState>, window: &mut Window, cx: &mut Context<Self>) {
        let handle = state.read(cx).focus_handle(cx);
        window.focus(&handle, cx);
    }

    /// Ask the engine to cancel the in-flight command.
    ///
    /// `phase` moves to `Stopping` immediately so further clicks and submissions are rejected, and returns
    /// to `Ready` only when the engine confirms with [`UiEvent::Cancelled`] (or [`UiEvent::Done`] if the
    /// command finished first).
    ///
    /// Startup can't be cancelled, but dropping its prompts' reply senders ends any first-run setup
    /// with an error, and startup then finishes with [`UiEvent::Started`].
    fn request_stop(&mut self, cx: &mut Context<Self>) {
        match self.phase {
            Phase::Starting => self.clear_prompts(),
            Phase::Running => {
                let _ = self.cancel_tx.send(());
                self.phase = Phase::Stopping;
                self.clear_prompts();
            }
            _ => return,
        }

        cx.notify();
    }

    /// Confirm interruption of active work, then request a save before exiting.
    ///
    /// Repeated close requests share one dialog. Dismissing it leaves the engine untouched;
    /// accepting it starts shutdown, but the app stays open until the engine acknowledges saving.
    fn request_exit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.exit_confirmation_open || self.phase == Phase::ShuttingDown {
            return;
        }

        if matches!(self.phase, Phase::Ready | Phase::Ended) {
            self.begin_shutdown(cx);
            return;
        }

        self.exit_confirmation_open = true;
        let answer = window.prompt(
            PromptLevel::Warning,
            "Quit while work is in progress?",
            Some("The unfinished operation may be interrupted and its answer lost. Completed conversation history will be saved before quitting."),
            &[PromptButton::cancel("Keep working"), PromptButton::new("Quit")],
            cx,
        );
        cx.spawn(async move |this, cx| {
            let answer = answer.await;
            let _ = this.update(cx, |this, cx| {
                this.exit_confirmation_open = false;

                if answer == Ok(1) {
                    this.begin_shutdown(cx);
                }

                cx.notify();
            });
        })
        .detach();
    }

    /// Stop active dispatch and queue shutdown. Save failures leave the engine available for retry.
    fn begin_shutdown(&mut self, cx: &mut Context<Self>) {
        if self.phase == Phase::Ended {
            cx.quit();
            return;
        }

        if self.cmd_tx.send(EngineCommand::Shutdown).is_err() {
            self.rows.push(ChatRow::Failed(
                "The engine is unavailable; could not save before exit.".into(),
            ));
            self.pane = Pane::Chat;
            cx.notify();
            return;
        }

        self.phase = Phase::ShuttingDown;
        self.clear_prompts();
        cx.notify();
    }

    /// Make a pane's top strip drag the window, with double-click to zoom.
    ///
    /// The press is armed on mouse down and consumed by the next mouse move, mirroring gpui-component's
    /// `TitleBar`: starting the drag directly from mouse down makes macOS delay clicks while it disambiguates
    /// double clicks.
    fn make_draggable(&mut self, surface: Stateful<Div>, cx: &mut Context<Self>) -> Stateful<Div> {
        surface
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(|this, _, window, cx| {
                    // A control that took the press, such as a `Button`, prevents the default; its
                    // click must not become a window move on the smallest motion.
                    this.drag_armed = !window.default_prevented();
                    GlobalState::suppress_text_selection(cx);
                    cx.stop_propagation();
                }),
            )
            .on_mouse_up(
                MouseButton::Left,
                cx.listener(|this, _, _, _| {
                    this.drag_armed = false;
                }),
            )
            .on_mouse_move(cx.listener(|this, event: &MouseMoveEvent, window, cx| {
                // The release can land outside the strip; a later hover must not move the window.
                if event.pressed_button != Some(MouseButton::Left) {
                    this.drag_armed = false;
                    return;
                }
                if this.drag_armed {
                    this.drag_armed = false;
                    TextSelection::end(window, cx);
                    cx.stop_active_drag(window);
                    window.start_window_move();
                }
            }))
            .when(cfg!(target_os = "macos"), |this| {
                this.on_double_click(|_, window, _| window.titlebar_double_click())
            })
            .when(cfg!(target_os = "linux"), |this| {
                this.on_double_click(|_, window, _| window.zoom_window())
            })
    }

    /// Render the translucent sidebar: brand row, command items, settings.
    fn render_sidebar(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let conversation_history = self.render_conversation_history(cx);
        let window_controls = Self::render_window_controls(window);
        let brand = self.make_draggable(
            div()
                .id("brand-drag")
                .flex()
                .items_center()
                .justify_between()
                .h(TITLE_BAR_HEIGHT)
                .pl(TRAFFIC_LIGHT_INSET)
                .flex_shrink_0()
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("zqa"),
                )
                .child(window_controls),
            cx,
        );

        v_flex()
            .w(SIDEBAR_WIDTH)
            .h_full()
            .flex_shrink_0()
            .bg(cx.theme().background.opacity(0.72))
            .border_r_1()
            .border_color(cx.theme().border)
            .child(brand)
            .child(
                v_flex()
                    .flex_1()
                    .min_h_0()
                    .p_2()
                    .gap_1()
                    .child(self.sidebar_item(
                        "sb-new",
                        Some(IconName::Plus),
                        "New chat",
                        SidebarAction::Run("/new"),
                        cx,
                    ))
                    .child(
                        div()
                            .px_2()
                            .pt_2()
                            .pb_1()
                            .text_size(px(11.))
                            .font_weight(FontWeight::MEDIUM)
                            .text_color(cx.theme().muted_foreground)
                            .child("History"),
                    )
                    .child(conversation_history),
            )
            .child(div().p_2().child(self.sidebar_item(
                "sb-settings",
                Some(IconName::Settings),
                "Settings",
                SidebarAction::ToggleSettings,
                cx,
            )))
            .into_any_element()
    }

    /// Render the min/zoom/close cluster on Linux, where the window manager draws no
    /// controls for client-decorated windows. Empty on other platforms.
    ///
    /// `use<>` keeps the returned element `'static`: edition 2024 return-position
    /// `impl Trait` otherwise captures the `window` borrow, which would pin it for
    /// the rest of the caller.
    fn render_window_controls(window: &mut Window) -> impl IntoElement + use<> {
        let client_decorated = cfg!(target_os = "linux")
            && matches!(window.window_decorations(), Decorations::Client { .. });

        h_flex()
            .gap_1()
            .pr_2()
            // Clicks on the controls must not start a window drag.
            .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
            .when(client_decorated, |this| {
                this.child(
                    Button::new("win-minimize")
                        .ghost()
                        .small()
                        .compact()
                        .icon(IconName::Minus)
                        .on_click(|_, window, _| window.minimize_window()),
                )
                .child(
                    Button::new("win-zoom")
                        .ghost()
                        .small()
                        .compact()
                        .icon(IconName::Maximize)
                        .on_click(|_, window, _| window.zoom_window()),
                )
                .child(
                    Button::new("win-close")
                        .ghost()
                        .small()
                        .compact()
                        .icon(IconName::Close)
                        .on_click(|_, window, cx| {
                            window.dispatch_action(Box::new(CloseWindow), cx);
                        }),
                )
            })
    }

    /// Render one sidebar command row.
    fn sidebar_item(
        &mut self,
        id: &'static str,
        icon: Option<IconName>,
        label: &'static str,
        action: SidebarAction,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let is_settings = matches!(&action, SidebarAction::ToggleSettings);
        let selected = is_settings && self.pane == Pane::Settings;
        let badge = is_settings && self.settings.read(cx).is_dirty();

        // The settings toggle is pure UI and works in any engine state; commands need
        // a live engine.
        let enabled = is_settings || self.phase.accepts_commands();

        let mut el = div()
            .id(id)
            .test_support()
            .flex()
            .items_center()
            .gap_2()
            .rounded_md()
            .px_2()
            .py_1()
            .text_size(px(13.))
            .when(selected, |this| this.bg(cx.theme().sidebar_accent))
            .when(enabled, |this| {
                this.text_color(cx.theme().foreground)
                    .hover(|style| style.bg(cx.theme().sidebar_accent))
            })
            .when(!enabled, |this| {
                this.text_color(cx.theme().muted_foreground).opacity(0.6)
            });

        if let Some(icon) = icon {
            el = el
                .child(
                    Icon::new(icon)
                        .small()
                        .text_color(cx.theme().muted_foreground),
                )
                .child(div().flex_1().child(label))
                .when(badge, |this| {
                    this.child(div().size(px(6.)).rounded_full().bg(cx.theme().warning))
                })
                .on_click(cx.listener(move |this, _, _, cx| {
                    if !enabled {
                        return;
                    }
                    this.execute_sidebar_action(&action, cx);
                }))
        }

        el
    }

    /// Apply a sidebar action after its enabled state has been checked.
    fn execute_sidebar_action(&mut self, action: &SidebarAction, cx: &mut Context<Self>) {
        self.dismiss_suggestions(cx);

        match action {
            SidebarAction::Run(command) => {
                self.pane = Pane::Chat;
                self.dispatch((*command).to_string(), cx);
            }
            SidebarAction::ResumeConversation(conversation) => {
                self.pane = Pane::Chat;
                self.phase = Phase::Resuming;
                let _ = self
                    .cmd_tx
                    .send(EngineCommand::ResumeConversation(Arc::clone(conversation)));
                cx.notify();
            }
            SidebarAction::ToggleSettings => {
                self.pane = match self.pane {
                    Pane::Settings => Pane::Chat,
                    Pane::Chat => {
                        self.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
                        Pane::Settings
                    }
                };
                cx.notify();
            }
        }
    }

    /// Render the saved conversation list or its empty/error state.
    fn render_conversation_history(&self, cx: &mut Context<Self>) -> AnyElement {
        match &self.conversation_history {
            Ok(history) if history.is_empty() => div()
                .px_2()
                .py_1()
                .text_size(px(11.))
                .text_color(cx.theme().muted_foreground)
                .child("No saved conversations yet.")
                .into_any_element(),
            Ok(history) => div()
                .id("conversation-history")
                .flex_1()
                .min_h_0()
                .overflow_y_scrollbar()
                .child(v_flex().gap_1().children(history.iter().enumerate().map(
                    |(index, conversation)| {
                        Self::conversation_history_item(index, conversation, cx)
                    },
                )))
                .into_any_element(),
            Err(error) => div()
                .px_2()
                .py_1()
                .text_size(px(11.))
                .text_color(cx.theme().danger)
                .child(SharedString::from(format!(
                    "Failed to load history: {error}"
                )))
                .into_any_element(),
        }
    }

    /// Render one saved conversation's title and latest text preview.
    fn conversation_history_item(
        index: usize,
        conversation: &Arc<SavedChatHistory>,
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let title: SharedString = conversation.title.clone().into();
        let preview: SharedString = conversation
            .preview()
            .unwrap_or("No text messages")
            .to_owned()
            .into();
        let action = SidebarAction::ResumeConversation(Arc::clone(conversation));

        div()
            .id(("history-item", index))
            .flex()
            .items_center()
            .rounded_md()
            .px_2()
            .py_1()
            .text_color(cx.theme().foreground)
            .hover(|style| style.bg(cx.theme().sidebar_accent))
            .child(
                v_flex()
                    .w_full()
                    .min_w_0()
                    .child(
                        div()
                            .text_size(px(13.))
                            .font_weight(FontWeight::MEDIUM)
                            .truncate()
                            .child(title),
                    )
                    .child(
                        div()
                            .text_size(px(11.))
                            .text_color(cx.theme().muted_foreground)
                            .truncate()
                            .child(preview),
                    ),
            )
            .on_click(cx.listener(move |this, _, _, cx| {
                if this.phase.accepts_commands() {
                    this.execute_sidebar_action(&action, cx);
                }
            }))
    }

    /// Render the main pane: header plus the active pane's body.
    fn render_main(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let body = match self.pane {
            Pane::Chat => v_flex()
                .flex_1()
                .min_h_0()
                .child(self.render_transcript(cx))
                .when_some(self.active_prompt.clone(), |body, prompt| {
                    body.child(
                        div()
                            .flex_shrink_0()
                            .px_4()
                            .pb_2()
                            .flex()
                            .justify_center()
                            .child(div().w_full().max_w(CONTENT_WIDTH).child(prompt)),
                    )
                })
                .child(self.render_dock(cx))
                .into_any_element(),
            Pane::Settings => self.settings.clone().into_any_element(),
        };

        v_flex()
            .flex_1()
            .min_w_0()
            .h_full()
            // Opaque over the window vibrancy; only the sidebar is translucent.
            .bg(cx.theme().background)
            .child(self.render_header(window, cx))
            .child(body)
            .into_any_element()
    }

    /// Render the main pane's draggable header: engine phase on the left, theme
    /// toggle on the right.
    ///
    /// The settings pane hides the app sidebar, so its header takes over the sidebar's
    /// title-bar duties: it clears the macOS traffic lights and draws the Linux window controls.
    fn render_header(&mut self, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let in_settings = self.pane == Pane::Settings;
        let lead = if in_settings {
            let dirty = self.settings.read(cx).is_dirty();

            // A pane title instead of engine state while settings are up.
            h_flex()
                .gap_2()
                .items_center()
                .child(
                    Button::new("settings-back")
                        .ghost()
                        .small()
                        .icon(IconName::ChevronLeft)
                        .label("Back")
                        .on_click(cx.listener(|this, _, _, cx| {
                            this.execute_sidebar_action(&SidebarAction::ToggleSettings, cx);
                        })),
                )
                .child(
                    div()
                        .text_size(px(13.))
                        .font_weight(FontWeight::SEMIBOLD)
                        .child("Settings"),
                )
                .when(dirty, |this| {
                    this.child(
                        div()
                            .text_size(px(11.))
                            .text_color(cx.theme().warning)
                            .child("Unsaved changes"),
                    )
                })
                .into_any_element()
        } else {
            let (dot, label) = match self.phase {
                Phase::Starting => (cx.theme().info, "Starting"),
                Phase::Ready => (cx.theme().success, "Ready"),
                Phase::Running => (cx.theme().info, "Working"),
                Phase::Resuming => (cx.theme().info, "Resuming"),
                Phase::Stopping => (cx.theme().warning, "Stopping"),
                Phase::ShuttingDown => (cx.theme().warning, "Saving before exit"),
                Phase::Ended => (cx.theme().muted_foreground, "Session ended"),
            };
            h_flex()
                .gap_2()
                .items_center()
                .child(div().size_2().rounded_full().bg(dot))
                .child(
                    div()
                        .text_size(px(12.))
                        .text_color(cx.theme().muted_foreground)
                        .child(label),
                )
                .into_any_element()
        };

        let toggle = Button::new("toggle-theme")
            .accessibility_label("Toggle color theme")
            .ghost()
            .small()
            .compact()
            .icon(if self.dark_theme {
                IconName::Sun
            } else {
                IconName::Moon
            })
            .on_click(cx.listener(|this, _, window, cx| {
                let mode = if this.dark_theme {
                    ThemeMode::Light
                } else {
                    ThemeMode::Dark
                };
                this.dark_theme = !this.dark_theme;
                Theme::change(mode, Some(window), cx);
            }));

        let header = div()
            .id("header-drag")
            .flex()
            .items_center()
            .justify_between()
            .h(TITLE_BAR_HEIGHT)
            .px_3()
            .when(in_settings && cfg!(target_os = "macos"), |this| {
                this.pl(TRAFFIC_LIGHT_INSET)
            })
            .flex_shrink_0()
            .child(lead)
            // Clicks on the toggle must not start a window drag.
            .child(
                h_flex()
                    .items_center()
                    .on_mouse_down(MouseButton::Left, |_, _, cx| cx.stop_propagation())
                    .child(toggle)
                    .when(in_settings, |this| {
                        this.child(Self::render_window_controls(window))
                    }),
            );

        self.make_draggable(header, cx).into_any_element()
    }

    /// Render the scrolling transcript of conversation turns.
    fn render_transcript(&self, cx: &Context<Self>) -> AnyElement {
        let busy = matches!(
            self.phase,
            Phase::Starting
                | Phase::Running
                | Phase::Resuming
                | Phase::Stopping
                | Phase::ShuttingDown
        );

        let count = self.rows.len() + if busy { self.progress.len() + 1 } else { 0 };
        let previous = self.transcript.item_count();

        // GPUI remeasures visible rows during layout. Event handlers invalidate changed
        // offscreen rows, so only the change in list length needs a splice here.
        if previous != count {
            let shared = previous.min(count);
            self.transcript.splice(shared..previous, count - shared);
        }

        let frame = div().flex_1().min_h_0().relative();
        if count == 0 {
            return frame
                .id("transcript")
                .flex()
                .items_center()
                .justify_center()
                .overflow_y_scrollbar()
                .child(self.render_welcome(cx))
                .into_any_element();
        }

        let items = list(
            self.transcript.clone(),
            cx.processor(move |app, ix, _, cx| {
                let content = if let Some(row) = app.rows.get(ix) {
                    Self::render_row(ix, row, cx)
                } else if ix + 1 < count {
                    let task_ix = ix - app.rows.len();
                    Self::render_progress(task_ix, &app.progress[task_ix], cx)
                } else {
                    app.render_busy(cx)
                };

                div()
                    .w_full()
                    .flex()
                    .justify_center()
                    .child(
                        div()
                            .w_full()
                            .max_w(CONTENT_WIDTH)
                            .px_2()
                            .pt_3()
                            .when(ix == 0, |row| row.pt_4())
                            .when(ix + 1 == count, |row| row.pb_4())
                            .child(content),
                    )
                    .into_any_element()
            }),
        )
        .size_full();

        // A width change (including the first layout) clears GPUI's height hints. Without
        // them, the scrollbar can only reach rows that have already been measured.
        let state = self.transcript.clone();
        let width = state.viewport_bounds().size.width;

        frame
            .child(ScrollBounce::new(
                "transcript-bounce",
                &self.transcript,
                items,
            ))
            .on_children_prepainted(move |_, _, _| {
                if state.viewport_bounds().size.width != width {
                    state.clone().with_uniform_item_height(ESTIMATED_ROW_HEIGHT);
                }
            })
            .id("transcript")
            .vertical_scrollbar(&self.transcript)
            .test_support()
            .into_any_element()
    }

    /// Render the last row after any active progress tasks.
    fn render_busy(&self, cx: &Context<Self>) -> AnyElement {
        h_flex()
            .w_full()
            .items_center()
            .gap_2()
            .child(Spinner)
            .child(
                div()
                    .text_size(px(13.))
                    .text_color(cx.theme().muted_foreground)
                    .child(match self.phase {
                        Phase::Starting => "Starting...",
                        Phase::Resuming => "Resuming...",
                        Phase::Stopping => "Stopping...",
                        Phase::ShuttingDown => "Saving before exit...",
                        _ => "Working...",
                    }),
            )
            .into_any_element()
    }

    /// Render a running task: a spinner and its label when the amount of work is unknown, or its
    /// label, a `completed / total` count and a progress bar when it is known.
    fn render_progress(ix: usize, task: &ProgressTask, cx: &Context<Self>) -> AnyElement {
        let label = div()
            .flex_1()
            .text_size(px(13.))
            .text_color(cx.theme().muted_foreground)
            .child(task.label.clone());

        let Some(total) = task.total else {
            return h_flex()
                .w_full()
                .items_center()
                .gap_2()
                .child(Spinner)
                .child(label)
                .into_any_element();
        };

        // An empty task has nothing left to do, so it shows as full.
        let percent = if total == 0 {
            100.0
        } else {
            task.completed as f32 / total as f32 * 100.0
        };

        v_flex()
            .w_full()
            .gap_1()
            .child(
                h_flex().w_full().items_center().gap_2().child(label).child(
                    div()
                        .text_size(px(12.))
                        .text_color(cx.theme().muted_foreground)
                        .child(format!(
                            "{} / {}",
                            format_count(task.completed),
                            format_count(total)
                        )),
                ),
            )
            .child(Progress::new(("progress", ix)).value(percent))
            .into_any_element()
    }

    /// Render one transcript block. `ix` is the row's index in `self.rows`, which interactive rows
    /// use for their element IDs and to find themselves again when clicked.
    fn render_row(ix: usize, row: &ChatRow, cx: &Context<Self>) -> AnyElement {
        match row {
            ChatRow::User(text) => h_flex()
                .w_full()
                .justify_end()
                .child(
                    div()
                        .max_w(rems(36.))
                        .rounded_xl()
                        .bg(cx.theme().secondary)
                        .text_color(cx.theme().secondary_foreground)
                        .px_3()
                        .py_2()
                        .text_size(px(13.))
                        .whitespace_normal()
                        .child(text.clone()),
                )
                .into_any_element(),
            ChatRow::Answer(text) => div()
                .w_full()
                .text_size(px(14.))
                .line_height(rems(1.45))
                .whitespace_normal()
                .child(text.trim_end().to_string())
                .into_any_element(),
            ChatRow::Styled(text, styles) => {
                let lines = Self::styled_lines(text).into_iter().map(|line| match line {
                    StyledLine::Text(segment) if segment.is_empty() => {
                        div().h(rems(1.45)).into_any_element()
                    }
                    StyledLine::Text(segment) => {
                        Self::styled_segment(text, styles, segment, cx).into_any_element()
                    }
                    StyledLine::Columns(first, rest) => h_flex()
                        .w_full()
                        .items_start()
                        .child(
                            div()
                                .w(STYLED_FIRST_COLUMN_WIDTH)
                                .flex_shrink_0()
                                .child(Self::styled_segment(text, styles, first, cx)),
                        )
                        .child(
                            div()
                                .flex_1()
                                .child(Self::styled_segment(text, styles, rest, cx)),
                        )
                        .into_any_element(),
                });

                v_flex()
                    .w_full()
                    .text_size(px(14.))
                    .line_height(rems(1.45))
                    .whitespace_normal()
                    .children(lines)
                    .into_any_element()
            }
            ChatRow::Reasoning(text) => div()
                .w_full()
                .border_l_2()
                .border_color(cx.theme().border)
                .pl_3()
                .text_size(px(12.))
                .line_height(rems(1.35))
                .text_color(cx.theme().muted_foreground)
                .whitespace_normal()
                .child(text.clone())
                .into_any_element(),
            ChatRow::ToolCall(call) => Self::render_tool_call(ix, call, cx),
            // Left-aligned with answers: status lines include long tool arguments, which read
            // badly centered.
            ChatRow::Status(lines) => div()
                .w_full()
                .text_size(px(11.))
                .font_family(cx.theme().mono_font_family.clone())
                .text_color(cx.theme().muted_foreground)
                .whitespace_normal()
                .child(lines.clone())
                .into_any_element(),
            ChatRow::Failed(message) => h_flex()
                .w_full()
                .justify_start()
                .child(
                    div()
                        .max_w(rems(42.))
                        .rounded_xl()
                        .border_1()
                        .border_color(cx.theme().danger.opacity(0.4))
                        .bg(cx.theme().danger.opacity(0.08))
                        .text_color(cx.theme().danger)
                        .px_3()
                        .py_2()
                        .text_size(px(13.))
                        .whitespace_normal()
                        .child(message.clone()),
                )
                .into_any_element(),
        }
    }

    /// Split a styled row's text into lines, and lines that contain a tab into two columns.
    ///
    /// Engine text such as `/help` lines up its columns with tabs, which only works with a
    /// terminal's tab stops. The GUI draws a tab as a fixed-width gap, so a line with a tab is
    /// split at its first run of tabs instead: the part before it goes in a fixed-width first
    /// column and the rest after it.
    ///
    /// # Returns
    ///
    /// Byte ranges into `text` for each line, or for each column of a line with a tab. Newlines
    /// and the tabs between columns are not part of any range.
    fn styled_lines(text: &str) -> Vec<StyledLine> {
        let mut lines = Vec::new();
        let mut start = 0;

        for line in text.split('\n') {
            let end = start + line.len();
            lines.push(match line.find('\t') {
                Some(tab) => {
                    let rest = line[tab..].trim_start_matches('\t');
                    StyledLine::Columns(start..start + tab, end - rest.len()..end)
                }
                None => StyledLine::Text(start..end),
            });

            start = end + 1;
        }

        lines
    }

    /// Draw `segment` of a styled row's `text`, with the parts of `styles` that fall inside it.
    fn styled_segment(
        text: &str,
        styles: &[(Range<usize>, TextStyle)],
        segment: Range<usize>,
        cx: &Context<Self>,
    ) -> StyledText {
        let highlights = styles.iter().filter_map(|(range, style)| {
            let start = range.start.max(segment.start);
            let end = range.end.min(segment.end);
            if start >= end {
                return None;
            }

            let highlight = match style {
                TextStyle::Plain => HighlightStyle::default(),
                TextStyle::Heading => HighlightStyle {
                    font_weight: Some(FontWeight::SEMIBOLD),
                    ..HighlightStyle::default()
                },
                TextStyle::Secondary => HighlightStyle {
                    color: Some(cx.theme().muted_foreground),
                    ..HighlightStyle::default()
                },
                TextStyle::Success => HighlightStyle {
                    color: Some(cx.theme().success),
                    ..HighlightStyle::default()
                },
                TextStyle::Warning => HighlightStyle {
                    color: Some(cx.theme().warning),
                    ..HighlightStyle::default()
                },
                TextStyle::Error => HighlightStyle {
                    color: Some(cx.theme().danger),
                    ..HighlightStyle::default()
                },
            };

            Some((start - segment.start..end - segment.start, highlight))
        });

        StyledText::new(text[segment.clone()].to_string()).with_highlights(highlights)
    }

    /// Render a tool call as a collapsible panel.
    ///
    /// The header shows a chevron, the tool's name, and its status: a spinner while it runs, then a
    /// check or a cross. Clicking the header toggles the body, which shows the arguments and the
    /// response or error as pretty-printed JSON.
    fn render_tool_call(ix: usize, call: &ToolCallRow, cx: &Context<Self>) -> AnyElement {
        let status = match &call.response {
            None => Spinner.into_any_element(),
            Some(Ok(_)) => Icon::new(IconName::CircleCheck)
                .xsmall()
                .text_color(cx.theme().muted_foreground)
                .into_any_element(),
            Some(Err(_)) => Icon::new(IconName::CircleX)
                .xsmall()
                .text_color(cx.theme().danger)
                .into_any_element(),
        };

        let header = h_flex()
            .id(("tool-call", ix))
            .test_support()
            .w_full()
            .items_center()
            .gap_2()
            .px_3()
            .py_2()
            .cursor_pointer()
            .text_size(px(12.))
            .child(
                Icon::new(if call.expanded {
                    IconName::ChevronDown
                } else {
                    IconName::ChevronRight
                })
                .xsmall()
                .text_color(cx.theme().muted_foreground),
            )
            .child(
                div()
                    .flex_1()
                    .font_weight(FontWeight::MEDIUM)
                    .child(call.name.clone()),
            )
            .child(status)
            .on_click(cx.listener(move |this, _, _, cx| {
                if let Some(ChatRow::ToolCall(call)) = this.rows.get_mut(ix) {
                    call.expanded = !call.expanded;
                    this.transcript.pause_following_tail();
                    this.transcript.remeasure_items(ix..ix + 1);
                    cx.notify();
                }
            }));

        let pretty = |value: &Value| {
            serde_json::to_string_pretty(value).unwrap_or_else(|_| value.to_string())
        };
        let body = call.expanded.then(|| {
            let response = match &call.response {
                None => "Response:\n(running)".to_string(),
                Some(Ok(value)) => format!("Response:\n{}", pretty(value)),
                Some(Err(message)) => format!("Error:\n{message}"),
            };

            div()
                .px_3()
                .pb_3()
                .text_size(px(11.))
                .font_family(cx.theme().mono_font_family.clone())
                .text_color(cx.theme().muted_foreground)
                .whitespace_normal()
                .child(format!("Arguments:\n{}\n\n{response}", pretty(&call.args)))
        });

        v_flex()
            .w_full()
            .rounded_lg()
            .border_1()
            .border_color(cx.theme().border)
            .bg(cx.theme().secondary.opacity(0.35))
            .child(header)
            .children(body)
            .into_any_element()
    }

    /// Render the empty-state welcome panel.
    fn render_welcome(&self, cx: &Context<Self>) -> AnyElement {
        v_flex()
            .gap_2()
            .items_center()
            .child(
                div()
                    .size(px(56.))
                    .rounded_full()
                    .bg(cx.theme().primary.opacity(0.12))
                    .flex()
                    .items_center()
                    .justify_center()
                    .child(
                        Icon::new(IconName::Bot)
                            .large()
                            .text_color(cx.theme().primary),
                    ),
            )
            .child(
                div()
                    .text_size(px(17.))
                    .font_weight(FontWeight::SEMIBOLD)
                    .child("Ask your library"),
            )
            .child(
                div()
                    .text_size(px(13.))
                    .text_color(cx.theme().muted_foreground)
                    .child("Query your Zotero collection, or pick a command from the sidebar"),
            )
            .into_any_element()
    }

    /// Render the floating input card with its circular action button.
    fn render_dock(&mut self, cx: &mut Context<Self>) -> AnyElement {
        if self.phase == Phase::Ended {
            return h_flex()
                .justify_center()
                .px_4()
                .py_3()
                .flex_shrink_0()
                .text_size(px(12.))
                .text_color(cx.theme().muted_foreground)
                .child("The session has ended. Restart zqa-gui to start a new one.")
                .into_any_element();
        }

        let stoppable = matches!(self.phase, Phase::Running | Phase::Stopping);
        let resuming = matches!(self.phase, Phase::Resuming | Phase::ShuttingDown);
        let busy = stoppable || resuming;

        let action = div()
            .id(if stoppable {
                "stop-button"
            } else if resuming {
                "resume-progress"
            } else {
                "send-button"
            })
            .size_8()
            .rounded_full()
            .flex()
            .items_center()
            .justify_center()
            .when(!busy, |this| {
                this.bg(cx.theme().primary)
                    .text_color(cx.theme().primary_foreground)
                    .hover(|style| style.bg(cx.theme().primary_hover))
                    .active(|style| style.bg(cx.theme().primary_active))
            })
            .when(stoppable, |this| {
                this.bg(cx.theme().secondary)
                    .text_color(cx.theme().secondary_foreground)
                    .hover(|style| style.bg(cx.theme().secondary_hover))
            })
            .when(resuming, |this| {
                this.bg(cx.theme().secondary).child(Spinner)
            })
            .when(!resuming, |this| {
                this.child(Icon::new(if stoppable {
                    IconName::Pause
                } else {
                    IconName::ArrowUp
                }))
            })
            .on_click(cx.listener(move |this, _, window, cx| {
                if stoppable {
                    this.request_stop(cx);
                } else if !resuming {
                    this.submit(window, cx);
                }
            }));

        v_flex()
            .flex_shrink_0()
            .px_4()
            .pb_3()
            .pt_1()
            .child(
                div().w_full().flex().justify_center().child(
                    div()
                        .relative()
                        .w_full()
                        .max_w(CONTENT_WIDTH)
                        .rounded_2xl()
                        .border_1()
                        .border_color(cx.theme().border)
                        .bg(cx.theme().popover)
                        .p_2()
                        .when_some(self.suggestions.as_ref(), |card, menu| {
                            menu.attach(card, cx)
                        })
                        .child(
                            Textarea::new(&self.input_state)
                                .appearance(false)
                                .disabled(busy),
                        )
                        .child(h_flex().justify_end().child(action)),
                ),
            )
            .when(self.usage != UsageMetadata::default(), |this| {
                this.child(self.render_usage_footer(cx))
            })
            .into_any_element()
    }

    /// Render the conversation's token usage and estimated cost as one muted line under the input
    /// box, aligned with its left edge. The cost is in U.S. dollars and is left out when no model's
    /// price is known.
    fn render_usage_footer(&self, cx: &Context<Self>) -> AnyElement {
        let mut parts = vec![
            format!(
                "{} input tokens",
                format_count(self.usage.input_tokens.into())
            ),
            format!(
                "{} output tokens",
                format_count(self.usage.output_tokens.into())
            ),
        ];

        if self.usage.estimated_cost > 0 {
            #[allow(
                clippy::cast_precision_loss,
                reason = "exact below 2^53 microdollars, about $9B"
            )]
            let dollars = self.usage.estimated_cost as f64 / 1_000_000.0;
            parts.push(format!("${dollars:.4}"));
        }

        // The same centered, width-capped column as the input box, so the line starts at its edge.
        div()
            .w_full()
            .flex()
            .justify_center()
            .child(
                div()
                    .w_full()
                    .max_w(CONTENT_WIDTH)
                    .px_3()
                    .pt_2()
                    .text_size(px(11.))
                    .text_color(cx.theme().muted_foreground)
                    .child(parts.join(" | ")),
            )
            .into_any_element()
    }
}

/// Animate the loader in GPUI's scene so waiting for the engine doesn't redraw the transcript.
#[derive(IntoElement)]
struct Spinner;

impl RenderOnce for Spinner {
    fn render(self, window: &mut Window, cx: &mut App) -> impl IntoElement {
        let rotation =
            TimedTransformation::rotation(Duration::from_millis(800), Transformation::default())
                .with_rotation_easing(Easing::EaseInOut);

        svg()
            .path(resolve_icon_path(IconName::Loader.path(), cx))
            .size_3()
            .flex_shrink_0()
            .text_color(window.text_style().color)
            .with_timed_transformation(rotation)
    }
}

/// Format a count with comma thousands separators, such as `12,345`.
///
/// NOTE: `format_number` in `zqa`'s `cli/app.rs` formats counts the same way for the CLI usage
/// footer. Maintainers should keep the two in sync.
fn format_count(count: u64) -> String {
    let digits = count.to_string();
    let mut formatted = String::with_capacity(digits.len() + digits.len() / 3);

    for (i, digit) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            formatted.push(',');
        }
        formatted.push(digit);
    }

    formatted
}

impl Render for ZqaApp {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        h_flex()
            .on_action(cx.listener(|this, _: &CloseWindow, window, cx| {
                this.request_exit(window, cx);
            }))
            .on_action(cx.listener(|this, _: &QuitApp, window, cx| {
                this.request_exit(window, cx);
            }))
            .on_action(cx.listener(|this, _: &SaveSettings, window, cx| {
                if this.pane == Pane::Settings {
                    this.settings
                        .update(cx, |pane, cx| pane.request_save(window, cx));
                }
            }))
            .size_full()
            .text_color(cx.theme().foreground)
            .when(self.pane == Pane::Chat, |this| {
                this.child(self.render_sidebar(window, cx))
            })
            .child(self.render_main(window, cx))
    }
}

/// Bind window and settings shortcuts using `cmd` on macOS and `ctrl` elsewhere.
fn bind_window_keys(cx: &mut App) {
    let (close_key, quit_key, save_key) = if cfg!(target_os = "macos") {
        ("cmd-w", "cmd-q", "cmd-s")
    } else {
        ("ctrl-w", "ctrl-q", "ctrl-s")
    };
    cx.bind_keys([
        KeyBinding::new(close_key, CloseWindow, None),
        KeyBinding::new(quit_key, QuitApp, None),
        KeyBinding::new(save_key, SaveSettings, None),
    ]);
}

fn main() {
    let (cmd_tx, cmd_rx) = tokio::sync::mpsc::unbounded_channel::<EngineCommand>();
    let (cancel_tx, cancel_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
    let (event_tx, event_rx) = futures::channel::mpsc::unbounded::<UiEvent>();
    spawn_engine(cmd_rx, cancel_rx, event_tx);

    let app = gpui_kit::application().with_assets(Assets);
    app.run(move |cx: &mut App| {
        gpui_kit::init(cx);
        bind_window_keys(cx);
        cx.on_window_closed(|cx, _window_id| {
            if cx.windows().is_empty() {
                cx.quit();
            }
        })
        .detach();

        // `init` always loads the light theme first; honor the OS appearance until the
        // user toggles it in-app. Must run after `init`, which overwrites the global.
        let dark_theme = matches!(
            cx.window_appearance(),
            gpui_kit::WindowAppearance::Dark | gpui_kit::WindowAppearance::VibrantDark
        );
        let mode = if dark_theme {
            ThemeMode::Dark
        } else {
            ThemeMode::Light
        };
        Theme::change(mode, None, cx);

        // `appears_transparent` + owned titlebar drag come from `TitleBar::window_options`;
        // we render the drag surfaces ourselves instead of a `TitleBar` widget. The window
        // background is blurred on macOS so the translucent sidebar picks up vibrancy.
        let mut window_options = TitleBar::window_options();
        window_options.window_bounds =
            Some(WindowBounds::centered(None, size(px(1080.), px(760.)), cx));
        window_options.window_min_size = Some(size(px(760.), px(520.)));
        window_options.window_background = if cfg!(target_os = "macos") {
            WindowBackgroundAppearance::Blurred
        } else {
            WindowBackgroundAppearance::Opaque
        };

        cx.spawn(async move |cx| {
            cx.open_window(window_options, move |window, cx| {
                let history = ZqaApp::load_conversation_history();
                let config_path = zqa::config::get_config_path().ok();
                let channels = EngineChannels {
                    cmd_tx,
                    cancel_tx,
                    event_rx,
                };
                let view = cx
                    .new(|cx| ZqaApp::new(channels, dark_theme, history, config_path, window, cx));

                // The root stays transparent so the sidebar can show the blur.
                cx.new(|cx| Root::new(view, window, cx).bg(transparent_black()))
            })
            .await
            .expect("failed to open window");
        })
        .detach();
    });
}

#[cfg(test)]
mod tests {
    use gpui_kit::test::TestWindowExt;
    use gpui_kit::{
        AppContext as _, Entity, ListOffset, ListState, ScrollDelta, TestAppContext,
        VisualTestContext, point, px, size,
    };
    use tokio::sync::{mpsc, oneshot};
    use zqa::io::{EngineEvent, StyledSpan, TextStyle};
    use zqa_macros::test_eq;
    use zqa_rag::llm::base::{
        ChatHistoryContent, ChatHistoryItem, MessageRole, ToolCallRequest, ToolCallResponse,
    };

    use super::{
        ChatRow, ChatRows, EngineCommand, INTERRUPTED_TOOL_CALL, Phase, ProgressTask, StyledLine,
        UiEvent, ZqaApp,
    };

    /// A whole-app fixture with no engine thread, provider calls, or initial filesystem reads.
    /// Tests can seed private view state through `app.update`, inject engine events through
    /// `events`, and inspect outgoing commands and cancellation signals.
    struct GuiHarness {
        app: Entity<ZqaApp>,
        events: futures::channel::mpsc::UnboundedSender<UiEvent>,
        commands: mpsc::UnboundedReceiver<EngineCommand>,
        cancellations: mpsc::UnboundedReceiver<()>,
    }

    impl GuiHarness {
        /// Seed the part of a draft after the caret, then type into the focused composer.
        fn type_before(&self, text: &str, suffix: &'static str, cx: &mut VisualTestContext) {
            cx.update(|window, cx| {
                let input = self.app.read(cx).input_state.clone();
                input.update(cx, |input, cx| {
                    input.set_value(suffix, window, cx);
                    input.set_selected_range(0..0, cx);
                });

                window.input(text, cx);
            });
            cx.run_until_parked();
        }

        /// Build the app with its startup checks finished, ready for commands.
        fn new(cx: &mut TestAppContext) -> (Self, &mut VisualTestContext) {
            let (harness, cx) = Self::starting(cx);
            harness.events.unbounded_send(UiEvent::Started).unwrap();
            cx.run_until_parked();

            (harness, cx)
        }

        /// Build the app while its startup checks are still running.
        fn starting(cx: &mut TestAppContext) -> (Self, &mut VisualTestContext) {
            Self::starting_with_config_path(None, cx)
        }

        /// Build the app with a specific `config.toml` path, ready for commands.
        fn with_config_path(
            config_path: std::path::PathBuf,
            cx: &mut TestAppContext,
        ) -> (Self, &mut VisualTestContext) {
            let (mut harness, cx) = Self::starting_with_config_path(Some(config_path), cx);
            harness.events.unbounded_send(UiEvent::Started).unwrap();
            cx.run_until_parked();

            // Startup reconciles the newly started engine with the on-disk config even if the
            // pane's own snapshot has not changed since construction.
            assert!(matches!(
                harness.commands.try_recv(),
                Ok(EngineCommand::ReloadConfig(_))
            ));

            (harness, cx)
        }

        /// Build the app while startup checks are still running, bound to an optional config path.
        fn starting_with_config_path(
            config_path: Option<std::path::PathBuf>,
            cx: &mut TestAppContext,
        ) -> (Self, &mut VisualTestContext) {
            cx.update(|cx| {
                gpui_kit::init(cx);
                super::bind_window_keys(cx);
            });
            let (cmd_tx, commands) = mpsc::unbounded_channel();
            let (cancel_tx, cancellations) = mpsc::unbounded_channel();
            let (events, event_rx) = futures::channel::mpsc::unbounded();
            let mut app = None;
            let (_, cx) = cx.add_window_view(|window, cx| {
                let channels = super::EngineChannels {
                    cmd_tx,
                    cancel_tx,
                    event_rx,
                };
                let view = cx.new(|cx| {
                    ZqaApp::new(channels, false, Ok(Vec::new()), config_path, window, cx)
                });
                app = Some(view.clone());
                super::Root::new(view, window, cx)
            });

            (
                Self {
                    app: app.unwrap(),
                    events,
                    commands,
                    cancellations,
                },
                cx,
            )
        }
    }

    #[gpui_kit::test]
    fn gui_shows_startup_prompts_before_accepting_commands(cx: &mut TestAppContext) {
        let (mut harness, cx) = GuiHarness::starting(cx);
        let (reply, mut answer) = oneshot::channel();
        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Confirm {
                message: "Run first-time setup?".into(),
                default: true,
                reply,
            }))
            .unwrap();
        cx.run_until_parked();

        // The setup prompt is shown, and commands wait until startup finishes.
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Starting);
            assert!(app.active_prompt.is_some());
        });
        test_eq!(answer.try_recv(), Err(oneshot::error::TryRecvError::Empty));
        cx.update(|window, cx| {
            window.input("/help", cx);
            window.press("enter", cx);
        });
        assert!(harness.commands.try_recv().is_err());

        harness.events.unbounded_send(UiEvent::Started).unwrap();
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Ready);
            assert!(app.active_prompt.is_none());
        });
    }

    #[gpui_kit::test]
    fn gui_composer_completes_commands_without_submitting(cx: &mut TestAppContext) {
        let (mut harness, cx) = GuiHarness::new(cx);
        cx.simulate_resize(size(px(760.), px(520.)));
        cx.update(|window, cx| window.input("/", cx));
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            let popup = window.find("suggestions").bounds();
            assert!(popup.top() >= px(0.));
            assert!(popup.bottom() <= window.find("input-state").bounds().top());
            window.press("up", cx);
            let last = zqa::cli::placeholder::SLASH_COMMANDS.len() - 1;
            assert!(window.find(("suggestion", last)).visible());
            window.press("down", cx);
            assert!(window.find(("suggestion", 0_usize)).visible());
            window.press("escape", cx);
        });
        cx.run_until_parked();

        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("suggestions").is_none());
            window.input("dcs", cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.press("down", cx);
            window.press("tab", cx);
        });
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let value = app.input_state.read(cx).value();
            test_eq!(value.as_ref(), "/docs list ");
            assert!(app.suggestions.is_none());
        });
        assert!(harness.commands.try_recv().is_err());

        cx.update(|window, cx| window.press("enter", cx));
        cx.run_until_parked();
        assert!(matches!(
            harness.commands.try_recv(),
            Ok(EngineCommand::Dispatch(command)) if command == "/docs list"
        ));

        harness
            .events
            .unbounded_send(UiEvent::Done(Ok(true)))
            .unwrap();
        cx.run_until_parked();

        for (before, after, key) in [("/doc", " list", "tab"), ("/docs", " clear", "enter")] {
            harness.type_before(before, after, cx);
            cx.update(|window, cx| {
                window.press("down", cx);
                window.press(key, cx);
            });
            cx.run_until_parked();
            assert!(harness.commands.try_recv().is_err());
            harness.app.read_with(cx, |app, cx| {
                let value = app.input_state.read(cx).value();
                test_eq!(value.as_ref(), "/docs list ");
                assert!(app.suggestions.is_none());
            });
        }

        harness.type_before("/se", " list", cx);
        cx.update(|window, cx| window.press("tab", cx));
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let value = app.input_state.read(cx).value();
            test_eq!(value.as_ref(), "/search list");
            assert!(app.suggestions.is_none());
        });

        for (before, after) in [("/docs", " list"), ("/", "docs remove paper.pdf")] {
            harness.type_before(before, after, cx);
            cx.update(|window, cx| window.press("enter", cx));
            cx.run_until_parked();
            assert!(matches!(
                harness.commands.try_recv(),
                Ok(EngineCommand::Dispatch(command)) if command == format!("{before}{after}")
            ));

            harness
                .events
                .unbounded_send(UiEvent::Done(Ok(true)))
                .unwrap();
            cx.run_until_parked();
        }
    }

    #[gpui_kit::test]
    fn gui_composer_suggests_only_at_word_boundaries(cx: &mut TestAppContext) {
        let (harness, cx) = GuiHarness::new(cx);
        cx.update(|window, cx| window.input("/search papers", cx));
        cx.run_until_parked();
        harness
            .app
            .read_with(cx, |app, _| assert!(app.suggestions.is_none()));

        cx.update(|window, cx| {
            window.press(
                if cfg!(target_os = "macos") {
                    "cmd-a"
                } else {
                    "ctrl-a"
                },
                cx,
            );
        });
        cx.update(|window, cx| window.input("See /help or me@example.org", cx));
        cx.run_until_parked();
        harness
            .app
            .read_with(cx, |app, _| assert!(app.suggestions.is_none()));

        cx.update(|window, cx| {
            window.press("shift-enter", cx);
            window.input("@", cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.find("suggestions").visible());
            window.press("left", cx);
        });
        cx.run_until_parked();
        harness
            .app
            .read_with(cx, |app, _| assert!(app.suggestions.is_none()));
    }

    #[gpui_kit::test]
    fn gui_composer_completes_a_pdf_in_place(cx: &mut TestAppContext) {
        let (harness, cx) = GuiHarness::new(cx);
        harness.type_before("Compare α @mth", " now", cx);
        harness.app.update(cx, |app, cx| {
            app.show_pdf_names(
                Ok(vec!["Another.pdf".into(), "Methods Paper.pdf".into()]),
                cx,
            );
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click(("suggestion", 0_usize), cx));
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let input = app.input_state.read(cx);
            let value = input.value();
            test_eq!(value.as_ref(), "Compare α @\"Methods Paper.pdf\" now");
            test_eq!(input.cursor(), "Compare α @\"Methods Paper.pdf\"".len());
            assert!(app.suggestions.is_none());
        });

        cx.update(|window, cx| window.input(" and @\"Notes.pdf", cx));
        cx.run_until_parked();
        harness.app.update(cx, |app, cx| {
            app.show_pdf_names(Ok(vec!["Notes.pdf".into()]), cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.press("enter", cx));
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let value = app.input_state.read(cx).value();
            test_eq!(
                value.as_ref(),
                "Compare α @\"Methods Paper.pdf\" and @\"Notes.pdf\" now"
            );
            test_eq!(app.phase, Phase::Ready);
        });

        for (fragment, suffix, expected) in [
            ("@ano", " now", "@Another.pdf now"),
            (
                "@\"mth",
                " with @\"Notes.pdf\" now",
                "@\"Methods Paper.pdf\" with @\"Notes.pdf\" now",
            ),
            (
                "@\"mth",
                " and \"more\"",
                "@\"Methods Paper.pdf\" and \"more\"",
            ),
            ("@\"mth", "\nnext\"", "@\"Methods Paper.pdf\"\nnext\""),
            (
                "@\"mth",
                "ods Paper.pdf\" now",
                "@\"Methods Paper.pdf\" now",
            ),
        ] {
            harness.type_before(fragment, suffix, cx);
            harness.app.update(cx, |app, cx| {
                app.show_pdf_names(
                    Ok(vec!["Another.pdf".into(), "Methods Paper.pdf".into()]),
                    cx,
                );
            });
            cx.run_until_parked();
            cx.update(|window, cx| window.press("tab", cx));
            cx.run_until_parked();
            harness.app.read_with(cx, |app, cx| {
                let value = app.input_state.read(cx).value();
                test_eq!(value.as_ref(), expected);
                assert!(app.suggestions.is_none());
            });
        }
    }

    /// Scrolling up one line across a row boundary should reveal the bottom of the preceding
    /// row, even if that row grew while it was outside the viewport.
    fn assert_scroll_into_row_end(list: &ListState, ix: usize, cx: &mut VisualTestContext) {
        cx.update(|window, cx| {
            list.scroll_to(ListOffset {
                item_ix: ix + 1,
                offset_in_item: px(0.),
            });
            window.scroll("transcript", ScrollDelta::Lines(point(0., 1.)), cx);

            let row = list.bounds_for_item(ix).unwrap();
            let viewport = list.viewport_bounds();
            assert!(row.size.height > viewport.size.height);
            assert!(
                row.bottom() > viewport.top() && row.bottom() < viewport.bottom(),
                "expected the end of row {ix} in the viewport, got {row:?} in {viewport:?}"
            );
        });
    }

    #[gpui_kit::test]
    fn gui_transcript_virtualizes_scrollback_and_follows_streamed_text(cx: &mut TestAppContext) {
        const ROWS: usize = 1_000;
        let (harness, cx) = GuiHarness::new(cx);
        cx.simulate_resize(size(px(1080.), px(760.)));
        let list = harness.app.update(cx, |app, cx| {
            app.rows = (0..ROWS)
                .map(|ix| ChatRow::Answer(format!("Answer {ix}")))
                .collect();
            app.phase = Phase::Running;
            cx.notify();
            app.transcript.clone()
        });

        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            test_eq!(list.item_count(), ROWS + 1);
            let tail = list.logical_scroll_top().item_ix;
            assert!(tail > ROWS / 2);
            window.scroll("transcript", ScrollDelta::Lines(point(0., 6.)), cx);
            assert!(list.logical_scroll_top().item_ix < tail);

            list.set_offset_from_scrollbar(point(px(0.), px(0.)));
            window.render_frame(cx);
            assert!(list.bounds_for_item(0).is_some());
            assert!(
                list.bounds_for_item(ROWS / 2).is_none(),
                "the middle should still be unmeasured"
            );
        });

        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Text {
                message: " more text".repeat(500),
            }))
            .unwrap();
        cx.run_until_parked();
        cx.update(|window, cx| window.render_frame(cx));
        let answer = list.bounds_for_item(ROWS - 1).unwrap();
        let busy = list.bounds_for_item(ROWS).unwrap();
        test_eq!(answer.bottom(), busy.top());
        test_eq!(busy.bottom(), list.viewport_bounds().bottom());

        cx.simulate_resize(size(px(760.), px(760.)));
        cx.run_until_parked();
        cx.update(|window, cx| window.render_frame(cx));
        let wrapped = list.bounds_for_item(ROWS - 1).unwrap();
        assert!(wrapped.size.height > answer.size.height);
        assert!(wrapped.size.height > list.viewport_bounds().size.height);
        test_eq!(
            list.bounds_for_item(ROWS).unwrap().bottom(),
            list.viewport_bounds().bottom()
        );
        cx.update(|window, cx| {
            window.scroll("transcript", ScrollDelta::Lines(point(0., 6.)), cx);
            let scrolled = list.bounds_for_item(ROWS - 1).unwrap();
            assert!(scrolled.top() > wrapped.top());
            assert!(scrolled.top() < list.viewport_bounds().top());

            // Deliver both events before the next frame. The reasoning replaces the
            // measured busy row, then the new answer pushes it out of view.
            harness.app.update(cx, |app, cx| {
                for event in [
                    EngineEvent::Reasoning {
                        message: "Reasoning\n".repeat(120),
                    },
                    EngineEvent::Text {
                        message: "Answer\n".repeat(120),
                    },
                ] {
                    app.handle_engine_event(event, window, cx);
                }

                app.transcript.scroll_to_end();
                cx.notify();
            });
        });
        cx.run_until_parked();
        assert_scroll_into_row_end(&list, ROWS, cx);
    }

    #[gpui_kit::test]
    fn gui_transcript_reflows_when_a_tool_panel_expands(cx: &mut TestAppContext) {
        let (harness, cx) = GuiHarness::new(cx);
        let list = harness.app.read_with(cx, |app, _| app.transcript.clone());
        for event in [
            EngineEvent::ToolCall {
                id: "search-1".into(),
                name: "search".into(),
                args: serde_json::json!({"query": "attention"}),
            },
            EngineEvent::Text {
                message: "Following answer".into(),
            },
        ] {
            harness
                .events
                .unbounded_send(UiEvent::Engine(event))
                .unwrap();
        }

        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            let collapsed = list.bounds_for_item(1).unwrap().top();
            window.click(("tool-call", 0_usize), cx);
            assert!(list.bounds_for_item(1).unwrap().top() > collapsed);
            window.click(("tool-call", 0_usize), cx);
            test_eq!(list.bounds_for_item(1).unwrap().top(), collapsed);
            window.click(("tool-call", 0_usize), cx);
        });

        // The expanded panel is above the viewport when its response arrives.
        for event in [
            EngineEvent::Text {
                message: "Answer\n".repeat(120),
            },
            EngineEvent::ToolResponse {
                id: "search-1".into(),
                name: "search".into(),
                response: Ok(serde_json::json!({"results": vec!["match"; 150]})),
            },
        ] {
            harness
                .events
                .unbounded_send(UiEvent::Engine(event))
                .unwrap();
            cx.run_until_parked();
        }

        assert_scroll_into_row_end(&list, 0, cx);
    }

    #[gpui_kit::test]
    fn gui_composer_dispatches_and_consumes_engine_output(cx: &mut TestAppContext) {
        let (mut harness, cx) = GuiHarness::new(cx);
        cx.update(|window, cx| {
            window.input("/help", cx);
            window.press("enter", cx);
        });
        cx.run_until_parked();

        let EngineCommand::Dispatch(command) = harness.commands.try_recv().unwrap() else {
            panic!("expected a dispatch command");
        };
        test_eq!(command, "/help");
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Running);
        });

        // Drain one-shot callbacks from the composer. The spinner should not keep
        // scheduling redraws while the engine is silent.
        cx.update(|window, cx| {
            cx.set_reduce_motion(false);
            window.simulate_next_frame(cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            test_eq!(window.simulate_next_frame(cx), 0);
        });

        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Text {
                message: "Synthetic help output".into(),
            }))
            .unwrap();

        // A restarted task replaces the old one, and a completed task disappears.
        let progress_events = [
            EngineEvent::ProgressStart {
                id: "parse".into(),
                label: "Parsing".into(),
                total: Some(10),
            },
            EngineEvent::ProgressStart {
                id: "embed".into(),
                label: "Embedding".into(),
                total: None,
            },
            EngineEvent::ProgressStart {
                id: "parse".into(),
                label: "Parsing again".into(),
                total: Some(20),
            },
            EngineEvent::ProgressUpdate {
                id: "parse".into(),
                completed: 5,
            },
            EngineEvent::ProgressComplete { id: "embed".into() },
        ];
        for event in progress_events {
            harness
                .events
                .unbounded_send(UiEvent::Engine(event))
                .unwrap();
        }
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            // Command, answer, one active task and the busy indicator.
            test_eq!(app.transcript.item_count(), 4);
            test_eq!(
                app.progress,
                [ProgressTask {
                    id: "parse".into(),
                    label: "Parsing again".into(),
                    total: Some(20),
                    completed: 5,
                }]
            );
        });

        harness
            .events
            .unbounded_send(UiEvent::Done(Ok(true)))
            .unwrap();
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Ready);
            test_eq!(trailing_answer(&app.rows), "Synthetic help output");
            test_eq!(app.transcript.item_count(), 2);
            assert!(
                app.progress.is_empty(),
                "progress should clear when the command ends"
            );
        });

        // A failed /quit leaves the window open so the user sees the error; a successful exit
        // command (`Ok(false)`) closes it instead of stranding an ended session.
        cx.update(|window, cx| {
            window.input("/quit", cx);
            window.press("enter", cx);
        });
        cx.run_until_parked();
        assert!(matches!(
            harness.commands.try_recv(),
            Ok(EngineCommand::Dispatch(command)) if command == "/quit"
        ));
        harness
            .events
            .unbounded_send(UiEvent::Done(Err("Save failed".into())))
            .unwrap();
        cx.run_until_parked();
        assert!(!cx.windows().is_empty());

        cx.update(|window, cx| {
            window.input("/exit", cx);
            window.press("enter", cx);
        });
        cx.run_until_parked();
        assert!(matches!(
            harness.commands.try_recv(),
            Ok(EngineCommand::Dispatch(command)) if command == "/exit"
        ));
        harness
            .events
            .unbounded_send(UiEvent::Done(Ok(false)))
            .unwrap();
        drop(harness.events);
        cx.run_until_parked();
        assert!(cx.windows().is_empty());
    }

    #[gpui_kit::test]
    fn gui_answers_queued_prompts_without_finishing_command(cx: &mut TestAppContext) {
        let (harness, cx) = GuiHarness::new(cx);
        harness.app.update(cx, |app, cx| {
            app.phase = Phase::Running;
            app.rows.push(ChatRow::Answer("Seeded conversation".into()));
            cx.notify();
        });
        let (reply, mut confirmation) = oneshot::channel();
        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Confirm {
                message: "Continue?".into(),
                default: true,
                reply,
            }))
            .unwrap();
        let (reply, mut line) = oneshot::channel();
        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Line {
                message: Some("What next?".into()),
                reply,
            }))
            .unwrap();
        cx.run_until_parked();

        cx.update(|window, cx| {
            window.click(("prompt-option", 1_usize), cx);
            window.click("send-prompt", cx);
        });
        cx.run_until_parked();
        test_eq!(confirmation.try_recv().unwrap(), false);

        cx.update(|window, cx| {
            window.input("A second response", cx);
            window.press("enter", cx);
        });
        cx.run_until_parked();
        test_eq!(line.try_recv().unwrap(), "A second response");
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Running);
            assert!(app.active_prompt.is_none());
            assert!(app.pending_prompts.is_empty());
            test_eq!(trailing_answer(&app.rows), "Seeded conversation");
        });
    }

    #[gpui_kit::test]
    fn gui_long_options_wrap_and_controls_stay_inside_resized_window(cx: &mut TestAppContext) {
        let (harness, cx) = GuiHarness::new(cx);
        harness.app.update(cx, |app, cx| {
            app.phase = Phase::Running;
            cx.notify();
        });
        let (reply, _answer) = oneshot::channel();
        harness.events.unbounded_send(UiEvent::Engine(EngineEvent::Choose {
            message: "Select an approach".into(),
            options: vec![
                "Compare the evidence across these papers, explain where their conclusions disagree, and give me a detailed summary of the assumptions, limitations, and practical implications for a follow-up study. Include enough context that I can understand the trade-offs without opening every paper, and clearly distinguish established results from suggestions that still need experimental validation.\n".into(),
                "A short alternative".into(),
            ],
            default: 0,
            reply,
        })).unwrap();
        cx.run_until_parked();
        let mut heights = Vec::new();

        for (width, height) in [(1080., 760.), (760., 760.), (760., 520.), (1080., 760.)] {
            cx.simulate_resize(size(px(width), px(height)));
            cx.run_until_parked();
            cx.update(|window, cx| {
                window.render_frame(cx);
                let option = window.find(("prompt-option", 0_usize)).bounds();
                heights.push(option.size.height);

                for bounds in [
                    option,
                    window.find("send-prompt").bounds(),
                    window.find("skip-prompt").bounds(),
                ] {
                    assert!(bounds.left() >= super::SIDEBAR_WIDTH);
                    assert!(bounds.right() <= px(width));
                    assert!(bounds.top() >= px(0.));
                    assert!(bounds.bottom() <= px(height));
                }
            });
        }

        assert!(
            heights[0] > px(40.),
            "the long label must span multiple lines"
        );
        assert!(
            heights[1] > heights[0],
            "narrowing the window must reflow the label"
        );
        test_eq!(heights[2], heights[1]);
        test_eq!(heights[3], heights[0]);
    }

    #[gpui_kit::test]
    fn gui_exit_confirms_busy_work_and_waits_for_save(cx: &mut TestAppContext) {
        let (mut harness, cx) = GuiHarness::new(cx);

        let (close_key, quit_key) = if cfg!(target_os = "macos") {
            ("cmd-w", "cmd-q")
        } else {
            ("ctrl-w", "ctrl-q")
        };

        for phase in [Phase::Running, Phase::Resuming, Phase::Stopping] {
            harness.app.update(cx, |app, _| app.phase = phase);
            cx.update(|window, cx| {
                window.press(close_key, cx);
                window.press(quit_key, cx);
            });
            assert!(cx.has_pending_prompt());
            cx.simulate_prompt_answer("Keep working");
            cx.run_until_parked();
            assert!(harness.commands.try_recv().is_err());
            assert!(harness.cancellations.try_recv().is_err());
            harness.app.read_with(cx, |app, _| {
                test_eq!(app.phase, phase);
                assert!(!app.exit_confirmation_open);
            });
        }

        harness.app.update(cx, |app, _| app.phase = Phase::Running);
        cx.update(|window, cx| window.press(quit_key, cx));
        cx.simulate_prompt_answer("Quit");
        cx.run_until_parked();
        assert!(matches!(
            harness.commands.try_recv(),
            Ok(EngineCommand::Shutdown)
        ));
        assert!(harness.cancellations.try_recv().is_err());
        harness.events.unbounded_send(UiEvent::Cancelled).unwrap();
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::ShuttingDown);
        });
        cx.update(|window, cx| window.press(close_key, cx));
        assert!(!cx.has_pending_prompt());
        assert!(harness.commands.try_recv().is_err());

        harness
            .events
            .unbounded_send(UiEvent::ShutdownComplete(Err("Save failed".into())))
            .unwrap();
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Ready);
            assert!(matches!(app.rows.last(), Some(ChatRow::Failed(message)) if message.as_ref() == "Save failed"));
        });
        cx.update(|window, cx| window.press(close_key, cx));
        assert!(!cx.has_pending_prompt());
        assert!(matches!(
            harness.commands.try_recv(),
            Ok(EngineCommand::Shutdown)
        ));

        harness
            .events
            .unbounded_send(UiEvent::ShutdownComplete(Ok(())))
            .unwrap();
        cx.run_until_parked();
        assert!(cx.windows().is_empty());
    }

    #[gpui_kit::test]
    fn gui_skip_cancels_and_clears_queued_prompts(cx: &mut TestAppContext) {
        let (mut harness, cx) = GuiHarness::new(cx);
        harness.app.update(cx, |app, cx| {
            app.phase = Phase::Running;
            cx.notify();
        });
        let (reply, mut first) = oneshot::channel();
        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Confirm {
                message: "Continue?".into(),
                default: true,
                reply,
            }))
            .unwrap();
        let (reply, mut second) = oneshot::channel();
        harness
            .events
            .unbounded_send(UiEvent::Engine(EngineEvent::Secret {
                message: "Secret".into(),
                reply,
            }))
            .unwrap();
        cx.run_until_parked();

        cx.update(|window, cx| window.click("skip-prompt", cx));
        cx.run_until_parked();
        harness.cancellations.try_recv().unwrap();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Stopping);
            assert!(app.active_prompt.is_none());
            assert!(app.pending_prompts.is_empty());
        });
        test_eq!(first.try_recv(), Err(oneshot::error::TryRecvError::Closed));
        test_eq!(second.try_recv(), Err(oneshot::error::TryRecvError::Closed));

        harness.events.unbounded_send(UiEvent::Cancelled).unwrap();
        cx.run_until_parked();
        harness.app.read_with(cx, |app, _| {
            test_eq!(app.phase, Phase::Ready);
        });
    }

    #[gpui_kit::test]
    fn gui_settings_loads_edits_saves_and_reloads_engine(cx: &mut TestAppContext) {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let initial = zqa::config::Config {
            model_provider: zqa_rag::capabilities::ModelProvider::OpenAI,
            embedding_provider: zqa_rag::capabilities::EmbeddingProvider::Gemini,
            gemini: Some(zqa::config::GeminiConfig {
                embedding_model: Some("gemini-embedding-2-preview".into()),
                ..Default::default()
            }),
            currency: "GBP".into(),
            ..Default::default()
        };
        initial.write_to_file(&config_path).unwrap();

        let (mut harness, cx) = GuiHarness::with_config_path(config_path.clone(), cx);
        cx.update(|window, cx| window.click("sb-settings", cx));
        cx.run_until_parked();

        harness.app.read_with(cx, |app, cx| {
            let settings = app.settings.read(cx);
            assert!(!settings.is_dirty());
            test_eq!(
                settings.draft().model_provider,
                zqa_rag::capabilities::ModelProvider::OpenAI
            );
            test_eq!(settings.draft().currency, "GBP");
        });

        // Type into the Currency input through real UI interaction, then save via the Save button.
        cx.simulate_resize(size(px(1080.), px(1200.)));
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.within("settings-currency").click("input-state", cx);
            #[cfg(target_os = "macos")]
            window.within("settings-currency").press("cmd-a", cx);
            #[cfg(not(target_os = "macos"))]
            window.within("settings-currency").press("ctrl-a", cx);
            window.within("settings-currency").press("backspace", cx);
            window.within("settings-currency").input("eur", cx);
        });
        cx.run_until_parked();

        harness.app.read_with(cx, |app, cx| {
            let settings = app.settings.read(cx);
            test_eq!(settings.draft().currency, "eur");
            assert!(settings.is_dirty());
        });

        // Switching to the stable model at the same width should not prompt for re-embedding.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(
                    |cfg| {
                        cfg.gemini.as_mut().unwrap().embedding_model =
                            Some("gemini-embedding-2".into())
                    },
                    cx,
                );
            });
        });
        cx.run_until_parked();

        let stale_bytes = std::fs::read(&config_path).unwrap();
        let stale_generation = harness.app.read_with(cx, |app, cx| {
            app.settings.read(cx).disk_generation_for_test()
        });

        cx.update(|window, cx| window.click("settings-save", cx));
        cx.run_until_parked();
        assert!(!cx.has_pending_prompt());

        harness.app.read_with(cx, |app, cx| {
            assert!(!app.settings.read(cx).is_dirty());
        });

        let saved = zqa::config::Config::from_file(&config_path).unwrap();
        test_eq!(saved.currency, "EUR");
        test_eq!(
            saved.gemini.as_ref().unwrap().embedding_model.as_deref(),
            Some("gemini-embedding-2")
        );

        let EngineCommand::ReloadConfig(reloaded) = harness.commands.try_recv().unwrap() else {
            panic!("expected ReloadConfig command after save");
        };
        test_eq!(reloaded.currency, "EUR");

        // A stale background poll read captured before Save must be dropped instead of reverting
        // the saved draft or sending the pre-save config back to the engine.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.apply_polled_bytes_for_test(Some(stale_bytes), stale_generation, cx);
            });
        });
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).draft().currency, "EUR");
            assert!(!app.settings.read(cx).is_dirty());
        });
        assert!(harness.commands.try_recv().is_err());

        // Engine reload errors surface as a warning banner and clear on the next success.
        harness
            .events
            .unbounded_send(UiEvent::ConfigReloaded(Err("Missing API key".into())))
            .unwrap();
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-engine-error").is_some());
        });

        harness
            .events
            .unbounded_send(UiEvent::ConfigReloaded(Ok(())))
            .unwrap();
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-engine-error").is_none());
        });

        // If the engine thread has already stopped, saving still writes to disk but warns that
        // the live session could not be updated.
        drop(harness.commands);
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(|cfg| cfg.currency = "CHF".into(), cx);
            });
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click("settings-save", cx));
        cx.run_until_parked();
        test_eq!(
            zqa::config::Config::from_file(&config_path)
                .unwrap()
                .currency,
            "CHF"
        );
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-engine-error").is_some());
        });
    }

    #[gpui_kit::test]
    fn gui_settings_syncs_external_changes_and_handles_parse_errors(cx: &mut TestAppContext) {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        zqa::config::Config::default()
            .write_to_file(&config_path)
            .unwrap();

        let (mut harness, cx) = GuiHarness::with_config_path(config_path.clone(), cx);
        cx.update(|window, cx| window.click("sb-settings", cx));
        cx.run_until_parked();

        // External write while clean syncs automatically via the periodic watcher and reloads
        // the engine.
        let external = zqa::config::Config {
            currency: "JPY".into(),
            max_retries: 6,
            ..Default::default()
        };
        external.write_to_file(&config_path).unwrap();

        cx.background_executor
            .advance_clock(super::settings::SYNC_POLL_INTERVAL);
        cx.run_until_parked();

        harness.app.read_with(cx, |app, cx| {
            let settings = app.settings.read(cx);
            assert!(!settings.is_dirty());
            test_eq!(settings.draft().currency, "JPY");
            test_eq!(settings.draft().max_retries, 6);
        });
        let EngineCommand::ReloadConfig(reloaded) = harness.commands.try_recv().unwrap() else {
            panic!("expected ReloadConfig command after external sync");
        };
        test_eq!(reloaded.currency, "JPY");

        // Invalid TOML on disk shows an error banner without clobbering the loaded draft.
        std::fs::write(&config_path, "model_provider = [invalid").unwrap();
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-disk-error").is_some());
        });
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).draft().currency, "JPY");
        });

        // Fixing the file clears the error banner and syncs again.
        let fixed = zqa::config::Config {
            currency: "CAD".into(),
            ..Default::default()
        };
        fixed.write_to_file(&config_path).unwrap();
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-disk-error").is_none());
        });
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).draft().currency, "CAD");
        });
    }

    #[gpui_kit::test]
    fn gui_settings_conflict_banner_and_save_confirmation(cx: &mut TestAppContext) {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        zqa::config::Config::default()
            .write_to_file(&config_path)
            .unwrap();

        let (mut harness, cx) =
            GuiHarness::starting_with_config_path(Some(config_path.clone()), cx);
        cx.update(|window, cx| window.click("sb-settings", cx));
        cx.run_until_parked();

        // Stage a local edit while starting, acknowledge an external disk change via "Keep my
        // edits", then let the engine finish starting: startup reconciliation must send the
        // acknowledged on-disk config (not the stale pre-change `saved_config`) while keeping the
        // dirty draft intact.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(|cfg| cfg.currency = "EUR".into(), cx);
            });
        });
        let kept_disk = zqa::config::Config {
            currency: "CAD".into(),
            ..Default::default()
        };
        kept_disk.write_to_file(&config_path).unwrap();
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-conflict-banner").is_some());
            window.click("settings-conflict-keep", cx);
        });
        cx.run_until_parked();

        harness.events.unbounded_send(UiEvent::Started).unwrap();
        cx.run_until_parked();

        let EngineCommand::ReloadConfig(started_cfg) = harness.commands.try_recv().unwrap() else {
            panic!("expected startup ReloadConfig command");
        };
        test_eq!(started_cfg.currency, "CAD");
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).draft().currency, "EUR");
            assert!(app.settings.read(cx).is_dirty());
        });

        // Modify config.toml externally while the draft is dirty.
        let external = zqa::config::Config {
            currency: "AUD".into(),
            ..Default::default()
        };
        external.write_to_file(&config_path).unwrap();

        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
        });
        cx.run_until_parked();

        // Conflict banner appears and local draft is preserved.
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-conflict-banner").is_some());
        });
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).draft().currency, "EUR");
        });

        // Clicking Save opens a confirmation prompt; cancelling leaves disk untouched.
        cx.update(|window, cx| window.click("settings-save", cx));
        assert!(cx.has_pending_prompt());
        cx.simulate_prompt_answer("Cancel");
        cx.run_until_parked();
        test_eq!(
            zqa::config::Config::from_file(&config_path)
                .unwrap()
                .currency,
            "AUD"
        );

        // Clicking Save again and choosing Overwrite writes the local draft and notifies the engine.
        cx.update(|window, cx| window.click("settings-save", cx));
        assert!(cx.has_pending_prompt());
        cx.simulate_prompt_answer("Overwrite");
        cx.run_until_parked();
        test_eq!(
            zqa::config::Config::from_file(&config_path)
                .unwrap()
                .currency,
            "EUR"
        );
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-conflict-banner").is_none());
        });
        let EngineCommand::ReloadConfig(reloaded) = harness.commands.try_recv().unwrap() else {
            panic!("expected ReloadConfig command after overwrite");
        };
        test_eq!(reloaded.currency, "EUR");

        // Reload button on the conflict banner adopts the external file.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(|cfg| cfg.currency = "CHF".into(), cx);
            });
        });
        let external = zqa::config::Config {
            currency: "SEK".into(),
            ..Default::default()
        };
        external.write_to_file(&config_path).unwrap();
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| pane.sync_from_disk(cx));
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click("settings-conflict-reload", cx));
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let settings = app.settings.read(cx);
            assert!(!settings.is_dirty());
            test_eq!(settings.draft().currency, "SEK");
        });
    }

    #[gpui_kit::test]
    fn gui_settings_controls_stay_inside_resized_window(cx: &mut TestAppContext) {
        let dir = tempfile::tempdir().unwrap();
        let config_path = dir.path().join("config.toml");
        let (harness, cx) = GuiHarness::with_config_path(config_path, cx);
        cx.update(|window, cx| window.click("sb-settings", cx));
        cx.run_until_parked();

        for (width, height) in [(1080., 760.), (760., 520.), (1080., 760.)] {
            cx.simulate_resize(size(px(width), px(height)));
            cx.run_until_parked();
            cx.update(|window, cx| {
                window.render_frame(cx);

                // Settings takes over the whole window; the app sidebar is hidden.
                assert!(window.try_find("sb-settings").is_none());

                for id in [
                    "settings-pane",
                    "settings-footer",
                    "settings-reload",
                    "settings-discard",
                    "settings-save",
                ] {
                    let bounds = window.find(id).bounds();
                    assert!(bounds.left() >= px(0.));
                    assert!(bounds.right() <= px(width));
                    assert!(bounds.top() >= px(0.));
                    assert!(bounds.bottom() <= px(height));
                }
            });
        }

        // Validation error prevents saving invalid currency.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(|cfg| cfg.currency = "US".into(), cx);
            });
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click("settings-save", cx));
        cx.run_until_parked();
        assert!(!dir.path().join("config.toml").exists());

        // Clearing the embedding model leaves the engine on the same default, so it saves without
        // asking.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(
                    |cfg| {
                        cfg.currency = "USD".into();
                        cfg.voyageai.as_mut().unwrap().embedding_model = None;
                    },
                    cx,
                );
            });
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click("settings-save", cx));
        assert!(!cx.has_pending_prompt());
        cx.run_until_parked();
        assert!(dir.path().join("config.toml").exists());

        // Changing the embedding width asks for confirmation before saving. CI pins the Voyage
        // model through `VOYAGE_AI_MODEL`, which overrides file edits, so the width (which has no
        // environment override) is the field that reliably changes the vectors here.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(
                    |cfg| cfg.voyageai.as_mut().unwrap().embedding_dims = Some(512),
                    cx,
                );
            });
        });
        cx.run_until_parked();
        cx.update(|window, cx| window.click("settings-save", cx));
        assert!(cx.has_pending_prompt());
        cx.simulate_prompt_answer("Cancel");
        cx.run_until_parked();
        test_eq!(
            zqa::config::Config::from_file(dir.path().join("config.toml"))
                .unwrap()
                .voyageai
                .unwrap()
                .embedding_dims,
            Some(zqa_rag::constants::DEFAULT_VOYAGE_EMBEDDING_DIM as usize)
        );

        cx.update(|window, cx| window.click("settings-save", cx));
        assert!(cx.has_pending_prompt());
        cx.simulate_prompt_answer("Save anyway");
        cx.run_until_parked();
        let saved = zqa::config::Config::from_file(dir.path().join("config.toml")).unwrap();
        test_eq!(saved.voyageai.as_ref().unwrap().embedding_dims, Some(512));

        // The Voyage AI page now differs from its defaults, so it offers a reset. Leaving settings
        // and coming back reopens the same page.
        cx.update(|window, cx| window.click("0-6", cx));
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_some());
            window.click("settings-back", cx);
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            assert!(window.try_find("settings-pane").is_none());
            window.click("sb-settings", cx);
        });
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            test_eq!(app.settings.read(cx).active_page(), 6);
        });

        cx.update(|window, cx| window.click("settings-reset-page", cx));
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            let draft = app.settings.read(cx).draft();
            let voyage = draft.voyageai.as_ref().unwrap();
            test_eq!(
                voyage.embedding_dims,
                Some(zqa_rag::constants::DEFAULT_VOYAGE_EMBEDDING_DIM as usize)
            );
            test_eq!(voyage.embedding_model, None);
        });
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });

        // Untouched provider pages (missing sections or unset optional fields) must not show
        // "Reset to defaults".
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(
                    |cfg| {
                        cfg.openai = None;
                        cfg.gemini = None;
                        cfg.ollama = None;
                        cfg.openrouter = None;
                        cfg.cohere = None;
                        cfg.voyageai.as_mut().unwrap().embedding_dims = None;
                    },
                    cx,
                );
            });
        });
        cx.run_until_parked();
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

        // An optional numeric field with a None default (reasoning_budget) is resettable when set
        // or invalid, and resets back to None.
        harness.app.update(cx, |app, cx| {
            app.settings.update(cx, |pane, cx| {
                pane.set_draft_for_test(
                    |cfg| cfg.anthropic.as_mut().unwrap().reasoning_budget = Some(1024),
                    cx,
                );
            });
        });
        cx.run_until_parked();
        cx.update(|window, cx| {
            window.click("0-1", cx);
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_some());
            window.click("settings-reset-page", cx);
        });
        cx.run_until_parked();
        harness.app.read_with(cx, |app, cx| {
            test_eq!(
                app.settings
                    .read(cx)
                    .draft()
                    .anthropic
                    .as_ref()
                    .unwrap()
                    .reasoning_budget,
                None
            );
        });
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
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
        cx.update(|window, cx| {
            window.render_frame(cx);
            assert!(window.try_find("settings-reset-page").is_none());
        });
    }

    /// The text of the trailing answer row, for assertions.
    fn trailing_answer(rows: &[ChatRow]) -> String {
        match rows.last() {
            Some(ChatRow::Answer(text)) => text.clone(),
            other => panic!("expected trailing answer, got {other:?}"),
        }
    }

    /// The lines of the trailing status row, for assertions.
    fn trailing_status_lines(rows: &[ChatRow]) -> Vec<&str> {
        match rows.last() {
            Some(ChatRow::Status(lines)) => lines.lines().collect(),
            other => panic!("expected trailing status row, got {other:?}"),
        }
    }

    #[test]
    fn stdout_chunks_merge_into_one_answer_row() {
        let mut rows = Vec::new();
        ZqaApp::fold_stdout(&mut rows, "Hello, ");
        ZqaApp::fold_stdout(&mut rows, "world!\n");

        assert_eq!(rows.len(), 1);
        assert_eq!(trailing_answer(&rows), "Hello, world!\n");
    }

    #[test]
    fn assistant_history_text_becomes_an_answer_row() {
        let item = ChatHistoryItem {
            role: MessageRole::Assistant,
            content: vec![
                ChatHistoryContent::Reasoning(" \n".into()),
                ChatHistoryContent::Text("".into()),
                ChatHistoryContent::Text("Assistant response".into()),
            ],
            native: None,
        };

        let rows = ChatRows::from_history(std::slice::from_ref(&item)).0;

        test_eq!(rows.len(), 1);
        assert_eq!(trailing_answer(&rows), "Assistant response");
    }

    #[test]
    fn tool_request_and_response_in_separate_items_become_one_row() {
        let history = [
            ChatHistoryItem {
                role: MessageRole::Assistant,
                content: vec![ChatHistoryContent::ToolCallRequest(ToolCallRequest {
                    id: "call-1".into(),
                    tool_name: "search".into(),
                    args: serde_json::json!({"query": "attention"}),
                })],
                native: None,
            },
            ChatHistoryItem {
                role: MessageRole::User,
                content: vec![ChatHistoryContent::ToolCallResponse(ToolCallResponse {
                    id: "call-1".into(),
                    tool_name: "search".into(),
                    result: Ok(serde_json::json!({"matches": 3})),
                })],
                native: None,
            },
        ];

        let rows = ChatRows::from_history(&history).0;

        assert_eq!(rows.len(), 1);
        let ChatRow::ToolCall(call) = &rows[0] else {
            panic!("expected a tool call row, got {:?}", rows[0]);
        };
        assert_eq!(call.name.as_ref(), "search");
        assert_eq!(call.args, serde_json::json!({"query": "attention"}));
        assert_eq!(call.response, Some(Ok(serde_json::json!({"matches": 3}))));
        assert!(!call.expanded);
    }

    #[test]
    fn tool_responses_complete_their_own_calls() {
        let mut rows = Vec::new();
        let transcript = ListState::new(0, super::ListAlignment::Top, px(0.));
        ZqaApp::start_tool_call(
            &mut rows,
            "a".into(),
            "search".into(),
            serde_json::json!({}),
        );
        ZqaApp::start_tool_call(
            &mut rows,
            "b".into(),
            "summarize".into(),
            serde_json::json!({}),
        );

        // Parallel calls can finish out of order, and a response can arrive without its call.
        ZqaApp::finish_tool_call(
            &mut rows,
            &transcript,
            "b".into(),
            "summarize".into(),
            Err("failed".into()),
        );
        ZqaApp::finish_tool_call(
            &mut rows,
            &transcript,
            "a".into(),
            "search".into(),
            Ok(serde_json::json!(1)),
        );
        ZqaApp::finish_tool_call(
            &mut rows,
            &transcript,
            "c".into(),
            "search".into(),
            Ok(serde_json::json!(2)),
        );

        // A call still running when the command ends is marked failed; finished calls keep theirs.
        ZqaApp::start_tool_call(
            &mut rows,
            "d".into(),
            "search".into(),
            serde_json::json!({}),
        );
        ZqaApp::interrupt_tool_calls(&mut rows, &transcript);

        let responses: Vec<_> = rows
            .iter()
            .map(|row| match row {
                ChatRow::ToolCall(call) => (call.id.as_ref(), call.response.clone()),
                other => panic!("expected a tool call row, got {other:?}"),
            })
            .collect();
        assert_eq!(
            responses,
            [
                ("a", Some(Ok(serde_json::json!(1)))),
                ("b", Some(Err("failed".to_string()))),
                ("c", Some(Ok(serde_json::json!(2)))),
                ("d", Some(Err(INTERRUPTED_TOOL_CALL.to_string()))),
            ]
        );
    }

    #[test]
    fn blank_stdout_before_any_answer_is_dropped() {
        let mut rows = Vec::new();
        ZqaApp::fold_stdout(&mut rows, "\n");

        assert!(rows.is_empty());
    }

    #[test]
    fn styled_text_becomes_a_styled_row_unless_it_is_all_secondary() {
        let span = |text: &str, style| StyledSpan {
            text: text.into(),
            style,
        };
        let mut rows = Vec::new();

        ZqaApp::fold_styled(
            &mut rows,
            &[
                span("Usage:\n", TextStyle::Heading),
                span("/help\n\n", TextStyle::Plain),
                span("Commands:\n", TextStyle::Heading),
            ],
        );
        ZqaApp::fold_styled(&mut rows, &[span("Search took 1s\n", TextStyle::Secondary)]);

        let [ChatRow::Styled(text, styles), ChatRow::Status(status)] = rows.as_slice() else {
            panic!("expected a styled row and a status row, got {rows:?}");
        };
        test_eq!(text, "Usage:\n/help\n\nCommands:");
        let ranges: Vec<_> = styles.iter().map(|(range, _)| range.clone()).collect();
        test_eq!(ranges, [0..7, 14..23]);
        assert!(
            styles
                .iter()
                .all(|(_, style)| matches!(style, TextStyle::Heading))
        );
        test_eq!(status, "Search took 1s");
    }

    #[test]
    fn styled_lines_split_at_the_first_run_of_tabs() {
        let text = "Commands:\n/help\t\t\tShow help\n\n/batch cancel <id>\tCancel";

        test_eq!(
            ZqaApp::styled_lines(text),
            [
                StyledLine::Text(0..9),
                StyledLine::Columns(10..15, 18..27),
                StyledLine::Text(28..28),
                StyledLine::Columns(29..47, 48..54),
            ]
        );
    }

    #[test]
    fn consecutive_stderr_lines_merge_into_one_status_row() {
        let mut rows = Vec::new();
        ZqaApp::fold_stderr(&mut rows, "Vector search completed in 1.20s\n");
        ZqaApp::fold_stderr(&mut rows, "Final draft completed in 3.40s\n");

        assert_eq!(rows.len(), 1);
        assert_eq!(
            trailing_status_lines(&rows),
            [
                "Vector search completed in 1.20s",
                "Final draft completed in 3.40s"
            ]
        );
    }

    #[test]
    fn stdout_between_stderr_lines_preserves_order() {
        let mut rows = Vec::new();
        ZqaApp::fold_stderr(&mut rows, "Vector search completed in 1.20s\n");
        ZqaApp::fold_stdout(&mut rows, "an answer\n");
        ZqaApp::fold_stderr(&mut rows, "Final draft completed in 3.40s\n");

        assert_eq!(rows.len(), 3);
        assert_eq!(
            trailing_status_lines(&rows),
            ["Final draft completed in 3.40s"]
        );
    }

    #[test]
    fn blank_stderr_lines_are_dropped() {
        let mut rows = Vec::new();
        ZqaApp::fold_stderr(&mut rows, "\n\n");

        assert!(rows.is_empty());
    }

    #[test]
    fn only_the_ready_phase_accepts_commands() {
        assert!(Phase::Ready.accepts_commands());
        assert!(!Phase::Running.accepts_commands());
        assert!(!Phase::Resuming.accepts_commands());
        assert!(!Phase::Stopping.accepts_commands());
        assert!(!Phase::ShuttingDown.accepts_commands());
        assert!(!Phase::Ended.accepts_commands());
    }

    #[test]
    fn new_is_recorded_as_a_reset_not_a_user_turn() {
        let mut rows = Vec::new();
        let mut pending = false;
        ZqaApp::record_command(&mut rows, &mut pending, "/new");

        assert!(rows.is_empty());
        assert!(pending);
    }

    #[test]
    fn ordinary_commands_are_echoed_as_user_turns() {
        let mut rows = Vec::new();
        let mut pending = false;
        ZqaApp::record_command(&mut rows, &mut pending, "/stats");

        assert_eq!(rows.len(), 1);
        assert!(matches!(rows[0], ChatRow::User(_)));
        assert!(!pending);
    }

    #[test]
    fn deferred_reset_clears_the_transcript_on_success() {
        let mut rows = vec![ChatRow::User("hi".into()), ChatRow::Answer("hello".into())];
        let mut pending = true;
        ZqaApp::finish_command(&mut rows, &mut pending, Ok(true));

        assert!(rows.is_empty());
        assert!(!pending);
    }

    #[test]
    fn failed_reset_keeps_the_transcript_and_reports_the_error() {
        let mut rows = vec![ChatRow::User("hi".into()), ChatRow::Answer("hello".into())];
        let mut pending = true;
        ZqaApp::finish_command(&mut rows, &mut pending, Err("save failed".into()));

        assert_eq!(rows.len(), 3);
        assert!(matches!(rows.last(), Some(ChatRow::Failed(_))));
        assert!(!pending);
    }
}
