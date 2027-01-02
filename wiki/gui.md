---
type: Crate
title: zqa-gui
description: The native GPUI desktop front-end that reuses the zqa engine, configuration, and LanceDB database.
tags: [gui, gpui, rag]
timestamp: 2027-01-01T19:36:02Z
---

# Purpose

`zqa-gui` is a native desktop front-end for the RAG pipeline, built on
[GPUI Kit](https://gpui-kit.com/) (`gpui-kit` 1.2). It is a separate,
MIT-licensed crate in the workspace rather than a feature of `zqa`. GPUI Kit
provides a single crates.io dependency that pins and re-exports compatible
GPUI, component, and asset crates.

# Architecture

The window is a chat-style harness over the same engine the CLI drives; there
is no second implementation of the pipeline. `bridge::spawn_engine` runs a
`zqa::session::Session` (see [the CLI](/cli.md#embeddable-sessions)) on a
dedicated thread with its own Tokio runtime.

| Direction | Channel | Messages |
| --- | --- | --- |
| GUI to engine | `EngineCommand` | `Dispatch(String)`, `ResumeConversation`, `ReloadConfig`, `Shutdown` |
| GUI to engine | `cancel_tx` | Cancel the running command. |
| Engine to GUI | `UiEvent` | `Engine(EngineEvent)`, `Done`, `ConversationResumed`, `ConfigReloaded`, `Started`, `Cancelled`, `ShutdownComplete` |

The engine thread runs `Session::start()` first (including first-run setup)
and then sends `Started`. Commands and config reloads that arrive while
another command runs are queued; reloads coalesce into one pending config, and
`Shutdown` interrupts in-flight work. Events still queued when a command ends
are forwarded before `Done` or `Cancelled`.

The view tracks a `Phase` (`Starting`, `Ready`, `Running`, `Resuming`,
`Stopping`, `ShuttingDown`, `Ended`), shown in the header. Only `Ready`
accepts commands, so startup prompts appear before any command runs. The engine
stops without sending `Started` if startup ends in `CLIError::ConfigError` or
`CLIError::MigrationError`, since there is no usable store.

The GUI opens the same LanceDB database and reads the same
[runtime configuration](/configuration.md) as the CLI, so real queries need the
same provider credentials.

# Window layout

The window has no system title bar; `make_draggable` draws its drag surfaces.
On macOS the background is blurred; on Linux with client decorations the app
draws its own minimize, zoom, and close buttons.

- **Sidebar**: "New chat" (`/new`), "Help" (`/help`), a "History" list of saved
  conversations (title and preview), and a "Settings" toggle.
- **Transcript**: `ChatRow`s (`User`, `Reasoning`, `ToolCall`, `Answer`,
  `Styled`, `Status`, `Failed`). Consecutive answer chunks merge into one
  answer and consecutive status lines into one block. Styled text with tab
  columns is laid out with a fixed-width first column.
- **Tool panels**: each tool call is a collapsible panel matched to its
  response by ID. It shows a spinner while running and a check or X when done;
  expanding it shows pretty-printed arguments and response. Panels still
  running when a command ends are marked interrupted.
- **Progress**: progress events show as a progress bar with a count when the
  total is known, or a spinner otherwise. All tasks clear when a command ends.
- **Usage footer**: sums `TokenUsage` events into input tokens, output tokens,
  and cost. It resets on `/new`. `format_count` has a `NOTE:` to stay in sync
  with `format_number` in the CLI.
- **Prompts**: `Confirm`, `Choose`, `Line`, and `Secret` events become queued
  `PromptCard`s with their own input (masked for secrets) and "Skip" and
  "Send" buttons. Skip cancels the running command.

Scroll panes use native scroll bounce and GPUI Kit scrollbars, and the
transcript scrolls to the bottom on each event.

# Conversations

Clicking a history entry sends `ResumeConversation`. A typed `/resume` is
detected by comparing `Session::conversation_id()` before and after the
command. Either way, the GUI rebuilds the transcript from the saved history
(pairing tool calls with responses across history items), replaces the usage
total, and refreshes the history list. `/new` clears the transcript only after
the command succeeds.

# Settings pane

`settings::SettingsPane` edits a draft of the file-backed configuration in
`~/.config/zqa/config.toml`, without environment overrides, so `.env` secrets
are never written to the file. It has pages for General settings and each
provider (Anthropic, OpenAI, Gemini, Ollama, OpenRouter, Voyage AI, Cohere).

- Save (`cmd-s` on macOS, `ctrl-s` elsewhere) writes the file with
  `Config::write_to_file`, which drops comments, then sends `ReloadConfig`. The
  engine applies it with `Session::reload_config`.
- A background poll every second compares the file on disk. A clean draft
  adopts external edits; a dirty draft shows a conflict banner with "Reload
  from disk" and "Keep my edits". Saving over a changed file asks whether to
  cancel, reload, or overwrite.
- After the engine reports `Started`, the pane pushes the on-disk config to the
  engine once, in case setup or an edit changed it.
- Parse and reload errors appear as alerts, and unsaved changes are flagged in
  the sidebar and header.

# Closing

`cmd-w` and `cmd-q` on macOS (`ctrl-w` and `ctrl-q` elsewhere), along with the
window close button, all call `request_exit`. If work is running, the GUI asks
whether to keep working or quit. Shutdown dispatches `/quit` to save the
conversation; the app closes the window and exits only after `ShutdownComplete`
succeeds, and a failed save leaves the GUI usable. Typing `/quit` or `/exit`
runs the same save path through `Dispatch` and closes the app when
`Done(Ok(false))` arrives. Closing the window during first-run setup ends
startup quietly.

# Platform requirements and tests

Building `zqa-gui` requires Rust 1.100 or later. On macOS, install the Xcode
command line tools. On Linux, font, display-backend, and related packages are
required (`clang`, `libfontconfig-dev`, `libwayland-dev`,
`libxkbcommon-x11-dev`, `libx11-xcb-dev`, `libzstd-dev`, `libvulkan1`); the
crate README also lists Fedora and Arch commands, and CI installs the same set.
GPUI's dependency graph is large, so the first build is slow.

Interaction tests use a `GuiHarness` in `main.rs` and run in CI with
`cargo test -p zqa -p zqa-gui`. Run them locally with
`cargo test -p zqa-gui gui_`. See [development workflow](/development.md) for
workspace-wide commands.

# Related concepts

[System overview](/system-overview.md) describes where the GUI sits relative
to the CLI and libraries. [The CLI](/cli.md) documents the command set, the
engine events, and the `Session` driver the GUI builds on.
