---
type: Crate
title: zqa CLI
description: The interactive application that processes Zotero libraries, manages sessions, and orchestrates search and RAG queries.
tags: [cli, zotero, rag]
timestamp: 2026-12-31T02:07:18-05:00
---

# Startup and state

`crates/zqa/src/main.rs` loads `.env` before starting the Tokio runtime. `zqa::run` then:

1. Loads the configuration with `load_config` (TOML, then environment, then CLI arguments).
2. Builds a store with `store_or_placeholder`, which falls back to a placeholder store when the configuration cannot build one yet.
3. Runs the startup checks inside `render_while`, so their prompts and messages render like any other command output.
4. Calls `open_store`, which builds the real `LanceZoteroStore` from the possibly updated configuration and [migrates it](#store-schema-and-migration), even when startup reported an error.

`LanceZoteroStore::from_schema` resolves the database URI when creating a store (see [runtime configuration](/configuration.md)).

The startup checks are:

- the first-run marker check, with a Retry / Ignore / Show error / Quit prompt
  if it fails;
- first-run setup (`oobe`), which asks its questions through prompt events;
- warnings for missing API keys (`Warning` for generation, `Error` for
  embedding and the configured reranker);
- a status line with the number of pending batch jobs.

Setup runs only when the session is interactive: no subcommand was given and
stdin is a terminal. A subcommand such as `zqa search <query>` still gets the
API-key and batch notices on stderr.

The REPL uses `rustyline` with history in `~/.zqa_history`. It keeps the
current chat history, title, imported documents, and session state in the
application context. `/quit` and interrupting the REPL both save the current
conversation; if the save fails, `/quit` reports the error and the REPL keeps
running.

# Commands

| Command | Purpose |
| --- | --- |
| `/process` | Read new Zotero items, parse their PDFs, add embeddings to the local store, refresh the metadata of stored items, and remove stale items. |
| `/search <query>` | Run vector retrieval and print paper titles without generation. |
| Natural-language input | Run a full RAG query; inputs shorter than ten characters are rejected as accidental prompts. |
| `/index`, `/dedup`, `/stats` | Maintain and inspect the local vector store. |
| `/checkhealth`, `/doctor` | Inspect storage health and diagnose database problems. |
| `/new`, `/resume` | Start a fresh conversation or load a saved one. |
| `/docs list`, `/docs remove <key>`, `/docs clear` | Inspect or remove session-scoped imported PDFs. |
| `/batch create`, `/batch check`, `/batch cancel <id>` | Manage supported provider batch-embedding jobs. |
| `/config`, `/help`, `/quit` | Display configuration, help, or leave the REPL. |

The non-interactive `zqa search <query>` subcommand runs the `/search` handler
without the REPL. It prints one title per line to stdout and the timing line to
stderr, rejects a blank query, and ignores `BrokenPipe` so it can be piped into
`head`.

# Engine events

All command output and input goes through `zqa::io::EngineEvent` values sent
over an `mpsc` channel, not through direct writes to stdout or reads from
stdin. The same events drive the terminal and [zqa-gui](/gui.md).

| Variant group | Variants | Purpose |
| --- | --- | --- |
| Output | `Text`, `StyledText { spans }`, `Reasoning`, `StatusUpdate`, `Warning`, `Error` | Answer text, styled reports, reasoning summaries, and status. |
| Tools | `ToolCall { name, id, args }`, `ToolResponse { name, id, response }` | Forwarded from the agent loop; `response` is `Result<Value, String>`. A cancelled tool call gets no `ToolResponse`. |
| Input | `Confirm`, `Choose`, `Line`, `Secret` | Prompts that carry a `oneshot` reply channel. `Choose` replies are 0-based. |
| Usage | `TokenUsage { usage }` | A usage delta for each priced provider call. |
| Progress | `ProgressStart`, `ProgressUpdate`, `ProgressComplete` | Progress bars or spinners keyed by ID; emitted while parsing library items. |

`EngineEvent` is `#[non_exhaustive]`. Events are not a failure signal; callers
use the command's returned `Result`. `StyledText` spans carry a `TextStyle`
(`Plain`, `Heading`, `Secondary`, `Success`, `Warning`, `Error`), and a tab
separates columns. Code emits events with `Context::emit` and
`Context::emit_multiple`; zqa-rag's `AgentEvent` converts into `EngineEvent`.

In the terminal, `render_while` runs a `tokio::select!` loop over the command
future and the event receiver. It renders each event through
`EngineEvent::handle_event` and the `Display` impl, drains remaining events
when the command finishes, sums `TokenUsage` into a usage footer, and clears
any unfinished progress bars. The `Display` impl adds no trailing newline,
except after `ToolCall` and `ToolResponse`. Reasoning renders dimmed and
italic. Failed tool responses print in red. Long tool responses are shortened
with `truncate_json`. The `Timed` tool wrapper reports tool timing as dimmed
`StyledText`.

# Library processing

`/process` reads Zotero metadata, converts parsed PDFs to Arrow record batches,
embeds them, and asks `LanceZoteroStore` to upsert them.

- The metadata query excludes items in Zotero's trash (`deletedItems`).
- `with_zotero_db` can read the library while Zotero is running: when
  `zotero.sqlite` is locked, it reads a temporary copy of the database and its
  WAL file, retrying up to 10 times, 500 ms apart.
- 100 or more new items trigger a confirmation prompt.
- `remove_stale_library_items` deletes store rows whose items are gone from
  Zotero. A failure is a warning; processing continues.
- `refresh_stale_metadata` updates the title, PDF path, `parent_key`, and `attachment_title` of stored rows that differ from Zotero, without parsing or embedding the PDF again. It keeps the stored `file_hash`, which describes the PDF that was last parsed. If there is none, it stores the hash of the file on disk, not Zotero's, which may belong to a version that has not been downloaded yet. A failure is a warning; processing continues.
- `find_changed_items` finds stored PDFs that were replaced or edited. It compares the stored `file_hash` with Zotero's, and hashes the file on disk only if they differ or Zotero has none, for example because the library doesn't sync files. `/process` parses the changed PDFs again. If the text is the same, `save_items_with_same_text` updates only the metadata; otherwise the PDF is embedded again. If parsing or embedding fails, the old row stays and the next run retries. `/batch create` does not look for changed PDFs.
- `/batch check` replaces a stored row that has text and a nonzero embedding only if the batch embedded the PDF that is on disk now and the row's `file_hash` is different. The order in which batches are imported or retried therefore doesn't matter. If the PDF can't be read or the batch has no hash for it, the row stays, and the next `/process` updates it if it is outdated.
- Only items whose `library_key` is not in the store count as new. Rows with blank text or an all-zero embedding are treated as missing, so they are parsed again.
- PDFs with no extractable text, such as scans, are not stored: a blank row can rank above real papers in a vector search. `/process` and `/batch create` count them in the parse summary, `/batch check` drops them from older batches, including when it retries failed items, and `/process` deletes a stored row if its PDF still has no text. They are parsed again on every run, in case the PDF has changed.
- After refreshing rows and after saving new ones, `/process` adds them to the existing search indices. If that fails, it sends a `Warning` event and searches are slower until `/index` succeeds. Only `/index` and `/batch` imports create the indices.
- Items whose embedding fails are left out of the store and listed in the
  summary (up to five titles), so the next `/process` picks them up again.

The store is the application-specific layer over [zqa-rag](/rag.md)'s `LanceBackend`. Its records include Zotero library keys, titles, PDF paths, and PDF text. `LanceZoteroStore::from_schema` resolves the database location from `LANCEDB_URI`, `<state dir>/data/lancedb-table`, or the relative default `data/lancedb-table`.

# Store schema and migration

`get_schema` in `utils/arrow.rs` defines the columns, and `SCHEMA_VERSION` is its version. Besides the title, path, text, and embedding, each row has:

| Column | Contents |
| --- | --- |
| `library_key` | Zotero key of the PDF attachment. Identifies the row. |
| `parent_key` | Zotero key of the paper the PDF belongs to, so PDFs of the same paper share it. A migrated row holds its own `library_key` here until it is filled in from Zotero. |
| `file_hash` | MD5 hash of the PDF that the stored text came from, in the format Zotero uses, or null if unknown. The schema migration and imports of batches created before this column existed store Zotero's hash without reading the PDF, so a PDF that had already changed by then is not found. |
| `attachment_title` | Title of the attachment in Zotero, or null. |

`LanceZoteroStore::migrate` runs at startup, before any command. If the store's version is lower than `SCHEMA_VERSION`, it runs the missing steps and then records the new version. Migrating to version 1 adds the last three columns and fills them in from Zotero without recomputing embeddings.

- If Zotero cannot be read or has no items, `migrate` logs a warning and leaves the version unrecorded, so the next start tries again. Until then, each PDF counts as its own paper, and `/dedup` refuses to run because it could delete PDFs of the same paper.
- If the store is newer than this `zqa` supports, or the migration fails, startup returns `CLIError::MigrationError` and no commands run.
- If the migration succeeds but the search indices cannot be updated, `open_store` sends a `Warning` event and startup continues. Searches are slower until `/index` succeeds.

To change the schema, increase `SCHEMA_VERSION` and add a step to `migrate`. An interrupted step runs again at the next start, so it must be safe to run twice.

# Deduplication

`/dedup` compares papers by title. If several Zotero items share a title, it keeps every PDF of the first one it finds and deletes the rows of the others. Two PDFs of the same item (the same `parent_key`) are never duplicates. If the PDFs of an item have different titles in the store, the item is deleted only if all of those titles are duplicates. This can happen after a rename, because `/process` does not refresh rows that are waiting to be parsed again.

`/dedup` uses the stored `parent_key` and does not read Zotero. After you merge two items or move a PDF to another item, run `/process` first to update the store. Otherwise `/dedup` still sees two papers and can delete one of the PDFs, which the next `/process` indexes again under the right item.

# Query execution

`/search` prints the titles of up to ten papers, one per line. A paper with several PDFs is listed once.

`/search` and `retrieval_tool` both use `LanceZoteroStore::vector_search`, which returns papers instead of PDFs:

- It fetches the `2 * limit` closest PDFs and keeps those of the first `limit` papers, grouped by `parent_key`. If a reranker is configured, it reranks only those.
- Each paper is ranked by its best PDF and returned with the metadata of its other stored PDFs. All of this comes from the store, not from Zotero.
- `retrieval_tool` gives the model the item ID of the best PDF and lists the IDs of the others. Item IDs are attachment keys, which `summarization_tool` accepts. If the attachment has a title, the extraction prompt names the file, so the model can tell a supplement from the paper. `summarization_tool` reports a PDF with no extractable text as an error instead of sending it to the LLM.

A natural-language query sends the user's text unchanged, with the summarize
system prompt, to the generation model. `build_query_tools` always registers
retrieval and summarization tools and the session-document tools
(`list_documents` and the user-document tool), even when no PDFs are imported.
The request applies the configured [tool iteration limit](/configuration.md)
from [zqa-rag](/rag.md). When the conversation has no title yet, a background
task generates one with the small model.

`record_usage` emits a `TokenUsage` event for each priced call as it reports
usage and marks the conversation dirty. Costs are stored in `UsageMetadata` in
microdollars (1 USD = 1,000,000). Embedding and reranking calls add cost but no
token counts, so the displayed tokens cover only generation. The usage footer
shows the turn's input and output tokens and the session cost, converted to
the configured `currency` with a cached exchange rate.

Imported PDFs are parsed with [zqa-pdftools](/pdf-processing.md), but live only
for the current session. This lets a question refer to a local PDF without
adding it to Zotero or the vector index.

# Saved conversations

Conversations are saved as `SavedChatHistory { history, date, title, usage }`
in `conversations/conversation_<millis>.json` under the state directory.
`get_conversation_history` skips files it cannot read or parse and logs a
warning. `/resume` lists conversations through a `Choose` prompt;
`resume_conversation` saves the current conversation before loading the chosen
one. Each history item can carry a raw provider payload for native replay (see
[zqa-rag](/rag.md#native-replay)); the design is in
`docs/design/04_conversation_storage.md`, of which Phase 0 is implemented.

# Embeddable sessions

`zqa::session::Session` lets other front-ends, such as [zqa-gui](/gui.md), reuse
the full retrieval and generation pipeline without depending on crate
internals.

| Method | Behavior |
| --- | --- |
| `Session::new(config, event_tx)` | Creates a session that emits `EngineEvent`s to an optional `mpsc::Sender`. |
| `start()` | Runs the startup checks, then rebuilds and migrates the store; returns `CLIError::ConfigError` if the final configuration still cannot build one, or `CLIError::MigrationError` if the store cannot be [migrated](#store-schema-and-migration). |
| `dispatch(&str)` | Runs one command; returns a `Send` future resolving to `Result<bool, CLIError>` (`false` after `/quit`). |
| `resume_conversation(&SavedChatHistory)` | Saves the current conversation and loads another. |
| `reload_config(Config)` | Validates the active providers, keeps the database URI, rebuilds the store, and clears the exchange-rate cache. |
| `conversation_id()` | Opaque `ConversationId` that changes when a different conversation is loaded. |
| `conversation()` | A `SavedChatHistory` snapshot of the current conversation. |

# Related concepts

[System overview](/system-overview.md) describes the full data flow.
[Runtime configuration](/configuration.md) documents provider selection, and
[macros](/macros.md) documents the test helpers used by this crate.
