# Change Log

# v0.2.0

The big one this time is a GUI: `zqa-gui` is a native front-end that shares its config and database with the CLI. Under the hood, the CLI and GUI now run the same engine and talk to it through events, which is what made the GUI possible. There's also arXiv search, cost estimates in your own currency, and a lot of PDF parsing fixes.

## Upgrading

* **Check your embedding model before running `/process`.** The default embedding model changed for Ollama (`embeddinggemma-2`, 768 dims), OpenAI (`text-embedding-3-large`, 3072 dims) and Cohere (`embed-v5.0-pro`). If you use one of these and never set `embedding_model` and `embedding_dims` in your config, either pin the old values or delete `~/.local/state/zqa/data/lancedb-table/` and re-run `/process`, since old and new vectors are incompatible. Voyage AI (the default) is unchanged, and Gemini's new default (`gemini-embedding-2`) works with vectors from the old one.
* **Gemini no longer takes `reasoning_budget`.** Use `reasoning_effort` instead.
* **ZeroEntropy support has been removed.** Switch to Voyage AI or Cohere for embedding and reranking. If you used ZeroEntropy for embedding, also delete `~/.local/state/zqa/data/lancedb-table/` and re-run `/process`.
* **`/embed` and `/embed fix` are gone.** Items that fail to embed are no longer stored, so the next `/process` retries them. `/process` also re-embeds rows left with blank text or zero vectors by older versions.
* The `--tui` option has been removed; it never did anything.
* The first run after upgrading migrates your database so it can track which PDFs belong to the same paper. This happens once and does not re-embed anything.

## Added

* **GUI** (`crates/zqa-gui`), built on GPUI Kit. It has conversation history and `/resume`, collapsible tool call panels, progress bars, a usage footer, first-run setup, a settings pane that stays in sync with `config.toml`, and suggestions for slash commands and `@` PDF mentions as you type. For now, build it from source with `cargo run -p zqa-gui`.
* **arXiv tools**: the model can search arXiv, then download and read papers to answer your question. Downloaded PDFs are cached.
* `zqa search <query>` runs a search without entering the prompt, and prints one title per line so you can pipe it into other tools.
* `/process <N>` processes up to N new items, so you can index a large library in smaller runs.
* `/process` lists the items that failed to embed in its summary, and removes items that are no longer in your Zotero library.
* Cost estimates can be shown in your own currency with the new `currency` option. First-run setup picks it from your locale or time zone.
* Reasoning is now shown while the model thinks.
* Prompt caching for Claude models (including Claude models on OpenRouter), so follow-up turns and tool loops cost less.
* The model now decides how many papers a retrieval returns.
* `tool_iteration_limit` config option to cap tool calls per message (default 20).
* zqa warns about saved conversations it can't read, instead of skipping them silently.
* Papers with more than one PDF (for example, supplementary material) now appear once in search results, and the model can see and read the paper's other PDFs. `/dedup` keeps all of them.
* `/process` re-embeds PDFs whose text has changed, and picks up titles you edited in Zotero.

## Changed

* Updated the default models for every provider. Anthropic now defaults to Claude Sonnet 5.6, with Claude Haiku 5.5 as the small model.
* Gemini generation now uses the Interactions API. Reasoning effort maps to Gemini's thinking levels, and OpenAI's reasoning effort is mapped per model.
* Reasoning stays off for OpenAI and Ollama unless you configure it.
* Costs are now priced from the token counts each provider reports, including embeddings and reranking, and by prompt-size tier for models that charge more for long prompts.
* Displayed token usage no longer counts embedding and reranking input tokens.
* The user's question is now sent to the model as typed, without a summarization wrapper.
* Adjacent short sections of a PDF are merged into one chunk instead of becoming tiny chunks.
* OpenAI requests no longer store responses server-side, and request encrypted reasoning instead.
* Release binaries are about half the size.

## Fixed

* zqa can read your Zotero database while Zotero is running.
* Trashed Zotero items are no longer indexed.
* PDF parsing: much better handling of CID-keyed fonts (multiple CMaps, missing or malformed `ToUnicode` maps, `/W` widths), simple fonts with `ToUnicode` maps, word boundaries, math fonts, Type 3 fonts, prose after radicals and fraction bars, sub/superscript markers at the end of a line, and the text before the first section.
* Failed embeddings are no longer stored as zero vectors, and successful batches are kept when other batches fail.
* `max_concurrent_requests`, `max_retries`, `max_tokens` and embedding dimensions from your config are now respected by every provider.
* 401 and 403 responses are reported as credential errors.
* Rerank requests stay within the provider's size limits, including for symbol-heavy PDF text.
* Gemini requests that fail with a malformed tool call or return no output are retried.
* Reasoning and tool calls are preserved correctly across turns and saved with the conversation, so `/resume` restores them.
* A paper with no authors no longer makes the whole search fail when you ask a question.
* The model now gets a paper's authors in the right order, and institutional authors are listed correctly.
* PDFs with no extractable text are no longer stored.
* zqa no longer crashes at startup if an API key isn't set.
* First-run setup is skipped when stdin isn't a terminal, instead of failing and never being offered again.
* Answering a batch menu with an out-of-range number no longer panics.
* Newer `/batch` results are no longer dropped when an older batch for the same item is fetched first.

## For library users

* `zqa` now exposes an event-driven session (`EngineEvent`) for front-ends, and `zqa-rag` reports progress through an `on_event` callback with `AgentEvent`.
* `zqa-rag` no longer reads environment variables; pass every setting through its configs.
* Tool failures are returned as `Result`, health checks and `/doctor` diagnoses are returned as data, and the `ApiClient` trait is removed in favour of a shared agentic loop.
* `CompletionApiResponse::usage` is now a `Vec<ModelUsage>` (use `total_usage` for totals), `ModelPricing` has pricing tiers, and `estimated_cost` is in microdollars instead of cents.
* `zqa`'s store searches return one `PaperMatch` per paper, with its best matching PDF and a list of the others.
* `zqa-pdftools` no longer has the `DEFAULT_SAME_WORD_THRESHOLD` constant.
* `zqa-rag` now uses `lancedb` 0.42 and `arrow` 59.
* `compute_source_embeddings` and `compute_query_embeddings` can return null entries for texts that failed to embed.

# v0.1.0

The first stable release, six months after the betas. Most of the work went into the PDF parser, a tool-based agent for answering questions, more providers, and batch embedding.

## Upgrading

* The LanceDB database now lives in zqa's state directory instead of the directory you run zqa from. Set `LANCEDB_URI` if you want to keep using an existing database somewhere else.
* The database now has a metadata table with the embedding provider, model and table version, so zqa can warn you when the two get out of sync.

## Added

* Questions are now answered by an agent with tools: a retrieval tool over your library, a summarization tool, and title generation for conversations.
* `@` mentions for local PDFs, with fuzzy file name suggestions. The file is parsed and searched for the question, but not added to Zotero or your library's index. `/docs` lists and clears these files.
* Ollama for generation and embedding (any local server that speaks the Anthropic Messages API works), and ZeroEntropy for embedding and reranking.
* Batch embedding with `/batch` (create, check, fetch and cancel), for Voyage AI. zqa checks for pending batches at startup.
* `/resume` to continue an earlier conversation, plus command suggestions as you type.
* `/config` to show the configuration in use, and `/dedup` to remove duplicate items.
* Cost estimates for each query, including embedding and reranking.
* Reasoning settings for each provider, and a small model setting used for cheaper sub-tasks.
* zqa checks that your API keys are set at startup, and masks them when you type them in.

## Changed

* PDFs are now split into chunks by section instead of being embedded whole.
* The PDF parser was rewritten around a tokenizer. Table and image skipping, `TJ` blocks and font handling all moved to it, and it handles more CID-keyed font layouts.
* The CLI was restructured around commands, and failing worker threads no longer bring down `/process`.

# v0.1.0-beta.2

Released two days after the first beta, to publish to crates.io: `cargo install zqa` works from here on.

* The library crates were renamed from `rag` and `pdftools` to `zqa-rag` and `zqa-pdftools`, so they could be published.
* Fixed the doctests and the minimum supported Rust version in CI.

# v0.1.0-beta.1

Initial beta release!
