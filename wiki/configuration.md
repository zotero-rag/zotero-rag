---
type: Configuration
title: Runtime Configuration
description: Provider settings, API credentials, and runtime defaults loaded from user configuration and environment variables.
tags: [configuration, providers, security]
timestamp: 2026-12-31T02:07:18-05:00
---

# Configuration sources

The user configuration file is `~/.config/zqa/config.toml`. It selects the
providers and models used for generation, embeddings, and optional reranking,
along with runtime limits such as concurrent requests and retries.

`zqa`'s `load_config` applies sources in this order, later ones winning: TOML,
then environment variables (`Config::read_env`), then CLI arguments. The
executable loads a local `.env` file first, so it can supply environment values
without putting credentials in TOML. Only `zqa` reads the environment:
`into_rag_config` converts the result into the config structs
[zqa-rag](/rag.md) consumes, copying `max_retries` into every provider config
and `max_concurrent_requests` into the embedding-capable ones.

Environment overrides include each provider's API key (`GEMINI_API_KEY` takes
priority over `GOOGLE_API_KEY`), model and small-model names (for example
`ANTHROPIC_MODEL` and `ANTHROPIC_MODEL_SMALL`), embedding models,
`OLLAMA_BASE_URL`, the reranker models `VOYAGE_AI_RERANKER` and
`COHERE_RERANKER`, and `MAX_CONCURRENT_REQUESTS`. Provider selection is not
exposed as an environment option.

`Config::write_to_file` writes the configuration back atomically, following
symlinks (for example, Stow-managed files) and keeping file permissions; it
does not preserve comments. The [zqa-gui](/gui.md) settings pane uses it.

Keep real credentials out of version control. A configuration file that is
managed with dotfiles should leave secret values blank and rely on environment
variables or a local `.env` file instead.

# Provider roles

| Role | Purpose |
| --- | --- |
| Generation | Produces conversational answers and tool calls. |
| Embedding | Converts library chunks and queries into vectors for retrieval. |
| Reranking | Optionally refines retrieved results before they reach the answer model. |

The provider registry supports Anthropic, OpenAI, OpenRouter, Gemini, and
Ollama for generation; OpenAI, Voyage AI, Cohere, Gemini, and
Ollama for embeddings; and Voyage AI, and Cohere for reranking.
Reranking is disabled when `reranker_provider` is omitted. Model names,
dimensions, token limits, and provider-specific options belong to each
provider's configuration section. `embedding_dims` (also
`OPENAI_EMBEDDING_DIMS` or `OLLAMA_EMBEDDING_DIMS`) must match the embedding
model's output width, or a reduced width for models that support dimension
reduction (OpenAI's text-embedding-3 family, Voyage AI, Cohere v4 and later,
Gemini Embedding). Cohere v3 models have fixed widths (1024, or 384 for light
variants), and a mismatched value is rejected. Changing `embedding_dims` or the
embedding model requires rebuilding the index, since old and new vectors are
incompatible. See [zqa-rag](/rag.md) for the provider and
retrieval abstractions.

# Reasoning settings

Reasoning is off by default for all providers. Each generation provider's
section can set `reasoning_budget` (a token budget) or `reasoning_effort`
(`none`, `minimal`, `low`, `medium`, `high`, `xhigh`, or `max`); effort is
the more widely supported form. When only one of the two is given, the other
is derived from a fixed mapping. Gemini accepts only `reasoning_effort`
(there is no Gemini `reasoning_budget` key),
since its Interactions API has no token budget. Anthropic validates the
configured effort at config load and routes it through the output-level
`effort` parameter of its adaptive-thinking models rather than a token
budget. Invalid effort values are rejected with an error listing the
accepted levels.

# Operational settings

`max_concurrent_requests` (default 1) controls concurrent embedding requests,
while `max_retries` (default 3) controls retries after rate limits and server
errors.
`tool_iteration_limit` bounds how many tool-call round trips a single user
message may trigger before the model is forced to answer without tools
(default 20). `currency` sets the ISO 4217 code that session cost estimates
are shown in (default `USD`); costs are converted with the latest European
Central Bank reference rate, fetched from the Frankfurter API, and fall back to
USD for currencies the ECB does not publish or when the rate cannot be fetched.

# File locations

| Item | Location |
| --- | --- |
| Configuration | `~/.config/zqa/config.toml` |
| State directory | `ZQA_STATE_DIR` if set, otherwise `zqa/` under the XDG state directory (or `~/.local/state`) |
| Vector database | `LANCEDB_URI` if set, otherwise `<state dir>/data/lancedb-table` |
| Saved conversations | `<state dir>/conversations/` |

`LanceZoteroStore::from_schema` resolves the database URI from `LANCEDB_URI`, falling back to `<state dir>/data/lancedb-table` when a UTF-8 state directory is available, and finally to the relative `data/lancedb-table` default.

# Related concepts

[System overview](/system-overview.md) shows where these choices affect the
runtime pipeline. [The CLI](/cli.md) owns user-facing setup and command flows.
