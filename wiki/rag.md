---
type: Crate
title: zqa-rag
description: The reusable library for provider clients, embeddings, reranking, and LanceDB-backed vector retrieval.
tags: [rag, providers, lancedb]
timestamp: 2026-12-25T15:29:55-05:00
---

# Responsibilities

`zqa-rag` separates provider-specific API details from the application. It
owns configuration types, LLM client creation, embedding and reranking
factories, the vector-backend abstraction, LanceDB integration, pricing, and
storage diagnostics. [The CLI](/cli.md) supplies Zotero-specific records and
user interaction on top of those interfaces.

The crate reads no environment variables or configuration files. Every
setting, including API keys, comes from config structs passed in by the
caller; [zqa](/configuration.md) does the environment and TOML loading. Only
`#[cfg(test)]` helpers in `config::test_env` read keys from the environment.

# Provider registry

`ProviderRegistry` maps a canonical `ProviderId` to factories for each
capability. A provider configuration selects a factory, which creates one of
these objects:

| Capability | Registered providers |
| --- | --- |
| Generation | Anthropic, OpenAI, OpenRouter, Gemini, Ollama |
| Embeddings | OpenAI, Voyage AI, Cohere, Gemini, Ollama |
| Reranking | Voyage AI, Cohere |
| Batch embeddings | Voyage AI |

The registry also registers embedding implementations with LanceDB. This keeps
provider selection in configuration rather than in application-specific code.

# LLM and tool interface

`ChatRequest` carries the message, chat history, an optional system prompt,
`max_tokens`, reasoning settings, a list of `Tool` trait objects, an optional
`tool_iteration_limit`, and an optional `on_event` callback. The system prompt
is mapped onto each provider's native system-instruction field.

`on_event` receives `AgentEvent` values (`events.rs`): `Text`, `Reasoning`,
`ToolCall { id, name, args }`, and `ToolResponse { id, name, response }`.
Text, reasoning, and tool-call events fire in response order before any tool
runs; each `ToolResponse` fires as its tool finishes, so responses arrive in
completion order.

Each tool supplies a name, description, JSON Schema for its arguments, and an
asynchronous `call` returning `Result<Value, String>`. Tool failures and calls
to unknown tool names become `Err` results in `ToolCallResponse.result`, which
are sent back to the model rather than aborting the loop.

## Reasoning

Reasoning is off unless configured: `LLMClient::get_reasoning_config` returns
`None` when the provider section sets no budget or effort. `ReasoningConfig`
accepts a token budget, an effort level (`none` through `max`), and a summary
preference; `normalize` fills in whichever of budget or effort is missing.
Providers adapt that form to their native API:

| Provider | Mapping |
| --- | --- |
| Anthropic | Adaptive-thinking models get the output-level `effort` parameter and `display: "summarized"`; `minimal` maps to `low`. With reasoning off, Sonnet 5.5+ sends `thinking.type: "between_tools"`; Opus 5.5+, Fable, and Mythos models, which cannot disable thinking, send no `thinking` and `effort: "low"`; other models send `"disabled"`. |
| OpenAI | Sends `reasoning.effort` with a summary (default `auto`) only when reasoning is configured. |
| Gemini | Maps effort onto the Interactions API's `thinking_level` (no token budget); `none` becomes `low` with a warning, `xhigh` and `max` become `high`. Requests `thinking_summaries: "auto"` only when reasoning is configured. |
| OpenRouter | Reports the `reasoning` field of each choice. |
| Ollama | Uses non-adaptive thinking driven by `reasoning_budget`. |

Reasoning text surfaces as `ContentType::Reasoning`, distinct from regular
text, so consumers can render or ignore it separately.

## Agentic loop

All generation providers share one loop. Each provider implements the internal
`AgenticClient` trait: it builds an initial history in its native message
format, performs one request-response round trip (`send_once`), and projects
saved history items back into native form (`project_history_item`). The shared
`send_message` default method dispatches tool calls until the model returns
text without tool requests.

The loop stops after `tool_iteration_limit` round trips (15 by default). On
the final turn, tools stay in the request but calls are forbidden with
`tool_choice: none` (Anthropic, OpenAI, OpenRouter, Gemini); Ollama drops the
tools instead. Tools are omitted only when the first turn is also the last.

`CompletionApiResponse` holds `usage: Vec<ModelUsage>` with one entry per
provider request (including retries), `history_additions` with the new
`ChatHistoryItem`s for the turn, and a `text()` helper that skips reasoning and
tool calls. `total_usage()` sums the per-request usage.

## Native replay

`ChatHistoryItem` has an optional `native: NativePayload` holding the raw
provider response body, the `ModelRef` that produced it (provider,
`ApiFlavor`, model, and requested model), and a `FrameHash`: an xxh3-128 hash
of the system prompt and tool definitions. A provider replays the raw payload
only for assistant items from the same provider and API flavor:

| Provider | Extra replay condition |
| --- | --- |
| Anthropic | None; thinking blocks are stripped when the frame hash differs from the current request. |
| OpenAI | None. Requests send `store: false` and, for models that support it, `include: ["reasoning.encrypted_content"]`. |
| Gemini | Same model, ignoring a `models/` prefix. |
| OpenRouter | Same model, ignoring a `:suffix`; replays `reasoning_details` so reasoning continues across turns. |
| Ollama | Same model, ignoring `:latest`; thinking signatures are optional. |

Other items are rebuilt from the canonical `ChatHistoryContent`. Canonical
reasoning is replayed as plain text on Anthropic, OpenAI, and OpenRouter, and
as a model-output text step on Gemini. See
`docs/design/04_conversation_storage.md` for the storage design.

## Provider notes

- Anthropic enables prompt caching with a top-level ephemeral `cache_control`
  when tools are present or history has more than one item. OpenRouter does
  the same for `anthropic/` models; a `NOTE:` comment links the two.
- Gemini uses the Interactions API (`POST /v1beta/interactions`, `store:
  false`). It retries, up to `max_retries`, malformed-tool-call errors, failed
  interactions, and completed interactions with no output; otherwise a bad
  status returns `LLMError::GenerationError`.
- `LLMError::from_status` reports 401 and 403 responses as `CredentialError`.

# Requests and retries

`request_with_backoff` retries 429 and 5xx responses up to the configured
`max_retries` (default 3), honoring `retry-after`. The delay is 2^attempt
seconds plus jitter, with the exponent capped at 6 (64 s). Embedding batches
run with up to `max_concurrent_requests` (default 1) in flight.

# Usage and pricing

Every request yields a `ModelUsage` covering input, cache-write, cache-read,
output, and reasoning tokens. `get_model_pricing` loads rates from LiteLLM's
`model_prices_and_context_window.json`, cached on disk according to
caller-supplied `PricingCacheOptions` and memoized in-process. It also tries
`voyage/<model>` and bare model names for OpenRouter `vendor/model` IDs, and
prices Ollama at zero.

`ModelPricing` holds base `TokenRates` (USD per token) plus prompt-size
`PricingTier`s parsed from LiteLLM's `*_above_<N>k_tokens` keys.
`estimate_cost` prices one request, picking the tier by its input tokens, so
callers sum per-request estimates. `get_usd_exchange_rate` fetches a currency
conversion rate from the Frankfurter API.

# Retrieval pipeline

Embedding providers implement LanceDB's embedding-function interface and the
`Embed` trait, whose `embed_query` returns a `QueryEmbedding` with the vector
and the provider-reported input tokens, so query embeddings can be priced.
`get_embedding_provider_with_config` returns an `Arc<dyn Embed>`, and the common
embedding layer handles batching, retries, and concurrency. Failed or missing
embeddings are null entries in the Arrow array rather than zero vectors; empty
texts still get zero vectors without an API call.

Voyage AI and Cohere use asymmetric `input_type` parameters: stored chunks are
embedded as documents and queries as search queries. The configured
`embedding_dims` is sent to every provider that supports reduced widths and
used as the vector schema width:

| Provider | Dimension handling |
| --- | --- |
| OpenAI | `dimensions` |
| Voyage AI | `output_dimension` |
| Cohere | `output_dimension`; Embed v3 models have fixed widths (1024, or 384 for light), and a mismatched configuration is rejected. |
| Gemini | Top-level `outputDimensionality` for `gemini-embedding-001`, `embedContentConfig.outputDimensionality` otherwise; the returned width is checked. |

Rerankers implement the `Rerank` trait, which returns result ordering for a
query and candidate texts.

`VectorBackend` is the generic persistence boundary: it defines connection,
indexing, insertion, updates to existing rows, deduplication, metadata, schema
versioning, and vector-search operations.
`vector_search` returns the records plus the query embedding's input tokens.
`LanceBackend` is the current implementation. It stores data and metadata
tables, records the embedding provider and model, and tracks data-table version
drift so health checks can detect out-of-band updates. Its default location is
the `LANCEDB_URI` constant (`data/lancedb-table`); `LanceBackend::with_uri`
takes another.

`schema_version` and `set_schema_version` read and record the version of the application's schema. A store that has never had one returns `None`. `LanceBackend` keeps the version in a `schema_version` column of the metadata table, and `LanceBackend::with_schema_version` sets the version to record when the backend creates the data table. The application decides what each version means and runs the migrations. [The CLI](/cli.md) describes the ones `zqa` has.

`update_existing_rows` updates matching rows and ignores the rest of the batch. The batch can leave columns out, so callers can change metadata without recomputing embeddings. `LanceBackend` also updates the existing indices afterwards, because LanceDB drops the updated rows from them.

# Storage operations

Health checking is backend-agnostic: `checkhealth` defines `HealthCheckResult`
and the `HealthCheckable` trait, and each backend implements the checks that
apply to it. Checks that do not apply are reported as absent. `LanceBackend`
reports table access, size, row counts, index state, and version drift.
`HealthCheckResult::report()` returns `HealthCheckReportLine`s with a
`HealthCheckStatus` (`Pass`, `Info`, `Warn`, `Fail`), stopping after a failed
check that later checks depend on.

`doctor` returns `Vec<Diagnosis { symptom, help }>` as data and runs no fixes.
[The CLI](/cli.md) renders both through `/checkhealth` and `/doctor`.

# Logging

`logging::preview` is a non-allocating display adapter that caps logged values
at 512 bytes with a truncation notice. Debug logs use it for request and
response bodies; it does not redact anything.

# Related concepts

[Runtime configuration](/configuration.md) selects providers and models.
[PDF processing](/pdf-processing.md) produces the text chunks that the
application converts into vector-store records.
