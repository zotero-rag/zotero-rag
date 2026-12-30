# zqa

A research agent for your Zotero library, written in Rust. Ask it a question, and it finds and reads the relevant papers, then answers with citations.

## Overview

You can use `zqa` from the command line or through a native GUI. It started out as a standard Retrieval-Augmented Generation (RAG) pipeline, but the model now runs the search itself. It has tools to search your library, pull the relevant passages out of the papers it picks, and search arXiv for papers you don't have. It decides which to use, and can keep searching until it has enough to answer.

Your library is indexed locally with embeddings, so you can also search it by meaning without asking a question.

### Features

* Answers questions from your library, with an APA reference list by default. Ask for another citation style if you prefer one.
* Searches arXiv when your library doesn't cover a question, then downloads and reads the papers it needs.
* Reads PDFs that aren't in your library: type `@` to pick one from your current directory.
* Search-only mode lists the most relevant papers, without using a generation model.
* Supports Anthropic, OpenAI, Gemini, OpenRouter, and Ollama for generation; Voyage AI, OpenAI, Gemini, Cohere, and Ollama for embedding; and Voyage AI and Cohere for reranking.
* Stores embeddings locally using LanceDB.
* Saves your conversations, so you can `/resume` them later, and shows what each one costs.
* Has a native GUI that shares its config, conversations, and database with the CLI. For now, you have to [build it from source](https://github.com/zotero-rag/zotero-rag/blob/master/crates/zqa-gui/README.md).

### Limitations

* Equations don't always survive PDF parsing, especially ones that use the `bmatrix`, `cases`, or `align` environments, so this is where models are most likely to make mistakes. Newer models (Sonnet 5+, for example) are fairly good at working out what the equation was supposed to be.
* Tables and figures are skipped, so `zqa` only knows what the paper's text says about them.
* Only PDFs attached to journal articles, conference papers, and preprints are indexed for now ([#489](https://github.com/zotero-rag/zotero-rag/issues/489)). Linked files aren't supported yet either ([#490](https://github.com/zotero-rag/zotero-rag/issues/490)).
* There are several other feature requests/bugs currently being tracked in [Issues](https://github.com/zotero-rag/zotero-rag/issues). Note that internally, issues are prioritized and stories are planned using [Linear](https://linear.app), so some metadata such as the priorities may not be up-to-date on GitHub Issues. This is not to discourage you from opening a GitHub issue yourself; those automatically sync to the Linear board, so I will see them.

## Usage

When you first run the CLI, you will be guided through setting up a config. This config file (see Configuration below for more details) contains details such as your preferred model provider and API keys. 

If you use a program like `stow` to manage your dotfiles, I recommend you either don't store your API keys in the config, or ensure your `~/.config/zqa/config.toml` is in `.gitignore`. If you prefer the former option, leave the API keys in the config file blank, and use environment variables or a `.env` file where you're working. For example, [my config](https://github.com/yrahul3910/dotfiles/blob/master/.config/zqa/config.toml) leaves placeholders for the API keys, and I have `.env` files in the directories where I actually use this. Now, I can safely use `stow` to keep my config synced across machines.

Once you have a config set up, you should first run `/process`, which will use your embedding provider to create a vector database. This step can take a long time! On my machine, with about 1500 papers in my Zotero library, this took about 3 hours when using `ollama` locally for embeddings, and about 40 minutes when using Voyage AI (the default). A lot of the delay with the APIs is mostly to respect their rate limits; the PDF parsing itself took about 3 seconds. It's possible that some PDFs fail to process when you're back; this is fine, and you can re-run `/process` at any time to handle failed/new Zotero entries. Each run also re-embeds PDFs whose text has changed, updates titles you edited in Zotero, and removes items you deleted.

To index a large library in smaller runs, use `/process 50` to try up to 50 new items, then repeat the command to continue. Items that are already indexed don't count toward the limit. Items that fail don't hold up the rest: each run picks up after the last item tried, and the failed ones are retried once zqa has gone through the whole library.

If you use Voyage AI for embeddings, you can also run `/batch create` to submit your library to its batch API, then `/batch check` to see whether the results are ready and save them.

The easiest way to get started is to run `/help`. This gives you a list of things you can do. If you only need to use this to ask questions, you simply type in your question and hit Enter. It's likely you might want to do other things as well; for example, `/search <query>` gives you papers in your library that are most relevant, with no further processing. This is particularly useful if you know some relevant keywords or ideas used by that paper. This also takes about 3 seconds and is *very* cheap, so it's an appealing option. You can also run it without entering the prompt, as `zqa search <query>`, which prints one title per line so you can pipe it into other tools.

When asking questions, you can also use @ to select a file in your local directory, and that file will be parsed (but not added to either Zotero or to the vector database). You can then ask questions based on that file, and the model can still search your library and arXiv to answer them.

The CLI has a `readline` implementation, so it respects your `.inputrc`. You can use

```
set editing-mode vi
```

in your `~/.inputrc` to use vim motions (the default is emacs bindings).

It is unlikely that you will run into a scenario where everything seems broken, but you can run `/checkhealth` to run health checks on your LanceDB database and `/doctor` to attempt to provide suggestions (but note that this does not actually apply the suggested fixes).

## Configuration

The TOML config goes in `~/.config/zqa/config.toml`, and has the following structure:

```toml
model_provider = "anthropic"  # Generation model provider
embedding_provider = "voyageai"  # Embedding model provider
reranker_provider = "voyageai"  # Omit this to disable reranking
max_concurrent_requests = 5  # Max concurrent embedding requests
max_retries = 3  # Max retries when network requests fail
tool_iteration_limit = 20  # Max tool call-processing iterations per user message
currency = "USD"  # ISO 4217 code for cost estimates; falls back to USD if no rate is available

# `log_level` is a CLI-only arg so it isn't applied inadvertently.

# Provider-specific configs. This allows you to merely change the `model_provider`
# above and have the settings for that provider applied.
[anthropic]
model = "claude-sonnet-5-6"
model_small = "claude-haiku-5-5"
api_key = "sk-ant-..."
max_tokens = 64000
reasoning_budget = 2048  # For Opus 4.5 and earlier
reasoning_effort = "high"  # For newer models

[ollama]
model = "muse-glimmer:30b"
model_small = "qwen3.5:0.8b"
max_tokens = 16384
embedding_model = "embeddinggemma-2"
embedding_dims = 768
reasoning_budget = 2048
base_url = "http://localhost:11434"  # Defaults to local ollama instance

[openai]
model = "gpt-6.2-sol"
model_small = "gpt-6-luna"
api_key = "sk-proj-..."
max_tokens = 64000
embedding_model = "text-embedding-3-large"
embedding_dims = 3072
reasoning_effort = "high"  # Supported by the most models

[gemini]
model = "gemini-4-neon"
model_small = "gemini-helium"
api_key = "AI..."
embedding_model = "gemini-embedding-2"
embedding_dims = 3072
reasoning_effort = "high"

[voyageai]
reranker = "rerank-3"
embedding_model = "voyage-4-large"
embedding_dims = 2048
api_key = "..."

[cohere]
reranker = "rerank-v5.0-pro"
embedding_model = "embed-v5.0-pro"
embedding_dims = 1536
api_key = "..."

[openrouter]
api_key = "..."
model = "google/gemini-4-neon"
model_small = "google/gemini-helium"
max_tokens = 64000
reasoning_effort = "high"
reasoning_budget = 2048
```

### Set up environment variables

Environment variables override the matching keys in `config.toml`. `zqa` (the CLI and GUI) reads them at startup; the `zqa-rag` library never reads the environment and takes every setting from the configs `zqa` passes it. The CLI also loads a `.env` file, but the GUI doesn't, so for the GUI, use `config.toml` or export the variables before starting it. For the CLI, create a `.env` in the directory you run `zqa` from, with the variables you need from this list:

```
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=
ANTHROPIC_MODEL_SMALL=

OPENAI_API_KEY=
OPENAI_EMBEDDING_MODEL=
OPENAI_EMBEDDING_DIMS=
OPENAI_MODEL=
OPENAI_MODEL_SMALL=

VOYAGE_AI_API_KEY=
VOYAGE_AI_MODEL=
VOYAGE_AI_RERANKER=

COHERE_API_KEY=
COHERE_MODEL=
COHERE_RERANKER=

GEMINI_API_KEY=
GEMINI_MODEL=
GEMINI_MODEL_SMALL=
GEMINI_EMBEDDING_MODEL=

LANCEDB_URI=

OPENROUTER_MODEL=
OPENROUTER_MODEL_SMALL=
OPENROUTER_API_KEY=

OLLAMA_MODEL=
OLLAMA_MODEL_SMALL=
OLLAMA_BASE_URL=
OLLAMA_EMBEDDING_MODEL=
OLLAMA_EMBEDDING_DIMS=

MAX_CONCURRENT_REQUESTS=5
```

The model choices in the example config above are defaults, and you can omit them. `MAX_CONCURRENT_REQUESTS` defaults to 1. By default, the app uses Anthropic for generation and Voyage AI for embedding. This is currently the recommended settings (and so you won't need an OpenAI API key set up).

`OPENAI_EMBEDDING_DIMS` (and each provider's `embedding_dims` config key) must match the embedding model's output width, or a reduced width for models that support dimension reduction (OpenAI's text-embedding-3 family, Voyage AI, Cohere v4/v5, Gemini Embedding). Cohere v3 models have fixed widths: set `embedding_dims = 1024` for the standard English/multilingual models or `384` for their light variants; the model selects the API output width. If you change your embedding model or dimensions, delete `~/.local/state/zqa/data/lancedb-table/` and run `/process` to rebuild the index, since old and new vectors are incompatible.

You likely don't need _all_ of these in your `.env` file: add just the ones you need, and defaults will be used for all the others. Remove the ones you don't need instead of leaving them blank, since a blank value overrides the default.

# Reporting issues

To report a bug, please re-run using `--log-level debug` and add the logs to your issue.

