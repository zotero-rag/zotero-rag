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
* Has a native GUI that shares its config, conversations, and database with the CLI. For now, you have to [build it from source](crates/zqa-gui/README.md).

### Limitations

* Equations don't always survive PDF parsing, especially ones that use the `bmatrix`, `cases`, or `align` environments, so this is where models are most likely to make mistakes. Newer models (Sonnet 5+, for example) are fairly good at working out what the equation was supposed to be.
* Tables and figures are skipped, so `zqa` only knows what the paper's text says about them.
* Only PDFs attached to journal articles, conference papers, and preprints are indexed for now ([#489](https://github.com/zotero-rag/zotero-rag/issues/489)). Linked files aren't supported yet either ([#490](https://github.com/zotero-rag/zotero-rag/issues/490)).
* There are several other feature requests/bugs currently being tracked in [Issues](https://github.com/zotero-rag/zotero-rag/issues). Note that internally, issues are prioritized and stories are planned using [Linear](https://linear.app), so some metadata such as the priorities may not be up-to-date on GitHub Issues. This is not to discourage you from opening a GitHub issue yourself; those automatically sync to the Linear board, so I will see them.

## Installation

This project is written in Rust, so you'll need `cargo` installed. If you don't already have it installed, follow the instructions from [the Rust website](https://rustup.rs/).

The most straightforward way to install this is using `cargo` directly:

```bash
cargo install zqa@0.2.0
```

You can install the "nightly" version (the `HEAD` of the GitHub repo, which will likely be newer than the latest release) using

```bash
cargo install --git https://github.com/zotero-rag/zotero-rag zqa
```

In general, this "nightly" release should be stable enough to use, but YMMV (if it means anything, though, I use the nightly version since it's convenient; I am therefore incentivized to fix bugs I encounter). This version will report its version `--version` as the latest stable release, so if you wish to switch to a new "stable" version when a release is made, it should, in theory, work seamlessly.

The crates.io release is kept up-to-date with the latest release on GitHub, so there's no benefit to using one over the other.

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

## Security

You should know that this comes with no warranty and I assume no liability if this bankrupts you, burns your house down, etc. etc. I can, however, give you reasonable security precautions that I use (in descending order of importance):

* **Set spending limits on your API keys.** If the provider does not have this option, set up email alerts for costs (and *please*, read your email; an alert mechanism is only as useful as the attention you pay to it). I have mine set to about $15 for Anthropic and $5 for Voyage AI.
* **Turn off automatic top-up.** This makes denial-of-wallet attacks harder.

# Developers Developers Developers

## Project Structure

The project is organized into six Rust crates:

- **zqa-macros**: Declarative macros; right now, this is just macros for tests
- **zqa-macros-proc**: Proc macros; it currently has one macro, also for tests
- **zqa-pdftools**: PDF parsing and text extraction
- **zqa-rag**: Provider clients for generation, embedding, and reranking, the tool-calling loop, and the vector database
- **zqa**: Command-line interface, the tools the model can use, and library indexing
- **zqa-gui**: Native GUI, built on GPUI Kit

## Requirements

- Rust 1.95 or higher for the CLI. Building `zqa-gui` or the full workspace requires Rust 1.100 or higher.
- Zotero with a local library
- API keys for the providers you use. With the defaults, that means Anthropic (for generation) and Voyage AI (for embeddings and reranking)

> [!NOTE]
> On Linux, the project is configured to use the `mold` linker for faster linking. You can either install `mold` by following the [repo's instructions](https://github.com/rui314/mold) or simply remove the `rustflags` line from `.cargo/config.toml`.

## Contributing

If you wish to contribute, comment on an issue you want to work on (or create an issue and then comment on that), and open a PR. The [CONTRIBUTING.md](./CONTRIBUTING.md) file has some basic troubleshooting steps, especially for issues that I've faced repeatedly. Make sure you run `cargo clippy --all-targets --all-features` and `cargo fmt --all` (this also runs in CI).

A good first issue is one that interests you as a user. The best issues to work on (in open-source in general) are ones that you personally have with the project. If you're stuck or need help getting started, just comment on the issue you want to work on, and I'll give you pointers. This project being entirely in Rust, however, I will assume you have some experience with it.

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

You can set `OLLAMA_BASE_URL` to any server running locally, *as long as it supports the Anthropic Messages API format*. Fortunately, this seems to be most such projects. For example, if you use an Apple Silicon Mac (i.e., one with an M-series chip), then you may prefer to use LM Studio over `ollama`, since it supports using the Apple Neural Engine and you will get *much* faster results with the same models. LM Studio's server also supports the Anthropic Messages API format out of the box, so all you would need to do is to load the models, start the server, and set `OLLAMA_BASE_URL=http://127.0.0.1:1234`.

You likely don't need _all_ of these in your `.env` file: add just the ones you need, and defaults will be used for all the others. Remove the ones you don't need instead of leaving them blank, since a blank value overrides the default. The exception to this is if you're _contributing_--in which case you will need all of the API keys set so that tests can run locally. Because the LLM space changes often, most tests are written without mocking so that any breaking changes caused by APIs changing is caught early.

## Running the program

You can run the code using

```bash
cargo run --bin zqa
```

The binary exposes some options, but most of them are unlikely to be useful at the moment for end-users.

## Testing

To run unit tests, a simple `cargo test` should suffice. Note that some tests are configured to not run in CI by checking for the `CI` environment variable. Similarly, integration tests do not run by default, and are enabled via the `INTEGRATION_TESTS` environment variable.

To see what a full session does, edit the commands in `test_live_session` (in `crates/zqa/src/cli/app.rs`) and run `cargo test -p zqa test_live_session -- --ignored --nocapture`. It uses your own config and API keys, so it costs money, but it runs on a small test library and leaves your own data alone. See [AGENTS.md](AGENTS.md#debugging) for details.

# Reporting issues

To report a bug, please re-run using `--log-level debug` and add the logs to your issue.

# FAQ

**Does this support vim motions?** Yes, obviously. Set up your `.inputrc` accordingly (on macOS, the program will also respect `.editrc`, and this takes precedence over `.inputrc`, which acts as a fallback).

**Will you make a GUI?** There is one! For now, you have to build it from source: see [`crates/zqa-gui`](crates/zqa-gui/README.md).

**I'm getting a "possible credentials error"!** Check that you set an API key in your `config.toml`, `.env`, or in your environment variables. Then, check that the API key has access to the API and is valid. Finally, check that your account has credits loaded.

**How do I write a config file for this?** Read [the docs](./README.md).

**Is this blazing fast?** Of course, it's written entirely in Rust. Here are your obligatory rocket emojis 🚀🚀

# Acknowledgements

Thank you to arXiv for use of its open access interoperability.

# License

MIT License - See [LICENSE](LICENSE) for details.
