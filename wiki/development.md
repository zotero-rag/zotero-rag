---
type: Development Guide
title: Development Workflow
description: Workspace layout, local requirements, and commands for building, testing, and linting the project.
tags: [development, rust, ci]
timestamp: 2026-12-10T17:51:50-05:00
---

# Workspace

The Cargo workspace contains six crates, all under `crates/`:

| Crate | Role |
| --- | --- |
| `zqa` | Command-line application. |
| `zqa-gui` | Native GPUI desktop front-end (unpublished). |
| `zqa-rag` | RAG, provider, and vector-storage library. |
| `zqa-pdftools` | PDF parsing and text-extraction library. |
| `zqa-macros` | Declarative macro crate. |
| `zqa-macros-proc` | Procedural macro crate. |

Building `zqa-gui` needs platform GUI dependencies; see [zqa-gui](/gui.md)
for the macOS and Linux requirements.

See [system overview](/system-overview.md) for their runtime relationship and
[macros](/macros.md) for the supporting crates.

# Local requirements

Use Rust 2024 edition or later. A local Zotero library and provider credentials
are needed for end-to-end use; see [runtime configuration](/configuration.md).
On Linux, `.cargo/config.toml` uses the `mold` linker for faster linking. Install
`mold` or remove that linker setting when it is unavailable.

The repository's `mise.toml` wraps `cargo` with `mbx`.

# Continuous integration

- The Clippy, coverage, and build workflows install `protobuf-compiler` plus
  the GPUI Linux packages listed in [zqa-gui](/gui.md).
- `build-zqa.yml` runs `cargo test -p zqa -p zqa-gui` on a pinned Rust
  toolchain, so GUI interaction tests run in CI.
- Other checks run formatting, Clippy with warnings denied, and `cargo-deny`.
  `deny.toml` bans `anyhow` except through listed third-party wrappers
  (`prost-derive` and the GPUI crates).
- Changes only under `wiki/` do not trigger the build workflows.
- Release builds (`cd.yml`, `.gitlab-ci.yml`) use the `dist` profile, which
  inherits `release` and adds `strip`, thin LTO, and one codegen unit. On
  macOS, Rust symbols are also hidden from the binary's exports to reduce its
  size.

# Common commands

| Purpose | Command |
| --- | --- |
| Build a release binary | `cargo build --release` |
| Build a distribution binary | `cargo build --profile dist --bin zqa` |
| Run the CLI | `cargo run --bin zqa` |
| Run the GUI | `cargo run -p zqa-gui` |
| Test the workspace | `cargo test --workspace` |
| Test one crate | `cargo test -p zqa-rag` |
| Format | `cargo fmt --all` |
| Check formatting | `cargo fmt --all -- --check` |
| Lint | `cargo clippy --all-targets --all-features -- -D warnings` |
| Benchmark PDF tools | `cargo bench -p zqa-pdftools` |

# Test notes

Integration tests in `crates/zqa/tests/` are disabled by default and use the
`INTEGRATION_TESTS` environment variable. When debugging PDF behavior, the
ignored PDF diagnostics can be run with `cargo test -p zqa-pdftools <test_name>
-- --ignored --nocapture`. GUI interaction tests run with
`cargo test -p zqa-gui gui_`.

`STYLE.md` sets documentation rules beyond `AGENTS.md`: each `# Errors` bullet
names the error enum variant, and `# Safety` sections appear only on
`unsafe fn` (`unsafe` blocks get `// SAFETY:` comments).

Do not commit API keys. Keep secrets in `.env` or the user configuration file,
and use `RUST_BACKTRACE=1` when investigating Rust failures.
