# Style Guide

- `use` blocks are grouped with blank lines separating external crates, std, and local modules.
- Module-level docs use `//!` at the top of the file describing the module's purpose. They can also give more detailed descriptions of how to use the module or how it connects to the others in the crate, especially if it mostly contains `pub` types and functions.
- Avoid abbreviations unless standard (e.g., `LLM`, `API`).
- Interfaces should be flexible, unsurprising, obvious, and constrained (see "Rust for Rustaceans").
- Common derives: `Debug`, `Clone`, `PartialEq`, `Serialize`, `Deserialize`, `Default` where useful.
- `anyhow` is disallowed. Prefer enums and `thiserror`, with `#[from]` for conversion where possible. If multiple error types map to one variant, use explicit `impl From<..>` blocks.
- Clippy allowances are specific and minimal (e.g., `too_many_arguments`, `too_many_lines` for complex functions).
- Writing to stdout/stderr is not allowed, except for `EngineEvent` implementations. Outside of tests, `println!`, `print!`, `eprintln!`, and `eprint!` and banned.
- Prefer channels over `Arc<Mutex<...>>` when a channel is simple enough; this is a preference, not a strict ban.
- Prefer atomics for shared primitive types when an `Atomic*` exists (e.g., `AtomicUsize`, `AtomicBool`) over `Arc<Mutex<...>>`.
- Prioritize performance in `zqa-pdftools`, but readability still counts.
- Use the Conventional Commits style for commit messages. Mark breaking changes accordingly, and add a `BREAKING: ` line in your commit's details describing it.

## Docs and comments

- Public types and functions have `///` docs.
- For API functions or abstractions such as traits that are expected to be the idiomatic way to do something (such as the `Tool` trait in `zqa-rag`), a good docstring includes a code example that ends up as a doctest.
- Function docs follow this pattern:
```rs
/// Description
///
/// # Arguments
///
/// * `some_arg` - Description
///
/// # Returns
///
/// Description
```
  - Summary line.
  - Optional paragraph(s) for context.
  - `# Arguments`, `# Returns`, `# Errors`, `# Panics`, `# Safety` sections as appropriate, in that order.
- Section formatting:
  - Insert a blank `///` line after each section header (`# Arguments`, `# Returns`, `# Errors`, `# Panics`, `# Safety`).
  - `# Arguments`, `# Panics`, and `# Errors` are always bulleted lists, even with a single item.
  - Each `# Errors` bullet must specify the error enum variant returned for that failure case (e.g., `CLIError::LanceError`), not just the top-level error type. Use links (e.g., `[`CLIError::LanceError`]`).
  - `# Returns` is a sentence for a single value; use bullets only if returning multiple values (e.g., tuples).
  - Add `# Panics` when the function can panic (e.g., uses `unwrap()`).
  - Add `# Safety` to an `unsafe fn`, stating what callers must uphold. An `unsafe` block inside a safe function gets a `// SAFETY:` comment on the block instead.

- `# Arguments` bullet items should follow the format: 
```rs
/// * `arg_name` - Description
```

- Bulleted wrapping alignment:
  - Continuation lines align with the text, not the bullet:

```rs
/// * some long bulleted item...
///   start here, not at the bullet.
```

## Pull requests

- PR titles must be Conventional Commit format (`feat(...)`, `fix(...)`, `perf(...)`, etc.).
- Descriptions can be blank; if present, keep them minimal and factual, avoiding exaggeration (e.g., "production grade").
- Performance (`perf:`) PRs must include benchmark results.
- In `zqa-pdftools`, three convenience functions are provided as tests:
  - `test_get_content_around_object` searches for text on a specific page of a document and gets some text around it.
  - `test_font_properties` gets the font properties for a specific font on a page of a document.
  - `test_pdf_content` gets the content stream of a page (defaults to first).

