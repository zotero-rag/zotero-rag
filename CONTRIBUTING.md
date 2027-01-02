# Contributing Guidelines

- Make sure to open an issue before submitting a pull request. This helps with issue tracking.
- See `STYLE.md` for the style guide.
- Make sure you review the [policy on AI use](./AI_POLICY.md) in this repo.
- Large PRs are auto-closed and require maintainer approval. "Large" means a net change (whether additions or deletions) of 1,000 lines, or a PR that has both additions and deletions of over 1,000 lines. Please communicate with a maintainer (ideally, through an issue) if you plan on submitting a large PR.

## Debugging

A few tests are provided specifically to help debugging when working with PDFs:

* `test_pdf_content` shows the raw PDF content stream for the first page of a specified file.
* `test_font_properties` prints out information about a font as obtained from the page's font dictionary. If available, it will also print out the font's CMap, but you can disable this by commenting out
  those lines.
* `test_get_content_around_object`: Extracts a byte slice surrounding a specific piece of text.

Run them via: `cargo test -p zqa-pdftools <test_name> -- --ignored --nocapture`

Two ignored tests in `crates/zqa/src/cli/app.rs` run a whole `zqa` session without a terminal, printing each event (tool calls, tool responses, answers) as it arrives:

* `test_live_session` runs a list of questions and slash commands in one session. Edit the list to see what the model does, for example after changing a prompt or a tool description. Use `/new` between questions to start a fresh conversation. Do not commit your edits to the list.
* `test_live_arxiv_paper_is_fetched_and_read` checks that the model searches arXiv, fetches a paper, and reads it.

Run them via: `cargo test -p zqa <test_name> -- --ignored --nocapture`

These use your own config and API keys, so **each run costs money**. They index the toy library in `crates/zqa/assets/Zotero` into a temporary database and use a temporary state directory, so your own library, index, and conversations are not touched. To write another test like these, call `run_live_session`, which returns the session's context and events. Mark it `#[ignore]` and `#[serial]`, and assert on tool calls and state, not on the wording of an answer, which varies between runs. These tests skip the terminal layer (line editing, completion, and prompts), so check changes to that by running the CLI.

## Troubleshooting Tips

### `cargo clippy --fix` errors with "unsupported mandatory extension: 'link'"

This is likely due to having `core.splitindex` set in your `.gitconfig`. To fix this, disable this setting for this repo:

```sh
git config core.splitindex false
git update-index --no-split-index
```

### warning: linker stderr: ld: __eh_frame section too large (max 16MB) to encode dwarf unwind offsets in compact unwind table, performance of exception handling might be affected

This is a known issue on macOS, but is ultimately harmless.
