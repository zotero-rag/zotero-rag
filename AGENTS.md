# Information for Coding Agents (Claude Code, Codex, Pi, etc.)

This is a Rust-based research agent that uses the user's Zotero library and external sources for answering questions.

# Project Structure

- **zqa-pdftools**: PDF parsing and text extraction utilities. Highly focused on zero-cost abstractions and zero-copy parsing.
- **zqa-rag**: Core RAG implementation with vector database (LanceDB) and AI provider clients (LLMs, Embeddings, Reranking).
- **zqa**: Command-line interface and query processing.
- **zqa-gui**: GPUI-based desktop app.

# Agent Skills

To maintain consistency and speed up development, leverage the available agent skills located in `.agents/skills/`.

- **`new-provider`**: Use this when scaffolding a new AI provider (LLM, Embedding, or Reranking) in `zqa-rag`. It provides a step-by-step checklist of all required trait implementations, factory registrations, and configuration touch-points.
- **`pdf-diagnostics`**: Use this when debugging PDF parsing issues in `zqa-pdftools`. It outlines a specific diagnostic workflow for introspecting PDF byte streams, font dictionaries, and text matrices without introducing regressions.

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

# PR Review

- Assess that the PR code follows idiomatic Rust and the coding standards set above.
- In general, bias heavily for performance, particularly in `zqa-pdftools`. Avoid heap allocations (`String`, `Vec`) where borrowed slices (`&str`, `&[u8]`) can be used. However, there may be cases where some efficiency is traded off for readability or better UX; but this should be limited. Performance (`perf`) PRs MUST include benchmark results. (Note: AI agents should generally avoid creating `perf` PRs for `zqa-pdftools`).
- PRs should, generally speaking, include tests for new branches, contracts, or regression paths that existing tests do not cover. Prefer a new case in an existing test over a new test function or mock-server scenario. Do not request tests for dependency behavior (serde, reqwest, std) or options nothing uses. Do not request dedicated regression tests for issues found in earlier revisions of the same PR: the point of review is to catch and fix the issues, not to bloat the test corpus. If such a fix adds a branch that callers depend on, one case in an existing test is enough.
- Minimize the use of emojis unless you need to strongly emphasize something; use standard Markdown instead.
- Do not leave inline comments unless you have specific recommendations for improvements.
- Do not leave inline comments to state that something has improved or is better than before.
- Keep your overall comment concise. In a paragraph or two, describe the overall PR quality and the recommendations in your comments.
- If an inline comment you leave is pedantic or otherwise minor, prefix it with "nit: ", and keep it short, about one sentence. This is not to discourage pedantry, but nits should be non-blocking. The sentence immediately following "nit: " should not start with a capital letter. Example: "nit: prefer `is_some_and(..)` over `is_some(..) && ..`".
- In general, the repo favors using tests to ensure that things that can go out of sync don't. See `test_all_reasoning_effort_values_mapped` in `crates/zqa-rag/src/llm/base.rs` or the various tests in `crates/zqa-rag/src/capabilities.rs`. This isn't strictly necessary, or blocking, however.
- When two files have code that is shared, similar, or otherwise would need to be updated together, if it would not be obvious to a maintainer that the two locations should be kept in sync, the repo uses `NOTE:` comments in *both* places. Such a comment must use the word "maintainers".
- You should review PRs thoroughly for correctness, efficiency/performance, and code style. If a maintainer or the PR description asks to focus on an aspect, you should do so in addition to a thorough review.
- Report every correctness finding in one review. When reviewing a revision, raise new findings only on code changed since your last review, plus earlier findings that are still unresolved. Always report a correctness bug, even in code that has not changed since your last review, and say that you missed it earlier.
- When a fix needs coverage, name the existing test that should hold the new case, unless it is genuinely not covered by any test.

## Style guide

`STYLE.md` has the repo's style guide; below are some additional guidelines.

You are expected to write code at the level of a senior engineer who cares about the codebase. Optimize for the person who reads this code next, not for finishing the diff.

## Fit in before you stand out

- **Read the surrounding code first.** Match its naming, structure, error handling, logging, and idioms. Local consistency beats any external "best practice." When in Rome.
- **Use the repo's established way of doing things.** If there's already a pattern for config, HTTP calls, dates, validation, or DI, use it. Introducing a second way to do the same thing is a regression even if your way is "nicer."

However: if there is a nicer way and the effort to change it is not significant, it's worth bring it up to the user.

## Don't reinvent or duplicate

- **Search before you write.** Before adding a helper, grep for an existing one. Most "utility" functions you're about to write already exist somewhere in the repo or its dependencies.
- **Rule of Three.** Copying once is fine. The *third* occurrence earns an abstraction. When you extract, generalize it properly--a shared helper with a special-case flag bolted on is worse than two copies.
- **Don't add a dependency** for something the standard library or an existing dependency already does well.
- **Don't reimplement the language or framework.** Reach for the built-in before the hand-rolled loop.

## Earn every abstraction

- **Don't extract a function that's used once** unless it names a genuinely non-obvious step or removes deep nesting. A one-shot helper usually just adds a layer to chase.
- **No pass-through one-liners.** A function that only renames or forwards to another function should be inlined and deleted.
- **A function justifies itself** by one of: reuse, a name that documents non-obvious intent, or a real testing/composition seam. "It's more granular" is not a justification.
- **YAGNI.** No parameters, options, config hooks, or interfaces added "in case we need them later." Build for what's in front of you; generalize when the second real caller appears.

## Be honest with the tools

- **Avoid silencing the linter to make an error go away.** There are limited scenarios where this is exempt, the most common being conversions between `usize` and `u64` or similar. Readability still matters, use good judgement.
- Suppressions should generally be **narrowly scoped to the single line**, and carry a comment explaining *why* (for `#[allow(..)]`, prefer `reason = ` over a comment). This should be rare.
- **Don't make tests pass by deleting, skipping, or weakening them.** If a test is genuinely wrong, say so and explain--don't quietly gut it.

## Code shape smells

- **Data clumps**: always passing `(userId, orgId, accountId)` together -> make a struct. Same for `(start, end)`, `(x, y)`, `(key, value)`.
- Rely on invariants in the code. If an argument is typed `usize`, there is no need for a `if (arg < 0)`. If an argument is typed as an `int`, don't "make sure", believe it, and let the type checker bring up issues. If a function is called after some invariants are checked, don't recheck inside the function. Either avoid the pre-call check, or remove it from the function and document that invariant in the function's docstring.
- For the items in this section, if the current code has these smells, follow the current code style, but bring up the possible refactor to the user if your own code has to use these smells.

## Comments

- **No decorative separators or banners** (`# -------- Section --------`, ASCII art headers). Well-structured code is navigable without them; if a file needs visual dividers, it needs splitting.
- **Comments explain *why*, not *what*.** Don't narrate code that already says what it does. Explain the non-obvious: a tricky invariant, a workaround, a reason for an unusual choice.
- **Match the tone of the codebase.** Read a few existing comments before writing your own and write in that register. Don't impose your own voice on a codebase that has one. **In particular, whimsical comments are explicitly allowed in this repo as long as they are not inappropriate; never comment on a PR solely for this.** The maintainer has final say on any such comments.
- **Don't reference the pre-refactor state.** Write changed code as if the current version is the only one that ever existed. No "old schema", "previously now uses", "changed from X", "formerly". The reader has no access to what was there before and no reason to care; that context lives in git, not the source.
- **No changelog comments** (`// added X`, `// fixed bug`). Git records history.
- **Delete commented-out code.** It's dead weight; git remembers it. There are extremely limited cases where this is exempt, and those cases generally involve providing context to other developers on how a certain solution was arrived at, debugging tips, or why a certain alternative doesn't work.

## Characters and punctuation

- **Plain ASCII in code, comments, commit messages, and output.** No emojis and no Unicode decoration. This is exempt for limited cases, such as when a test needs to verify something with Unicode characters.
- **Don't use the em-dash character.** Use `-`, or `--` where an em-dash genuinely reads better, and let the editor's font and ligatures handle rendering. Do not use spaces around the em-dash.
- **No other "smart" punctuation** either: use straight quotes, `...` for an ellipsis, and plain hyphens. Let tooling render glyphs; don't paste them in.

## Naming

- Names reveal intent and match the codebase's conventions and casing.
- Avoid abbreviations unless they're already standard in this repo or domain.
- Common abbreviations such as `idx` for an index, `i` for a loop counter, etc., are fine.
- A name that needs a comment to explain what it holds is the wrong name.
- Booleans read as yes/no questions: `isActive`, `hasAccess`, `canEdit`--not `activeFlag`, `access`, `edit`.

## Make special cases disappear

- **Restructure to eliminate edge cases, don't pile on branches to handle them.** The mark of taste is the special case that vanishes after you pick the right data structure or formulation--not the function that grows another `if` for every input.
- **Get the data model right and the code follows.** Choose the data structure that fits the problem at hand; this tends to avoid ugly code.
- **Make illegal states unrepresentable.** Prefer types/structures where the bad case can't be constructed over runtime checks that hope to catch it.
- **Reduce nesting.** Guard clauses and early returns over deep `if`/`else` pyramids.

## Stay in scope

- **Do what was asked--and the cleanup it directly requires--but don't gold-plate.** Don't refactor unrelated code, rename things wholesale, or "while I'm here" your way into a sprawling diff.
- **Keep diffs surgical.** A reviewer should be able to see exactly what changed and why. Smaller, focused changes over large opportunistic ones.
- **Leave it at least as clean as you found it**, but separate genuine drive-by improvements from the task and call them out rather than burying them.

## Before you call it done

- Run the build, the formatter, the linter, the type checker, and the tests. Report honestly: if something fails or you skipped a step, say so with the output--don't claim green when it's not.
- Re-read your own diff as a reviewer would. If anything in it would make *you* leave a comment, fix it first.

