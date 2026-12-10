---
type: Crate
title: zqa-pdftools
description: The academic-PDF parser that extracts structured text, detects sections, and produces retrieval chunks.
tags: [pdf, parsing, chunking]
timestamp: 2026-12-10T17:51:50-05:00
---

# Purpose

`zqa-pdftools` extracts text from academic PDFs for the retrieval pipeline. Its
parser is tuned for papers: it skips images and uses heuristics to remove table
content, recognizes common Computer Modern math fonts, and records
font-derived section boundaries.

# Extraction pipeline

| Stage | Responsibility |
| --- | --- |
| Load pages | `extract_text` loads the PDF with `lopdf` and processes each page. |
| Tokenize content streams | `tokenizer` recognizes PDF literals, hex strings, names, numbers, and operators. |
| Decode text | `parse` handles text operators and spacing; `fonts` resolves simple and CID-keyed encodings, preferring each font's ToUnicode CMap where one exists. |
| Repair and classify | Edits repair ligatures and script markers; font size and boldness identify section boundaries. |
| Produce content | `ExtractedContent` returns text, section boundaries, and page count. |

All four text-showing operators (`TJ`, `Tj`, and the quote forms `'` and `"`)
are decoded the same way; the quote forms include an implicit line break, so
the parser emits a newline before their text regardless of whether the string
arrived as a literal or hex token. Word boundaries are derived from each
font's own space width (scaled by a fixed fraction, with a fallback default)
rather than a global threshold, and space widths are cached per page and font.
Literal-string escapes, octal escapes, and unmapped simple-font codes are
preserved rather than dropped. Type 3 fonts are treated as simple fonts, and a
`Tf` that selects a font without a `BaseFont` still replaces the current font
instead of inheriting the previous font's encoding or math transform.

For supported Computer Modern fonts, math mappings convert selected symbols to
LaTeX; the transform table covers a broad range of CM fonts and symbols.
Section levels are inferred from font sizes, and only the first four
levels are retained.

# Chunking

`Chunker` turns `ExtractedContent` into `DocumentChunk` values with a
one-based chunk ID, total chunk count, text, byte range, page range, and the
strategy used. Two strategies are available:

| Strategy | Behavior |
| --- | --- |
| `WholeDocument` | Keep the complete extracted document in one chunk. |
| `SectionBased(max_chars)` | Preserve detected section boundaries where possible and split text to the maximum character budget. |

Embedding providers can recommend a strategy, but callers remain free to
choose one. [The CLI](/cli.md) uses these chunks when it processes Zotero and
session-imported PDFs for [zqa-rag](/rag.md).

# Heuristics and limits

Table detection relies on text-position operators and alignment thresholds, so
unusual tables or multi-column layouts can be misclassified. To keep prose
that follows math rules (radicals, fraction bars), `get_table_bounds` treats a
matched `BT`...`ET` block as a paragraph when it has at least three vertical
`Td` moves averaging at least 4.5 characters per move; the table then ends
before that block. Font and CMap
coverage varies by PDF; fonts without a usable ToUnicode CMap (including
fonts whose CMap cannot be parsed) are marked unmappable and their text is
skipped rather than misdecoded. CMaps are capped at 8192
entries to bound malformed inputs, and whitespace inside hex strings is
ignored when counting skipped characters. Unrecognized `beginbf` blocks are
rejected as unparsed. Spacing, superscripts, and subscripts are heuristic, and
complex mathematical environments such as `bmatrix`, `cases`, and `align` can
extract poorly.

# Diagnostics

Ignored debugging tests in `parse.rs` print raw page content, inspect font
properties and CMaps, or show content around anchor text. Run one with:

```sh
cargo test -p zqa-pdftools <test_name> -- --ignored --nocapture
```

`extract_text` and `Chunker::chunk` log page progress, extraction summaries,
and chunk counts at debug level. Regression fixtures for math paragraphs and
Type 3 fonts live in `crates/zqa-pdftools/assets/`.

The crate also has Criterion benchmarks for parsing throughput. See
[development workflow](/development.md) for the standard benchmark command and
[macros](/macros.md) for test helpers used by the parser tests.
