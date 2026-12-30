# zqa-pdftools

A work-in-progress PDF parser tailored to academic papers. Extracts text, detects document structure, converts math font symbols, and splits documents into embedding-ready chunks. Ignores tables and images.

## Features

- **Text extraction**: Parses PDF content streams, skipping images and tables
- **Section detection**: Infers hierarchy from font size analysis
- **Math symbol conversion**: Translates Computer Modern font encodings (CMEX, CMMI, CMSY, MSBM) to LaTeX representations
- **Document chunking**: Section-based or whole-document strategies

## Usage

### Extract text and sections

```rust,no_run
use zqa_pdftools::parse::extract_text;

fn print_sections(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let content = extract_text(path)?;
    println!("Pages: {}", content.page_count);

    for section in &content.sections {
        let text = &content.text_content[section.byte_index..];
        println!("[L{}] {}", section.level, text.lines().next().unwrap_or_default());
    }

    Ok(())
}
```

### Chunk a document

```rust,no_run
use zqa_pdftools::chunk::{Chunker, ChunkingStrategy};
use zqa_pdftools::parse::extract_text;

fn print_chunks(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    let content = extract_text(path)?;
    let chunker = Chunker::new(content, ChunkingStrategy::SectionBased(15_000));

    for chunk in chunker.chunk() {
        println!("Pages {:?}, {} bytes", chunk.page_range, chunk.content.len());
    }

    Ok(())
}
```

## Key Types

### `ExtractedContent`

Result of a successful parse:

| Field | Type | Description |
|-------|------|-------------|
| `text_content` | `String` | Full extracted text |
| `sections` | `Vec<SectionBoundary>` | Detected section boundaries |
| `page_count` | `usize` | Total page count |

### `SectionBoundary`

```rust
pub struct SectionBoundary {
    pub page_number: usize,   // 0-indexed
    pub byte_index:  usize,   // offset into ExtractedContent::text_content
    pub level:       usize,   // 0 = title, 1 = section, 2 = subsection, ...
    pub parent_idx:  Option<usize>,
    pub font_size:   f32,
}
```

### `ChunkingStrategy`

```rust
pub enum ChunkingStrategy {
    WholeDocument,
    SectionBased(usize),  // max characters per chunk
}
```

### `DocumentChunk`

```rust
pub struct DocumentChunk {
    pub chunk_id:    usize,
    pub chunk_count: usize,
    pub content:     String,
    pub byte_range:  (usize, usize),
    pub page_range:  (usize, usize),
    pub strategy:    ChunkingStrategy,
}
```

## Limitations

- Still a work in progress; complex multi-column layouts may not parse correctly
- Table and figure content is intentionally skipped
- Math extraction is limited to Computer Modern font families

## MSRV

Rust **1.91** (edition 2024).
