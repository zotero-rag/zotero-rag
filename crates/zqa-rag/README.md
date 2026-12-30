# zqa-rag

Provider clients for LLMs, embeddings, and reranking, with tool calling and a LanceDB vector store. This crate powers [`zqa`](https://crates.io/crates/zqa).

See [docs.rs](https://docs.rs/zqa-rag) for the full API.

## Features

- **Generation**: Anthropic, OpenAI, Gemini, OpenRouter, Ollama
- **Embedding**: Voyage AI, OpenAI, Gemini, Cohere, Ollama
- **Reranking**: Voyage AI, Cohere
- **Tool calling**: Implement the `Tool` trait, and the client runs the model's tool calls until it has an answer.
- **Vector store**: LanceDB storage and search, with health checks and suggested fixes
- **Retries**: Exponential backoff with jitter. If a response has a `Retry-After` header, the client waits that long instead.
- **Cost estimates**: Uses LiteLLM's pricing data, which is fetched from GitHub and cached

The enums in `capabilities` list which providers support each operation.

## Usage

### Generate a response

```rust,no_run
use zqa_rag::config::{AnthropicConfig, LLMClientConfig};
use zqa_rag::llm::base::{ChatRequest, ContentType};
use zqa_rag::llm::factory::get_client_with_config;

async fn ask(api_key: String) -> Result<(), Box<dyn std::error::Error>> {
    let config = LLMClientConfig::Anthropic(AnthropicConfig {
        api_key,
        ..Default::default()
    });
    let client = get_client_with_config(&config)?;

    let request = ChatRequest {
        message: "What is a transformer?".into(),
        ..Default::default()
    };
    let response = client.send_message(&request).await?;

    for content in &response.content {
        if let ContentType::Text(text) = content {
            println!("{text}");
        }
    }

    Ok(())
}
```

### Call tools

Implement `Tool`, then pass your tools in `ChatRequest::tools` as `Some(&tools)`, where `tools` is a `Vec<Box<dyn Tool>>`. The arguments are JSON that should match the schema from `parameters`.

```rust,no_run
use std::pin::Pin;

use schemars::{JsonSchema, Schema, schema_for};
use serde::Deserialize;
use serde_json::{Value, json};
use zqa_rag::llm::tools::Tool;

#[derive(Deserialize, JsonSchema)]
struct AddInput {
    a: i64,
    b: i64,
}

struct AddTool;

impl Tool for AddTool {
    fn name(&self) -> String {
        "add".into()
    }

    fn description(&self) -> String {
        "Adds two integers.".into()
    }

    fn parameters(&self) -> Schema {
        schema_for!(AddInput)
    }

    fn call<'a>(
        &'a self,
        args: Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, String>> + Send + 'a>> {
        Box::pin(async move {
            let input: AddInput = serde_json::from_value(args).map_err(|e| e.to_string())?;

            Ok(json!({ "sum": input.a + input.b }))
        })
    }
}
```

### Embed text

`embed_query` embeds a search query. To embed documents, use `embed_documents`, which takes an Arrow array of strings and returns a null entry for each text that could not be embedded.

```rust,no_run
use zqa_rag::config::VoyageAIConfig;
use zqa_rag::embedding::common::{EmbeddingProviderConfig, get_embedding_provider_with_config};

async fn embed(config: VoyageAIConfig) -> Result<(), Box<dyn std::error::Error>> {
    let provider = get_embedding_provider_with_config(&EmbeddingProviderConfig::VoyageAI(config))?;
    let result = provider.embed_query("attention mechanisms").await?;
    println!("{} dimensions", result.embedding.len());

    Ok(())
}
```

### Store and search vectors

`LanceBackend` implements the `VectorBackend` trait. The record batches you insert must already have their embeddings, in a column called `embeddings`.

```rust,no_run
use std::sync::Arc;

use arrow_array::RecordBatch;
use arrow_schema::Schema;
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::vector::backends::backend::VectorBackend;
use zqa_rag::vector::backends::lance::LanceBackend;

async fn store_and_search(
    config: EmbeddingProviderConfig,
    schema: Arc<Schema>,
    batches: Vec<RecordBatch>,
) -> Result<(), Box<dyn std::error::Error>> {
    let backend = LanceBackend::new(config, schema, "text".into()).with_uri("data/my-table");

    // Rows whose `id` is already stored are replaced.
    backend.insert_items(batches, Some(&["id"])).await?;

    let (results, _tokens) = backend.vector_search("attention mechanisms".into(), 10).await?;
    println!("{} batches", results.len());

    Ok(())
}
```

## Configuration

Each provider has a config struct in `config`, such as `AnthropicConfig` or `OllamaConfig`. The crate does not read environment variables or config files, so you need to pass in API keys and other settings yourself.

## MSRV

Rust **1.95** (edition 2024).
