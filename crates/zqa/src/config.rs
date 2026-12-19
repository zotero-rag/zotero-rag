use std::env;
use std::fmt::Display;
use std::num::ParseIntError;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use thiserror::Error;
use zqa_rag::capabilities::{EmbeddingProvider, ModelProvider, RerankerProvider};
use zqa_rag::config::LLMClientConfig;
#[allow(clippy::wildcard_imports)]
use zqa_rag::constants::*;
use zqa_rag::constants::{DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL};
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::llm::base::ReasoningEffort;
use zqa_rag::providers::ProviderId;
use zqa_rag::reranking::common::RerankProviderConfig;

/// TOML config. Below is an example config with most of the defaults. Environment variables
/// override the matching TOML keys when [`Config::read_env`] is called. This crate is the only one
/// that reads the environment: `zqa-rag` takes every setting, including API keys, from the
/// provider configs built here. Note that reasoning defaults to off for all providers; the example
/// below shows you how you can set reasoning parameters.
///
/// Note on `embedding_dims`: this must match the embedding model's output width (or a
/// reduced, Matryoshka-style width for models that support dimension reduction, such as
/// OpenAI's text-embedding-3 family and Voyage AI's models). Changing `embedding_model` or
/// `embedding_dims` changes the vectors produced, so existing indexes must be rebuilt
/// (delete `data/lancedb-table/`) after such a change.
///
/// ```toml
/// model_provider = "anthropic"  # Generation model provider
/// embedding_provider = "voyageai"  # Embedding model provider
/// reranker_provider = "voyageai"  # Omit this to skip reranking
/// max_concurrent_requests = 5  # Max concurrent embedding requests
/// max_retries = 3  # Max retries when network requests fail
/// tool_iteration_limit = 15  # Max tool call-processing iterations per user message
/// currency = "USD"  # ISO 4217 code for cost estimates; falls back to USD if no rate is available
///
/// # `log_level` is a CLI-only arg so it isn't applied inadvertently.
///
/// # Provider-specific configs. This allows you to merely change the `model_provider`
/// # above and have the settings for that provider applied.
/// [anthropic]
/// model = "claude-sonnet-5"
/// model_small = "claude-haiku-4-5"
/// api_key = "sk-ant-..."
/// max_tokens = 64000
/// reasoning_budget = 2048  # For Opus 4.5 and earlier
/// reasoning_effort = "high"  # For newer models
///
/// [ollama]
/// model = "qwen3.5:latest"  # Defaults to the 9B version
/// model_small = "qwen3.5:0.8b"
/// max_tokens = 8192
/// embedding_model = "qwen3-embedding"
/// embedding_dims = 4096
/// reasoning_budget = 2048
/// base_url = "http://localhost:11434"  # Defaults to local ollama instance
///
/// [openai]
/// model = "gpt-5.6-terra"
/// model_small = "gpt-5.6-luna"
/// api_key = "sk-proj-..."
/// max_tokens = 8192
/// embedding_model = "text-embedding-3-small"
/// embedding_dims = 1536
/// reasoning_effort = "high"  # Supported by the most models
///
/// [gemini]
/// model = "gemini-3.1-pro-preview"
/// model_small = "gemini-3.1-flash-lite-preview"
/// api_key = "AI..."
/// embedding_model = "gemini-embedding-2-preview"
/// embedding_dims = 3072
/// reasoning_effort = "high"
///
/// [voyageai]
/// reranker = "rerank-2.5"
/// embedding_model = "voyage-4-large"
/// embedding_dims = 2048
/// api_key = "..."
///
/// [cohere]
/// reranker = "rerank-v4.0-pro"
/// embedding_model = "embed-v4.0"
/// embedding_dims = 1536
/// api_key = "..."
///
/// [openrouter]
/// api_key = "..."
/// model = "moonshotai/kimi-k3"
/// model_small = "openai/gpt-5.6-luna"
/// max_tokens = 32000
/// reasoning_effort = "high"
/// reasoning_budget = 2048
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct Config {
    /// Generation model provider (anthropic, openai, gemini, openrouter)
    #[serde(default = "default_model_provider")]
    pub model_provider: ModelProvider,

    /// Embedding provider (anthropic, openai, voyageai, gemini, cohere)
    #[serde(default = "default_embedding_provider")]
    pub embedding_provider: EmbeddingProvider,

    /// Reranker provider (voyageai, cohere). Omit this to disable reranking.
    pub reranker_provider: Option<RerankerProvider>,

    /// Maximum number of concurrent embedding requests
    #[serde(default = "default_max_concurrent_requests")]
    pub max_concurrent_requests: usize,

    /// Maximum number of retries for failed network requests
    #[serde(default = "default_max_retries")]
    pub max_retries: usize,

    /// Maximum number of tool call-processing iterations per user message
    #[serde(default = "default_max_tool_iterations")]
    pub tool_iteration_limit: usize,

    /// ISO 4217 code of the currency that cost estimates are shown in. Costs are converted from
    /// USD with the latest ECB reference rate, falling back to USD if no rate is available.
    #[serde(default = "default_currency")]
    pub currency: String,

    /// Anthropic-specific configuration
    #[serde(default)]
    pub anthropic: Option<AnthropicConfig>,

    /// Ollama-specific configuration
    #[serde(default)]
    pub ollama: Option<OllamaConfig>,

    /// OpenAI-specific configuration
    #[serde(default)]
    pub openai: Option<OpenAIConfig>,

    /// Gemini-specific configuration
    #[serde(default)]
    pub gemini: Option<GeminiConfig>,

    /// Voyage AI-specific configuration
    #[serde(default)]
    pub voyageai: Option<VoyageAIConfig>,

    /// Cohere-specific configuration
    #[serde(default)]
    pub cohere: Option<CohereConfig>,

    /// OpenRouter-specific configuration
    #[serde(default)]
    pub openrouter: Option<OpenRouterConfig>,

    /// Mock client config (used for testing)
    #[cfg(test)]
    #[serde(default)]
    pub mock: Option<MockConfig>,
}

impl Display for Config {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{:#?}", self.redacted())
    }
}

/// Follow any symlink chain starting at `path` so atomic replacement updates the target file
/// rather than overwriting the symlink itself, even when the target does not exist yet.
fn resolve_symlink_target(path: &Path) -> Result<PathBuf, std::io::Error> {
    const MAX_SYMLINK_DEPTH: usize = 40;

    let mut current = path.to_path_buf();

    for _ in 0..MAX_SYMLINK_DEPTH {
        match std::fs::symlink_metadata(&current) {
            Ok(meta) if meta.file_type().is_symlink() => {
                let link_target = std::fs::read_link(&current)?;
                current = if link_target.is_absolute() {
                    link_target
                } else {
                    current
                        .parent()
                        .unwrap_or_else(|| Path::new("."))
                        .join(link_target)
                };
            }
            Ok(_) => return Ok(current),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(current),
            Err(err) => return Err(err),
        }
    }

    Err(std::io::Error::new(
        std::io::ErrorKind::InvalidInput,
        format!("Too many levels of symbolic links: {}", path.display()),
    ))
}

fn redact(secret: Option<&String>) -> Option<String> {
    let s = secret?;
    let len = s.len();
    if len >= 4
        && let Some((head, _)) = s.split_at_checked(2)
        && let Some((_, tail)) = s.split_at_checked(len - 2)
    {
        return Some(format!("{head}***{tail}"));
    }

    Some("***".into())
}

impl Config {
    /// Parse configuration from a TOML string.
    ///
    /// # Arguments
    ///
    /// * `content` - TOML document contents.
    ///
    /// # Errors
    ///
    /// * `ConfigError::Parse` - If TOML parsing fails.
    pub fn from_toml_str(content: &str) -> Result<Self, ConfigError> {
        let config: Config = toml::from_str(content)?;
        Ok(config)
    }

    /// Load configuration from a TOML file
    ///
    /// # Arguments
    ///
    /// * `path` - Path to the TOML configuration file.
    ///
    /// # Errors
    ///
    /// * `ConfigError::Io` - If the file cannot be read.
    /// * `ConfigError::Parse` - If TOML parsing fails.
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, ConfigError> {
        let content = std::fs::read_to_string(path)?;
        Self::from_toml_str(&content)
    }

    /// Atomically serialize and write configuration to a TOML file.
    ///
    /// Parent directories are created if they do not exist. A temporary file in the same
    /// directory is written and persisted over `path`, so concurrent readers see either the
    /// previous file or the complete replacement. When `path` is a symlink (for example, managed
    /// by GNU Stow), the resolved target is replaced so the symlink stays intact. Existing file
    /// permissions are preserved when overwriting an existing file.
    ///
    /// # Arguments
    ///
    /// * `path` - Destination path for the TOML configuration file.
    ///
    /// # Errors
    ///
    /// * `ConfigError::Serialize` - If serializing to TOML fails.
    /// * `ConfigError::Io` - If creating directories, writing, or renaming the temporary file fails.
    pub fn write_to_file<P: AsRef<Path>>(&self, path: P) -> Result<(), ConfigError> {
        use std::io::Write as _;

        let target = resolve_symlink_target(path.as_ref())?;

        let parent = target
            .parent()
            .filter(|dir| !dir.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        std::fs::create_dir_all(parent)?;

        let serialized = toml::to_string_pretty(self)?;
        let existing_permissions = std::fs::metadata(&target)
            .ok()
            .map(|meta| meta.permissions());

        let mut temp = tempfile::NamedTempFile::new_in(parent)?;
        if let Some(permissions) = existing_permissions {
            temp.as_file().set_permissions(permissions)?;
        }

        temp.write_all(serialized.as_bytes())?;
        temp.as_file().sync_all()?;
        temp.persist(&target).map_err(|err| err.error)?;

        Ok(())
    }

    /// Overwrite config from environment variables (higher priority)
    ///
    /// # Errors
    ///
    /// * `ConfigError::ParseFieldError` - If parsing a field as an integer fails.
    pub fn read_env(&mut self) -> Result<(), ConfigError> {
        // Main options
        // The model providers are not exposed as env options.
        if let Ok(max_concurrent_requests) = env::var("MAX_CONCURRENT_REQUESTS") {
            self.max_concurrent_requests = max_concurrent_requests.parse()?;
        }

        // Anthropic options
        if let Some(anthropic_config) = &mut self.anthropic {
            // The max tokens is not exposed as an env option.
            anthropic_config.model.replace_with_env("ANTHROPIC_MODEL");
            anthropic_config
                .model_small
                .replace_with_env("ANTHROPIC_MODEL_SMALL");
            anthropic_config
                .api_key
                .replace_with_env("ANTHROPIC_API_KEY");
        }

        // Ollama options
        if let Some(ollama_config) = &mut self.ollama {
            ollama_config.model.replace_with_env("OLLAMA_MODEL");
            ollama_config
                .embedding_model
                .replace_with_env("OLLAMA_EMBEDDING_MODEL");
            ollama_config
                .embedding_dims
                .replace_with_env("OLLAMA_EMBEDDING_DIMS");
            ollama_config
                .model_small
                .replace_with_env("OLLAMA_MODEL_SMALL");
            ollama_config.base_url.replace_with_env("OLLAMA_BASE_URL");
        }

        // OpenAI options
        if let Some(openai_config) = &mut self.openai {
            // The max tokens option is not exposed as an env option.
            openai_config.model.replace_with_env("OPENAI_MODEL");
            openai_config
                .model_small
                .replace_with_env("OPENAI_MODEL_SMALL");
            openai_config.api_key.replace_with_env("OPENAI_API_KEY");
            openai_config
                .embedding_model
                .replace_with_env("OPENAI_EMBEDDING_MODEL");
            openai_config
                .embedding_dims
                .replace_with_env("OPENAI_EMBEDDING_DIMS");
        }

        // Gemini options
        if let Some(gemini_config) = &mut self.gemini {
            // embedding_dims is not exposed as an env option
            gemini_config.model.replace_with_env("GEMINI_MODEL");
            gemini_config
                .model_small
                .replace_with_env("GEMINI_MODEL_SMALL");
            // GEMINI_API_KEY has priority over GOOGLE_API_KEY
            gemini_config.api_key.replace_with_env("GOOGLE_API_KEY");
            gemini_config.api_key.replace_with_env("GEMINI_API_KEY");
            gemini_config
                .embedding_model
                .replace_with_env("GEMINI_EMBEDDING_MODEL");
        }

        // VoyageAI options
        if let Some(voyage_config) = &mut self.voyageai {
            // embedding_dims is not exposed as an env option
            voyage_config
                .reranker
                .replace_with_env("VOYAGE_AI_RERANKER");
            voyage_config
                .embedding_model
                .replace_with_env("VOYAGE_AI_MODEL");
            voyage_config.api_key.replace_with_env("VOYAGE_AI_API_KEY");
        }

        // Cohere options
        if let Some(cohere_config) = &mut self.cohere {
            // embedding_dims is not exposed as an env option
            cohere_config.reranker.replace_with_env("COHERE_RERANKER");
            cohere_config
                .embedding_model
                .replace_with_env("COHERE_MODEL");
            cohere_config.api_key.replace_with_env("COHERE_API_KEY");
        }

        // OpenRouter options
        if let Some(openrouter_config) = &mut self.openrouter {
            openrouter_config.model.replace_with_env("OPENROUTER_MODEL");
            openrouter_config
                .model_small
                .replace_with_env("OPENROUTER_MODEL_SMALL");
            openrouter_config
                .api_key
                .replace_with_env("OPENROUTER_API_KEY");
        }

        Ok(())
    }

    /// Get the embedding configuration for an arbitrary embedding provider.
    ///
    /// If the provider is not an embedding provider, this returns `None`.
    #[must_use]
    pub fn get_embedding_provider_config(
        &self,
        provider: ProviderId,
    ) -> Option<EmbeddingProviderConfig> {
        match EmbeddingProvider::try_from(provider).ok()? {
            EmbeddingProvider::Cohere => self
                .cohere
                .as_ref()
                .map(|c| EmbeddingProviderConfig::Cohere(c.clone().into_rag_config(self))),
            EmbeddingProvider::OpenAI => self
                .openai
                .as_ref()
                .map(|c| EmbeddingProviderConfig::OpenAI(c.clone().into_rag_config(self))),
            EmbeddingProvider::VoyageAI => self
                .voyageai
                .as_ref()
                .map(|c| EmbeddingProviderConfig::VoyageAI(c.clone().into_rag_config(self))),
            EmbeddingProvider::Gemini => self
                .gemini
                .as_ref()
                .map(|c| EmbeddingProviderConfig::Gemini(c.clone().into_rag_config(self))),
            EmbeddingProvider::Ollama => self
                .ollama
                .as_ref()
                .map(|c| EmbeddingProviderConfig::Ollama(c.clone().into_rag_config(self))),
            _ => None,
        }
    }

    /// Get the embedding configuration based on the `embedding_provider` value.
    #[must_use]
    pub fn get_embedding_config(&self) -> Option<EmbeddingProviderConfig> {
        self.get_embedding_provider_config(ProviderId::from(&self.embedding_provider))
    }

    #[must_use]
    pub fn get_reranker_config(&self) -> Option<RerankProviderConfig> {
        match self.reranker_provider {
            Some(RerankerProvider::VoyageAI) => self
                .voyageai
                .as_ref()
                .map(|cfg| RerankProviderConfig::VoyageAI(cfg.clone().into_rag_config(self))),
            Some(RerankerProvider::Cohere) => self
                .cohere
                .as_ref()
                .map(|cfg| RerankProviderConfig::Cohere(cfg.clone().into_rag_config(self))),
            _ => None,
        }
    }

    /// Get the LLM client configuration using the small model variant. If no small model is
    /// configured, uses the provider's default small model, except for Ollama, which falls back to
    /// the regular model because its default small model may not be pulled locally.
    #[must_use]
    pub fn get_small_model_config(&self) -> Option<LLMClientConfig> {
        let mut client_config = self.get_generation_config()?;

        let small_model_name = match self.model_provider {
            ModelProvider::Anthropic => Some(
                self.anthropic
                    .as_ref()
                    .and_then(|c| c.model_small.as_deref())
                    .unwrap_or(DEFAULT_ANTHROPIC_MODEL_SMALL),
            ),
            ModelProvider::Ollama => self.ollama.as_ref().and_then(|c| c.model_small.as_deref()),
            ModelProvider::OpenAI => Some(
                self.openai
                    .as_ref()
                    .and_then(|c| c.model_small.as_deref())
                    .unwrap_or(DEFAULT_OPENAI_MODEL_SMALL),
            ),
            ModelProvider::Gemini => Some(
                self.gemini
                    .as_ref()
                    .and_then(|c| c.model_small.as_deref())
                    .unwrap_or(DEFAULT_GEMINI_MODEL_SMALL),
            ),
            ModelProvider::OpenRouter => Some(
                self.openrouter
                    .as_ref()
                    .and_then(|c| c.model_small.as_deref())
                    .unwrap_or(DEFAULT_OPENROUTER_MODEL_SMALL),
            ),
            _ => None,
        };

        if let Some(small_model_name) = small_model_name {
            match &mut client_config {
                LLMClientConfig::Anthropic(c) => small_model_name.clone_into(&mut c.model),
                LLMClientConfig::Ollama(c) => small_model_name.clone_into(&mut c.model),
                LLMClientConfig::OpenAI(c) => small_model_name.clone_into(&mut c.model),
                LLMClientConfig::Gemini(c) => small_model_name.clone_into(&mut c.model),
                LLMClientConfig::OpenRouter(c) => small_model_name.clone_into(&mut c.model),
                _ => (),
            }
        }

        Some(client_config)
    }

    #[must_use]
    pub fn get_embedding_model_name(&self) -> Option<String> {
        self.get_embedding_config().map(|config| match config {
            EmbeddingProviderConfig::OpenAI(cfg) => cfg.embedding_model,
            EmbeddingProviderConfig::Gemini(cfg) => cfg.embedding_model,
            EmbeddingProviderConfig::VoyageAI(cfg) => cfg.embedding_model,
            EmbeddingProviderConfig::Ollama(cfg) => cfg.embedding_model,
            EmbeddingProviderConfig::Cohere(cfg) => cfg.embedding_model,
            _ => unimplemented!("unsupported embedding provider: {}", config.provider_id()),
        })
    }

    #[must_use]
    pub fn get_generation_model_name(&self) -> Option<String> {
        self.get_generation_config().map(|config| match config {
            LLMClientConfig::Anthropic(cfg) => cfg.model,
            LLMClientConfig::Ollama(cfg) => cfg.model,
            LLMClientConfig::OpenAI(cfg) => cfg.model,
            LLMClientConfig::Gemini(cfg) => cfg.model,
            LLMClientConfig::OpenRouter(cfg) => cfg.model,
            #[cfg(test)]
            LLMClientConfig::Mock(_) => String::new(),
            _ => unimplemented!("unsupported generation provider: {}", config.provider_id()),
        })
    }

    /// Return the configuration object with all API keys redacted.
    #[must_use]
    pub fn redacted(&self) -> Self {
        let mut clone = self.clone();

        if let Some(cfg) = clone.anthropic.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        if let Some(cfg) = clone.openai.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        if let Some(cfg) = clone.gemini.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        if let Some(cfg) = clone.openrouter.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        if let Some(cfg) = clone.voyageai.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        if let Some(cfg) = clone.cohere.as_mut() {
            cfg.api_key = redact(cfg.api_key.as_ref());
        }

        clone
    }

    #[must_use]
    pub fn get_generation_config(&self) -> Option<LLMClientConfig> {
        match self.model_provider {
            ModelProvider::Anthropic => self
                .anthropic
                .as_ref()
                .map(|cfg| LLMClientConfig::Anthropic(cfg.clone().into_rag_config(self))),
            ModelProvider::Ollama => self
                .ollama
                .as_ref()
                .map(|cfg| LLMClientConfig::Ollama(cfg.clone().into_rag_config(self))),
            ModelProvider::OpenAI => self
                .openai
                .as_ref()
                .map(|cfg| LLMClientConfig::OpenAI(cfg.clone().into_rag_config(self))),
            ModelProvider::Gemini => self
                .gemini
                .as_ref()
                .map(|cfg| LLMClientConfig::Gemini(cfg.clone().into_rag_config(self))),
            ModelProvider::OpenRouter => self
                .openrouter
                .as_ref()
                .map(|cfg| LLMClientConfig::OpenRouter(cfg.clone().into_rag_config(self))),
            #[cfg(test)]
            ModelProvider::Mock => self
                .mock
                .as_ref()
                .map(|cfg| LLMClientConfig::Mock(cfg.clone().into())),
            _ => None,
        }
    }
}

/// Errors reading, parsing, or writing TOML
#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("Failed to read or write config file: {0}")]
    Io(#[from] std::io::Error),

    #[error("Failed to parse TOML: {0}")]
    Parse(#[from] toml::de::Error),

    #[error("Failed to serialize TOML: {0}")]
    Serialize(#[from] toml::ser::Error),

    #[error("Failed to parse value: {0}")]
    ParseField(#[from] ParseIntError),
}

/// Anthropic provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct AnthropicConfig {
    /// Model name (e.g., "claude-sonnet-5")
    pub model: Option<String>,

    /// Small model name, used for generating conversation titles
    pub model_small: Option<String>,

    /// API key
    pub api_key: Option<String>,

    /// Maximum tokens for generation
    #[serde(default = "default_anthropic_max_tokens")]
    pub max_tokens: u32,

    /// Token budget for extended thinking. Omit to disable thinking.
    /// Only used on models with manual extended thinking (Claude Opus 4.5 and earlier).
    pub reasoning_budget: Option<u32>,

    /// Reasoning effort ("low", "medium", "high", "xhigh", "max") for models with adaptive
    /// thinking (Claude Opus 4.6+ and Claude 5 models). Omit to use the model default.
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            model: Some(DEFAULT_ANTHROPIC_MODEL.into()),
            model_small: Some(DEFAULT_ANTHROPIC_MODEL_SMALL.into()),
            max_tokens: DEFAULT_ANTHROPIC_MAX_TOKENS,
            api_key: None,
            reasoning_budget: None,
            reasoning_effort: None,
        }
    }
}

/// `ollama` provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct OllamaConfig {
    /// Model name (e.g., "qwen3.5")
    pub model: Option<String>,
    /// Small model name, used for generating conversation titles
    pub model_small: Option<String>,
    /// Maximum tokens for generation
    pub max_tokens: Option<u32>,
    /// Embedding model name (e.g., "qwen3-embedding")
    pub embedding_model: Option<String>,
    /// Embedding dimension size
    pub embedding_dims: Option<usize>,
    /// Base URL for the ollama API (e.g., "http://localhost:11434")
    pub base_url: Option<String>,
    /// Token budget for extended thinking. Omit to disable thinking.
    pub reasoning_budget: Option<u32>,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            model: Some(DEFAULT_OLLAMA_MODEL.into()),
            max_tokens: Some(DEFAULT_OLLAMA_MAX_TOKENS),
            model_small: Some(DEFAULT_OLLAMA_MODEL_SMALL.into()),
            embedding_model: Some(DEFAULT_OLLAMA_EMBEDDING_MODEL.into()),
            embedding_dims: Some(DEFAULT_OLLAMA_EMBEDDING_DIM),
            base_url: Some(DEFAULT_OLLAMA_BASE_URL.into()),
            reasoning_budget: None,
        }
    }
}

/// `OpenAI` provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenAIConfig {
    /// Model name (e.g., "gpt-5.6-terra")
    pub model: Option<String>,

    /// Small model name, used for generating conversation titles
    pub model_small: Option<String>,

    /// API key
    pub api_key: Option<String>,

    /// Maximum tokens for generation
    #[serde(default = "default_openai_max_tokens")]
    pub max_tokens: u32,

    /// Embedding model name
    pub embedding_model: Option<String>,

    /// Embedding dimensions
    pub embedding_dims: Option<usize>,

    /// Reasoning effort level (e.g., "high"). Omit to disable reasoning.
    pub reasoning_effort: Option<String>,
}

impl Default for OpenAIConfig {
    fn default() -> Self {
        Self {
            model: Some(DEFAULT_OPENAI_MODEL.into()),
            model_small: Some(DEFAULT_OPENAI_MODEL_SMALL.into()),
            max_tokens: DEFAULT_OPENAI_MAX_TOKENS,
            embedding_model: Some(DEFAULT_OPENAI_EMBEDDING_MODEL.into()),
            embedding_dims: Some(DEFAULT_OPENAI_EMBEDDING_DIM as usize),
            api_key: None,
            reasoning_effort: None,
        }
    }
}

/// Gemini provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct GeminiConfig {
    /// Model name (e.g., "gemini-2.5-pro")
    pub model: Option<String>,

    /// Small model name, used for generating conversation titles
    pub model_small: Option<String>,

    /// API key
    pub api_key: Option<String>,

    /// Embedding model name
    pub embedding_model: Option<String>,

    /// Embedding dimensions
    pub embedding_dims: Option<usize>,

    /// Reasoning effort, mapped to a Gemini thinking level. Defaults to `high` when omitted.
    pub reasoning_effort: Option<ReasoningEffort>,
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            model: Some(DEFAULT_GEMINI_MODEL.into()),
            model_small: Some(DEFAULT_GEMINI_MODEL_SMALL.into()),
            embedding_model: Some(DEFAULT_GEMINI_EMBEDDING_MODEL.into()),
            embedding_dims: Some(DEFAULT_GEMINI_EMBEDDING_DIM as usize),
            api_key: None,
            reasoning_effort: None,
        }
    }
}

/// Voyage AI provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct VoyageAIConfig {
    /// Reranker model name
    pub reranker: Option<String>,

    /// Embedding model name
    pub embedding_model: Option<String>,

    /// Embedding dimensions
    pub embedding_dims: Option<usize>,

    /// API key
    pub api_key: Option<String>,
}

impl Default for VoyageAIConfig {
    fn default() -> Self {
        Self {
            reranker: Some(DEFAULT_VOYAGE_RERANK_MODEL.into()),
            embedding_model: Some(DEFAULT_VOYAGE_EMBEDDING_MODEL.into()),
            embedding_dims: Some(DEFAULT_VOYAGE_EMBEDDING_DIM as usize),
            api_key: None,
        }
    }
}

/// Cohere provider configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct CohereConfig {
    /// Reranker model name
    pub reranker: Option<String>,

    /// Embedding model name
    pub embedding_model: Option<String>,

    /// Embedding dimensions
    pub embedding_dims: Option<usize>,

    /// API key
    pub api_key: Option<String>,
}

impl Default for CohereConfig {
    fn default() -> Self {
        Self {
            reranker: Some(DEFAULT_COHERE_RERANK_MODEL.into()),
            embedding_model: Some(DEFAULT_COHERE_EMBEDDING_MODEL.into()),
            embedding_dims: Some(DEFAULT_COHERE_EMBEDDING_DIM as usize),
            api_key: None,
        }
    }
}

/// `TestClient` configuration
#[cfg(test)]
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct MockConfig {
    /// Preset responses
    pub responses: Vec<String>,
}

/// `OpenRouter` configuration
#[derive(Debug, Clone, PartialEq, Eq, Deserialize, Serialize)]
pub struct OpenRouterConfig {
    /// Generation model
    pub model: Option<String>,

    /// Small model name, used for generating conversation titles
    pub model_small: Option<String>,

    /// API key
    pub api_key: Option<String>,

    /// Max output tokens
    pub max_tokens: Option<u32>,

    /// Reasoning effort level (e.g., "high"). Omit to disable reasoning.
    pub reasoning_effort: Option<String>,

    /// Token budget for extended thinking. Omit to disable thinking.
    pub reasoning_budget: Option<u32>,
}

impl Default for OpenRouterConfig {
    fn default() -> Self {
        Self {
            model: Some(DEFAULT_OPENROUTER_MODEL.into()),
            model_small: Some(DEFAULT_OPENROUTER_MODEL_SMALL.into()),
            api_key: None,
            max_tokens: None,
            reasoning_effort: None,
            reasoning_budget: None,
        }
    }
}

// Default value functions
fn default_model_provider() -> ModelProvider {
    cfg_select! {
        test => ModelProvider::Mock,
        _ => ModelProvider::Anthropic,
    }
}

fn default_embedding_provider() -> EmbeddingProvider {
    EmbeddingProvider::VoyageAI
}

#[allow(clippy::unnecessary_wraps)]
fn default_reranker_provider() -> Option<RerankerProvider> {
    Some(RerankerProvider::VoyageAI)
}

fn default_max_concurrent_requests() -> usize {
    DEFAULT_MAX_CONCURRENT_REQUESTS
}

fn default_max_tool_iterations() -> usize {
    DEFAULT_MAX_TOOL_ITERATIONS
}

fn default_currency() -> String {
    String::from("USD")
}

fn default_max_retries() -> usize {
    DEFAULT_MAX_RETRIES
}

fn default_anthropic_max_tokens() -> u32 {
    DEFAULT_ANTHROPIC_MAX_TOKENS
}

fn default_openai_max_tokens() -> u32 {
    DEFAULT_OPENAI_MAX_TOKENS
}

/// An extension trait for strings to be updated with a value from the environment.
trait OverwriteFromEnv {
    fn replace_with_env(&mut self, _var: &str)
    where
        Self: Sized,
    {
    }
}

impl OverwriteFromEnv for String {
    fn replace_with_env(&mut self, var: &str) {
        if let Ok(env_var) = env::var(var) {
            *self = env_var;
        }
    }
}

impl OverwriteFromEnv for Option<usize> {
    fn replace_with_env(&mut self, var: &str)
    where
        Self: Sized,
    {
        if let Ok(env_var) = env::var(var)
            && let Ok(value) = env_var.parse::<usize>()
        {
            *self = Some(value);
        }
    }
}

impl OverwriteFromEnv for Option<String> {
    fn replace_with_env(&mut self, var: &str) {
        if let Ok(env_var) = env::var(var) {
            *self = Some(env_var);
        }
    }
}

impl Default for Config {
    fn default() -> Self {
        Self {
            model_provider: default_model_provider(),
            embedding_provider: default_embedding_provider(),
            reranker_provider: default_reranker_provider(),
            max_concurrent_requests: default_max_concurrent_requests(),
            max_retries: default_max_retries(),
            tool_iteration_limit: default_max_tool_iterations(),
            currency: default_currency(),
            anthropic: Some(AnthropicConfig::default()),
            ollama: Some(OllamaConfig::default()),
            openai: Some(OpenAIConfig::default()),
            gemini: Some(GeminiConfig::default()),
            voyageai: Some(VoyageAIConfig::default()),
            cohere: Some(CohereConfig::default()),
            openrouter: Some(OpenRouterConfig::default()),
            #[cfg(test)]
            mock: None,
        }
    }
}

// Convert zqa configs to rag configs
impl AnthropicConfig {
    /// Convert this configuration into the `zqa-rag` Anthropic configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for Anthropic clients.
    ///
    /// # Panics
    ///
    /// * If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::AnthropicConfig {
        zqa_rag::config::AnthropicConfig {
            api_key: self
                .api_key
                .expect("Anthropic API key not found. Please set it in your config file or as ANTHROPIC_API_KEY."),
            model: self.model.unwrap_or(DEFAULT_ANTHROPIC_MODEL.into()),
            max_tokens: self.max_tokens,
            reasoning_budget: self.reasoning_budget,
            reasoning_effort: self.reasoning_effort.map(|r| r.to_string()),
            max_retries: app_config.max_retries,
        }
    }
}

impl OllamaConfig {
    /// Convert this configuration into the `zqa-rag` `ollama` configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for `ollama` clients.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::OllamaConfig {
        zqa_rag::config::OllamaConfig {
            model: self.model.unwrap_or(DEFAULT_OLLAMA_MODEL.into()),
            max_tokens: self.max_tokens.unwrap_or(DEFAULT_OLLAMA_MAX_TOKENS),
            embedding_model: self
                .embedding_model
                .unwrap_or(DEFAULT_OLLAMA_EMBEDDING_MODEL.into()),
            embedding_dims: self.embedding_dims.unwrap_or(DEFAULT_OLLAMA_EMBEDDING_DIM),
            base_url: self.base_url.unwrap_or(DEFAULT_OLLAMA_BASE_URL.into()),
            reasoning_budget: self.reasoning_budget,
            max_retries: app_config.max_retries,
            max_concurrent_requests: app_config.max_concurrent_requests,
        }
    }
}

impl OpenAIConfig {
    /// Convert this configuration into the `zqa-rag` OpenAI configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for OpenAI clients.
    ///
    /// # Panics
    ///
    /// * If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::OpenAIConfig {
        zqa_rag::config::OpenAIConfig {
            api_key: self
                .api_key
                .or_else(|| env::var("OPENAI_API_KEY").ok())
                .expect(
                "OpenAI API key not found. Please set it in your config file or as OPENAI_API_KEY.",
            ),
            model: self.model.unwrap_or(DEFAULT_OPENAI_MODEL.into()),
            max_tokens: self.max_tokens,
            embedding_model: self
                .embedding_model
                .unwrap_or_else(|| DEFAULT_OPENAI_EMBEDDING_MODEL.to_string()),
            embedding_dims: self
                .embedding_dims
                .unwrap_or(DEFAULT_OPENAI_EMBEDDING_DIM as usize),
            reasoning_effort: self.reasoning_effort,
            max_retries: app_config.max_retries,
            max_concurrent_requests: app_config.max_concurrent_requests,
        }
    }
}

impl GeminiConfig {
    /// Convert this configuration into the `zqa-rag` Gemini configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for Gemini clients.
    ///
    /// # Panics
    ///
    /// * If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::GeminiConfig {
        use zqa_rag::constants::{DEFAULT_GEMINI_EMBEDDING_DIM, DEFAULT_GEMINI_EMBEDDING_MODEL};

        zqa_rag::config::GeminiConfig {
            api_key: self.api_key.expect(
                "Gemini API key not found. Please set it in your config file or as GEMINI_API_KEY.",
            ),
            model: self.model.unwrap_or(DEFAULT_GEMINI_MODEL.into()),
            embedding_model: self
                .embedding_model
                .unwrap_or_else(|| DEFAULT_GEMINI_EMBEDDING_MODEL.to_string()),
            embedding_dims: self
                .embedding_dims
                .unwrap_or(DEFAULT_GEMINI_EMBEDDING_DIM as usize),
            reasoning_effort: Some(self.reasoning_effort.map_or_else(
                || DEFAULT_GEMINI_REASONING_EFFORT.to_owned(),
                |e| e.to_string(),
            )),
            max_retries: app_config.max_retries,
            max_concurrent_requests: app_config.max_concurrent_requests,
        }
    }
}

#[cfg(test)]
impl From<MockConfig> for zqa_rag::config::MockConfig {
    fn from(value: MockConfig) -> Self {
        Self {
            responses: value.responses,
        }
    }
}

impl VoyageAIConfig {
    /// Convert this configuration into the `zqa-rag` Voyage AI configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for Voyage AI clients.
    ///
    /// # Panics
    ///
    /// If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::VoyageAIConfig {
        use zqa_rag::constants::{
            DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL,
            DEFAULT_VOYAGE_RERANK_MODEL,
        };

        zqa_rag::config::VoyageAIConfig {
            api_key: self
                .api_key
                .or_else(|| env::var("VOYAGE_AI_API_KEY").ok())
                .expect("Voyage API key not found. Please set it in your config file or as VOYAGE_AI_API_KEY."),
            embedding_model: self
                .embedding_model
                .unwrap_or_else(|| DEFAULT_VOYAGE_EMBEDDING_MODEL.to_string()),
            embedding_dims: self
                .embedding_dims
                .unwrap_or(DEFAULT_VOYAGE_EMBEDDING_DIM as usize),
            reranker: self
                .reranker
                .unwrap_or_else(|| DEFAULT_VOYAGE_RERANK_MODEL.to_string()),
            max_retries: app_config.max_retries,
            max_concurrent_requests: app_config.max_concurrent_requests,
        }
    }
}

impl CohereConfig {
    /// Convert this configuration into the `zqa-rag` Cohere configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for Cohere clients.
    ///
    /// # Panics
    ///
    /// If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::CohereConfig {
        use zqa_rag::constants::{
            DEFAULT_COHERE_EMBEDDING_DIM, DEFAULT_COHERE_EMBEDDING_MODEL,
            DEFAULT_COHERE_RERANK_MODEL,
        };

        zqa_rag::config::CohereConfig {
            api_key: self
                .api_key
                .or_else(|| env::var("COHERE_API_KEY").ok())
                .expect(
                "Cohere API key not found. Please set it in your config file or as COHERE_API_KEY.",
            ),
            embedding_model: self
                .embedding_model
                .unwrap_or_else(|| DEFAULT_COHERE_EMBEDDING_MODEL.to_string()),
            embedding_dims: self
                .embedding_dims
                .unwrap_or(DEFAULT_COHERE_EMBEDDING_DIM as usize),
            reranker: self
                .reranker
                .unwrap_or_else(|| DEFAULT_COHERE_RERANK_MODEL.to_string()),
            max_retries: app_config.max_retries,
            max_concurrent_requests: app_config.max_concurrent_requests,
        }
    }
}

impl OpenRouterConfig {
    /// Convert this configuration into the `zqa-rag` OpenRouter configuration.
    ///
    /// # Arguments
    ///
    /// * `app_config` - The application config, which holds settings shared by all providers.
    ///
    /// # Returns
    ///
    /// The `zqa-rag` configuration for OpenRouter clients.
    ///
    /// # Panics
    ///
    /// * If no API key is configured.
    #[must_use]
    pub fn into_rag_config(self, app_config: &Config) -> zqa_rag::config::OpenRouterConfig {
        zqa_rag::config::OpenRouterConfig {
            api_key: self
                .api_key
                .or_else(|| env::var("OPENROUTER_API_KEY").ok())
                .expect("OpenRouter API key not found. Please set it in your config file or as OPENROUTER_API_KEY."),
            model: self.model.unwrap_or(DEFAULT_OPENROUTER_MODEL.into()),
            max_tokens: self.max_tokens.unwrap_or(DEFAULT_OPENROUTER_MAX_TOKENS),
            reasoning_effort: self.reasoning_effort,
            reasoning_budget: self.reasoning_budget,
            max_retries: app_config.max_retries,
        }
    }
}

#[cfg(test)]
mod tests {
    use zqa_macros::test_eq;

    use super::*;

    #[test]
    fn test_parse_full_config() {
        let toml_str = r#"
            model_provider = "anthropic"
            embedding_provider = "voyageai"
            reranker_provider = "voyageai"
            max_concurrent_requests = 5
            max_retries = 7

            [anthropic]
            model = "claude-sonnet-4-5"
            model_small = "claude-sonnet-4"
            api_key = "sk-ant-test"
            max_tokens = 64000

            [openai]
            model = "gpt-5.2"
            api_key = "sk-proj-test"
            max_tokens = 8192
            embedding_model = "text-embedding-3-small"
            embedding_dims = 1536

            [voyageai]
            api_key = "voyage-test"
            reranker = "rerank-2.5"
            embedding_model = "voyage-3-large"
            embedding_dims = 2048

            [cohere]
            api_key = "cohere-test"
            embedding_model = "embed-v4.0"
            embedding_dims = 256

            [gemini]
            api_key = "gemini-test"
            embedding_model = "gemini-embedding-001"
            embedding_dims = 768

            [ollama]
            embedding_model = "nomic-embed-text"
            embedding_dims = 768
        "#;

        let config: Config = toml::from_str(toml_str).unwrap();
        test_eq!(config.model_provider, ModelProvider::Anthropic);
        test_eq!(config.embedding_provider, EmbeddingProvider::VoyageAI);
        test_eq!(config.max_concurrent_requests, 5);
        test_eq!(config.max_retries, 7);

        let Some(LLMClientConfig::Anthropic(generation)) = config.get_generation_config() else {
            panic!("Expected an Anthropic generation config");
        };
        test_eq!(generation.max_retries, 7);
        let Some(EmbeddingProviderConfig::OpenAI(embedding)) =
            config.get_embedding_provider_config(ProviderId::OpenAI)
        else {
            panic!("Expected an OpenAI embedding config");
        };
        test_eq!(embedding.max_retries, 7);
        test_eq!(embedding.max_concurrent_requests, 5);
        let Some(EmbeddingProviderConfig::VoyageAI(embedding)) = config.get_embedding_config()
        else {
            panic!("Expected a Voyage AI embedding config");
        };
        test_eq!(embedding.max_concurrent_requests, 5);
        test_eq!(embedding.max_retries, 7);
        for provider in [ProviderId::Cohere, ProviderId::Gemini, ProviderId::Ollama] {
            let (max_concurrent_requests, max_retries) =
                match config.get_embedding_provider_config(provider) {
                    Some(EmbeddingProviderConfig::Cohere(embedding)) => {
                        (embedding.max_concurrent_requests, embedding.max_retries)
                    }
                    Some(EmbeddingProviderConfig::Gemini(embedding)) => {
                        (embedding.max_concurrent_requests, embedding.max_retries)
                    }
                    Some(EmbeddingProviderConfig::Ollama(embedding)) => {
                        (embedding.max_concurrent_requests, embedding.max_retries)
                    }
                    _ => panic!("Expected a {provider:?} embedding config"),
                };
            test_eq!(max_concurrent_requests, 5);
            test_eq!(max_retries, 7);
        }

        let small_model = |model_provider| match (Config {
            model_provider,
            ..config.clone()
        })
        .get_small_model_config()
        {
            Some(LLMClientConfig::Anthropic(c)) => c.model,
            Some(LLMClientConfig::OpenAI(c)) => c.model,
            Some(LLMClientConfig::Ollama(c)) => c.model,
            _ => panic!("Expected a {model_provider:?} small model config"),
        };
        test_eq!(small_model(ModelProvider::Anthropic), "claude-sonnet-4");
        test_eq!(
            small_model(ModelProvider::OpenAI),
            DEFAULT_OPENAI_MODEL_SMALL
        );
        test_eq!(small_model(ModelProvider::Ollama), DEFAULT_OLLAMA_MODEL);

        let anthropic = config.anthropic.unwrap();
        test_eq!(anthropic.model, Some("claude-sonnet-4-5".into()));
        test_eq!(anthropic.model_small, Some("claude-sonnet-4".into()));
        test_eq!(anthropic.max_tokens, 64_000);

        let voyageai = config.voyageai.unwrap();
        test_eq!(voyageai.reranker.unwrap(), "rerank-2.5");
        test_eq!(voyageai.embedding_model.unwrap(), "voyage-3-large");
    }

    #[test]
    fn test_parse_minimal_config() {
        let toml_str = r#"
            model_provider = "openai"
        "#;

        let config: Config = toml::from_str(toml_str).unwrap();
        test_eq!(config.model_provider, ModelProvider::OpenAI);
        test_eq!(config.embedding_provider, EmbeddingProvider::VoyageAI); // default
        test_eq!(config.max_concurrent_requests, 1); // default
    }

    #[test]
    fn test_gemini_reasoning_effort_is_propagated() {
        for (reasoning_effort, expected) in [(None, "high"), (Some(ReasoningEffort::Low), "low")] {
            let gemini = GeminiConfig {
                api_key: Some("test-key".into()),
                reasoning_effort,
                ..GeminiConfig::default()
            };
            let rag_config = gemini.into_rag_config(&Config::default());
            test_eq!(rag_config.reasoning_effort.as_deref(), Some(expected));
        }
    }

    #[test]
    fn test_redact_none() {
        assert_eq!(redact(None), None);
    }

    #[test]
    fn test_redact_short_key() {
        // Strings shorter than 4 chars get fully masked
        assert_eq!(redact(Some(&"ab".into())), Some("***".into()));
        assert_eq!(redact(Some(&"abc".into())), Some("***".into()));
    }

    #[test]
    fn test_redact_normal_key() {
        // Shows first 2 and last 2 characters
        assert_eq!(
            redact(Some(&"sk-ant-abc123".into())),
            Some("sk***23".into())
        );
        // Exactly 4 chars: first 2 and last 2 overlap but are still shown
        assert_eq!(redact(Some(&"abcd".into())), Some("ab***cd".into()));
    }

    #[test]
    fn test_redacted_masks_all_provider_keys() {
        let config = Config {
            anthropic: Some(AnthropicConfig {
                api_key: Some("sk-ant-abcdef".into()),
                ..AnthropicConfig::default()
            }),
            openai: Some(OpenAIConfig {
                api_key: Some("sk-proj-abcdef".into()),
                ..OpenAIConfig::default()
            }),
            gemini: Some(GeminiConfig {
                api_key: Some("AIzaabcdef".into()),
                ..GeminiConfig::default()
            }),
            openrouter: Some(OpenRouterConfig {
                api_key: Some("or-abcdef".into()),
                ..OpenRouterConfig::default()
            }),
            voyageai: Some(VoyageAIConfig {
                api_key: Some("pa-abcdef".into()),
                ..VoyageAIConfig::default()
            }),
            cohere: Some(CohereConfig {
                api_key: Some("co-abcdef".into()),
                ..CohereConfig::default()
            }),
            ..Config::default()
        };

        let redacted = config.redacted();

        assert_ne!(
            redacted.anthropic.as_ref().unwrap().api_key,
            Some("sk-ant-abcdef".into())
        );
        assert_ne!(
            redacted.openai.as_ref().unwrap().api_key,
            Some("sk-proj-abcdef".into())
        );
        assert_ne!(
            redacted.gemini.as_ref().unwrap().api_key,
            Some("AIzaabcdef".into())
        );
        assert_ne!(
            redacted.openrouter.as_ref().unwrap().api_key,
            Some("or-abcdef".into())
        );
        assert_ne!(
            redacted.voyageai.as_ref().unwrap().api_key,
            Some("pa-abcdef".into())
        );
        assert_ne!(
            redacted.cohere.as_ref().unwrap().api_key,
            Some("co-abcdef".into())
        );

        // Spot-check the format: first 2 + *** + last 2
        assert_eq!(
            redacted.anthropic.as_ref().unwrap().api_key,
            Some("sk***ef".into())
        );
    }

    #[test]
    fn test_redacted_none_key_stays_none() {
        let config = Config {
            anthropic: Some(AnthropicConfig {
                api_key: None,
                ..AnthropicConfig::default()
            }),
            ..Config::default()
        };

        let redacted = config.redacted();
        assert_eq!(redacted.anthropic.unwrap().api_key, None);
    }

    #[test]
    fn test_redacted_does_not_mutate_original() {
        let config = Config {
            anthropic: Some(AnthropicConfig {
                api_key: Some("sk-ant-secret".into()),
                ..AnthropicConfig::default()
            }),
            ..Config::default()
        };

        let _ = config.redacted();
        assert_eq!(
            config.anthropic.unwrap().api_key,
            Some("sk-ant-secret".into())
        );
    }

    #[test]
    fn test_redacted_preserves_non_key_fields() {
        let config = Config {
            anthropic: Some(AnthropicConfig {
                model: Some("claude-opus-4-6".into()),
                api_key: Some("sk-ant-secret".into()),
                max_tokens: 8192,
                ..AnthropicConfig::default()
            }),
            ..Config::default()
        };

        let redacted = config.redacted();
        let anthropic = redacted.anthropic.unwrap();
        assert_eq!(anthropic.model, Some("claude-opus-4-6".into()));
        assert_eq!(anthropic.max_tokens, 8192);
    }

    #[test]
    fn test_write_to_file_round_trips_and_creates_parent_dirs() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nested").join("config.toml");

        let config = Config {
            model_provider: ModelProvider::OpenAI,
            embedding_provider: EmbeddingProvider::Gemini,
            reranker_provider: None,
            max_concurrent_requests: 7,
            max_retries: 4,
            tool_iteration_limit: 20,
            currency: "EUR".into(),
            ..Config::default()
        };

        config.write_to_file(&path).unwrap();
        let reloaded = Config::from_file(&path).unwrap();
        test_eq!(reloaded, config);
    }

    #[cfg(unix)]
    #[test]
    fn test_write_to_file_preserves_symlink() {
        let dir = tempfile::tempdir().unwrap();
        let target = dir.path().join("real-config.toml");
        let link = dir.path().join("config.toml");
        std::fs::write(&target, "").unwrap();
        std::os::unix::fs::symlink(&target, &link).unwrap();

        let config = Config {
            currency: "GBP".into(),
            ..Config::default()
        };

        config.write_to_file(&link).unwrap();
        assert!(
            std::fs::symlink_metadata(&link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        test_eq!(Config::from_file(&target).unwrap().currency, "GBP");

        // A dangling relative symlink creates its target file without replacing the symlink.
        let dangling_link = dir.path().join("dangling.toml");
        std::os::unix::fs::symlink(Path::new("nested").join("future.toml"), &dangling_link)
            .unwrap();
        config.write_to_file(&dangling_link).unwrap();
        assert!(
            std::fs::symlink_metadata(&dangling_link)
                .unwrap()
                .file_type()
                .is_symlink()
        );
        test_eq!(
            Config::from_file(dir.path().join("nested").join("future.toml"))
                .unwrap()
                .currency,
            "GBP"
        );
    }
}

/// An error that represents a failure to read the base user directory. This is only created
/// when `directories::UserDirs::new` fails.
#[derive(Debug, Error)]
pub struct BaseDirError;

impl Display for BaseDirError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Failed to read base directory.")
    }
}

/// Get the config directory for the application.
///
/// # Returns
///
/// If successful, a `PathBuf` with the path to the config directory.
///
/// # Errors
///
/// * `BaseDirError` - If `directories::UserDirs::new` fails.
pub fn get_config_dir() -> Result<PathBuf, BaseDirError> {
    let base_dir = directories::UserDirs::new().ok_or(BaseDirError)?;
    Ok(base_dir.home_dir().join(".config").join("zqa"))
}

/// Get the default `config.toml` file path for the application.
///
/// # Returns
///
/// The path `~/.config/zqa/config.toml` resolved from the user's home directory.
///
/// # Errors
///
/// * `BaseDirError` - If `directories::UserDirs::new` fails.
pub fn get_config_path() -> Result<PathBuf, BaseDirError> {
    Ok(get_config_dir()?.join("config.toml"))
}
