//! Configuration structures for RAG providers
//!
//! Every provider client is built from one of these configs. The crate does not read environment
//! variables or config files; resolving API keys and settings is the caller's job (`zqa` reads
//! them from its TOML config and the environment).

use crate::constants::{
    DEFAULT_ANTHROPIC_MAX_TOKENS, DEFAULT_ANTHROPIC_MODEL, DEFAULT_GEMINI_EMBEDDING_DIM,
    DEFAULT_GEMINI_EMBEDDING_MODEL, DEFAULT_GEMINI_MODEL, DEFAULT_GEMINI_REASONING_EFFORT,
    DEFAULT_MAX_CONCURRENT_REQUESTS, DEFAULT_MAX_RETRIES, DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_EMBEDDING_DIM, DEFAULT_OLLAMA_EMBEDDING_MODEL, DEFAULT_OLLAMA_MAX_TOKENS,
    DEFAULT_OLLAMA_MODEL, DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL,
    DEFAULT_OPENAI_MAX_TOKENS, DEFAULT_OPENAI_MODEL, DEFAULT_OPENROUTER_MAX_TOKENS,
    DEFAULT_OPENROUTER_MODEL,
};
use crate::providers::ProviderId;

/// Configuration for Anthropic LLM provider
#[derive(Debug, Clone)]
pub struct AnthropicConfig {
    /// API key for Anthropic
    pub api_key: String,
    /// Model name (e.g., "claude-sonnet-4-5")
    pub model: String,
    /// Maximum tokens for generation
    pub max_tokens: u32,
    /// Token budget for extended thinking. `None` disables thinking.
    /// Only used on models with manual extended thinking (Claude Opus 4.5 and earlier).
    pub reasoning_budget: Option<u32>,
    /// Reasoning effort level ("low", "medium", "high", "xhigh", "max") for models with
    /// adaptive thinking (Claude Opus 4.6+ and Claude 5 models). `None` uses the model default.
    pub reasoning_effort: Option<String>,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
}

impl Default for AnthropicConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            model: DEFAULT_ANTHROPIC_MODEL.into(),
            max_tokens: DEFAULT_ANTHROPIC_MAX_TOKENS,
            reasoning_budget: None,
            reasoning_effort: None,
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }
}

/// Configuration for OpenAI LLM and embedding provider
#[derive(Debug, Clone)]
pub struct OpenAIConfig {
    /// API key for OpenAI
    pub api_key: String,
    /// Model name for generation (e.g., "gpt-5.2")
    pub model: String,
    /// Maximum tokens for generation
    pub max_tokens: u32,
    /// Embedding model name
    pub embedding_model: String,
    /// Embedding dimensions
    pub embedding_dims: usize,
    /// Reasoning effort level (e.g., "high"). `None` disables reasoning.
    pub reasoning_effort: Option<String>,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
    /// Maximum number of concurrent embedding requests
    pub max_concurrent_requests: usize,
}

impl Default for OpenAIConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            model: DEFAULT_OPENAI_MODEL.into(),
            max_tokens: DEFAULT_OPENAI_MAX_TOKENS,
            embedding_model: DEFAULT_OPENAI_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_OPENAI_EMBEDDING_DIM as usize,
            reasoning_effort: None,
            max_retries: DEFAULT_MAX_RETRIES,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT_REQUESTS,
        }
    }
}

/// Configuration for `ollama` LLM and embedding provider
#[derive(Debug, Clone)]
pub struct OllamaConfig {
    /// Model name for generation (e.g., "qwen3.5")
    pub model: String,
    /// Maximum tokens for generation
    pub max_tokens: u32,
    /// Embedding model name
    pub embedding_model: String,
    /// Embedding dimensions
    pub embedding_dims: usize,
    /// Base URL for the ollama API (e.g., "http://localhost:11434")
    pub base_url: String,
    /// Token budget for extended thinking. `None` disables thinking.
    pub reasoning_budget: Option<u32>,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
    /// Maximum number of concurrent embedding requests
    pub max_concurrent_requests: usize,
}

impl Default for OllamaConfig {
    fn default() -> Self {
        Self {
            model: DEFAULT_OLLAMA_MODEL.into(),
            max_tokens: DEFAULT_OLLAMA_MAX_TOKENS,
            embedding_model: DEFAULT_OLLAMA_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_OLLAMA_EMBEDDING_DIM,
            base_url: DEFAULT_OLLAMA_BASE_URL.into(),
            reasoning_budget: None,
            max_retries: DEFAULT_MAX_RETRIES,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT_REQUESTS,
        }
    }
}

/// Configuration for Gemini LLM and embedding provider
#[derive(Debug, Clone)]
pub struct GeminiConfig {
    /// API key for Gemini
    pub api_key: String,
    /// Model name for generation (e.g., "gemini-2.5-pro")
    pub model: String,
    /// Embedding model name
    pub embedding_model: String,
    /// Embedding dimensions
    pub embedding_dims: usize,
    /// Reasoning effort, mapped to a Gemini thinking level. Defaults to `Some("high")`.
    /// An explicit `None` leaves the thinking level up to Gemini.
    pub reasoning_effort: Option<String>,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
    /// Maximum number of concurrent embedding requests
    pub max_concurrent_requests: usize,
}

impl Default for GeminiConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            model: DEFAULT_GEMINI_MODEL.into(),
            embedding_model: DEFAULT_GEMINI_EMBEDDING_MODEL.into(),
            embedding_dims: DEFAULT_GEMINI_EMBEDDING_DIM as usize,
            reasoning_effort: Some(DEFAULT_GEMINI_REASONING_EFFORT.into()),
            max_retries: DEFAULT_MAX_RETRIES,
            max_concurrent_requests: DEFAULT_MAX_CONCURRENT_REQUESTS,
        }
    }
}

/// Configuration for Voyage AI embedding and reranking provider
#[derive(Debug, Clone)]
pub struct VoyageAIConfig {
    /// API key for Voyage AI
    pub api_key: String,
    /// Embedding model name
    pub embedding_model: String,
    /// Embedding dimensions
    pub embedding_dims: usize,
    /// Reranker model name
    pub reranker: String,
    /// Maximum number of concurrent embedding requests
    pub max_concurrent_requests: usize,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
}

/// Configuration for Cohere embedding and reranking provider
#[derive(Debug, Clone)]
pub struct CohereConfig {
    /// API key for Cohere
    pub api_key: String,
    /// Embedding model name
    pub embedding_model: String,
    /// Embedding dimensions
    pub embedding_dims: usize,
    /// Reranker model name
    pub reranker: String,
    /// Maximum number of concurrent embedding requests
    pub max_concurrent_requests: usize,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
}

/// Configuration for OpenRouter provider
#[derive(Debug, Clone)]
pub struct OpenRouterConfig {
    /// API key for OpenRouter
    pub api_key: String,
    /// Model name (e.g., "anthropic/claude-sonnet-4.5")
    pub model: String,
    /// Output token budget
    pub max_tokens: u32,
    /// Reasoning effort level (e.g., "high"). `None` disables reasoning.
    pub reasoning_effort: Option<String>,
    /// Token budget for extended thinking. `None` disables thinking.
    pub reasoning_budget: Option<u32>,
    /// Maximum number of retries for a request that fails in a retryable way
    pub max_retries: usize,
}

impl Default for OpenRouterConfig {
    fn default() -> Self {
        Self {
            api_key: String::new(),
            max_tokens: DEFAULT_OPENROUTER_MAX_TOKENS,
            model: DEFAULT_OPENROUTER_MODEL.into(),
            reasoning_effort: None,
            reasoning_budget: None,
            max_retries: DEFAULT_MAX_RETRIES,
        }
    }
}

/// Configuration for the mock LLM provider.
#[cfg(any(test, feature = "mock"))]
#[derive(Debug, Clone)]
pub struct MockConfig {
    /// Canned responses returned in order, one per request.
    pub responses: Vec<String>,
}

/// Configuration for LLM clients
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum LLMClientConfig {
    /// Anthropic client configuration
    Anthropic(crate::config::AnthropicConfig),
    /// Ollama client configuration
    Ollama(crate::config::OllamaConfig),
    /// OpenAI client configuration
    OpenAI(crate::config::OpenAIConfig),
    /// OpenRouter client configuration
    OpenRouter(crate::config::OpenRouterConfig),
    /// Gemini client configuration
    Gemini(crate::config::GeminiConfig),
    /// Mock client configuration (enabled by the `mock` feature)
    #[cfg(any(test, feature = "mock"))]
    Mock(crate::config::MockConfig),
}

impl LLMClientConfig {
    /// Return the canonical provider ID
    #[must_use]
    pub const fn provider_id(&self) -> ProviderId {
        match self {
            Self::Anthropic(_) => ProviderId::Anthropic,
            Self::Ollama(_) => ProviderId::Ollama,
            Self::OpenAI(_) => ProviderId::OpenAI,
            Self::OpenRouter(_) => ProviderId::OpenRouter,
            Self::Gemini(_) => ProviderId::Gemini,
            #[cfg(any(test, feature = "mock"))]
            Self::Mock(_) => ProviderId::Mock,
        }
    }

    /// Get the model name for the client
    #[must_use]
    pub fn model_name(&self) -> &str {
        match self {
            Self::Anthropic(cfg) => &cfg.model,
            Self::Ollama(cfg) => &cfg.model,
            Self::OpenAI(cfg) => &cfg.model,
            Self::OpenRouter(cfg) => &cfg.model,
            Self::Gemini(cfg) => &cfg.model,
            #[cfg(any(test, feature = "mock"))]
            Self::Mock(_) => "",
        }
    }
}

/// Provider configs for tests that call live APIs, with API keys and optional model, dimension, or
/// concurrency overrides read from the environment.
///
/// The crate never reads the environment itself; callers pass configs explicitly. Live tests still
/// need real keys (and, for Ollama, the server URL), and CI sets cheaper model overrides and
/// `MAX_CONCURRENT_REQUESTS`. These helpers read those variables (typically loaded from `.env` by
/// `dotenv`), ignore unset or blank values, and fall back to the same defaults that `zqa` uses. A
/// missing key is left empty, so the test fails on the provider's authentication error.
#[cfg(test)]
pub(crate) mod test_env {
    use super::{
        AnthropicConfig, CohereConfig, GeminiConfig, OllamaConfig, OpenAIConfig, OpenRouterConfig,
        VoyageAIConfig,
    };
    use crate::constants::{
        DEFAULT_ANTHROPIC_MODEL, DEFAULT_COHERE_EMBEDDING_DIM, DEFAULT_COHERE_EMBEDDING_MODEL,
        DEFAULT_COHERE_RERANK_MODEL, DEFAULT_GEMINI_EMBEDDING_MODEL, DEFAULT_GEMINI_MODEL,
        DEFAULT_MAX_CONCURRENT_REQUESTS, DEFAULT_MAX_RETRIES, DEFAULT_OLLAMA_BASE_URL,
        DEFAULT_OLLAMA_EMBEDDING_DIM, DEFAULT_OLLAMA_EMBEDDING_MODEL, DEFAULT_OLLAMA_MODEL,
        DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL, DEFAULT_OPENAI_MODEL,
        DEFAULT_OPENROUTER_MODEL, DEFAULT_VOYAGE_EMBEDDING_DIM, DEFAULT_VOYAGE_EMBEDDING_MODEL,
        DEFAULT_VOYAGE_RERANK_MODEL,
    };

    /// Builds provider test configs from an environment lookup closure so unit tests can verify
    /// overrides without mutating process-global environment variables.
    struct EnvConfig<F>(F);

    impl<F: Fn(&str) -> Option<String>> EnvConfig<F> {
        fn non_empty(&self, var: &str) -> Option<String> {
            (self.0)(var)
                .map(|value| value.trim().to_owned())
                .filter(|value| !value.is_empty())
        }

        fn or_default(&self, var: &str, default: &str) -> String {
            self.non_empty(var).unwrap_or_else(|| default.into())
        }

        fn api_key(&self, var: &str) -> String {
            self.non_empty(var).unwrap_or_default()
        }

        fn positive_usize(&self, var: &str, default: usize) -> usize {
            self.non_empty(var)
                .and_then(|value| value.parse::<usize>().ok())
                .filter(|&n| n > 0)
                .unwrap_or(default)
        }

        fn max_concurrent_requests(&self) -> usize {
            self.positive_usize("MAX_CONCURRENT_REQUESTS", DEFAULT_MAX_CONCURRENT_REQUESTS)
        }

        fn anthropic(&self) -> AnthropicConfig {
            AnthropicConfig {
                api_key: self.api_key("ANTHROPIC_API_KEY"),
                model: self.or_default("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL),
                ..AnthropicConfig::default()
            }
        }

        fn openai(&self) -> OpenAIConfig {
            OpenAIConfig {
                api_key: self.api_key("OPENAI_API_KEY"),
                model: self.or_default("OPENAI_MODEL", DEFAULT_OPENAI_MODEL),
                embedding_model: self
                    .or_default("OPENAI_EMBEDDING_MODEL", DEFAULT_OPENAI_EMBEDDING_MODEL),
                embedding_dims: self.positive_usize(
                    "OPENAI_EMBEDDING_DIMS",
                    DEFAULT_OPENAI_EMBEDDING_DIM as usize,
                ),
                max_concurrent_requests: self.max_concurrent_requests(),
                ..OpenAIConfig::default()
            }
        }

        fn gemini(&self) -> GeminiConfig {
            let api_key = self
                .non_empty("GEMINI_API_KEY")
                .or_else(|| self.non_empty("GOOGLE_API_KEY"))
                .unwrap_or_default();

            GeminiConfig {
                api_key,
                model: self.or_default("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
                embedding_model: self
                    .or_default("GEMINI_EMBEDDING_MODEL", DEFAULT_GEMINI_EMBEDDING_MODEL),
                max_concurrent_requests: self.max_concurrent_requests(),
                ..GeminiConfig::default()
            }
        }

        fn ollama(&self) -> OllamaConfig {
            OllamaConfig {
                base_url: self.or_default("OLLAMA_BASE_URL", DEFAULT_OLLAMA_BASE_URL),
                model: self.or_default("OLLAMA_MODEL", DEFAULT_OLLAMA_MODEL),
                embedding_model: self
                    .or_default("OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL),
                embedding_dims: self
                    .positive_usize("OLLAMA_EMBEDDING_DIMS", DEFAULT_OLLAMA_EMBEDDING_DIM),
                max_concurrent_requests: self.max_concurrent_requests(),
                ..OllamaConfig::default()
            }
        }

        fn openrouter(&self) -> OpenRouterConfig {
            OpenRouterConfig {
                api_key: self.api_key("OPENROUTER_API_KEY"),
                model: self.or_default("OPENROUTER_MODEL", DEFAULT_OPENROUTER_MODEL),
                ..OpenRouterConfig::default()
            }
        }

        fn voyage(&self) -> VoyageAIConfig {
            VoyageAIConfig {
                api_key: self.api_key("VOYAGE_AI_API_KEY"),
                embedding_model: self.or_default("VOYAGE_AI_MODEL", DEFAULT_VOYAGE_EMBEDDING_MODEL),
                embedding_dims: DEFAULT_VOYAGE_EMBEDDING_DIM as usize,
                reranker: self.or_default("VOYAGE_AI_RERANKER", DEFAULT_VOYAGE_RERANK_MODEL),
                max_concurrent_requests: self.max_concurrent_requests(),
                max_retries: DEFAULT_MAX_RETRIES,
            }
        }

        fn cohere(&self) -> CohereConfig {
            CohereConfig {
                api_key: self.api_key("COHERE_API_KEY"),
                embedding_model: self.or_default("COHERE_MODEL", DEFAULT_COHERE_EMBEDDING_MODEL),
                embedding_dims: DEFAULT_COHERE_EMBEDDING_DIM as usize,
                reranker: self.or_default("COHERE_RERANKER", DEFAULT_COHERE_RERANK_MODEL),
                max_concurrent_requests: self.max_concurrent_requests(),
                max_retries: DEFAULT_MAX_RETRIES,
            }
        }
    }

    fn env_lookup(var: &str) -> Option<String> {
        std::env::var(var).ok()
    }

    /// An Anthropic config using `ANTHROPIC_API_KEY` and optional `ANTHROPIC_MODEL`.
    pub(crate) fn anthropic() -> AnthropicConfig {
        EnvConfig(env_lookup).anthropic()
    }

    /// An OpenAI config using `OPENAI_API_KEY` and optional `OPENAI_MODEL`,
    /// `OPENAI_EMBEDDING_MODEL`, `OPENAI_EMBEDDING_DIMS`, and `MAX_CONCURRENT_REQUESTS`.
    pub(crate) fn openai() -> OpenAIConfig {
        EnvConfig(env_lookup).openai()
    }

    /// A Gemini config using `GEMINI_API_KEY` (falling back to `GOOGLE_API_KEY` when unset or
    /// blank) and optional `GEMINI_MODEL`, `GEMINI_EMBEDDING_MODEL`, and
    /// `MAX_CONCURRENT_REQUESTS`.
    pub(crate) fn gemini() -> GeminiConfig {
        EnvConfig(env_lookup).gemini()
    }

    /// An Ollama config using `OLLAMA_BASE_URL`, `OLLAMA_MODEL`, `OLLAMA_EMBEDDING_MODEL`,
    /// `OLLAMA_EMBEDDING_DIMS`, and `MAX_CONCURRENT_REQUESTS` where set and non-empty, and the
    /// defaults otherwise.
    pub(crate) fn ollama() -> OllamaConfig {
        EnvConfig(env_lookup).ollama()
    }

    /// An OpenRouter config using `OPENROUTER_API_KEY` and optional `OPENROUTER_MODEL`.
    pub(crate) fn openrouter() -> OpenRouterConfig {
        EnvConfig(env_lookup).openrouter()
    }

    /// A Voyage AI config using `VOYAGE_AI_API_KEY` and optional `VOYAGE_AI_MODEL`,
    /// `VOYAGE_AI_RERANKER`, and `MAX_CONCURRENT_REQUESTS`.
    pub(crate) fn voyage() -> VoyageAIConfig {
        EnvConfig(env_lookup).voyage()
    }

    /// A Cohere config using `COHERE_API_KEY` and optional `COHERE_MODEL`, `COHERE_RERANKER`, and
    /// `MAX_CONCURRENT_REQUESTS`.
    pub(crate) fn cohere() -> CohereConfig {
        EnvConfig(env_lookup).cohere()
    }

    mod tests {
        use std::collections::HashMap;

        use super::EnvConfig;
        use crate::constants::{
            DEFAULT_ANTHROPIC_MODEL, DEFAULT_COHERE_EMBEDDING_DIM, DEFAULT_COHERE_EMBEDDING_MODEL,
            DEFAULT_COHERE_RERANK_MODEL, DEFAULT_GEMINI_EMBEDDING_DIM,
            DEFAULT_GEMINI_EMBEDDING_MODEL, DEFAULT_GEMINI_MODEL, DEFAULT_MAX_CONCURRENT_REQUESTS,
            DEFAULT_OLLAMA_BASE_URL, DEFAULT_OLLAMA_EMBEDDING_DIM, DEFAULT_OLLAMA_EMBEDDING_MODEL,
            DEFAULT_OLLAMA_MODEL, DEFAULT_OPENAI_EMBEDDING_DIM, DEFAULT_OPENAI_EMBEDDING_MODEL,
            DEFAULT_OPENAI_MODEL, DEFAULT_OPENROUTER_MODEL, DEFAULT_VOYAGE_EMBEDDING_DIM,
            DEFAULT_VOYAGE_EMBEDDING_MODEL, DEFAULT_VOYAGE_RERANK_MODEL,
        };

        fn env_config(vars: &[(&str, &str)]) -> EnvConfig<impl Fn(&str) -> Option<String> + use<>> {
            let map: HashMap<String, String> = vars
                .iter()
                .map(|(k, v)| ((*k).to_owned(), (*v).to_owned()))
                .collect();
            EnvConfig(move |var: &str| map.get(var).cloned())
        }

        fn assert_defaults(env: &EnvConfig<impl Fn(&str) -> Option<String>>) {
            let (openai, voyage, cohere, gemini, ollama) = (
                env.openai(),
                env.voyage(),
                env.cohere(),
                env.gemini(),
                env.ollama(),
            );
            assert_eq!(env.anthropic().model, DEFAULT_ANTHROPIC_MODEL);
            assert_eq!(openai.model, DEFAULT_OPENAI_MODEL);
            assert_eq!(openai.embedding_model, DEFAULT_OPENAI_EMBEDDING_MODEL);
            assert_eq!(openai.embedding_dims, DEFAULT_OPENAI_EMBEDDING_DIM as usize);
            assert_eq!(env.openrouter().model, DEFAULT_OPENROUTER_MODEL);
            assert_eq!(voyage.embedding_model, DEFAULT_VOYAGE_EMBEDDING_MODEL);
            assert_eq!(voyage.embedding_dims, DEFAULT_VOYAGE_EMBEDDING_DIM as usize);
            assert_eq!(voyage.reranker, DEFAULT_VOYAGE_RERANK_MODEL);
            assert_eq!(cohere.embedding_model, DEFAULT_COHERE_EMBEDDING_MODEL);
            assert_eq!(cohere.embedding_dims, DEFAULT_COHERE_EMBEDDING_DIM as usize);
            assert_eq!(cohere.reranker, DEFAULT_COHERE_RERANK_MODEL);
            assert_eq!(gemini.model, DEFAULT_GEMINI_MODEL);
            assert_eq!(gemini.embedding_model, DEFAULT_GEMINI_EMBEDDING_MODEL);
            assert_eq!(gemini.embedding_dims, DEFAULT_GEMINI_EMBEDDING_DIM as usize);
            assert_eq!(ollama.base_url, DEFAULT_OLLAMA_BASE_URL);
            assert_eq!(ollama.model, DEFAULT_OLLAMA_MODEL);
            assert_eq!(ollama.embedding_model, DEFAULT_OLLAMA_EMBEDDING_MODEL);
            assert_eq!(ollama.embedding_dims, DEFAULT_OLLAMA_EMBEDDING_DIM);
            assert_eq!(
                [
                    openai.max_concurrent_requests,
                    voyage.max_concurrent_requests,
                    cohere.max_concurrent_requests,
                    gemini.max_concurrent_requests,
                    ollama.max_concurrent_requests,
                ],
                [DEFAULT_MAX_CONCURRENT_REQUESTS; 5]
            );
        }

        #[test]
        fn test_env_honors_overrides_and_ignores_blank_values() {
            assert_defaults(&env_config(&[]));
            assert_defaults(&env_config(&[
                ("ANTHROPIC_MODEL", ""),
                ("OPENAI_MODEL", "   "),
                ("OPENAI_EMBEDDING_MODEL", "\t"),
                ("OPENAI_EMBEDDING_DIMS", "  "),
                ("OPENROUTER_MODEL", " \n "),
                ("VOYAGE_AI_MODEL", ""),
                ("VOYAGE_AI_RERANKER", "  "),
                ("COHERE_MODEL", ""),
                ("COHERE_RERANKER", " "),
                ("GEMINI_MODEL", ""),
                ("GEMINI_EMBEDDING_MODEL", "  "),
                ("OLLAMA_BASE_URL", " "),
                ("OLLAMA_MODEL", ""),
                ("OLLAMA_EMBEDDING_MODEL", "  "),
                ("OLLAMA_EMBEDDING_DIMS", "\t"),
                ("MAX_CONCURRENT_REQUESTS", "   "),
            ]));

            // Invalid or zero numeric values fall back to defaults, and blank GEMINI_API_KEY
            // falls back to GOOGLE_API_KEY.
            for invalid in ["0", "not-a-number"] {
                let env = env_config(&[
                    ("MAX_CONCURRENT_REQUESTS", invalid),
                    ("OPENAI_EMBEDDING_DIMS", invalid),
                    ("OLLAMA_EMBEDDING_DIMS", invalid),
                    ("GEMINI_API_KEY", "  "),
                    ("GOOGLE_API_KEY", "google-fallback"),
                ]);
                assert_defaults(&env);
                assert_eq!(env.gemini().api_key, "google-fallback");
            }

            // Non-empty overrides (including CI's cheap-model settings and explicit embedding
            // dimensions) are applied.
            let overridden = env_config(&[
                ("ANTHROPIC_API_KEY", "ant-key"),
                ("ANTHROPIC_MODEL", " claude-haiku-5-5 "),
                ("OPENAI_API_KEY", "oai-key"),
                ("OPENAI_MODEL", "gpt-6-luna"),
                ("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"),
                ("OPENAI_EMBEDDING_DIMS", "1536"),
                ("OPENROUTER_API_KEY", "or-key"),
                ("OPENROUTER_MODEL", "openai/gpt-6-luna"),
                ("VOYAGE_AI_API_KEY", "voy-key"),
                ("VOYAGE_AI_MODEL", "voyage-4-lite"),
                ("VOYAGE_AI_RERANKER", "rerank-2-lite"),
                ("COHERE_API_KEY", "coh-key"),
                ("COHERE_MODEL", "embed-v4.0"),
                ("COHERE_RERANKER", "rerank-v4.0-fast"),
                ("GEMINI_API_KEY", "gem-key"),
                ("GOOGLE_API_KEY", "ignored-fallback"),
                ("GEMINI_MODEL", "gemini-helium"),
                ("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001"),
                ("OLLAMA_BASE_URL", "http://127.0.0.1:1234"),
                ("OLLAMA_MODEL", "qwen3.5:0.8b"),
                ("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
                ("OLLAMA_EMBEDDING_DIMS", " 512 "),
                ("MAX_CONCURRENT_REQUESTS", " 5 "),
            ]);

            let (anthropic, openai, openrouter, voyage, cohere, gemini, ollama) = (
                overridden.anthropic(),
                overridden.openai(),
                overridden.openrouter(),
                overridden.voyage(),
                overridden.cohere(),
                overridden.gemini(),
                overridden.ollama(),
            );
            assert_eq!(anthropic.api_key, "ant-key");
            assert_eq!(anthropic.model, "claude-haiku-5-5");
            assert_eq!(openai.api_key, "oai-key");
            assert_eq!(openai.model, "gpt-6-luna");
            assert_eq!(openai.embedding_model, "text-embedding-3-small");
            assert_eq!(openai.embedding_dims, 1536);
            assert_eq!(openrouter.api_key, "or-key");
            assert_eq!(openrouter.model, "openai/gpt-6-luna");
            assert_eq!(voyage.api_key, "voy-key");
            assert_eq!(voyage.embedding_model, "voyage-4-lite");
            assert_eq!(voyage.embedding_dims, DEFAULT_VOYAGE_EMBEDDING_DIM as usize);
            assert_eq!(voyage.reranker, "rerank-2-lite");
            assert_eq!(cohere.api_key, "coh-key");
            assert_eq!(cohere.embedding_model, "embed-v4.0");
            assert_eq!(cohere.embedding_dims, DEFAULT_COHERE_EMBEDDING_DIM as usize);
            assert_eq!(cohere.reranker, "rerank-v4.0-fast");
            assert_eq!(gemini.api_key, "gem-key");
            assert_eq!(gemini.model, "gemini-helium");
            assert_eq!(gemini.embedding_model, "gemini-embedding-001");
            assert_eq!(gemini.embedding_dims, DEFAULT_GEMINI_EMBEDDING_DIM as usize);
            assert_eq!(ollama.base_url, "http://127.0.0.1:1234");
            assert_eq!(ollama.model, "qwen3.5:0.8b");
            assert_eq!(ollama.embedding_model, "nomic-embed-text");
            assert_eq!(ollama.embedding_dims, 512);
            assert_eq!(
                [
                    openai.max_concurrent_requests,
                    voyage.max_concurrent_requests,
                    cohere.max_concurrent_requests,
                    gemini.max_concurrent_requests,
                    ollama.max_concurrent_requests,
                ],
                [5; 5]
            );
        }
    }
}
