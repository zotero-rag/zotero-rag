//! Structs, functions, and traits shared by reranking clients

use std::pin::Pin;
use std::sync::Arc;

use crate::capabilities::RerankerProvider;
use crate::llm::errors::LLMError;
use crate::pricing::BilledUsage;
use crate::providers::ProviderId;
use crate::providers::registry::provider_registry;

/// A trait indicating reranking capabilities.
pub trait Rerank: Send + Sync {
    /// Rerank items using the provider.
    ///
    /// # Arguments
    ///
    /// * `items` - The items to rerank.
    /// * `query` - The query to rerank against.
    ///
    /// # Returns
    ///
    /// The indices of the items in reranked order, with the usage the provider reported.
    fn rerank<'a>(
        &'a self,
        items: &'a [&str],
        query: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Reranked, LLMError>> + Send + 'a>>;
}

/// The result of a rerank request.
#[derive(Debug, Clone, PartialEq)]
pub struct Reranked {
    /// Indices of the reranked items, most relevant first.
    pub indices: Vec<usize>,
    /// The usage the provider reported, or `None` if the response did not include it.
    pub usage: Option<BilledUsage>,
}

/// Gets a reranking provider with configuration
///
/// # Arguments
///
/// * `config`: Provider-specific configuration
///
/// # Returns
///
/// A thread-safe object that can rerank items
///
/// # Errors
///
/// Returns an error if provider configuration is invalid or initialization fails.
pub fn get_reranking_provider_with_config(
    config: &RerankProviderConfig,
) -> Result<Arc<dyn Rerank>, LLMError> {
    provider_registry().create_reranker(config)
}

/// Configuration enum for reranking providers
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RerankProviderConfig {
    /// Configuration for VoyageAI reranking provider
    VoyageAI(crate::config::VoyageAIConfig),
    /// Configuration for Cohere reranking provider
    Cohere(crate::config::CohereConfig),
}

impl RerankProviderConfig {
    /// Return the canonical provider ID.
    #[must_use]
    pub const fn provider_id(&self) -> ProviderId {
        match self {
            Self::VoyageAI(_) => ProviderId::VoyageAI,
            Self::Cohere(_) => ProviderId::Cohere,
        }
    }

    /// Return the provider (enum)
    #[must_use]
    #[allow(clippy::missing_panics_doc)]
    pub fn provider(&self) -> RerankerProvider {
        self.provider_id()
            .try_into()
            .expect("Reranking configs always map to valid providers")
    }

    #[must_use]
    /// Return the name of the provider for this config.
    pub fn provider_name(&self) -> &str {
        self.provider_id().as_str()
    }

    /// Returns the reranker model name.
    #[must_use]
    pub fn model_name(&self) -> &str {
        match self {
            Self::VoyageAI(c) => &c.reranker,
            Self::Cohere(c) => &c.reranker,
        }
    }
}
