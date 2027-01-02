//! Provides pricing information for the various providers regardless of their capabilities. Values
//! are based on the [LiteLLM
//! repo](https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json), which
//! is cached. This module makes a few assumptions for caching behavior:
//!
//! * First, it assumes that generally speaking, model prices won't change. Historically this has
//!   been true, at least for mainstream models.
//! * Second, it assumes that any new model is added relatively quickly to this JSON file. We of
//!   course, do not directly control this, but we need *some* way to get pricing info.
//!
//! There isn't a real point in keeping our own table of this since (a) it's a chore to keep up to
//! date, and I don't want to be stuck updating this until the heat death of the universe (b) the
//! only time pricing matters is if the user already has an Internet connection, so we can also
//! grab this file.

use std::iter::Sum;
use std::ops::{Add, AddAssign};
use std::path::PathBuf;
use std::time::Duration;

use reqwest::header::HeaderMap;
use serde::{Deserialize, Serialize};
use tempfile::NamedTempFile;
use tokio::sync::OnceCell;

use crate::http_client::{HttpClient, ReqwestClient};

const LITELLM_PRICING_URL: &str =
    "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json";
const FRANKFURTER_URL: &str = "https://api.frankfurter.dev/v1/latest";

/// How long [`get_model_pricing`] waits to connect when downloading the LiteLLM pricing catalog.
const PRICING_CONNECT_TIMEOUT: Duration = Duration::from_secs(10);

/// How long [`get_model_pricing`] waits between reads when downloading the LiteLLM pricing
/// catalog.
const PRICING_READ_TIMEOUT: Duration = Duration::from_secs(15);

/// Overall wall-clock cap on downloading the LiteLLM pricing catalog so a trickling response
/// cannot stall indefinitely.
const PRICING_FETCH_TIMEOUT: Duration = Duration::from_secs(30);

/// How long [`get_usd_exchange_rate`] waits for the Frankfurter API before giving up.
const EXCHANGE_RATE_TIMEOUT: Duration = Duration::from_secs(5);

static PRICING_CACHE: OnceCell<serde_json::Value> = OnceCell::const_new();

/// Usage information for a model. This does not include pricing estimates; for that information,
/// use [`ModelPricing::estimate_cost`].
///
/// One thing to note is that the Gemini API doesn't distinguish between cache reads and writes in
/// its response, see [docs]. For that case, we arbitrarily populate this value in
/// `input_cache_read` and set `input_cache_written` to 0.
///
/// [docs]: https://ai.google.dev/api/generate-content#UsageMetadata
#[derive(Debug, Default, Copy, Clone, Serialize, Deserialize)]
pub struct ModelUsage {
    /// Total input tokens used, including cache writes and reads. See
    /// the [OTel semantic
    /// conventions](https://github.com/open-telemetry/semantic-conventions-genai/blob/63f8200eee093730ce845d26ce2aafb621b0807e/docs/gen-ai/gen-ai-spans.md).
    pub input_tokens: u32,
    /// Input tokens written to cache
    pub input_cache_written: u32,
    /// Input tokens read from the cache
    pub input_cache_read: u32,
    /// Output tokens
    pub output_tokens: u32,
    /// Reasoning tokens generated
    pub reasoning_tokens: u32,
}

impl Add<ModelUsage> for ModelUsage {
    type Output = ModelUsage;

    fn add(self, rhs: ModelUsage) -> Self::Output {
        Self {
            input_tokens: self.input_tokens + rhs.input_tokens,
            input_cache_read: self.input_cache_read + rhs.input_cache_read,
            input_cache_written: self.input_cache_written + rhs.input_cache_written,
            output_tokens: self.output_tokens + rhs.output_tokens,
            reasoning_tokens: self.reasoning_tokens + rhs.reasoning_tokens,
        }
    }
}

impl AddAssign<ModelUsage> for ModelUsage {
    fn add_assign(&mut self, rhs: ModelUsage) {
        *self = *self + rhs;
    }
}

impl Sum<ModelUsage> for ModelUsage {
    fn sum<I: Iterator<Item = ModelUsage>>(iter: I) -> Self {
        iter.fold(ModelUsage::default(), Add::add)
    }
}

impl<'a> Sum<&'a ModelUsage> for ModelUsage {
    fn sum<I: Iterator<Item = &'a ModelUsage>>(iter: I) -> Self {
        iter.copied().sum()
    }
}

/// Per-token rates for one pricing tier of an AI model, in USD per token.
#[derive(Debug, Default, Copy, Clone, PartialEq)]
pub struct TokenRates {
    /// Cost per one input (prompt) token, in USD.
    pub input_cost_per_token: f64,
    /// Cost per one input (prompt) token written to a cache with a 5m ttl.
    pub cache_write_cost_per_token: f64,
    /// Cost per one cached input (prompt) token, in USD.
    pub cached_input_cost_per_token: f64,
    /// Cost per one output (completion) token, in USD.
    pub output_cost_per_token: f64,
}

/// Rates that some models charge for a whole request once its prompt is long enough, such as the
/// long-context rates of Claude Haiku 5.5 (above 100K input tokens), Gemini Pro models (above
/// 200K), and GPT-5.4 and later (above 272K).
#[derive(Debug, Copy, Clone, PartialEq)]
pub struct PricingTier {
    /// The tier applies to requests with strictly more input tokens than this, counting cache reads
    /// and writes.
    pub above_input_tokens: u32,
    /// The rates for every token of such a request.
    pub rates: TokenRates,
}

/// Pricing for an AI model, in USD per token.
///
/// Pricing values sourced from official provider pages; see
/// <https://github.com/BerriAI/litellm/blob/main/model_prices_and_context_window.json>
/// for a regularly updated cross-provider reference.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct ModelPricing {
    /// Rates for requests that are in none of the [`Self::tiers`].
    pub rates: TokenRates,
    /// Prompt-size tiers, in increasing order of [`PricingTier::above_input_tokens`]. Empty for
    /// models with flat pricing.
    pub tiers: Vec<PricingTier>,
    /// Cost per search unit, in USD, for rerankers billed per search (LiteLLM's
    /// `input_cost_per_query`). `0.0` for other models.
    pub cost_per_search_unit: f64,
}

/// The units an embedding or reranking request was billed in.
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum BilledUsage {
    /// Input tokens.
    InputTokens(u32),
    /// Search units, for rerankers billed per search rather than per token, such as Cohere's
    /// Rerank 3.5 and 4.
    SearchUnits(u32),
}

impl ModelPricing {
    /// Estimate the total USD cost of one request. Providers pick a prompt-size tier per request,
    /// so `usage` must not be the sum of several requests; sum the estimates instead.
    ///
    /// # Arguments
    ///
    /// * `usage` - The token usage of a single request.
    ///
    /// # Returns
    ///
    /// Estimated cost in USD.
    #[must_use]
    pub fn estimate_cost(&self, usage: ModelUsage) -> f64 {
        let rates = self
            .tiers
            .iter()
            .rfind(|tier| usage.input_tokens > tier.above_input_tokens)
            .map_or(&self.rates, |tier| &tier.rates);

        [
            (
                usage
                    .input_tokens
                    .saturating_sub(usage.input_cache_written)
                    .saturating_sub(usage.input_cache_read),
                rates.input_cost_per_token,
            ),
            (usage.input_cache_written, rates.cache_write_cost_per_token),
            (usage.input_cache_read, rates.cached_input_cost_per_token),
            (usage.output_tokens, rates.output_cost_per_token),
        ]
        .map(|(n, c)| f64::from(n) * c)
        .iter()
        .sum()
    }

    /// Estimate the USD cost of one embedding or reranking request.
    ///
    /// # Arguments
    ///
    /// * `usage` - The units the request was billed in.
    ///
    /// # Returns
    ///
    /// Estimated cost in USD.
    #[must_use]
    pub fn estimate_billed_cost(&self, usage: BilledUsage) -> f64 {
        match usage {
            BilledUsage::InputTokens(input_tokens) => self.estimate_cost(ModelUsage {
                input_tokens,
                ..Default::default()
            }),
            BilledUsage::SearchUnits(units) => f64::from(units) * self.cost_per_search_unit,
        }
    }
}

/// Cache options for updating pricing information.
pub struct PricingCacheOptions {
    /// Path to the file where the file is stored. This does *not* need to actually exist on disk;
    /// if it doesn't, this will be used as the location to save the file. It is, of course,
    /// assumed that we have permissions to read from/write to this file, and that the directories
    /// leading to this filename exist. In particular, `get_model_pricing` will *not* perform a
    /// `mkdir -p` before creating this file.
    pub cache_path: PathBuf,
    /// Time-to-live for the cache (in s), before it is refreshed. If `None`, this is equivalent to
    /// infinity (i.e., it is *never* refreshed). This is likely to be a bad idea, but I won't stop
    /// you from shooting yourself in the foot (as long as you do it explicitly--this struct does
    /// not provide a `Default` impl).
    ///
    /// Technically, setting this to `None` conflicts with the case where `cache_path` itself
    /// doesn't exist; in this case, the file is still fetched, i.e., the `ttl` aims to end up in a
    /// situation where the file exists, however stale. If you do not want any caching, you should
    /// instead set `cache_opts` itself to `None` in `get_model_pricing`.
    pub ttl: Option<usize>,
}

impl PricingCacheOptions {
    /// Determines if the cache file should be fetched from the LiteLLM repo. In any of the failure
    /// cases, this returns `false`, since an attempt to fetch would fail. However, the fact that
    /// this returns any value at all should not be taken as indication that the file itself
    /// exists; callers should still verify that `cache_path` exists after calling this.
    ///
    /// This function returning `true` also does not mean the file exists and can be written to;
    /// that would introduce a class of [TOCTOU] bugs. All that said, this function returning true
    /// indicates that *all* of the following are true:
    ///
    /// * `self.cache_path` is a path that ends with a JSON filename.
    /// * `self.cache_path` definitely exists or definitely doesn't; more precisely, it is not in a
    ///   condition whose existence can neither be confirmed nor denied. See [`std::fs::exists`]
    ///   for details.
    /// * One of the following is true:
    ///     * `self.cache_path` does not exist *at the time of checking*.
    ///     * `self.cache_path` exists *at the time of checking*, and `self.ttl` contains a value
    ///       greater than the time elapsed since the file's last modified time (mtime).
    ///
    /// [TOCTOU]: https://doc.rust-lang.org/stable/std/fs/index.html#time-of-check-to-time-of-use-toctou
    pub(crate) fn should_fetch(&self) -> bool {
        let extension = self.cache_path.extension();

        if extension.is_none_or(|ext| !ext.eq_ignore_ascii_case("json")) {
            // The file extension is not a JSON, so we act like a coward and assume this
            // isn't our cache to maintain; i.e., we should *not* attempt to fetch and replace
            // this file.
            return false;
        }

        match self.cache_path.try_exists() {
            Err(_) => return false,
            Ok(false) => return true,
            _ => {}
        }

        let Some(ttl) = self.ttl else {
            return false;
        };

        self.cache_path
            .metadata()
            .and_then(|meta| meta.modified())
            .ok()
            .and_then(|mtime| mtime.elapsed().ok())
            .is_some_and(|age| age > Duration::from_secs(ttl as u64))
    }
}

/// Find the LiteLLM catalog entry for `model` from `provider`.
///
/// LiteLLM keys most models by their bare name and some by `{prefix}/{model}`, where the prefix
/// can differ from our provider ID (`voyage` for Voyage AI). OpenRouter model IDs are
/// `vendor/model`, and LiteLLM lists the underlying model under its bare name, whose rates
/// OpenRouter passes through. The keys are tried in that order.
///
/// # Arguments
///
/// * `catalog` - The parsed LiteLLM pricing catalog.
/// * `provider` - Our provider ID, as in [`get_model_pricing`].
/// * `model` - The model name as sent to the provider.
///
/// # Returns
///
/// The matching entry, or `None` if no key matches.
fn find_catalog_entry<'a>(
    catalog: &'a serde_json::Value,
    provider: &str,
    model: &str,
) -> Option<&'a serde_json::Value> {
    let litellm_prefix = match provider {
        "voyageai" => "voyage",
        other => other,
    };

    catalog
        .get(model)
        .or_else(|| catalog.get(format!("{litellm_prefix}/{model}")))
        .or_else(|| catalog.get(model.split_once('/')?.1))
}

/// Load the LiteLLM pricing catalog from disk, refreshing it over HTTP first when required by
/// `cache_opts`.
///
/// # Arguments
///
/// * `cache_opts` - Cache path and TTL options, or `None` to fetch into a temporary file.
///
/// # Returns
///
/// The parsed JSON catalog.
///
/// # Errors
///
/// * Returns a `String` error if a temporary cache file cannot be created, or if the cache file
///   cannot be read or parsed as JSON.
async fn load_pricing_catalog(
    cache_opts: Option<PricingCacheOptions>,
) -> Result<serde_json::Value, String> {
    // Keep the `NamedTempFile` alive so the underlying file is not deleted before we read it.
    let _tempfile;
    let (path, should_fetch) = match cache_opts {
        None => {
            let f = NamedTempFile::new().map_err(|e| e.to_string())?;
            let p = f.path().to_path_buf();
            _tempfile = Some(f);
            (p, true)
        }
        Some(opt) => {
            let fetch = opt.should_fetch();
            (opt.cache_path, fetch)
        }
    };

    if should_fetch {
        let fetched = async {
            reqwest::Client::builder()
                .connect_timeout(PRICING_CONNECT_TIMEOUT)
                .read_timeout(PRICING_READ_TIMEOUT)
                .timeout(PRICING_FETCH_TIMEOUT)
                .build()?
                .get(LITELLM_PRICING_URL)
                .send()
                .await?
                .error_for_status()?
                .bytes()
                .await
        }
        .await;
        match fetched {
            Ok(bytes) => {
                if let Err(e) = tokio::fs::write(&path, &bytes).await {
                    log::warn!("Failed to write pricing cache file: {e}");
                }
            }
            Err(e) => {
                log::warn!("Failed to fetch pricing file, using cache if available: {e}");
            }
        }
    }

    let content = tokio::fs::read_to_string(&path)
        .await
        .map_err(|e| e.to_string())?;
    serde_json::from_str::<serde_json::Value>(&content).map_err(|e| e.to_string())
}

/// Look up pricing for a `(provider, model)` pair.
///
/// # Arguments
///
/// * `provider` - The name of the provider. Must be one of the values in any of the `*Provider`
///   enums in [`crate::capabilities`].
/// * `model` - The model used.
/// * `cache_opts` - An optional set of options if a cache should be used. If `None`, a cache is
///   not used. If `Some(opts)`, then `opts.cache_path` is used as the file for the cache, and if
///   the file is out-of-date (based on `opts.ttl`) or does not exist, it is fetched. Note that
///   `cache_opts` (including `ttl`) only applies until the catalog is first loaded in this
///   process; subsequent calls reuse the in-memory cache.
///
/// # Returns
///
/// * `None` when pricing is unknown (unknown future model, etc.).
/// * `Some` with all rates set to `0.0` for local/free providers (Ollama).
pub async fn get_model_pricing(
    provider: &str,
    model: &str,
    cache_opts: Option<PricingCacheOptions>,
) -> Option<ModelPricing> {
    if provider == "ollama" {
        return Some(ModelPricing::default());
    }

    let json = PRICING_CACHE
        .get_or_try_init(|| load_pricing_catalog(cache_opts))
        .await
        .ok()?;

    let entry = find_catalog_entry(json, provider, model)?;

    let rate = |key: &str, fallback: f64| {
        entry
            .get(key)
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(fallback)
    };
    let rates = TokenRates {
        input_cost_per_token: entry.get("input_cost_per_token")?.as_f64()?,
        cache_write_cost_per_token: rate("cache_creation_input_token_cost", 0.0),
        cached_input_cost_per_token: rate("cache_read_input_token_cost", 0.0),
        output_cost_per_token: entry.get("output_cost_per_token")?.as_f64()?,
    };

    // LiteLLM lists a tier's rates under `<base key>_above_<N>k_tokens`, and every tier has an
    // input rate. Keys with further suffixes (`_priority`, `_batches`, ...) are for service tiers
    // we don't use.
    let mut thresholds: Vec<u32> = entry
        .as_object()?
        .keys()
        .filter_map(|key| {
            key.strip_prefix("input_cost_per_token_above_")?
                .strip_suffix("k_tokens")?
                .parse::<u32>()
                .ok()?
                .checked_mul(1000)
        })
        .collect();
    thresholds.sort_unstable();

    // A tier that omits a rate keeps the one from the tier below it.
    let mut tiers: Vec<PricingTier> = Vec::with_capacity(thresholds.len());
    for above_input_tokens in thresholds {
        let below = tiers.last().map_or(rates, |tier| tier.rates);
        let suffix = format!("_above_{}k_tokens", above_input_tokens / 1000);
        let tier_rate =
            |base_key: &str, fallback: f64| rate(&format!("{base_key}{suffix}"), fallback);

        tiers.push(PricingTier {
            above_input_tokens,
            rates: TokenRates {
                input_cost_per_token: tier_rate("input_cost_per_token", below.input_cost_per_token),
                cache_write_cost_per_token: tier_rate(
                    "cache_creation_input_token_cost",
                    below.cache_write_cost_per_token,
                ),
                cached_input_cost_per_token: tier_rate(
                    "cache_read_input_token_cost",
                    below.cached_input_cost_per_token,
                ),
                output_cost_per_token: tier_rate(
                    "output_cost_per_token",
                    below.output_cost_per_token,
                ),
            },
        });
    }

    Some(ModelPricing {
        rates,
        tiers,
        cost_per_search_unit: rate("input_cost_per_query", 0.0),
    })
}

/// Look up how many units of `currency` one U.S. dollar buys, so that USD costs from
/// [`ModelPricing::estimate_cost`] can be shown in a local currency. Rates are the daily reference
/// rates published by the European Central Bank, served by the [Frankfurter
/// API](https://frankfurter.dev), so only the currencies the ECB tracks are supported. The lookup
/// gives up after five seconds, since it only affects how costs are displayed.
///
/// # Arguments
///
/// * `currency` - An ISO 4217 currency code, such as `"EUR"` or `"INR"`. Case-insensitive.
///
/// # Returns
///
/// `Some(1.0)` for `"USD"` without a network request, `Some(rate)` for other supported
/// currencies, or `None` if the currency is unsupported or the rate could not be fetched.
pub async fn get_usd_exchange_rate(currency: &str) -> Option<f64> {
    fetch_usd_exchange_rate(&ReqwestClient::default(), currency).await
}

/// Implementation of [`get_usd_exchange_rate`] over any [`HttpClient`], so tests can mock the
/// Frankfurter response.
///
/// # Arguments
///
/// * `client` - The HTTP client used to call the Frankfurter API.
/// * `currency` - An ISO 4217 currency code. Case-insensitive.
///
/// # Returns
///
/// The same value as [`get_usd_exchange_rate`].
pub(crate) async fn fetch_usd_exchange_rate<C: HttpClient>(
    client: &C,
    currency: &str,
) -> Option<f64> {
    let currency = currency.to_ascii_uppercase();
    if currency == "USD" {
        return Some(1.0);
    }

    // Currency codes are three letters, so this also keeps the code safe to put in the URL.
    if currency.len() != 3 || !currency.bytes().all(|b| b.is_ascii_uppercase()) {
        log::warn!("{currency} is not a valid ISO 4217 currency code; showing costs in USD");
        return None;
    }

    let url = format!("{FRANKFURTER_URL}?base=USD&symbols={currency}");
    let request = async {
        client
            .get_json(&url, HeaderMap::new())
            .await?
            .error_for_status()?
            .json::<serde_json::Value>()
            .await
    };
    let json = match tokio::time::timeout(EXCHANGE_RATE_TIMEOUT, request).await {
        Ok(Ok(json)) => json,
        Ok(Err(e)) => {
            log::warn!("Failed to fetch the USD to {currency} exchange rate: {e}");
            return None;
        }
        Err(_) => {
            log::warn!("Timed out fetching the USD to {currency} exchange rate");
            return None;
        }
    };

    let rate = json
        .get("rates")
        .and_then(|rates| rates.get(&currency))
        .and_then(serde_json::Value::as_f64);
    if rate.is_none() {
        log::warn!("No USD to {currency} exchange rate is available; showing costs in USD");
    }

    rate
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use tempfile::NamedTempFile;

    use super::*;
    use crate::http_client::SequentialMockHttpClient;

    #[test]
    fn test_estimate_cost_basic() {
        let usage = ModelUsage {
            input_tokens: 1000,
            input_cache_written: 0,
            input_cache_read: 0,
            output_tokens: 500,
            reasoning_tokens: 0,
        };
        let pricing = ModelPricing {
            rates: TokenRates {
                input_cost_per_token: 0.000_003,
                output_cost_per_token: 0.000_015,
                cached_input_cost_per_token: 0.000_003_75,
                cache_write_cost_per_token: 0.000_000_3,
            },
            tiers: Vec::new(),
            cost_per_search_unit: 0.0,
        };
        let cost = pricing.estimate_cost(usage);
        let expected = 0.0105;

        // Relative tolerance
        assert!((cost - expected).abs() < expected * f64::EPSILON * 10.0);
    }

    #[test]
    fn test_estimate_cost_zero_tokens() {
        let pricing = ModelPricing {
            rates: TokenRates {
                input_cost_per_token: 0.000_003,
                output_cost_per_token: 0.000_015,
                cached_input_cost_per_token: 0.000_003_75,
                cache_write_cost_per_token: 0.000_000_3,
            },
            tiers: Vec::new(),
            cost_per_search_unit: 0.0,
        };

        assert!(pricing.estimate_cost(ModelUsage::default()) < f64::EPSILON);
    }

    #[test]
    fn test_estimate_cost_output_only() {
        let pricing = ModelPricing {
            rates: TokenRates {
                input_cost_per_token: 0.000_001,
                output_cost_per_token: 0.000_002,
                cached_input_cost_per_token: 0.000_003_75,
                cache_write_cost_per_token: 0.000_000_3,
            },
            tiers: Vec::new(),
            cost_per_search_unit: 0.0,
        };
        let usage = ModelUsage {
            input_tokens: 0,
            input_cache_written: 0,
            input_cache_read: 0,
            output_tokens: 1000,
            reasoning_tokens: 0,
        };

        let cost = pricing.estimate_cost(usage);
        let expected = 0.002;

        assert!((cost - expected).abs() < expected * f64::EPSILON * 10.0);
    }

    #[test]
    fn test_estimate_cost_all_fields() {
        let pricing = ModelPricing {
            rates: TokenRates {
                input_cost_per_token: 0.000_003,
                output_cost_per_token: 0.000_015,
                cached_input_cost_per_token: 0.000_003_75,
                cache_write_cost_per_token: 0.000_000_3,
            },
            tiers: Vec::new(),
            cost_per_search_unit: 0.0,
        };
        let usage = ModelUsage {
            input_tokens: 2000,
            input_cache_written: 500,
            input_cache_read: 500,
            output_tokens: 1000,
            reasoning_tokens: 0,
        };

        let cost = pricing.estimate_cost(usage);
        let expected = 0.020_025;

        assert!((cost - expected).abs() < expected * f64::EPSILON * 10.0);
    }

    #[test]
    fn test_estimate_cost_with_mostly_cached_tokens() {
        let pricing = ModelPricing {
            rates: TokenRates {
                input_cost_per_token: 0.000_003,
                output_cost_per_token: 0.000_015,
                cached_input_cost_per_token: 0.000_003_75,
                cache_write_cost_per_token: 0.000_000_3,
            },
            tiers: Vec::new(),
            cost_per_search_unit: 0.0,
        };
        let usage = ModelUsage {
            input_tokens: 2000,
            input_cache_written: 500,
            input_cache_read: 1200,
            output_tokens: 1000,
            reasoning_tokens: 0,
        };

        let cost = pricing.estimate_cost(usage);
        let expected = 0.02055;

        assert!((cost - expected).abs() < expected * f64::EPSILON * 10.0);
    }

    #[test]
    fn test_should_fetch_no_extension_returns_false() {
        let opts = PricingCacheOptions {
            cache_path: PathBuf::from("/tmp/pricingcache_no_ext"),
            ttl: Some(3600),
        };

        assert!(!opts.should_fetch());
    }

    #[test]
    fn test_should_fetch_non_json_extension_returns_false() {
        let opts = PricingCacheOptions {
            cache_path: PathBuf::from("/tmp/pricingcache.txt"),
            ttl: Some(3600),
        };

        assert!(!opts.should_fetch());
    }

    #[test]
    fn test_should_fetch_nonexistent_file_returns_true() {
        let opts = PricingCacheOptions {
            cache_path: PathBuf::from("/tmp/zqa_pricing_does_not_exist_abc123.json"),
            ttl: Some(3600),
        };

        assert!(opts.should_fetch());
    }

    #[test]
    fn test_should_fetch_no_ttl_existing_file_returns_false() {
        let mut f = NamedTempFile::with_suffix(".json").unwrap();
        f.write_all(b"{}").unwrap();
        let opts = PricingCacheOptions {
            cache_path: f.path().to_path_buf(),
            ttl: None,
        };

        assert!(!opts.should_fetch());
    }

    #[test]
    fn test_should_fetch_fresh_file_returns_false() {
        let mut f = NamedTempFile::with_suffix(".json").unwrap();
        f.write_all(b"{}").unwrap();
        let opts = PricingCacheOptions {
            cache_path: f.path().to_path_buf(),
            ttl: Some(usize::MAX),
        };

        assert!(!opts.should_fetch());
    }

    const SAMPLE_JSON: &str = r#"{
        "gpt-5.4": {
            "input_cost_per_token": 0.0000025,
            "output_cost_per_token": 0.00001,
            "input_cost_per_token_above_272k_tokens": 0.000005,
            "output_cost_per_token_above_272k_tokens": 0.000015,
            "input_cost_per_token_above_272k_tokens_priority": 0.00001
        },
        "openrouter/qwen3-max": {
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000004,
            "cache_read_input_token_cost": 0.0000002,
            "input_cost_per_token_above_128k_tokens": 0.000003,
            "input_cost_per_token_above_32k_tokens": 0.000002,
            "output_cost_per_token_above_32k_tokens": 0.000008,
            "cache_read_input_token_cost_above_128k_tokens": 0.0000006
        },
        "openrouter/mistral-7b": {
            "input_cost_per_token": 0.0000001,
            "output_cost_per_token": 0.0000002
        },
        "voyage/voyage-4-large": {
            "input_cost_per_token": 0.00000012,
            "output_cost_per_token": 0.0
        },
        "rerank-v4.0-pro": {
            "input_cost_per_query": 0.0025,
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0
        }
    }"#;

    /// Write `json` to a fresh `.json` tempfile and return cache options that will
    /// never trigger a re-fetch (ttl = usize::MAX on a file that was just written).
    fn make_cache(json: &str) -> (NamedTempFile, PricingCacheOptions) {
        let mut f = NamedTempFile::with_suffix(".json").unwrap();
        f.write_all(json.as_bytes()).unwrap();
        let path = f.path().to_path_buf();
        let opts = PricingCacheOptions {
            cache_path: path,
            ttl: Some(usize::MAX),
        };
        (f, opts)
    }

    #[tokio::test]
    async fn test_get_pricing_ollama_returns_zero() {
        let (_f, opts) = make_cache(SAMPLE_JSON);
        for cache_opts in [Some(opts), None] {
            let p = get_model_pricing("ollama", "llama3.2", cache_opts)
                .await
                .unwrap();

            assert!(p.rates.input_cost_per_token < f64::EPSILON);
            assert!(p.rates.output_cost_per_token < f64::EPSILON);
        }
    }

    #[tokio::test]
    async fn test_get_pricing_known_model() {
        // NOTE: This cannot be changed to `_`! That would clean up the tempfile.
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("openai", "gpt-5.4", Some(opts))
            .await
            .unwrap();
        let expected_input_cost = 0.000_002_5;
        let expected_output_cost = 0.00001;

        assert!(
            (p.rates.input_cost_per_token - expected_input_cost).abs()
                < expected_input_cost * f64::EPSILON * 10.0
        );
        assert!(
            (p.rates.output_cost_per_token - expected_output_cost).abs()
                < expected_output_cost * f64::EPSILON * 10.0
        );
        assert_eq!(
            p.tiers,
            [PricingTier {
                above_input_tokens: 272_000,
                rates: TokenRates {
                    input_cost_per_token: 0.000_005,
                    output_cost_per_token: 0.000_015,
                    ..TokenRates::default()
                },
            }]
        );

        // Once initialized, lookups return the in-memory catalog without re-fetching.
        assert_eq!(get_model_pricing("openai", "gpt-5.4", None).await, Some(p));

        // Tiers are sorted, and a rate missing from a tier is inherited from the tier below.
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("openrouter", "qwen3-max", Some(opts))
            .await
            .unwrap();
        let first_tier = TokenRates {
            input_cost_per_token: 0.000_002,
            cache_write_cost_per_token: 0.0,
            cached_input_cost_per_token: 0.000_000_2,
            output_cost_per_token: 0.000_008,
        };

        assert_eq!(
            p.tiers,
            [
                PricingTier {
                    above_input_tokens: 32_000,
                    rates: first_tier,
                },
                PricingTier {
                    above_input_tokens: 128_000,
                    rates: TokenRates {
                        input_cost_per_token: 0.000_003,
                        cached_input_cost_per_token: 0.000_000_6,
                        ..first_tier
                    },
                },
            ]
        );
    }

    #[tokio::test]
    async fn test_get_pricing_reranker_per_search_unit() {
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("cohere", "rerank-v4.0-pro", Some(opts))
            .await
            .unwrap();

        assert!((p.cost_per_search_unit - 0.0025).abs() < 1e-15);
        assert!((p.estimate_billed_cost(BilledUsage::SearchUnits(2)) - 0.005).abs() < 1e-15);
        assert!(p.estimate_billed_cost(BilledUsage::InputTokens(1000)).abs() < f64::EPSILON);

        // Models billed per token have no per-search rate.
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("voyageai", "voyage-4-large", Some(opts))
            .await
            .unwrap();
        assert!(p.cost_per_search_unit.abs() < f64::EPSILON);
        assert!((p.estimate_billed_cost(BilledUsage::InputTokens(1000)) - 0.000_12).abs() < 1e-15);
    }

    #[tokio::test]
    async fn test_get_pricing_fallback_provider_slash_model_key() {
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("openrouter", "mistral-7b", Some(opts))
            .await
            .unwrap();
        let expected_input_cost = 0.000_000_1;
        let expected_output_cost = 0.000_000_2;

        assert!(
            (p.rates.input_cost_per_token - expected_input_cost).abs()
                < expected_input_cost * f64::EPSILON * 10.0
        );
        assert!(
            (p.rates.output_cost_per_token - expected_output_cost).abs()
                < expected_output_cost * f64::EPSILON * 10.0
        );

        // LiteLLM prefixes Voyage models with `voyage`, not our `voyageai` provider ID.
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("voyageai", "voyage-4-large", Some(opts))
            .await
            .unwrap();
        assert!((p.rates.input_cost_per_token - 0.000_000_12).abs() < 1e-18);

        // An OpenRouter `vendor/model` ID falls back to the model's bare name.
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("openrouter", "openai/gpt-5.4", Some(opts))
            .await
            .unwrap();
        assert!((p.rates.input_cost_per_token - 0.000_002_5).abs() < 1e-18);
    }

    #[tokio::test]
    async fn test_get_pricing_unknown_model_returns_none() {
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let result = get_model_pricing("openai", "foobar", Some(opts)).await;

        assert!(result.is_none());
    }

    #[tokio::test]
    async fn test_fetch_usd_exchange_rate() {
        let client = SequentialMockHttpClient::from_status_bodies([
            (200, r#"{"base":"USD","rates":{"EUR":0.9}}"#.to_string()),
            (200, r#"{"base":"USD","rates":{}}"#.to_string()),
            (404, r#"{"message":"not found"}"#.to_string()),
        ]);

        // USD and invalid codes never reach the client, so they don't consume mock responses.
        assert_eq!(get_usd_exchange_rate("usd").await, Some(1.0));
        assert_eq!(fetch_usd_exchange_rate(&client, "EUR&x=1").await, None);
        assert_eq!(fetch_usd_exchange_rate(&client, "eur").await, Some(0.9));
        assert_eq!(fetch_usd_exchange_rate(&client, "XYZ").await, None);
        assert_eq!(fetch_usd_exchange_rate(&client, "XYZ").await, None);
    }

    #[tokio::test]
    async fn test_get_pricing_estimate_round_trip() {
        let (_f, opts) = make_cache(SAMPLE_JSON);
        let p = get_model_pricing("openai", "gpt-5.4", Some(opts))
            .await
            .unwrap();
        let usage = ModelUsage {
            input_tokens: 100,
            input_cache_written: 0,
            input_cache_read: 0,
            output_tokens: 50,
            reasoning_tokens: 0,
        };

        let cost = p.estimate_cost(usage);
        let expected = 100.0 * 0.000_002_5 + 50.0 * 0.00001;

        assert!((cost - expected).abs() < expected * f64::EPSILON * 10.0);

        // A prompt at the threshold keeps the base rates; one above it pays the tier's rates for
        // every token.
        let at_threshold = p.estimate_cost(ModelUsage {
            input_tokens: 272_000,
            ..usage
        });
        let above_threshold = p.estimate_cost(ModelUsage {
            input_tokens: 272_001,
            ..usage
        });
        let expected_at = 272_000.0 * 0.000_002_5 + 50.0 * 0.00001;
        let expected_above = 272_001.0 * 0.000_005 + 50.0 * 0.000_015;

        assert!((at_threshold - expected_at).abs() < expected_at * f64::EPSILON * 10.0);
        assert!((above_threshold - expected_above).abs() < expected_above * f64::EPSILON * 10.0);
    }
}
