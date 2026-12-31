//! Command handlers for query operations.

use std::path::Path;
use std::pin::pin;
use std::sync::{Arc, atomic};
use std::time::Instant;

use tokio::sync::mpsc::{self, UnboundedSender};
use zqa_rag::embedding::common::EmbeddingProviderConfig;
use zqa_rag::events::AgentEvent;
use zqa_rag::llm::base::{ChatHistoryContent, ChatHistoryItem, ChatRequest, MessageRole};
use zqa_rag::llm::factory::{LLMClient, get_client_with_config};
use zqa_rag::llm::tools::{CallbackFn, Tool};
use zqa_rag::providers::registry::provider_registry;

use crate::cli::errors::CLIError;
use crate::cli::handlers::documents::{
    get_document_mentions, get_user_document_tools, import_document,
};
use crate::cli::prompts::{get_summarize_system_prompt, get_title_prompt, get_title_system_prompt};
use crate::common::Context;
use crate::io::{EngineEvent, StyledSpan, TextStyle};
use crate::state::{UsageMetadata, get_state_dir};
use crate::store::common::ZoteroStore;
use crate::tools::arxiv::{ArxivFetchTool, ArxivSearchTool};
use crate::tools::mixins::ToolExt;
use crate::tools::retrieval::RetrievalTool;
use crate::tools::summarization::SummarizationTool;

/// Perform a vector search and return the titles of the matching papers.
///
/// The search timing is emitted as a secondary-text event. The titles are returned rather than
/// emitted, so the caller decides where they go: the REPL emits them as text events, and the
/// `search` subcommand writes them to `stdout`.
///
/// # Arguments
///
/// * `search_term` - The search string to run against the vector database. Surrounding whitespace
///   is ignored.
/// * `ctx` - The application context, including the store, configuration, and event sender.
///
/// # Returns
///
/// The title of each matching paper, best match first.
///
/// # Errors
///
/// * `CLIError::CommandError` - If `search_term` is blank.
/// * `CLIError::LanceError` - If the query cannot be embedded or the table cannot be searched.
/// * `CLIError::LLMError` - If the configured reranker cannot be created or reranking fails.
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn search_titles(
    search_term: &str,
    ctx: &mut Context,
) -> Result<Vec<String>, CLIError> {
    let search_term = search_term.trim();
    if search_term.is_empty() {
        return Err(CLIError::CommandError(
            "Please provide a search term.".to_string(),
        ));
    }

    let vector_search_start = Instant::now();
    let (search_results, _) = ctx
        .store
        .vector_search(
            search_term.to_string(),
            10,
            ctx.config.get_reranker_config().as_ref(),
        )
        .await?;
    let vector_search_duration = vector_search_start.elapsed();
    ctx.emit(EngineEvent::StyledText {
        spans: vec![StyledSpan {
            text: format!("Vector search completed in {vector_search_duration:.2?}\n\n"),
            style: TextStyle::Secondary,
        }],
    })
    .await?;

    Ok(search_results
        .into_iter()
        .map(|paper| paper.item.metadata.title)
        .collect())
}

/// Perform a vector search and emit matching titles as text events, one per line.
///
/// # Arguments
///
/// * `search_term` - The search string to run against the vector database.
/// * `ctx` - The application context, including the store, configuration, and event sender.
///
/// # Returns
///
/// `Ok(())` if the search and event publication completed without error.
///
/// # Errors
///
/// * `CLIError::CommandError` - If `search_term` is blank.
/// * `CLIError::LanceError` - If the query cannot be embedded or the table cannot be searched.
/// * `CLIError::LLMError` - If the configured reranker cannot be created or reranking fails.
/// * `CLIError::ChannelSendError` - If the event receiver is closed.
pub(crate) async fn handle_search_cmd(
    search_term: String,
    ctx: &mut Context,
) -> Result<(), CLIError> {
    let titles = search_titles(&search_term, ctx).await?;
    ctx.emit_multiple(titles.into_iter().map(|title| EngineEvent::Text {
        message: format!("{title}\n"),
    }))
    .await?;

    Ok(())
}

/// Generate a title for a conversation based on the given user query.
///
/// # Arguments
///
/// * `user_query` - The user query.
/// * `client` - A configured [`LLMClient`].
/// * `model` - The model string to use.
///
/// # Returns
///
/// A tuple consisting of the generated title and the usage statistics for the LLM call.
async fn generate_title(
    user_query: String,
    client: LLMClient,
    model: String,
) -> Option<(String, UsageMetadata)> {
    let prompt = get_title_prompt(&user_query);
    let request = ChatRequest {
        chat_history: Vec::new(),
        max_tokens: Some(20),
        message: prompt,
        system_prompt: Some(get_title_system_prompt().to_owned()),
        reasoning: None,
        tools: None,
        on_event: None,
        tool_iteration_limit: None,
    };

    let response = match client.send_message(&request).await {
        Ok(r) => r,
        Err(error) => {
            log::debug!(
                "Background title generation failed: {}",
                zqa_rag::logging::preview(error)
            );
            return None;
        }
    };

    let title = response.text().trim().to_string();

    let usage = UsageMetadata::from_rag_usage(&response.usage, client.get_provider(), &model).await;
    Some((title, usage))
}

/// Build the tools available to the model for a query, each reporting on `status_tx`.
///
/// # Arguments
///
/// * `llm_client` - The client the summarization tool uses.
/// * `embedding_config` - A validated embedding config.
/// * `ctx` - The application context, for the store, configuration and imported documents.
/// * `status_tx` - The channel the tool wrappers send their status events on.
/// * `cost_tx` - The channel to send priced usage over.
///
/// # Returns
///
/// The retrieval and summarization tools, the arXiv tools, and tools for the session's documents,
/// which include the arXiv papers the model fetches.
///
/// # Errors
///
/// * [`CLIError::StateDirError`] if the state directory, where arXiv PDFs are cached, can't be found.
/// * [`CLIError::ConfigError`] if no embedding configuration is available.
/// * [`CLIError::LLMError`] if the configured generation provider cannot be constructed.
fn build_query_tools(
    llm_client: LLMClient,
    embedding_config: EmbeddingProviderConfig,
    ctx: &mut Context,
    status_tx: UnboundedSender<EngineEvent>,
    cost_tx: UnboundedSender<UsageMetadata>,
) -> Result<Vec<Box<dyn Tool>>, CLIError> {
    let store = Arc::new(ctx.store.clone());
    let retrieval_tool = RetrievalTool::new(
        Arc::clone(&store),
        embedding_config,
        ctx.config.get_reranker_config(),
        ctx.path_options.library_path.clone(),
        cost_tx.clone(),
    );

    let summarization_tool = SummarizationTool::new(llm_client, store, cost_tx.clone());

    let arxiv_fetch_tool = ArxivFetchTool::new(
        Arc::clone(&ctx.state.imports),
        get_state_dir()?.join("arxiv"),
    );

    let mut tools: Vec<Box<dyn Tool>> = vec![
        Box::new(retrieval_tool.timed(status_tx.clone())),
        Box::new(summarization_tool.timed(status_tx.clone())),
        Box::new(ArxivSearchTool::default().timed(status_tx.clone())),
        Box::new(arxiv_fetch_tool.timed(status_tx.clone())),
    ];
    let document_tools = get_user_document_tools(ctx, status_tx, cost_tx)?;
    tools.extend(document_tools);

    Ok(tools)
}

/// Add `usage` to the conversation's total and report it to frontends as a `TokenUsage` delta.
///
/// Each priced call is recorded as it reports its usage, so a query that is cancelled or fails part
/// way still counts the calls that finished. Usage that is all zero is skipped.
///
/// # Arguments
///
/// * `ctx` - The application context whose conversation total is updated and marked unsaved.
/// * `usage` - The usage of one priced call.
///
/// # Errors
///
/// * Returns a [`CLIError`] if the event receiver is closed.
async fn record_usage(ctx: &mut Context, usage: UsageMetadata) -> Result<(), CLIError> {
    if usage == UsageMetadata::default() {
        return Ok(());
    }

    ctx.state.usage += usage;
    ctx.state.dirty.store(true, atomic::Ordering::Relaxed);
    ctx.emit(EngineEvent::TokenUsage { usage }).await?;

    Ok(())
}

/// Answer a user query using retrieval and generation over the user's Zotero library.
///
/// # Arguments
///
/// * `query` - The user query.
/// * `ctx` - The application context, including conversation state, providers, and the event sender.
///
/// # Returns
///
/// `Ok(())` if the query and response-metadata event publication completed without error.
///
/// # Errors
///
/// * Returns a [`CLIError`] if configuration is invalid, document import fails, provider calls fail
///   before final response handling, the event receiver is closed, or conversation state mutexes
///   are poisoned (`CLIError::LockPoisoningError`).
#[allow(clippy::too_many_lines)]
pub(crate) async fn handle_query_cmd(query: String, ctx: &mut Context) -> Result<(), CLIError> {
    ctx.emit(EngineEvent::Text {
        message: "\n".into(),
    })
    .await?;
    log::debug!(
        "Starting query: input_bytes={}, tool_iteration_limit={}",
        query.len(),
        ctx.config.tool_iteration_limit
    );

    for mention in get_document_mentions(&query) {
        let path = match import_document(ctx, Path::new(&mention)) {
            Ok(p) => p,
            Err(e) => {
                ctx.emit(EngineEvent::Error {
                    message: format!("Failed to import {mention}: {e}\n"),
                })
                .await?;
                continue;
            }
        };
        ctx.emit(EngineEvent::StatusUpdate {
            message: format!("Imported document: {path}\n"),
        })
        .await?;
    }

    let llm_client = ctx
        .config
        .get_generation_config()
        .map(|c| provider_registry().create_llm(&c))
        .transpose()?
        .ok_or(CLIError::ConfigError(
            "Failed to get LLM generation config in `run_query`".into(),
        ))?;

    // Validated here, before the title task is spawned and its tokens are spent, and passed to
    // `build_query_tools`.
    let embedding_config = ctx
        .config
        .get_embedding_config()
        .ok_or(CLIError::ConfigError(
            "Embedding config is required before queries can be run.".into(),
        ))?;

    // Set up channels to communicate cost
    let (cost_tx, mut cost_rx) = mpsc::unbounded_channel::<UsageMetadata>();

    // Spawn a background title generation task from the query alone, in parallel with summarization.
    // Only generate a title if we don't already have one (i.e., first query in the conversation).
    let title_slot = Arc::clone(&ctx.state.title);
    if title_slot.lock()?.is_none()
        && let Some(small_config) = ctx.config.get_small_model_config()
        && let Ok(small_client) = get_client_with_config(&small_config)
    {
        let title_cost_tx = cost_tx.clone();
        let title_model_name = small_config.model_name().to_string();
        let query = query.clone();
        tokio::spawn(async move {
            if let Some((title, usage)) =
                generate_title(query, small_client, title_model_name).await
            {
                let _ = title_cost_tx.send(usage);
                if !title.is_empty()
                    && let Ok(mut slot) = title_slot.lock()
                {
                    *slot = Some(title);
                }
            }
        });
    }

    // Text, reasoning and tool events share one queue to preserve the provider's content order.
    let (response_tx, mut response_rx) = mpsc::unbounded_channel::<EngineEvent>();
    let (status_tx, mut status_rx) = mpsc::unbounded_channel::<EngineEvent>();
    let on_event: Arc<CallbackFn<AgentEvent>> = Arc::new(move |event: &AgentEvent| {
        let _ = response_tx.send(event.clone().into());
    });

    let final_draft_start = Instant::now();
    let chat_history = Arc::clone(&ctx.state.chat_history);
    let result = {
        let tools = build_query_tools(
            llm_client.clone(),
            embedding_config,
            ctx,
            status_tx,
            cost_tx.clone(),
        )?;

        let request = {
            let history = chat_history.lock()?;
            ChatRequest {
                chat_history: history.clone(),
                max_tokens: None,
                message: query.clone(),
                system_prompt: Some(get_summarize_system_prompt()),
                reasoning: llm_client.get_reasoning_config(),
                tools: Some(&tools),
                on_event: Some(on_event),
                tool_iteration_limit: Some(ctx.config.tool_iteration_limit),
            }
        };
        log::debug!(
            "Query ready: history_items={}, tools={}",
            request.chat_history.len(),
            tools.len()
        );

        let mut send_message = pin!(llm_client.send_message(&request));
        loop {
            tokio::select! {
                Some(event) = response_rx.recv() => ctx.emit(event).await?,
                Some(event) = status_rx.recv() => ctx.emit(event).await?,
                Some(usage) = cost_rx.recv() => record_usage(ctx, usage).await?,
                result = &mut send_message => break result,
            }
        }
    };
    // Once the above block ends, the remaining sender left is the title generation task's.
    drop(cost_tx);

    // Producers can race the response's completion; drain the leftovers.
    while let Ok(event) = response_rx.try_recv() {
        ctx.emit(event).await?;
    }
    while let Ok(event) = status_rx.try_recv() {
        ctx.emit(event).await?;
    }
    while let Some(usage) = cost_rx.recv().await {
        record_usage(ctx, usage).await?;
    }

    let final_draft_duration = final_draft_start.elapsed();

    match result {
        Ok(response) => {
            log::debug!(
                "Query completed in {final_draft_duration:.2?}: usage={:?}",
                response.total_usage()
            );
            ctx.emit(EngineEvent::StyledText {
                spans: vec![StyledSpan {
                    text: format!("Final draft completed in {final_draft_duration:.2?}\n"),
                    style: TextStyle::Secondary,
                }],
            })
            .await?;

            let response_usage = UsageMetadata::from_rag_usage(
                &response.usage,
                ctx.config.model_provider,
                &ctx.config.get_generation_model_name().unwrap_or_default(),
            )
            .await;
            record_usage(ctx, response_usage).await?;

            // Update state - re-acquire lock
            let mut history = chat_history.lock()?;
            history.push(ChatHistoryItem {
                role: MessageRole::User,
                content: vec![ChatHistoryContent::Text(query)],
                native: None,
            });

            history.extend(response.history_additions);
            ctx.state.dirty.store(true, atomic::Ordering::Relaxed);
        }
        Err(e) => {
            log::debug!(
                "Query failed in {final_draft_duration:.2?}: {}",
                zqa_rag::logging::preview(&e)
            );
            ctx.emit_multiple([
                EngineEvent::StyledText {
                    spans: vec![StyledSpan {
                        text: format!("Final draft failed in {final_draft_duration:.2?}\n"),
                        style: TextStyle::Secondary,
                    }],
                },
                EngineEvent::Error {
                    message: format!(
                        "Failed to call the LLM endpoint for the final response: {e}\n"
                    ),
                },
            ])
            .await?;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, atomic};

    use zqa_macros::{test_eq, test_ok};
    use zqa_macros_proc::retry;
    use zqa_rag::events::AgentEvent;

    use super::{handle_query_cmd, handle_search_cmd, record_usage};
    use crate::cli::errors::CLIError;
    use crate::common::test_support::{TestPaths, capture_events, create_test_context};
    use crate::io::EngineEvent;
    use crate::state::UsageMetadata;

    /// Reasoning and answers retain distinct event types and trailing newlines.
    #[test]
    fn agent_events_keep_reasoning_separate_from_answers() {
        let reasoning = EngineEvent::from(AgentEvent::Reasoning(
            "Compare the sources.\nThey agree.".into(),
        ));
        let answer = EngineEvent::from(AgentEvent::Text("The answer.".into()));

        let EngineEvent::Reasoning { message } = reasoning else {
            panic!("Expected a reasoning event");
        };

        test_eq!(message, "Compare the sources.\nThey agree.\n");

        let EngineEvent::Text { message } = answer else {
            panic!("Expected a text event");
        };

        test_eq!(message, "The answer.\n");
    }

    /// A text-only response produces an answer event, not a reasoning event.
    #[test]
    fn text_response_leaves_reasoning_output_empty() {
        let event = EngineEvent::from(AgentEvent::Text("The answer.".into()));

        let EngineEvent::Text { message } = event else {
            panic!("Expected a text event");
        };

        test_eq!(message, "The answer.\n");
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_search_only() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut setup_ctx = paths.context(vec![]);
        let result = paths.process(None, &mut setup_ctx).await;
        test_ok!(result);

        let mut ctx = paths.context(vec![]); // search doesn't use LLMs
        let (result, events) = capture_events(&mut ctx, async |ctx| {
            handle_search_cmd(
                "How should I oversample in defect prediction?".to_string(),
                ctx,
            )
            .await
        })
        .await;
        test_ok!(result);
        assert!(result.is_ok());

        let output_len: usize = events
            .iter()
            .map(|event| match event {
                EngineEvent::Text { message } => message.len(),
                _ => 0,
            })
            .sum();
        assert!(output_len > 20);

        // This paper has two PDFs in the toy library, but is listed once.
        let lines: Vec<&str> = events
            .iter()
            .filter_map(|event| match event {
                EngineEvent::Text { message }
                    if message.starts_with("Learning Rate Curriculum") =>
                {
                    Some(message.as_str())
                }
                _ => None,
            })
            .collect();
        test_eq!(lines, vec!["Learning Rate Curriculum\n"]);
    }

    #[retry(3)]
    #[tokio::test(flavor = "multi_thread")]
    async fn test_run_query() {
        dotenv::dotenv().ok();

        let paths = TestPaths::new();
        let mut setup_ctx = paths.context(vec![]);
        let _ = paths.process(None, &mut setup_ctx).await;

        // TODO: At some point, we'll want to add support for tool calls on these. Right now, the
        // underlying `TestClient` doesn't call `process_tool_calls
        let mut ctx = paths.context(vec!["You have papers X, Y, and Z.".into()]);
        let (result, events) = capture_events(&mut ctx, async |ctx| {
            handle_query_cmd(
                "What papers do I have about learning rate scheduling?".to_string(),
                ctx,
            )
            .await
        })
        .await;

        test_ok!(result);
        assert!(result.is_ok());

        // The mock client reports no usage, and usage that is all zero isn't sent.
        test_eq!(
            events
                .iter()
                .filter(|event| matches!(event, EngineEvent::TokenUsage { .. }))
                .count(),
            0
        );
    }

    #[tokio::test]
    async fn record_usage_updates_the_conversation_as_usage_arrives() {
        let usage = UsageMetadata {
            input_tokens: 10,
            output_tokens: 2,
            estimated_cost: 30,
            ..UsageMetadata::default()
        };
        let mut ctx = create_test_context(vec![]);

        let (result, events) = capture_events(&mut ctx, async |ctx| {
            record_usage(ctx, UsageMetadata::default()).await?;
            record_usage(ctx, usage).await
        })
        .await;

        test_ok!(result);
        test_eq!(ctx.state.usage, usage);
        assert!(ctx.state.dirty.load(atomic::Ordering::Relaxed));

        // Zero usage is skipped, so only the real call is reported.
        let deltas: Vec<_> = events
            .iter()
            .filter_map(|event| match event {
                EngineEvent::TokenUsage { usage } => Some(*usage),
                _ => None,
            })
            .collect();
        test_eq!(deltas, [usage]);
    }

    #[tokio::test]
    async fn handle_query_cmd_returns_error_on_poisoned_chat_history() {
        let mut ctx = create_test_context(vec![]);
        *ctx.state.title.lock().unwrap() = Some("Existing title".into());

        let history = Arc::clone(&ctx.state.chat_history);
        let _ = std::thread::spawn(move || {
            let _guard = history.lock().unwrap();
            panic!("poison chat history lock");
        })
        .join();

        let result = handle_query_cmd("test query".into(), &mut ctx).await;
        assert!(matches!(result, Err(CLIError::LockPoisoningError(_))));
    }
}
