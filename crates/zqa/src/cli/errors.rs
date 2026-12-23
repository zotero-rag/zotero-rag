use std::io;
use std::sync::PoisonError;

use thiserror::Error;
use tokio::sync::mpsc::error::SendError;
use tokio::sync::oneshot;
use zqa_rag::llm::errors::LLMError;
use zqa_rag::vector::backends::lance::LanceError;

use crate::config::ConfigError;
use crate::io::EngineEvent;
use crate::state::StateError;
use crate::utils;

#[derive(Debug, Error)]
pub enum CLIError {
    #[error("Error parsing library: {0}")]
    ArrowError(String),
    #[error("Channel send error: {0}")]
    ChannelSendError(#[from] Box<SendError<EngineEvent>>),
    #[error("Channel receive error: {0}")]
    ChannelRecvError(String),
    #[error("Command error: {0}")]
    CommandError(String),
    #[error("Configuration error: {0}")]
    ConfigError(String),
    #[error("IO Error: {0}")]
    IOError(#[from] io::Error),
    #[error("LanceDB error: {0}")]
    LanceError(String),
    #[error("Error communicating with the LLM: {0}")]
    LLMError(String),
    #[error("Mutex poisoning error: {0}")]
    LockPoisoningError(String),
    #[error("Could not update the index for this version of zqa: {0}")]
    MigrationError(String),
    #[error("Error from readline: {0}")]
    ReadlineError(String),
    #[error("Serialization error: {0}")]
    SerializationError(#[from] serde_json::Error),
    #[error("Error accessing state directory: {0}")]
    StateDirError(#[from] StateError),
}

impl From<oneshot::error::RecvError> for CLIError {
    fn from(value: oneshot::error::RecvError) -> Self {
        Self::ChannelRecvError(value.to_string())
    }
}

impl From<SendError<EngineEvent>> for CLIError {
    fn from(error: SendError<EngineEvent>) -> Self {
        Self::ChannelSendError(Box::new(error))
    }
}

impl From<oneshot::error::TryRecvError> for CLIError {
    fn from(value: oneshot::error::TryRecvError) -> Self {
        Self::ChannelRecvError(value.to_string())
    }
}

impl From<ConfigError> for CLIError {
    fn from(value: ConfigError) -> Self {
        Self::ConfigError(value.to_string())
    }
}

impl<T> From<PoisonError<T>> for CLIError {
    fn from(value: PoisonError<T>) -> Self {
        Self::LockPoisoningError(value.to_string())
    }
}

impl From<LanceError> for CLIError {
    fn from(value: LanceError) -> Self {
        Self::LanceError(value.to_string())
    }
}

impl From<lancedb::Error> for CLIError {
    fn from(value: lancedb::Error) -> Self {
        Self::LanceError(value.to_string())
    }
}

impl From<utils::arrow::ArrowError> for CLIError {
    fn from(value: utils::arrow::ArrowError) -> Self {
        Self::ArrowError(value.to_string())
    }
}

impl From<arrow_schema::ArrowError> for CLIError {
    fn from(value: arrow_schema::ArrowError) -> Self {
        Self::ArrowError(value.to_string())
    }
}

impl From<&arrow_schema::ArrowError> for CLIError {
    fn from(value: &arrow_schema::ArrowError) -> Self {
        Self::ArrowError(value.to_string())
    }
}

impl From<LLMError> for CLIError {
    fn from(value: LLMError) -> Self {
        Self::LLMError(value.to_string())
    }
}
