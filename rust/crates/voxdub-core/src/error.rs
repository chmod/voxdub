use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum VoxdubError {
    #[error("rights attestation required before running dubbing job")]
    RightsNotAttested,

    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("SQLite database error: {0}")]
    Database(#[from] sqlx::Error),

    #[error("media engine error: {0}")]
    Media(String),

    #[error("sidecar error ({step} / {code}): {message}")]
    Sidecar {
        code: String,
        step: String,
        message: String,
        retriable: bool,
    },

    #[error("invalid state or input: {0}")]
    InvalidInput(String),
}

pub type Result<T> = std::result::Result<T, VoxdubError>;
