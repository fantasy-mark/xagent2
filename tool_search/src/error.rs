use thiserror::Error;

/// 库层统一错误类型。所有变体都实现 `std::error::Error + Send + Sync`，
/// 便于跨线程传播与 `anyhow` 包装。
#[derive(Debug, Error)]
pub enum ToolSearchError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("embedding failed: {0}")]
    Embedding(String),

    #[error("model setup failed: {0}")]
    Model(String),

    #[error("tool entry has empty or missing description (server={server}, name={name})")]
    EmptyDescription { server: String, name: String },
}

impl From<std::io::Error> for ToolSearchError {
    fn from(e: std::io::Error) -> Self {
        ToolSearchError::Io {
            path: String::new(),
            source: e,
        }
    }
}