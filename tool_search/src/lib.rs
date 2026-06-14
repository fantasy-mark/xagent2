//! `tool_search` — cross-encoder 语义检索 MCP 工具，基于 `BAAI/bge-reranker-base`。
//!
//! 典型用法：
//! ```no_run
//! use tool_search::{RerankModel, Reranker, ToolIndex};
//!
//! # async fn run() -> anyhow::Result<()> {
//! let idx = ToolIndex::load("mcp_tools.json", RerankModel::BgeRerankerBase).await?;
//! let reranker = Reranker::new(RerankModel::BgeRerankerBase)?;
//! let top = idx.search("show me sales trend over time", 5, &reranker).await?;
//! for m in top {
//!     println!("{:.3}  {}::{}", m.score, m.server, m.name);
//! }
//! # Ok(()) }
//! ```

pub mod bi_encoder;
pub mod error;
pub mod index;
pub mod loader;
pub mod rerank;

pub use bi_encoder::{BiEncoder, BiEncoderModel, BiEncoderScorer};
pub use error::ToolSearchError;
pub use index::{Match, SearchTimings, ToolIndex};
pub use loader::ToolMeta;
pub use rerank::{QueryScorer, RerankModel, Reranker};