//! 检索后端：基于 `fastembed-rs` 4.x 的 cross-encoder 重排。
//!
//! 支持的模型：
//! - `BAAI/bge-reranker-base`  — 英文 + 中文，512 token，~1.06 GB fp32。
//! - `rozgo/bge-reranker-v2-m3` — 多语言（含中英日韩等），512 token；权重是分片 ONNX，
//!   主文件 `model.onnx` + 外部数据 `model.onnx.data`。
//!
//! 与 bi-encoder embedding 不同，reranker 对每个 `(query, document)` 对做一次前向推理，
//! 输出一个相关性 logit（无界，越大越相关）。54 条工具规模下延迟约 0.3–0.6 s（CPU）。
//!
//! 加载策略：
//! 1. 优先 `./models/<repo_slug>/...` 下的本地文件（用 `try_new_from_user_defined`，无需网络）。
//!    - 简单模型（仅 `model.onnx`）→ `OnnxSource::Memory`，从字节加载。
//!    - 多文件模型（含 `.onnx.data`）→ `OnnxSource::File`，fastembed 从磁盘读，能正确解析外部数据。
//! 2. 缺失则回退到 fastembed 默认的 hf-hub 拉取（需要 huggingface.co 或 HF_ENDPOINT 可达）。
//!
//! 模型权重统一 gitignore。

use std::path::{Path, PathBuf};

use fastembed::{
    OnnxSource, RerankInitOptions, RerankInitOptionsUserDefined, RerankerModel as FRm,
    TextRerank, TokenizerFiles, UserDefinedRerankingModel,
};

use crate::error::ToolSearchError;

/// 允许用户在库 API 层面切换 reranker 模型，而无需直接依赖 `fastembed`。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RerankModel {
    /// `BAAI/bge-reranker-base` fp32（英文 + 中文；512 token；~1.06 GB）。
    BgeRerankerBase,
    /// `BAAI/bge-reranker-base` 动态 int8 量化版（同架构；~280 MB；精度损失 < 1%）。
    /// 通过 `optimum-cli onnxruntime quantize --avx2` 从 fp32 版本量化得到。
    /// 远端无官方 int8 仓库——必须本地放置（`./models/BAAI/bge-reranker-base-int8/...`）。
    BgeRerankerBaseInt8,
    /// `rozgo/bge-reranker-v2-m3`（多语言；512 token；~2.3 GB；权重带 `.onnx.data`）。
    BgeRerankerV2M3,
}

impl RerankModel {
    /// 远端 / 本地缓存目录所用的 repo slug。
    pub fn repo_slug(self) -> &'static str {
        match self {
            RerankModel::BgeRerankerBase => "BAAI/bge-reranker-base",
            RerankModel::BgeRerankerBaseInt8 => "BAAI/bge-reranker-base-int8",
            RerankModel::BgeRerankerV2M3 => "rozgo/bge-reranker-v2-m3",
        }
    }

    /// 映射到 fastembed 4 的 `RerankerModel` 枚举（hf-hub 下载用）。
    /// `BgeRerankerBaseInt8` 没有官方仓库，调用方应确保本地有文件。
    pub(crate) fn to_fastembed(self) -> FRm {
        match self {
            RerankModel::BgeRerankerBase => FRm::BGERerankerBase,
            RerankModel::BgeRerankerBaseInt8 => FRm::BGERerankerBase,
            RerankModel::BgeRerankerV2M3 => FRm::BGERerankerV2M3,
        }
    }

    /// 单个 ONNX 主文件相对仓库根的路径。带 `extra_files` 时表示还有外部数据需要共存目录。
    fn onnx_main(self) -> &'static str {
        match self {
            RerankModel::BgeRerankerBase | RerankModel::BgeRerankerBaseInt8 => "onnx/model.onnx",
            RerankModel::BgeRerankerV2M3 => "model.onnx",
        }
    }

    /// 模型除 `onnx_main` 之外的额外 ONNX 文件（外部数据等）。
    /// 这些文件必须与主 ONNX 在同一目录，fastembed 才能在 `OnnxSource::File` 模式下解析。
    fn extra_files(self) -> &'static [&'static str] {
        match self {
            RerankModel::BgeRerankerBase | RerankModel::BgeRerankerBaseInt8 => &[],
            RerankModel::BgeRerankerV2M3 => &["model.onnx.data"],
        }
    }

    /// 模型是否需要多个 ONNX 文件（决定走 `OnnxSource::File` 还是 `Memory`）。
    fn needs_multi_file(self) -> bool {
        !self.extra_files().is_empty()
    }
}

/// 检索器（封装 `fastembed::TextRerank`）。
pub struct Reranker {
    inner: TextRerank,
}

impl Reranker {
    /// 构造检索器。
    ///
    /// 优先使用 `./models/<repo_slug>/...` 下的本地权重文件（无网络）；
    /// 缺失时回退到 fastembed 的 hf-hub 下载路径。
    pub fn new(model: RerankModel) -> Result<Self, ToolSearchError> {
        let cache = cache_dir();
        if let Some(inner) = Self::try_load_local(model, &cache)? {
            return Ok(Self { inner });
        }

        let opts = RerankInitOptions::new(model.to_fastembed())
            .with_cache_dir(cache.clone())
            .with_show_download_progress(false);
        let inner = TextRerank::try_new(opts).map_err(|e| {
            ToolSearchError::Model(format!(
                "{:?} (no local files under {} and hf-hub failed: {})",
                model,
                cache.join(model.repo_slug()).display(),
                e
            ))
        })?;
        Ok(Self { inner })
    }

    /// 尝试从本地 cache 加载模型权重。
    /// 返回 `Ok(Some(_))` 当成功，`Ok(None)` 当文件不全，`Err(_)` 当文件存在但损坏。
    fn try_load_local(
        model: RerankModel,
        cache: &Path,
    ) -> Result<Option<TextRerank>, ToolSearchError> {
        let dir = cache.join(model.repo_slug());
        let onnx_path = dir.join(model.onnx_main());
        let tokenizer_path = dir.join("tokenizer.json");
        let config_path = dir.join("config.json");
        let special_tokens_path = dir.join("special_tokens_map.json");
        let tokenizer_config_path = dir.join("tokenizer_config.json");

        let mut all_exist = [
            onnx_path.exists(),
            tokenizer_path.exists(),
            config_path.exists(),
            special_tokens_path.exists(),
            tokenizer_config_path.exists(),
        ]
        .iter()
        .all(|x| *x);
        if all_exist {
            for extra in model.extra_files() {
                if !dir.join(extra).exists() {
                    all_exist = false;
                    break;
                }
            }
        }
        if !all_exist {
            return Ok(None);
        }

        let read = |p: &Path| -> Result<Vec<u8>, ToolSearchError> {
            std::fs::read(p).map_err(|e| ToolSearchError::Io {
                path: p.display().to_string(),
                source: e,
            })
        };
        let tf = TokenizerFiles {
            tokenizer_file: read(&tokenizer_path)?,
            config_file: read(&config_path)?,
            special_tokens_map_file: read(&special_tokens_path)?,
            tokenizer_config_file: read(&tokenizer_config_path)?,
        };

        // 多文件模型必须用 `OnnxSource::File`：fastembed 会按 ONNX 协议从主文件同目录
        // 读取 `.onnx.data` 等外部数据；`Memory` 模式无法做到。
        let onnx_source = if model.needs_multi_file() {
            OnnxSource::File(onnx_path)
        } else {
            OnnxSource::Memory(read(&onnx_path)?)
        };

        let udm = UserDefinedRerankingModel::new(onnx_source, tf);
        let opts = RerankInitOptionsUserDefined::default();
        let inner = TextRerank::try_new_from_user_defined(udm, opts)
            .map_err(|e| ToolSearchError::Model(format!("local reranker load {:?}: {}", model, e)))?;
        Ok(Some(inner))
    }

    /// 对一组文档按相关性打分。
    ///
    /// 返回 `Vec<f32>` 与 `docs` 一一对应：值越大越相关。**Score 是原始 logit**（无界），
    /// 调用方如需 0..1 概率可用 `1.0 / (1.0 + (-score).exp())`。
    pub fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>, ToolSearchError> {
        if docs.is_empty() {
            return Ok(Vec::new());
        }
        let results = self
            .inner
            .rerank(query, docs.to_vec(), false, Some(64))
            .map_err(|e| ToolSearchError::Embedding(e.to_string()))?;
        // fastembed.rerank() 返回按 score 降序的 Vec<RerankResult>；用 index 还原成原序。
        let mut scores = vec![f32::NAN; docs.len()];
        for r in results {
            if r.index < scores.len() {
                scores[r.index] = r.score;
            }
        }
        Ok(scores)
    }
}

/// 可插拔的 query 评分抽象。`ToolIndex::search` 接受任何实现者，
/// 这样测试可以注入 fake scorer 而无需加载真实模型。
pub trait QueryScorer {
    fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>, ToolSearchError>;
}

impl QueryScorer for Reranker {
    fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>, ToolSearchError> {
        Reranker::score_pairs(self, query, docs)
    }
}

fn default_models_dir() -> PathBuf {
    if let Ok(p) = std::env::current_dir() {
        let m = p.join("models");
        if m.exists() || std::fs::create_dir_all(&m).is_ok() {
            return m;
        }
    }
    PathBuf::from(".cache/fastembed")
}

fn cache_dir() -> PathBuf {
    // 1. 若调用者已通过 FASTEMBED_CACHE_DIR 显式设置，优先使用。
    if let Ok(p) = std::env::var("FASTEMBED_CACHE_DIR") {
        return PathBuf::from(p);
    }
    // 2. 否则使用 CWD 下的 ./models（gitignored）。
    default_models_dir()
}