//! Bi-encoder 嵌入层（第一阶段召回）。
//!
//! 默认模型 `BAAI/bge-small-en-v1.5`（384 维、33 MB、CPU ~5 ms / 文本）。
//! 跨编码器前用 54 条 tool description 离线嵌入；查询时只嵌入 query 一次，
//! 做点积取 top-N，再交给 cross-encoder 重排 top-N 即可。
//!
//! 加载策略：与 [`crate::rerank::Reranker`] 相同——优先本地 `./models/...`，
//! 缺失则回退 hf-hub。

use std::path::{Path, PathBuf};

use fastembed::{
    EmbeddingModel as FEm, InitOptions, InitOptionsUserDefined, TextEmbedding, TokenizerFiles,
    UserDefinedEmbeddingModel,
};

use crate::error::ToolSearchError;

/// Bi-encoder 嵌入模型枚举。当前只支持一个变体；预留扩展空间。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiEncoderModel {
    /// `BAAI/bge-small-en-v1.5`（384 维，英文优；中文可用；~33 MB）。
    BgeSmallEn,
}

impl BiEncoderModel {
    pub(crate) fn repo_slug(self) -> &'static str {
        match self {
            BiEncoderModel::BgeSmallEn => "Xenova/bge-small-en-v1.5",
        }
    }
    pub(crate) fn to_fastembed(self) -> FEm {
        match self {
            BiEncoderModel::BgeSmallEn => FEm::BGESmallENV15,
        }
    }
    pub(crate) fn onnx_relative(self) -> &'static str {
        "onnx/model.onnx"
    }
}

/// 轻量 bi-encoder 嵌入器，用于第一阶段召回。
pub struct BiEncoder {
    inner: TextEmbedding,
}

impl BiEncoder {
    /// 构造嵌入器。
    pub fn new(model: BiEncoderModel) -> Result<Self, ToolSearchError> {
        let cache = cache_dir();
        if let Some(inner) = Self::try_load_local(model, &cache)? {
            return Ok(Self { inner });
        }
        let opts = InitOptions::new(model.to_fastembed())
            .with_cache_dir(cache.clone())
            .with_show_download_progress(false);
        let inner = TextEmbedding::try_new(opts).map_err(|e| {
            ToolSearchError::Model(format!(
                "{:?} (no local files under {} and hf-hub failed: {})",
                model,
                cache.join(model.repo_slug()).display(),
                e
            ))
        })?;
        Ok(Self { inner })
    }

    fn try_load_local(model: BiEncoderModel, cache: &Path) -> Result<Option<TextEmbedding>, ToolSearchError> {
        let dir = cache.join(model.repo_slug());
        let onnx_path = dir.join(model.onnx_relative());
        let tokenizer_path = dir.join("tokenizer.json");
        let config_path = dir.join("config.json");
        let special_tokens_path = dir.join("special_tokens_map.json");
        let tokenizer_config_path = dir.join("tokenizer_config.json");

        let all_exist = [
            onnx_path.exists(), tokenizer_path.exists(), config_path.exists(),
            special_tokens_path.exists(), tokenizer_config_path.exists(),
        ].iter().all(|x| *x);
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
        let onnx = read(&onnx_path)?;
        let udm = UserDefinedEmbeddingModel::new(onnx, tf);
        let opts = InitOptionsUserDefined::default();
        let inner = TextEmbedding::try_new_from_user_defined(udm, opts)
            .map_err(|e| ToolSearchError::Model(format!("local bi-encoder load {:?}: {}", model, e)))?;
        Ok(Some(inner))
    }

    /// 嵌入一组 passages（用于离线工具索引）。
    pub fn embed_passages<S: AsRef<str>>(
        &self, texts: &[S],
    ) -> Result<Vec<Vec<f32>>, ToolSearchError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let owned: Vec<String> = texts.iter().map(|s| s.as_ref().to_owned()).collect();
        let vecs = self.inner.embed(owned, None)
            .map_err(|e| ToolSearchError::Embedding(e.to_string()))?;
        Ok(vecs)
    }

    /// 嵌入单个 query。
    pub fn embed_query(&self, text: &str) -> Result<Vec<f32>, ToolSearchError> {
        let mut v = self.embed_passages(&[text])?;
        Ok(v.pop().unwrap_or_default())
    }
}

/// 可插拔的双编码器抽象——`ToolIndex::search` 接受任何实现者，便于测试注入 fake。
pub trait BiEncoderScorer {
    /// 嵌入一段查询文本，返回与文档同维度的向量。
    fn embed_query_vec(&self, text: &str) -> Result<Vec<f32>, ToolSearchError>;
    /// 嵌入一批 passages（用于离线工具索引）。默认实现是逐条调用 `embed_query_vec`。
    fn embed_passages_for_prefilter(
        &self,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, ToolSearchError> {
        let mut out = Vec::with_capacity(texts.len());
        for t in texts {
            out.push(self.embed_query_vec(t)?);
        }
        Ok(out)
    }
}

impl BiEncoderScorer for BiEncoder {
    fn embed_query_vec(&self, text: &str) -> Result<Vec<f32>, ToolSearchError> {
        BiEncoder::embed_query(self, text)
    }
    fn embed_passages_for_prefilter(
        &self,
        texts: &[String],
    ) -> Result<Vec<Vec<f32>>, ToolSearchError> {
        // 用真正的 batched 接口，比 trait 默认的逐条循环更高效
        BiEncoder::embed_passages(self, texts)
    }
}

fn cache_dir() -> PathBuf {
    if let Ok(p) = std::env::var("FASTEMBED_CACHE_DIR") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::current_dir() {
        let m = p.join("models");
        if m.exists() || std::fs::create_dir_all(&m).is_ok() {
            return m;
        }
    }
    PathBuf::from(".cache/fastembed")
}