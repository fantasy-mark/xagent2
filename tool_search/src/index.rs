//! 内存工具索引 + 双阶段（bi-encoder 召回 + cross-encoder 重排）top-k 检索。

use std::path::Path;

use crate::bi_encoder::BiEncoderScorer;
use crate::error::ToolSearchError;
use crate::loader::{load_tools, ToolMeta};
use crate::rerank::{QueryScorer, RerankModel};

/// 单条检索命中。
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Match {
    pub server: String,
    pub name: String,
    pub description: String,
    /// 跨编码器 logit：值越大越相关（**无界**，并非 [-1, 1] 余弦相似度）。
    pub score: f32,
}

/// 单次 `search_timed` 调用各阶段耗时（毫秒）。`total` 不严格等于各阶段之和
/// （包含少量如 `Vec` 分配等未单独计时的开销）。
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct SearchTimings {
    /// bi-encoder 嵌入 query（仅当 pre-filter 启用时非零）
    pub embed_query_ms: f64,
    /// bi-encoder 余弦召回 top_n（仅当 pre-filter 启用时非零）
    pub pre_filter_ms: f64,
    /// `scorer.score_pairs`（cross-encoder 前向推理）
    pub score_ms: f64,
    /// 排序 + 截断 top-k + 构造 `Match` 的 CPU 时间
    pub sort_ms: f64,
    /// `search_timed` 内部总耗时
    pub total_ms: f64,
    /// 参与打分的文档数（pre-filter 后；纯 cross-encoder 模式 = `ToolIndex::len()`）
    pub docs_scored: usize,
    /// 最终返回的结果条数
    pub results_returned: usize,
    /// bi-encoder 召回的候选数（仅当 pre-filter 启用时 = `top_n`）
    pub pre_filter_top_n: Option<usize>,
}

impl SearchTimings {
    pub fn summary_lines(&self) -> Vec<String> {
        let mut lines = Vec::new();
        if let Some(n) = self.pre_filter_top_n {
            lines.push(format!("pre-filter top_n:   {n}"));
            lines.push(format!("bi-encoder embed:   {:>8.2} ms  (query)", self.embed_query_ms));
            lines.push(format!("bi-encoder recall:  {:>8.2} ms", self.pre_filter_ms));
        }
        lines.push(format!("docs scored:        {}  (after pre-filter)", self.docs_scored));
        lines.push(format!("results returned:   {}", self.results_returned));
        lines.push(format!("score (forward):    {:>8.2} ms", self.score_ms));
        lines.push(format!("sort + top-k:       {:>8.2} ms", self.sort_ms));
        lines.push(format!("total:              {:>8.2} ms", self.total_ms));
        lines
    }
}

/// 进程内工具索引：仅持有元数据 + 可选的 bi-encoder 预嵌入矩阵。
pub struct ToolIndex {
    meta: Vec<ToolMeta>,
    /// 预嵌入的描述矩阵（已 L2 归一化）。`Some` 时启用两阶段召回。
    pre_filter_matrix: Option<Vec<Vec<f32>>>,
}

impl ToolIndex {
    /// 从 `mcp_tools.json` 路径加载工具列表，**不**做嵌入。
    pub async fn load<P: AsRef<Path>>(
        tools_path: P,
        _model: RerankModel,
    ) -> Result<Self, ToolSearchError> {
        let meta = load_tools(&tools_path)?;
        Ok(Self { meta, pre_filter_matrix: None })
    }

    /// 从 `mcp_tools.json` 路径加载 + 用 bi-encoder 预嵌入所有 description。
    /// 加载时会额外花约 50 ms 嵌入 54 条工具（一次性成本）。
    pub async fn load_with_pre_filter<P: AsRef<Path>, B: BiEncoderScorer>(
        tools_path: P,
        _model: RerankModel,
        bi_encoder: &B,
    ) -> Result<Self, ToolSearchError> {
        let meta = load_tools(&tools_path)?;
        let texts: Vec<&str> = meta.iter().map(|m| m.description.as_str()).collect();
        let owned: Vec<String> = texts.iter().map(|s| s.to_string()).collect();
        let matrix = bi_encoder
            .embed_passages_for_prefilter(&owned)
            .map_err(|e| match e {
                ToolSearchError::Io { .. }
                | ToolSearchError::Json(_)
                | ToolSearchError::Embedding(_)
                | ToolSearchError::Model(_)
                | ToolSearchError::EmptyDescription { .. } => e,
            })?;
        Ok(Self { meta, pre_filter_matrix: Some(matrix) })
    }

    /// 测试钩子：用给定的元数据直接构造索引（绕过 JSON 加载）。
    pub fn from_meta(meta: Vec<ToolMeta>) -> Self {
        Self { meta, pre_filter_matrix: None }
    }

    /// 测试钩子：同上，但带预嵌入矩阵。
    pub fn from_meta_with_pre_filter(meta: Vec<ToolMeta>, matrix: Vec<Vec<f32>>) -> Self {
        assert_eq!(meta.len(), matrix.len());
        Self { meta, pre_filter_matrix: Some(matrix) }
    }

    pub fn len(&self) -> usize {
        self.meta.len()
    }

    pub fn is_empty(&self) -> bool {
        self.meta.is_empty()
    }

    /// 是否有预过滤的 bi-encoder 矩阵。
    pub fn has_pre_filter(&self) -> bool {
        self.pre_filter_matrix.is_some()
    }

    /// top-k 重排检索。**不带** bi-encoder 预过滤。
    pub async fn search<S: QueryScorer + ?Sized>(
        &self,
        query: &str,
        k: usize,
        scorer: &S,
    ) -> Result<Vec<Match>, ToolSearchError> {
        Ok(self.search_timed(query, k, scorer, None::<(&dyn BiEncoderScorer, usize)>).await?.0)
    }

    /// top-k 重排检索，**带** bi-encoder 预过滤：先用 bi-encoder 召回 top_n，
    /// 再用 cross-encoder 重排 top_n 候选。`top_n` 必须 ≥ k。
    pub async fn search_with_pre_filter<S: QueryScorer + ?Sized, B: BiEncoderScorer>(
        &self,
        query: &str,
        k: usize,
        scorer: &S,
        bi_encoder: &B,
        top_n: usize,
    ) -> Result<Vec<Match>, ToolSearchError> {
        Ok(self.search_timed(query, k, scorer, Some((bi_encoder, top_n))).await?.0)
    }

    /// 完整版本：可选用 bi-encoder 预过滤。返回 `(matches, timings)`。
    pub async fn search_timed<S: QueryScorer + ?Sized>(
        &self,
        query: &str,
        k: usize,
        scorer: &S,
        pre_filter: Option<(&dyn BiEncoderScorer, usize)>,
    ) -> Result<(Vec<Match>, SearchTimings), ToolSearchError> {
        let total_start = std::time::Instant::now();
        let mut timings = SearchTimings::default();

        if query.trim().is_empty() || k == 0 || self.meta.is_empty() {
            timings.total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
            return Ok((Vec::new(), timings));
        }

        // 1) 决定参与 cross-encoder 打分的文档下标
        let (candidate_idx, embed_ms, recall_ms) = match pre_filter {
            Some((be, top_n)) if self.pre_filter_matrix.is_some() && top_n > 0 => {
                let matrix = self.pre_filter_matrix.as_ref().unwrap();
                let embed_start = std::time::Instant::now();
                let q_vec = be.embed_query_vec(query)?;
                let embed_elapsed = embed_start.elapsed().as_secs_f64() * 1000.0;

                let recall_start = std::time::Instant::now();
                let mut scored: Vec<(usize, f32)> = matrix
                    .iter()
                    .enumerate()
                    .map(|(i, v)| (i, dot(v, &q_vec)))
                    .collect();
                // 取 top_n（不要求全局排序）
                scored.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                let take = top_n.min(scored.len());
                let idx: Vec<usize> = scored.into_iter().take(take).map(|(i, _)| i).collect();
                let recall_elapsed = recall_start.elapsed().as_secs_f64() * 1000.0;

                timings.pre_filter_top_n = Some(take);
                (idx, embed_elapsed, recall_elapsed)
            }
            _ => {
                // 无预过滤：所有 meta 都参与打分
                let idx: Vec<usize> = (0..self.meta.len()).collect();
                (idx, 0.0, 0.0)
            }
        };
        timings.docs_scored = candidate_idx.len();
        timings.embed_query_ms = embed_ms;
        timings.pre_filter_ms = recall_ms;

        // 2) cross-encoder 前向推理（仅对候选）
        let score_start = std::time::Instant::now();
        let docs: Vec<&str> = candidate_idx.iter().map(|&i| self.meta[i].description.as_str()).collect();
        let scores = scorer.score_pairs(query, &docs)?;
        timings.score_ms = score_start.elapsed().as_secs_f64() * 1000.0;

        // 3) 排序 + 截断 + 构造结果
        let sort_start = std::time::Instant::now();
        let mut indexed: Vec<(usize, f32)> = scores.into_iter().enumerate().collect();
        indexed.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let take = k.min(indexed.len());
        let results: Vec<Match> = indexed
            .into_iter()
            .take(take)
            .map(|(local_i, s)| {
                let global_i = candidate_idx[local_i];
                Match {
                    server: self.meta[global_i].server.clone(),
                    name: self.meta[global_i].name.clone(),
                    description: self.meta[global_i].description.clone(),
                    score: s,
                }
            })
            .collect();
        timings.sort_ms = sort_start.elapsed().as_secs_f64() * 1000.0;
        timings.results_returned = results.len();
        timings.total_ms = total_start.elapsed().as_secs_f64() * 1000.0;

        Ok((results, timings))
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f32;
    for (x, y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::ToolMeta;

    #[test]
    fn from_meta_basic() {
        let meta = vec![
            ToolMeta { server: "s".into(), name: "a".into(), description: "alpha".into() },
            ToolMeta { server: "s".into(), name: "b".into(), description: "beta".into() },
        ];
        let idx = ToolIndex::from_meta(meta);
        assert_eq!(idx.len(), 2);
        assert!(!idx.is_empty());
        assert!(!idx.has_pre_filter());
    }

    #[test]
    fn timings_default_zero() {
        let t = SearchTimings::default();
        assert_eq!(t.score_ms, 0.0);
        assert_eq!(t.docs_scored, 0);
        assert!(t.pre_filter_top_n.is_none());
    }

    #[test]
    fn summary_lines_minimum() {
        let t = SearchTimings::default();
        let lines = t.summary_lines();
        // 至少 3 行：docs scored / results returned / score / sort / total
        assert!(lines.len() >= 5);
    }
}