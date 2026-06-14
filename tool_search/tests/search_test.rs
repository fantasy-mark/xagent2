//! 不依赖 reranker 模型，纯逻辑测试 `ToolIndex::search` + 排序。
//!
//! 用一个 `FakeScorer` 把 query 长度映射到确定性 score，模拟 reranker 输出。

use tool_search::index::ToolIndex;
use tool_search::loader::ToolMeta;
use tool_search::{QueryScorer, ToolSearchError};

fn fake_meta(n: usize) -> Vec<ToolMeta> {
    (0..n)
        .map(|i| ToolMeta {
            server: "test".into(),
            name: format!("tool_{i}"),
            description: format!("desc {i}"),
        })
        .collect()
}

/// FakeScorer：`score = 文档编号 + (query length % 7) as f32`，保证不同 query 有不同稳定排序。
struct FakeScorer;

impl QueryScorer for FakeScorer {
    fn score_pairs(&self, query: &str, docs: &[&str]) -> Result<Vec<f32>, ToolSearchError> {
        let q_off = (query.chars().count() % 7) as f32;
        // 文档没真用上；用 docs 自身长度作为扰动以模拟"不同 query 不同排序"。
        let _ = docs;
        Ok((0..docs.len()).map(|i| (i as f32) + q_off).collect())
    }
}

#[tokio::test]
async fn from_meta_basic() {
    let idx = ToolIndex::from_meta(fake_meta(3));
    assert_eq!(idx.len(), 3);
    assert!(!idx.is_empty());
}

#[tokio::test]
async fn k_zero_returns_empty() {
    let idx = ToolIndex::from_meta(fake_meta(3));
    let r = idx.search("anything", 0, &FakeScorer).await.unwrap();
    assert!(r.is_empty());
}

#[tokio::test]
async fn empty_query_returns_empty() {
    let idx = ToolIndex::from_meta(fake_meta(3));
    let r = idx.search("   ", 5, &FakeScorer).await.unwrap();
    assert!(r.is_empty());
}

#[tokio::test]
async fn k_larger_than_n_truncates() {
    let idx = ToolIndex::from_meta(fake_meta(3));
    let r = idx.search("any", 100, &FakeScorer).await.unwrap();
    assert_eq!(r.len(), 3);
}

#[tokio::test]
async fn scores_are_monotonically_non_increasing() {
    let idx = ToolIndex::from_meta(fake_meta(6));
    let r = idx.search("a", 6, &FakeScorer).await.unwrap();
    assert_eq!(r.len(), 6);
    for win in r.windows(2) {
        assert!(
            win[0].score >= win[1].score,
            "scores not non-increasing: {} then {}",
            win[0].score,
            win[1].score
        );
    }
}

#[tokio::test]
async fn empty_index_returns_empty() {
    let idx = ToolIndex::from_meta(vec![]);
    let r = idx.search("anything", 5, &FakeScorer).await.unwrap();
    assert!(r.is_empty());
}