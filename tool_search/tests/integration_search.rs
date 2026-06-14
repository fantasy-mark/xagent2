//! 端到端集成测试：加载真实 `mcp_tools.json`，跑 3 个 query，断言 top-3。
//!
//! 默认 `#[ignore]`——首次运行会下载约 1.1–2.3 GB 模型。
//! 本地运行：`cargo test --test integration_search -- --ignored`

use std::path::PathBuf;

use tool_search::{RerankModel, Reranker, ToolIndex};

fn tools_path() -> PathBuf {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.pop();
    p.push("mcp_tools.json");
    p
}

async fn search_with(model: RerankModel, query: &str, k: usize) -> Vec<tool_search::Match> {
    let idx = ToolIndex::load(tools_path(), model).await.expect("load index");
    let reranker = Reranker::new(model).expect("reranker");
    idx.search(query, k, &reranker).await.expect("search")
}

// ===== BAAI/bge-reranker-base =====

#[tokio::test]
#[ignore = "requires bge-reranker-base (~1.1GB); run with --ignored"]
async fn base_top3_for_english_query() {
    let r = search_with(RerankModel::BgeRerankerBase, "show me sales trend over time", 3).await;
    assert_eq!(r.len(), 3);
    assert!(r.iter().any(|m| m.server == "sdt"), "got: {:#?}", r);
}

#[tokio::test]
#[ignore = "requires bge-reranker-base (~1.1GB); run with --ignored"]
async fn base_top3_for_chinese_query() {
    let r = search_with(RerankModel::BgeRerankerBase, "查询相似的失效分析案例", 3).await;
    assert_eq!(r.len(), 3);
}

#[tokio::test]
#[ignore = "requires bge-reranker-base (~1.1GB); run with --ignored"]
async fn base_top3_for_pending_checkin() {
    let r = search_with(RerankModel::BgeRerankerBase, "list pending pre-checkin items", 3).await;
    assert_eq!(r.len(), 3);
    assert!(r.iter().any(|m| m.name.contains("pending_checkin")), "got: {:#?}", r);
}

// ===== rozgo/bge-reranker-v2-m3 =====

#[tokio::test]
#[ignore = "requires bge-reranker-v2-m3 (~2.3GB); run with --ignored"]
async fn v2m3_top3_for_english_query() {
    let r = search_with(RerankModel::BgeRerankerV2M3, "show me sales trend over time", 3).await;
    assert_eq!(r.len(), 3);
    assert!(r.iter().any(|m| m.server == "sdt"), "got: {:#?}", r);
}

#[tokio::test]
#[ignore = "requires bge-reranker-v2-m3 (~2.3GB); run with --ignored"]
async fn v2m3_top3_for_chinese_query() {
    let r = search_with(RerankModel::BgeRerankerV2M3, "查询相似的失效分析案例", 3).await;
    assert_eq!(r.len(), 3);
    // v2-m3 的多语言训练使其更可能正确命中 xsal::neo4j_query_similar_fa_cases。
    assert!(r.iter().any(|m| m.name == "neo4j_query_similar_fa_cases"), "got: {:#?}", r);
}

#[tokio::test]
#[ignore = "requires bge-reranker-v2-m3 (~2.3GB); run with --ignored"]
async fn v2m3_top3_for_pending_checkin() {
    let r = search_with(RerankModel::BgeRerankerV2M3, "list pending pre-checkin items", 3).await;
    assert_eq!(r.len(), 3);
    assert!(r.iter().any(|m| m.name.contains("pending_checkin")), "got: {:#?}", r);
}