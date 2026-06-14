use std::time::Instant;
use tool_search::{RerankModel, Reranker};

fn main() -> anyhow::Result<()> {
    eprintln!("[smoke] creating reranker...");
    let t = Instant::now();
    let reranker = Reranker::new(RerankModel::BgeRerankerBase)?;
    eprintln!("[smoke] reranker ready in {:?}", t.elapsed());

    let docs = ["a chart that shows trends over time", "list pending check-in items", "the weather in Paris"];
    let t = Instant::now();
    let scores = reranker.score_pairs("trend over time", &docs)?;
    eprintln!("[smoke] score_pairs took {:?}", t.elapsed());
    for (d, s) in docs.iter().zip(scores.iter()) {
        eprintln!("  score={:>8.3}  doc={}", s, d);
    }
    Ok(())
}