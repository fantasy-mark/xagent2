//! CLI 入口：`tool_search search --tools ./mcp_tools.json --query "..." [--k 5] [--json] [--model NAME] [--pre-filter-top-n N]`

use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Parser, Subcommand as ClapSubcommand, ValueEnum};
use tool_search::{BiEncoder, BiEncoderModel, RerankModel, Reranker, ToolIndex};

#[derive(Parser, Debug)]
#[command(name = "tool_search", version, about = "Top-k semantic search over MCP tools (bi-encoder + cross-encoder two-stage)")]
struct Cli {
    #[command(subcommand)]
    subcommand: Command,
}

#[derive(ClapSubcommand, Debug)]
enum Command {
    /// 给定 query，从 tools JSON 中返回 top-k 工具。
    Search {
        /// 工具描述 JSON 文件路径。
        #[arg(long)]
        tools: PathBuf,
        /// 用户问题。
        #[arg(long)]
        query: String,
        /// 返回前 k 个结果（默认 5）。
        #[arg(long, default_value_t = 5)]
        k: usize,
        /// 输出 JSON 数组而不是人类可读表格。
        #[arg(long, default_value_t = false)]
        json: bool,
        /// 使用的 reranker 模型（默认 bge-reranker-base）。
        #[arg(long, value_enum, default_value_t = ModelArg::BgeRerankerBase)]
        model: ModelArg,
        /// Bi-encoder 预召回 top-n 候选再做 cross-encoder（0 = 关闭；>0 启用；推荐 10–20）。
        #[arg(long, default_value_t = 0)]
        pre_filter_top_n: usize,
        /// 打印耗时分解到 stderr。
        #[arg(long, short = 'v', default_value_t = false)]
        verbose: bool,
    },
}

/// CLI 可见的模型选择枚举（与库内 `RerankModel` 一一对应）。
#[derive(Copy, Clone, Debug, PartialEq, Eq, ValueEnum)]
enum ModelArg {
    /// `BAAI/bge-reranker-base` fp32（英文 + 中文；~1.06 GB）
    BgeRerankerBase,
    /// `BAAI/bge-reranker-base` 动态 int8 量化版（~280 MB；需要本地文件）
    BgeRerankerBaseInt8,
    /// `rozgo/bge-reranker-v2-m3`（多语言；~2.3 GB；ONNX 带 `.data` 外部数据）
    BgeRerankerV2M3,
}

impl From<ModelArg> for RerankModel {
    fn from(m: ModelArg) -> Self {
        match m {
            ModelArg::BgeRerankerBase => RerankModel::BgeRerankerBase,
            ModelArg::BgeRerankerBaseInt8 => RerankModel::BgeRerankerBaseInt8,
            ModelArg::BgeRerankerV2M3 => RerankModel::BgeRerankerV2M3,
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {:#}", e);
            ExitCode::FAILURE
        }
    }
}

fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    let (tools, query, k, as_json, model, pre_filter_top_n, verbose) = match cli.subcommand {
        Command::Search { tools, query, k, json, model, pre_filter_top_n, verbose } => {
            (tools, query, k, json, model, pre_filter_top_n, verbose)
        }
    };
    let model: RerankModel = model.into();

    // tokio runtime for async load/search
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?;
    rt.block_on(async move {
        // 1) 可选 Bi-encoder 构造（仅当启用 pre-filter）
        let bi_start = Instant::now();
        let bi_encoder_opt = if pre_filter_top_n > 0 {
            Some(BiEncoder::new(BiEncoderModel::BgeSmallEn)?)
        } else {
            None
        };
        let bi_init_ms = bi_start.elapsed().as_secs_f64() * 1000.0;

        // 2) ToolIndex 加载（可能预嵌入 54 条工具）
        let idx_start = Instant::now();
        let idx = match &bi_encoder_opt {
            Some(be) => ToolIndex::load_with_pre_filter(&tools, model, be).await?,
            None => ToolIndex::load(&tools, model).await?,
        };
        let idx_ms = idx_start.elapsed().as_secs_f64() * 1000.0;

        // 3) Reranker 构造
        let rerank_start = Instant::now();
        let reranker = Reranker::new(model)?;
        let rerank_ms = rerank_start.elapsed().as_secs_f64() * 1000.0;

        // 4) 检索
        let (matches, timings) = match bi_encoder_opt {
            Some(be) => idx
                .search_timed(
                    &query,
                    k,
                    &reranker,
                    Some((&be as &dyn tool_search::BiEncoderScorer, pre_filter_top_n)),
                )
                .await?,
            None => idx.search_timed(&query, k, &reranker, None::<(&dyn tool_search::BiEncoderScorer, usize)>).await?,
        };

        if as_json {
            println!("{}", serde_json::to_string_pretty(&matches)?);
        } else if matches.is_empty() {
            println!("(no results)");
        } else {
            println!("{:>8}  {:<24}  description", "logit", "server::name");
            println!("{}", "-".repeat(80));
            for m in &matches {
                let full = format!("{}::{}", m.server, m.name);
                let desc = m.description.replace('\n', " ");
                let desc_short = if desc.chars().count() > 80 {
                    let cut: String = desc.chars().take(77).collect();
                    format!("{cut}…")
                } else {
                    desc
                };
                println!("{:>8.3}  {:<24}  {}", m.score, full, desc_short);
            }
        }

        if verbose {
            eprintln!();
            eprintln!("[timing] model:          {:?}", model);
            if pre_filter_top_n > 0 {
                eprintln!("[timing] bi-encoder:     BgeSmallEn (BAAI/bge-small-en-v1.5, 33 MB)");
                eprintln!("[timing] bi init:        {:>8.2} ms", bi_init_ms);
            }
            eprintln!("[timing] tool index:     {:>8.2} ms  ({} tools loaded, pre_filter={})", idx_ms, idx.len(), idx.has_pre_filter());
            eprintln!("[timing] reranker init:  {:>8.2} ms", rerank_ms);
            for line in timings.summary_lines() {
                eprintln!("[timing] {line}");
            }
            eprintln!(
                "[timing] grand total:    {:>8.2} ms",
                bi_init_ms + idx_ms + rerank_ms + timings.total_ms
            );
        }

        Ok::<(), anyhow::Error>(())
    })
}