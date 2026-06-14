## 1. 项目脚手架

- [x] 1.1 在仓库根用 `cargo new --lib tool_search` 创建库 crate，并在同一 `Cargo.toml` 添加 `[[bin]] name = "tool_search" path = "src/bin/search.rs"`
- [x] 1.2 在 `Cargo.toml` 加入依赖：`fastembed = "4"`、`serde = { version = "1", features = ["derive"] }`、`serde_json = "1"`、`anyhow = "1"`、`thiserror = "1"`、`clap = { version = "4", features = ["derive"] }`，dev 依赖 `tempfile = "3"`
- [x] 1.3 创建 `.gitignore` 追加 `models/`、`target/`、`**/*.onnx` 等模型权重条目

## 2. 数据模型与错误类型

- [x] 2.1 在 `src/lib.rs` 定义公开结构 `ToolMeta { server: String, name: String, description: String }` 与 `Match { server: String, name: String, description: String, score: f32 }`（`Match` 派生 `Serialize` 用于 CLI `--json`）
- [x] 2.2 在 `src/error.rs` 用 `thiserror` 定义 `ToolSearchError` 枚举：`Io`、`Json(#[from] serde_json::Error)`、`Embedding(String)`、`Model(String)`、`EmptyDescription`，均实现 `std::error::Error + Send + Sync`

## 3. JSON 加载器

- [x] 3.1 在 `src/loader.rs` 定义对应 `mcp_tools.json` 的 serde 结构 `ToolsFile { servers: Vec<ServerEntry> }`、`ServerEntry { name, tool_count, tools: Vec<ToolEntry> }`、`ToolEntry { name, description }`
- [x] 3.2 实现 `pub fn load_tools(path: &Path) -> Result<Vec<ToolMeta>, ToolSearchError>`：遍历 `servers[*].tools[*]`，description 为空返回 `EmptyDescription`，否则 push `{server, name, description}`

## 4. 嵌入模块

- [x] 4.1 `pub enum EmbeddingModel { BgeSmallEn, BgeSmallZh }` 映射到 fastembed 4 的 `EmbeddingModel::BGESmallENV15 / BGESmallZHV15`
- [x] 4.2 `Embedder` 封装 fastembed 4.9.1 `TextEmbedding`；`embed_passages` / `embed_query` 同步；额外暴露 `pub trait QueryEmbedder` 让测试注入 fake
- [x] 4.3 模型加载策略：优先 `./models/Xenova/<model>/onnx/model.onnx` 等本地文件（用 `try_new_from_user_defined`，无需网络）；缺失则回退到 hf-hub 拉取

## 5. 向量索引与检索

- [x] 5.1 `pub struct ToolIndex { meta, matrix }`，提供 `pub async fn load(tools_path, model) -> Result<Self>`
- [x] 5.2 `pub async fn search<E: QueryEmbedder>(query, k, embedder) -> Result<Vec<Match>>`：trim 空 / k==0 / 空索引都返回空；k>n 截断为 n
- [x] 5.3 检索阶段同步：纯 Rust 点积 `dot(a, b)`，fastembed 输出已归一化，余弦 ≡ 点积
- [x] 5.4 `sort_unstable_by` 降序排序后 `take(k.min(n))`

## 6. CLI

- [x] 6.1 `src/bin/search.rs` 用 clap 4 定义 `Cli { Command::Search { --tools, --query, --k, --json } }`
- [x] 6.2 `main` 中 `Cli::parse()` → `ToolIndex::load(...).await` → `idx.search(...).await` → 根据 `--json` 输出 JSON 或人类可读表
- [x] 6.3 错误用 `anyhow::Result` + `eprintln!("error: {:#}")` + `ExitCode::FAILURE`

## 7. 测试

- [x] 7.1 `tests/loader_test.rs`：4 个测试通过（正常解析、缺 description、文件不存在、JSON 损坏）
- [x] 7.2 `tests/search_test.rs`：5 个测试通过，使用 `FakeEmbedder`（trait `QueryEmbedder` 实现）做纯逻辑验证：基础、`k==0`、空 query、`k>n`、分数单调非递增
- [x] 7.3 `tests/integration_search.rs` 标 `#[ignore]`，3 个端到端测试通过：英文 query、中文 query、"pending checkin" 命中 `cofa_*_pending_checkin`

## 8. 文档与验证

- [x] 8.1 `README.md`：依赖、模型加载策略（本地优先 → hf-hub 回退）、CLI/库用法、测试说明
- [x] 8.2 `cargo build --release` 成功；CLI 端到端验证通过——query "trend over time" 返回 `sdt::generate_line_chart` (0.735)、`sdt::generate_area_chart` (0.692)、`cofa::cofa_get_fa_details_for_ai` (0.670)
- [x] 8.3 `cargo clippy --all-targets -- -D warnings` 干净通过