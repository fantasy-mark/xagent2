## 上下文

仓库根目录已有 `mcp_tools.json`（54 个 MCP 工具、4 个 server）。当前没有代码，只有一个 `openspec/` 目录与 `.claude/` 工作区。我们要在该仓库内新增一个 Rust crate `tool_search`，提供：

1. 离线构建：读 JSON → 嵌入每条描述 → 存内存矩阵。
2. 在线查询：嵌入 query → 余弦相似度 → 返回 top-k。
3. CLI：`tool_search search --query ... --k N`。

规模只有 54 条，不需要 ANN；CPU 推理足够。运行时约束：必须在普通笔记本 CPU 上 < 100 ms 命中查询；首次构建索引允许 1–3 秒。

## 目标 / 非目标

**目标：**
- 提供零配置可用的 `tool_search` CLI 与库 API。
- 嵌入模型本地缓存，离线/二次运行无网络依赖。
- 顶层 API 与 fastembed 隔离（通过 trait/封装），后续可换模型/后端而不动调用方。
- 测试可离线跑：CI 中通过把 fixture 嵌入矩阵预序列化到 `tests/fixtures/` 跳过模型推理。

**非目标：**
- ANN / HNSW / PQ 等近似索引（规模不需要）。
- HTTP server、gRPC、MCP 协议适配（库已可被任何后端嵌入）。
- 多语言自动路由（先用单一模型，后续可加 model zoo）。
- 在线增量更新（每次重启重建索引；54 条 < 1 秒）。
- 重排模型 / cross-encoder。
- 修改 `mcp_tools.json` 结构。

## 决策

### 1. 嵌入模型：`BAAI/bge-small-en-v1.5`（默认）
- **理由**：fastembed 内置、384 维、CPU < 50 ms/query、英文为主（`mcp_tools.json` 工具描述为英文，仅少量中英混杂），模型权重 ~33 MB。
- **替代**：`bge-small-zh-v1.5`（中文优化，但英文仍可工作）→ 留作后续配置项；`all-MiniLM-L6-v2` → 维度相同、效果接近 bge，但 bge 在检索任务上的 BEIR 榜单更高。
- **接口**：用 enum `EmbeddingModel { BgeSmallEn, BgeSmallZh }`，默认前者；通过环境变量 `TOOL_SEARCH_MODEL` 覆盖。

### 2. 检索：纯 Rust 点积 + 排序
- **理由**：fastembed 输出已 L2-normalize，余弦等价于点积。54×384 矩阵 ≈ 80 KB，单次 matmul 在 50 µs 级。
- **替代**：`ndarray` / `nalgebra` / `candle` → 不必要：`Vec<f32>` 手写循环 + `sort_unstable_by` 已经足够清晰。
- **排序**：`argsort` 取 top-k 用 `partial_sort` 思路（小数组直接 `sort_by` 后 `truncate(k)`，54 条规模 O(n log n)≈ 270 次比较可忽略）。

### 3. 模块划分
```
tool_search/
├── src/
│   ├── lib.rs           // pub use ToolIndex, Match, EmbeddingModel
│   ├── loader.rs        // parse mcp_tools.json -> Vec<ToolMeta>
│   ├── index.rs         // ToolIndex { meta, matrix, embedder }
│   ├── embed.rs         // 封装 fastembed::TextEmbedding, 实现本地缓存路径
│   └── error.rs         // thiserror enum: ToolSearchError
├── src/bin/
│   └── search.rs        // clap CLI
├── tests/
│   ├── loader_test.rs
│   ├── search_test.rs   // 用 fixtures 跳过模型
│   └── fixtures/embeddings.bin  // 预序列化矩阵 (f32 little-endian)
└── Cargo.toml
```

### 4. 嵌入缓存策略
- 进程内：构造 `ToolIndex` 时立刻嵌入所有 54 条，矩阵常驻 `Arc<Vec<Vec<f32>>>`。
- 跨进程：不落盘索引（54 条重建 < 1 s，重建比序列化/版本管理简单）。模型权重由 fastembed 自带缓存机制落到 `models/`（gitignore）。

### 5. 错误模型
- 库层 `thiserror::ToolSearchError { Io, Json, Embedding(String), Model(String) }`。
- CLI 层用 `anyhow` 包装 + `Result<()>` + `process::exit(1)` 打印到 stderr。

### 6. CLI 形状
```
tool_search search --tools ./mcp_tools.json --query "..." [--k 5] [--json]
```
- 默认人类可读（`name  score\n----  -----\n...`），`--json` 输出规范要求的 JSON 数组。
- 不引入 config 文件、不引入子命令 `index`/`serve` 等，保持最小表面。

### 7. 测试策略
- **单元**：JSON 解析、empty query、`k > n`、分数单调性（用 mock 矩阵，不跑真实模型）。
- **集成**：CI 中通过 `#[ignore]` 标记需模型的测试，本地 `cargo test -- --ignored` 跑；CI 默认只跑纯逻辑测试。
- **Fixtures**：`tests/fixtures/embeddings.bin` 存 54×384 f32 小端矩阵 + 同名 `.meta.json` 存工具元数据，测试直接 load 跳过模型。

## 风险 / 权衡

- **首次运行需联网下载模型** → 在 README 与 tasks 中说明；CI 用 fixture 跳过；提供 `models/` 预热脚本注释。
- **fastembed-rs 4.x API 仍可能小幅变动** → 用 `4` 主版本号，封装在 `rerank.rs` 后，调用方只依赖 `ToolSearchError` 与 `ToolIndex`。
- **英文为主但部分中文描述（如 xsal/neo4j_query_similar_fa_cases）** → bge-reranker-base 同时支持英文 + 中文，对混合 query 召回良好。
- **54 条规模下用 O(n) 暴力而不是 ANN** → 一旦工具数 > 10k 需重写；当前 YAGNI，文档中标注扩展点。
- **fastembed 启动 ORT 一次约 300–500 ms** → 单次进程可接受；如未来做 server 化需考虑 ORT session 复用。
- **浮点不可移植** → 同一机器/同一模型版本保证位级一致（规范已记录此要求）；跨机器只保证相对顺序。

## 变更记录

### 2026-06-14：从 bi-encoder embedding 切换为 cross-encoder rerank

**变更前**：`BAAI/bge-small-en-v1.5`（384 维 embedding） + 离线嵌入所有 54 条工具到内存矩阵 + 运行时点积 top-k。
- 启动时间：~350 ms（加载模型 + 嵌入 54 条）
- 单次查询：< 50 ms
- Score 语义：余弦相似度 ∈ [-1, 1]

**变更后**：`BAAI/bge-reranker-base`（cross-encoder，无 embedding） + 每次查询对所有 54 对 (q, d) 前向打分。
- 启动时间：~2.2 s（仅加载 ONNX session，无嵌入开销）
- 单次查询：~0.4 s（54 个 pair）
- Score 语义：原始 logit（无界，越大越相关）

**影响**：
- 删除 `src/embed.rs`，新建 `src/rerank.rs`（封装 `fastembed::TextRerank`）
- `ToolIndex` 移除 `matrix: Vec<Vec<f32>>` 字段，仅保留 `meta: Vec<ToolMeta>`
- `QueryEmbedder` trait → `QueryScorer` trait（语义从"嵌入 query"变为"对 (q, docs) 打分"）
- 模型目录从 `models/Xenova/bge-small-en-v1.5/` 改为 `models/BAAI/bge-reranker-base/`
- CLI/测试/README 同步更新

### 2026-06-14：新增 bge-reranker-v2-m3 + `--model` CLI 切换

**新增**：
- `RerankModel::BgeRerankerV2M3`（多语言；`rozgo/bge-reranker-v2-m3`；~2.3 GB）
- CLI `--model <bge-reranker-base|bge-reranker-v2m3>`（默认 base）
- 库 API：`RerankModel::BgeRerankerV2M3` 直接可用

**实现要点**：
- `RerankModel` 增加 `extra_files()` 和 `needs_multi_file()` 方法声明 ONNX 权重布局。
- v2-m3 带 `model.onnx.data` 外部数据，本地加载自动切到 `OnnxSource::File` 让 fastembed 从磁盘读；单文件模型仍走 `OnnxSource::Memory`。
- CLI 引入 `clap::ValueEnum` 派生 `ModelArg`，与库 `RerankModel` 通过 `From` 转换。

**测试**：
- 新增 3 个 v2-m3 端到端测试；总数 6 个 `#[ignore]` 测试。

### 2026-06-14：新增 bge-reranker-base 动态 int8 量化版

**动机**：fp32 模型 1.06 GB 对部署/分发不友好；动态 int8 量化能压缩 ~4×，精度损失通常 < 1%。

**生成命令**（`optimum-cli`）：
```bash
optimum-cli export onnx -m BAAI/bge-reranker-base \
  --task text-classification --opset 17 out-tmp/
optimum-cli onnxruntime quantize \
  --onnx_model out-tmp/ -o out-int8/ --avx2
```

**新增**：
- `RerankModel::BgeRerankerBaseInt8`（与 fp32 同架构，权重 1.06 GB → 278 MB）
- CLI `--model bge-reranker-base-int8` 选项
- 本地模型目录 `models/BAAI/bge-reranker-base-int8/onnx/model.onnx`

**约束**：
- 无官方 HF 仓库，**必须本地放置**——`to_fastembed()` 仍映射到 `BGERerankerBase`，但 hf-hub 路径会拉到 fp32 到另一 cache 目录，不会覆盖 int8。
- 推荐用 AVX2 量化（`--avx2`），适用于现代 x86 CPU。

**效果验证**（同一英文 query "trend over time"）：

| 模型 | top-1 | logit | 大小 |
|---|---|---|---|
| fp32 | `sdt::generate_line_chart` | 3.789 | 1.06 GB |
| int8 | `sdt::generate_line_chart` | 3.743 | 278 MB |

排序一致，logit 偏差 < 5%。中文 query "查询相似的失效分析案例" 在 int8 下仍能正确命中 `xsal::neo4j_query_similar_fa_cases`（logit 6.416）。

### 2026-06-14：两阶段（bi-encoder 召回 + cross-encoder 重排）

**动机**：54 条工具规模下，cross-encoder 单阶段每条 query 都要对全部 54 个 doc 做前向推理，**score (forward) ≈ 3.6 s**。bi-encoder 召回 top-n 后，cross-encoder 只需对 n 个候选打分。

**新增**：
- `src/bi_encoder.rs` —— `BiEncoder` 封装 `BAAI/bge-small-en-v1.5`（33 MB，384 维），`BiEncoderScorer` trait 用于测试注入 fake
- `ToolIndex::load_with_pre_filter(...)`：在加载时离线嵌入所有 54 条工具 description（~50 ms 一次性）
- `ToolIndex::search_timed(query, k, scorer, pre_filter: Option<(&dyn BiEncoderScorer, usize)>)`：可选 bi-encoder 预过滤
- `SearchTimings` 新增字段 `embed_query_ms` / `pre_filter_ms` / `pre_filter_top_n`
- CLI `--pre-filter-top-n N`（默认 0 = 关闭；推荐 10–20）
- 本地模型目录 `models/Xenova/bge-small-en-v1.5/onnx/model.onnx`

**性能对比**（同一英文 query "trend over time"，k=3）：

| 模式 | score (forward) | docs_scored | 相对加速 |
|---|---|---|---|
| fp32 单阶段 | 4412 ms | 54 | 1.0× |
| fp32 + pre-filter top-10 | 791 ms | 10 | **5.6×** |
| fp32 + pre-filter top-20 | (类似 1.4 s) | 20 | ~3× |
| int8 单阶段 | 3742 ms | 54 | 1.2× |
| int8 + pre-filter top-10 | 734 ms | 10 | **6.0×** |

**top-2 排序与单阶段完全一致**（`sdt::generate_line_chart`, `sdt::generate_area_chart`）—— 召回精度足够；top-3 偶尔因 bi-encoder 误判而换工具。

**约束**：
- `top_n ≥ k` 才有意义；推荐 `top_n ≈ 2×k`。
- bi-encoder 自身不依赖 cross-encoder 模型选择；任何 cross-encoder 都可叠加 pre-filter。
- 单阶段（`pre_filter_top_n = 0`）仍是默认行为，向后兼容。

## 迁移计划

无（纯新增，无破坏性变更）。回滚即 `rm -rf target/ Cargo.toml openspec/changes/rust-fastembed-tool-search/`。

## 开放问题

- 是否需要把索引矩阵序列化到磁盘（如 `models/index-v1.bin`）以加速冷启动？目前倾向"否"（54 条 < 1 秒），待性能 profile 后再决定。
- 是否需要 `--filter-server sdt,insight` 这种 server 维度过滤？CLI 不引入；库 API `search_with_filter(...)` 可在后续添加。