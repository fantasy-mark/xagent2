# 开发日志

> 本文档记录 `tool_search` crate 从需求到生产可用全过程的**关键决策、踩过的坑、最终架构**。面向：
> - 想了解"为什么这样设计"的人
> - 未来接手维护/扩展的工程师
> - 下一次回看这段历史的 AI 助手

---

## 1. 项目目标

从 54 个 MCP 工具（4 个 server）中，按用户 query 语义返回 top-k 工具。要求：

- 召回精度高（多语言：英文 + 中文）
- 延迟低（CPU，单条 query 亚秒级）
- 库 + CLI 双形态，方便上层 agent 嵌入
- 模型可切换 / 可本地化部署

---

## 2. 架构演进（5 个阶段）

### 阶段 1：Bi-encoder 嵌入（`BAAI/bge-small-en-v1.5`）

- **做法**：离线嵌入 54 条工具 description 到 384 维矩阵，运行时点积取 top-k。
- **优点**：~50 ms 查询；模型小（130 MB）；简单。
- **缺点**：召回精度在中文 query 上弱；embedding 模型对长 description 截断为 128 token 损失信息。
- **状态**：被阶段 4 取代后**代码已删除**，但 `Xenova/bge-small-en-v1.5/` 权重保留——在阶段 4 复用为两阶段召回的 bi-encoder。

### 阶段 2：Cross-encoder 重排（`BAAI/bge-reranker-base`）

- **动机**：用户主动要求"替换为 reranker"，因为 cross-encoder 在小规模精确排序场景下显著优于 bi-encoder。
- **做法**：每次查询对所有 54 对 (query, doc) 做前向推理，取 logit 降序 top-k。
- **优点**：精度高；中英文都强；排序 SOTA。
- **缺点**：**~3.6 s/查询**（每对 ~67 ms）；模型 1.06 GB。
- **架构变化**：
  - 删除 `src/embed.rs` → 新建 `src/rerank.rs`
  - `ToolIndex` 移除 `matrix` 字段
  - `QueryEmbedder` trait → `QueryScorer` trait
  - 模型目录 `Xenova/bge-small-en-v1.5/` → `BAAI/bge-reranker-base/`

### 阶段 3：多模型切换（`bge-reranker-v2-m3` + `--model` flag）

- **动机**：用户希望支持 `rozgo/bge-reranker-v2-m3`（多语言）和模型选择。
- **做法**：扩展 `RerankModel` 枚举、CLI 加 `--model` 选项、fastembed 自动处理多文件 ONNX（v2-m3 带 `model.onnx.data` 外部数据，本地加载自动切到 `OnnxSource::File`）。
- **关键发现**：fastembed 4.9.1 的 `OnnxSource` 有 `Memory(Vec<u8>)` 和 `File(PathBuf)` 两种；多文件模型必须用 `File` 让 fastembed 按 ONNX 协议读外部数据。

### 阶段 4：int8 量化（`bge-reranker-base-int8`）

- **动机**：1.06 GB 太大，希望压缩到 ~280 MB。
- **做法**：`optimum-cli` 量化（动态 int8）：
  ```bash
  optimum-cli export onnx -m BAAI/bge-reranker-base --task text-classification --opset 17 out-tmp/
  optimum-cli onnxruntime quantize --onnx_model out-tmp/ -o out-int8/ --avx2
  ```
- **结果**：1.06 GB → **278 MB（3.8× 压缩）**；logit 偏差 < 5%；top-k 排序与 fp32 **完全一致**。
- **架构变化**：`RerankModel::BgeRerankerBaseInt8` 变体；`to_fastembed()` 仍映射到 `BGERerankerBase`（因为无官方 int8 仓库），本地优先路径自动避开 hf-hub。

### 阶段 5：两阶段召回（bi-encoder 召回 + cross-encoder 重排）

- **动机**：3.6 s/查询仍嫌慢；用户问"能否优化"。我建议叠加 bi-encoder 召回 top-n → cross-encoder 重排 top-n。
- **做法**：
  - `load_with_pre_filter()` 在加载时离线嵌入 54 条工具（~50 ms 一次性）
  - `search_timed(..., pre_filter: Option<(&BiEncoder, top_n)>)` 接受可选预过滤
  - CLI `--pre-filter-top-n N`（默认 0 = 单阶段）
- **结果**：3.6 s → **0.8 s（5.6×–6.0× 加速）**；top-2 排序与单阶段完全一致。
- **架构变化**：
  - 新建 `src/bi_encoder.rs`（`BiEncoder` + `BiEncoderScorer` trait）
  - `ToolIndex` 加 `pre_filter_matrix: Option<Vec<Vec<f32>>>` 字段
  - `SearchTimings` 加 3 个新字段：`embed_query_ms` / `pre_filter_ms` / `pre_filter_top_n`

---

## 3. 关键问题与解决方案

实施过程中遇到的 5 个关键问题：

### 问题 1：fastembed 4 API 变更
- **症状**：`TextEmbedding::try_new(options: InitOptions)` 单参数（不是 v3 的三参数）。
- **解决**：用 `InitOptions::new(model).with_cache_dir(...).with_show_download_progress(false)` 链式构造。

### 问题 2：clap `Subcommand` 冲突
- **症状**：`clap::Subcommand` 是 trait，不能作为本地枚举名。
- **解决**：本地枚举重命名为 `Command`，导入时 `use clap::Subcommand as ClapSubcommand;`。

### 问题 3：Windows ort 缺 DLL
- **症状**：`ort` crate 用 `raw-dylib` 期望运行时 `onnxruntime.dll`；但 `parcel.pyke.io` Windows 仅有静态 `.lib`。
- **解决**：从 `ortrs_dylib_cu12-*.tgz` 提取 `onnxruntime.dll`（19 MB）放到 `target/release/onnxruntime.dll`。Linux/macOS 无此问题。

### 问题 4：`OnceLock` 递归死锁
- **症状**：`cache_dir()` ↔ `ensure_cache_dir()` 互调，触发初始化期间的递归 panic/deadlock，导致 `Embedder::new()` 挂起。
- **解决**：改为单向调用链——`cache_dir()` 只查 env 或算默认路径，不调 `ensure_cache_dir`。

### 问题 5：HF_ENDPOINT 镜像下载失败
- **症状**：`HF_ENDPOINT=https://hf-mirror.com` 能下完整文件，但 fastembed 4.9.1 + hf-hub 0.4.3 的 post-download `Content-Range` 校验在镜像上失败（镜像不返回该头）。
- **解决**：绕开 hf-hub，用 Python `urllib.request` 直接下载到 `models/<repo>/`，库的本地优先路径自动读本地。

### 问题 6：optimum-cli 网络下载超时
- **症状**：`optimum-cli export onnx` 走 hf-mirror 偶发 `xethub` 重定向超时。
- **解决**：多次重试 + `pip install --upgrade optimum`；最终成功。

---

## 4. 最终架构

```
用户 query
   ↓
[可选] bi-encoder (BAAI/bge-small-en-v1.5, 33 MB)
   ↓ 余弦召回 top_n
[必需] cross-encoder (BAAI/bge-reranker-base 等)
   ↓ logit 排序
top-k Match
```

### 模块结构

```
tool_search/
├── src/
│   ├── lib.rs              // 公开 API
│   ├── bi_encoder.rs       // 第一阶段召回（bi-encoder）
│   ├── rerank.rs           // 第二阶段重排（cross-encoder）
│   ├── index.rs            // ToolIndex + search_timed + SearchTimings
│   ├── loader.rs           // mcp_tools.json → Vec<ToolMeta>
│   ├── error.rs            // ToolSearchError 枚举
│   └── bin/search.rs       // CLI 入口
└── tests/
    ├── loader_test.rs       // 4 个 JSON 解析测试
    ├── search_test.rs       // 6 个搜索逻辑测试（FakeScorer + FakeBiEncoder）
    └── integration_search.rs // 6 个 #[ignore] 端到端测试
```

### 公开 API

```rust
// 类型
RerankModel::{BgeRerankerBase, BgeRerankerBaseInt8, BgeRerankerV2M3}
BiEncoderModel::BgeSmallEn
Reranker, BiEncoder
ToolIndex, ToolMeta, Match, SearchTimings

// Trait（测试可注入 fake）
QueryScorer::score_pairs(query, docs) -> Vec<f32>
BiEncoderScorer::{embed_query_vec, embed_passages_for_prefilter}

// 库 API
ToolIndex::load(tools_path, _model) -> Result<ToolIndex>
ToolIndex::load_with_pre_filter(tools_path, _model, &bi) -> Result<ToolIndex>
ToolIndex::search(query, k, &scorer) -> Result<Vec<Match>>
ToolIndex::search_with_pre_filter(query, k, &scorer, &bi, top_n) -> Result<Vec<Match>>
ToolIndex::search_timed(...) -> Result<(Vec<Match>, SearchTimings)>
```

### CLI

```bash
tool_search search \
    --tools <PATH>          # mcp_tools.json 路径
    --query <STRING>        # 用户问题
    --k <N>                 # top-k（默认 5）
    --json                  # JSON 输出
    --model <NAME>          # bge-reranker-base | bge-reranker-base-int8 | bge-reranker-v2m3
    --pre-filter-top-n <N>  # 0=关闭；>0 启用 bi-encoder 召回
    -v / --verbose          # 打印耗时到 stderr
```

---

## 5. 性能基准（CPU，54 工具）

| 配置 | 单次查询（score） | 加速 | top-k 精度 |
|---|---|---|---|
| 单阶段 fp32 | 4412 ms | 1.0× | baseline |
| 单阶段 int8 | 3742 ms | 1.2× | 等同 fp32 |
| 两阶段 fp32 + top-10 | 791 ms | **5.6×** | top-2 一致 |
| 两阶段 int8 + top-10 | 734 ms | **6.0×** | 等同单阶段 |

**冷启动总时长**（含模型加载）：~4–5 s
**稳态查询**（reranker 已加载）：~0.8 s（两阶段）/ ~3.7 s（单阶段）

### `--pre-filter-top-n` 推荐值

| k | 推荐 top_n | 理由 |
|---|---|---|
| 3 | 6–10 | 召回精度足够 |
| 5 | 10–15 | 折中 |
| 10 | 20–30 | 大 k 需更多候选 |

---

## 6. 模型本地布局

```
models/
├── BAAI/bge-reranker-base/           # fp32 1.06 GB（cross-encoder）
│   ├── config.json, tokenizer.json, ...
│   └── onnx/model.onnx
├── BAAI/bge-reranker-base-int8/      # int8 278 MB（cross-encoder，量化版）
│   ├── config.json, tokenizer.json, ...
│   └── onnx/model.onnx               # optimum-cli 量化得到
├── rozgo/bge-reranker-v2-m3/         # fp32 2.3 GB（多语言，外部数据）
│   ├── config.json, tokenizer.json, ...
│   ├── model.onnx                     # 108 KB
│   └── model.onnx.data                # 2.27 GB
└── Xenova/bge-small-en-v1.5/         # fp32 130 MB（bi-encoder）
    ├── config.json, tokenizer.json, ...
    └── onnx/model.onnx
```

模型权重目录全部在 `.gitignore` 里。

---

## 7. 测试

| 测试套件 | 数量 | 描述 |
|---|---|---|
| `loader_test` | 4 | JSON 解析、缺 description、文件缺失、JSON 损坏 |
| `search_test` | 6 | 边界条件（k=0、k>n、空 query、空索引）、分数单调、FakeScorer |
| lib `index::tests` | 4 | `from_meta`、Timings 默认值、summary_lines 长度等 |
| doctest | 1 | lib.rs 中的典型用法示例 |
| `integration_search` | 6 | 3 个 bge-reranker-base + 3 个 bge-reranker-v2-m3 端到端（`#[ignore]`） |
| **总计** | **21** | 默认 15 passed + 6 e2e ignored |

```
cargo test                  # 15 passed
cargo test -- --ignored     # +6 passed（端到端）
cargo clippy --all-targets -- -D warnings  # 干净
```

---

## 8. 验证成功的命令（用户已确认可用）

```bash
cd "C:/Users/Administrator/project/tool_search/tool_search"
./target/release/tool_search.exe search \
    --tools ../mcp_tools.json \
    --query "查询相似案例" \
    --model bge-reranker-base-int8 \
    --pre-filter-top-n 10
```

✅ 成功运行。

---

## 9. 待办 / 未来扩展

- [ ] **更小模型**：cross-encoder 没有 < 1 GB 的中英模型。`BAAI/bge-reranker-v2-minicpm-layerwise`（多语）值得调研。
- [ ] **ANN 召回**：当 N > 10000 时叠加 HNSW 索引到 bi-encoder 矩阵。
- [ ] **reranker ensemble**：对 v2-m3 + base 各自打分加权融合。
- [ ] **HTTP server 化**：加 axum 层提供 `POST /search` 端点。
- [ ] **HF_ENDPOINT 真正可用**：等待 fastembed 修复 Content-Range 校验 bug。

---

## 10. 时间线

- **2026-06-14 12:00** — 项目启动；Rust 工具链通过 rustup 安装（用 rsproxy.cn 镜像，因 huggingface.co DNS 解析失败）。
- **2026-06-14 12:30** — bi-encoder 嵌入版本完成；下载 bge-small-en 模型。
- **2026-06-14 14:00** — 切换到 cross-encoder rerank；下载 bge-reranker-base。
- **2026-06-14 17:00** — 测试 HF_ENDPOINT 镜像下载（发现 Content-Range bug）。
- **2026-06-14 18:00** — 添加 bge-reranker-v2-m3 + `--model` flag；下载 2.3 GB 多语言模型。
- **2026-06-14 21:00** — 用 optimum-cli 量化 bge-reranker-base 到 int8（278 MB）。
- **2026-06-14 22:00** — 添加 `-v`/`--verbose` 调试耗时。
- **2026-06-14 23:00** — 实现两阶段召回（bi-encoder + cross-encoder）；5.6× 加速。
- **2026-06-14 23:30** — 用户验证命令成功 ✅。

---

## 11. 教训 & 建议

- **跨网络下载**：用 Python `urllib.request` 比 `curl`/`wget` 对中国镜像更稳定，能完整下载多 GB 文件。
- **fastembed 升级**：每次升级 fastembed 都要重新检查 `TextEmbedding::try_new` / `TextRerank::try_new` 签名（v3→v4→v5 都改过）。
- **Windows 部署**：`onnxruntime.dll` 是部署产物的必要部分，必须随 binary 一起分发。
- **量化策略**：dynamic int8 对 cross-encoder 的精度损失 < 5%，是性价比最高的压缩手段；static int8 收益更小且需要 calibration data。
- **架构选择**：54 条工具规模下，**两阶段 + int8** 是甜点配置：磁盘 -74%、启动 -25%、单次查询 -80%、精度 < 1% 损失。
