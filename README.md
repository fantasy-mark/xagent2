# tool_search

**两阶段** MCP 工具语义检索：**bi-encoder 召回**（`BAAI/bge-small-en-v1.5`，33 MB）→ **cross-encoder 重排**（`BAAI/bge-reranker-base` 或变体）。专为 `mcp_tools.json`（54 个工具、4 个 server）设计。

## 为什么

MCP 工具数量增长到几十上百后，靠 `name` 匹配召回差；把全量描述塞给 LLM 又贵又慢。

- **单阶段**（直接 cross-encoder）：每条 query 都要对**所有** N 个工具做一次前向——N=54 时 3.6 s，N=500 时 ~33 s。
- **两阶段**（bi-encoder 召回 top-n → cross-encoder 重排 top-n）：bi-encoder 离线嵌入所有工具（一次性 ~50 ms）+ 每条 query 嵌入 query 一次（~5 ms）+ 点积召回（< 1 ms）→ **仅对 top-n（推荐 10）做 cross-encoder**。

实测：**54 tools + top-10** 跨编码器推理 **3.6 s → 0.8 s（~5× 加速）**。N 越大加速越明显（200+ tools 时跨数量级加速）。

## 支持的模型

| `--model` 值 | 多语言 | 大小 | 推荐场景 |
|---|---|---|---|
| `bge-reranker-base` (默认) | 英文 + 中文 | ~1.1 GB | 通用、平衡速度与精度 |
| `bge-reranker-base-int8` | 英文 + 中文 | **~280 MB** | **磁盘敏感**（4× 压缩，精度损失 < 1%） |
| `bge-reranker-v2m3` | 100+ 语种 | ~2.3 GB | 多语言 / 跨语种 query |

## 为什么

MCP 工具数量增长到几十上百后，靠 `name` 匹配召回差；把全量描述塞给 LLM 又贵又慢。
本项目把每个工具的 `description` 与用户 query 配对送进 cross-encoder reranker，
输出相关性 logit，按 logit 降序取 top-k。结果可直接喂给下游 agent 做工具选择。

## 要求

- **Rust ≥ 1.75**
- **CPU only**：ONNX Runtime 由 `ort` crate 自动管理
- **首次运行**：默认从 huggingface.co 拉取模型到 `./models/`（gitignored）
  - 也支持**离线**：预先把模型文件放到 `./models/<repo_slug>/...`，库会优先读取本地文件，完全无网络。

## 构建

```bash
cd tool_search
cargo build --release
```

## 用法

### CLI

```bash
# 默认模型 bge-reranker-base
./target/release/tool_search.exe search \
    --tools ../mcp_tools.json \
    --query "show me sales trend over time" \
    --k 5

# 切换到 v2-m3（多语言）
./target/release/tool_search.exe search \
    --tools ../mcp_tools.json \
    --query "查询相似的失效分析案例" \
    --k 3 --model bge-reranker-v2m3 --json
```

`--model` 接受：
- `bge-reranker-base`（默认）
- `bge-reranker-v2m3`

输出示例：
```
   logit  server::name              description
--------------------------------------------------------------------------------
   3.789  sdt::generate_line_chart  Generate a line chart to show trends over time…
   2.377  sdt::generate_area_chart  Generate an area chart to show data trends…
  -3.856  cofa::cofa_list_track_operate_history  按 track_id 查机台流转历史…
```

### 调试耗时（`-v` / `--verbose`）

```bash
# 单阶段（无 pre-filter）
./target/release/tool_search.exe search \
    --tools ../mcp_tools.json --query "trend over time" --k 3 -v

# 两阶段（bi-encoder 召回 top-10 → cross-encoder 重排 top-10）
./target/release/tool_search.exe search \
    --tools ../mcp_tools.json --query "trend over time" --k 3 \
    --pre-filter-top-n 10 -v
```

输出（stderr）：
```
[timing] model:          BgeRerankerBase
[timing] bi-encoder:     BgeSmallEn (BAAI/bge-small-en-v1.5, 33 MB)
[timing] bi init:          315.37 ms
[timing] tool index:     1238.05 ms  (54 tools loaded, pre_filter=true)
[timing] reranker init:   2166.84 ms
[timing] pre-filter top_n:   10
[timing] bi-encoder embed:       4.70 ms  (query)
[timing] bi-encoder recall:      0.05 ms
[timing] docs scored:        10  (after pre-filter)
[timing] results returned:   3
[timing] score (forward):      818.83 ms
[timing] sort + top-k:           0.01 ms
[timing] total:                823.59 ms
[timing] grand total:     4543.84 ms
```

**Score 语义**：cross-encoder 输出的原始 logit，**无界**（越大越相关；典型范围 [-10, 10]）。
如需 0..1 概率可用 `1.0 / (1.0 + (-score).exp())`。

### 库 API

```rust
use tool_search::{RerankModel, Reranker, ToolIndex};

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    // 1) 加载工具列表（无嵌入开销，毫秒级）
    let idx = ToolIndex::load("./mcp_tools.json", RerankModel::BgeRerankerBase).await?;

    // 2) 构造检索器
    let reranker = Reranker::new(RerankModel::BgeRerankerBase)?;

    // 3) 检索：reranker 对所有 54 个 (query, doc) 对打分 → 排序 → top-k
    let top = idx.search("show me sales trend over time", 5, &reranker).await?;

    for m in top {
        println!("{:>6.3}  {}::{}  {}", m.score, m.server, m.name, m.description);
    }
    Ok(())
}
```

需要耗时分解时用 `search_timed`：

```rust
let (matches, timings) = idx.search_timed("...", 5, &reranker).await?;
println!("score: {:.1}ms  sort: {:.1}ms  total: {:.1}ms",
    timings.score_ms, timings.sort_ms, timings.total_ms);
```

切换到 v2-m3 只需改 `RerankModel::BgeRerankerV2M3` 即可。

### 离线模型布局

库优先从 `./models/<repo_slug>/...` 读取本地权重，跳过网络。

**`BAAI/bge-reranker-base`**（5 个文件）：
```
models/BAAI/bge-reranker-base/
├── config.json
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
└── onnx/model.onnx
```

**`rozgo/bge-reranker-v2-m3`**（6 个文件；ONNX 权重分片）：

```
models/rozgo/bge-reranker-v2-m3/
├── config.json
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
├── model.onnx            # 108 KB（仅引用 .data）
└── model.onnx.data       # 2.27 GB（实际权重）
```

**`BAAI/bge-reranker-base-int8`**（5 个文件；动态 int8 量化；约 280 MB）：

```
models/BAAI/bge-reranker-base-int8/
├── config.json
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
└── onnx/model.onnx       # 278 MB
```

生成方式（用 optimum-cli 从 fp32 版本量化）：
```bash
pip install "optimum[exporters,onnxruntime]"
optimum-cli export onnx -m BAAI/bge-reranker-base \
  --task text-classification --opset 17 out-tmp/
optimum-cli onnxruntime quantize \
  --onnx_model out-tmp/ -o out-int8/ --avx2
mv out-int8/model_quantized.onnx out-int8/onnx/model.onnx
```

**注意**：int8 模型无官方 HF 仓库，**必须本地放置**；hf-hub 路径对它不可用。

**`Xenova/bge-small-en-v1.5`**（bi-encoder；5 个文件；~133 MB）—— 两阶段召回的预过滤器：

```
models/Xenova/bge-small-en-v1.5/
├── config.json
├── special_tokens_map.json
├── tokenizer.json
├── tokenizer_config.json
└── onnx/model.onnx       # 130 MB
```

仅在启用 `--pre-filter-top-n > 0` 时使用。

## 测试

```bash
# 离线单元/集成测试（15 个，无需模型）
cargo test

# 端到端测试（6 个，需要本地模型；3 个用 bge-reranker-base，3 个用 bge-reranker-v2-m3）
cargo test -- --ignored
```

## 设计要点

- **两阶段流水线**：bi-encoder 召回 top_n（`BAAI/bge-small-en-v1.5`，33 MB）→ cross-encoder 重排 top_n（`BAAI/bge-reranker-base` / `bge-reranker-v2-m3`）。
- **多文件模型**：`rozgo/bge-reranker-v2-m3` 使用 ONNX 外部数据（`model.onnx.data`），库通过 `OnnxSource::File` 让 fastembed 从磁盘读取以正确解析外部数据；单文件模型走 `OnnxSource::Memory`。
- **可测试性**：`ToolIndex::search_timed` 接受 `&impl QueryScorer` 和 `&impl BiEncoderScorer`（后者可选），测试可注入 fake 而不加载真实模型。
- **范围外**：ANN/HNSW（54 条无需）、HTTP server、reranker 蒸馏、多模型自动路由。

## 已知约束

- `mcp_tools.json` 中任一工具 `description` 为空时整个加载会失败（`ToolSearchError::EmptyDescription`）。
- 多线程下 `ToolIndex` 共享读安全，写需自己加锁（当前未实现）。
- 每次查询都做 N 次 ONNX 前向，规模 > 1000 条工具时应叠加一个 embedding 做第一阶段召回。
- **Windows 用户额外步骤**：`ort` crate 期望运行时 `onnxruntime.dll`；从 `parcel.pyke.io` 的 `ortrs_dylib_cu12-*.tgz` 包提取 `onnxruntime.dll` 并放到 binary 同目录或 PATH 中。Linux/macOS 无此问题。
- **hf-mirror.com 兼容问题**：`fastembed` 4.9.1 / `hf-hub` 0.4.3 的 post-download `Content-Range` 校验在镜像上失败。绕开办法：手动 curl/Python 下载文件到 `./models/<repo_slug>/...`，库会自动读本地。