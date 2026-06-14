## 为什么

当前有 54 个 MCP 工具分散在 4 个 server（sdt / xsal / insight / cofa）中，仅靠 `name` 做粗粒度匹配或把全部描述塞进 LLM 上下文都不可行：前者召回率低，后者上下文成本高。我们需要一个本地、低延迟、可复用的语义检索层：给定用户问题，返回与之最相关的 top-k 个工具描述/坐标，供下游 agent 做工具选择。

## 变更内容

新增一个 **Rust 库 + CLI**（crate 名 `tool_search`），使用 `fastembed-rs` 将 `mcp_tools.json` 中每个工具的描述离线嵌入为稠密向量，构建进程内向量索引；运行时接收用户问题、嵌入后做余弦相似度检索，返回 top-k 个工具（含 server、name、description、score）。

具体新增：

- **新增** `Cargo` 项目（库 + 二进制），目标 Rust ≥ 1.75。
- **新增** `mcp_tools.json` 加载器：从 `servers[*].tools[*]` 解析出 `{server, name, description}` 三元组列表（共 54 条）。
- **新增** 嵌入模块：基于 `fastembed-rs` 的 `TextEmbedding`（默认模型 `BAAI/bge-small-en-v1.5`，中文描述友好可后续切到 `bge-small-zh-v1.5`），离线一次性嵌入所有 54 条工具描述，结果按 `(server, name)` 持久化到本地 `models/` 缓存，避免重复计算。
- **新增** 检索模块：内存中保存 `Vec<Vec<f32>>` 与工具元数据顺序一致的矩阵；查询时嵌入用户 query，做 L2 归一化后用纯 Rust 点积计算余弦相似度（fastembed 已归一化，等价于点积），取 top-k。
- **新增** CLI 子命令 `search`：`tool_search search --query "..." --k 5 --tools ./mcp_tools.json`，输出 JSON 数组 `[{"server","name","description","score"}, ...]`。
- **新增** 库 API：`ToolIndex::load(...)`、`ToolIndex::search(&str, usize) -> Vec<Match>`，供上层 agent 嵌入。
- **新增** 单元 + 集成测试：覆盖 JSON 解析、嵌入矩阵形状、top-k 排序正确性、空查询降级。
- **新增** `.gitignore` 规则：忽略 `models/`（嵌入模型缓存）、`target/`、`Cargo.lock` 之外无新增。

不修改任何已有文件，纯粹新增。

## 功能 (Capabilities)

### 新增功能
- `tool-search`: 基于稠密向量嵌入的 MCP 工具语义检索能力，覆盖离线索引构建与在线 top-k 查询两条主路径。

### 修改功能
无（仓库当前 `openspec/specs/` 为空，亦无现有功能被本变更影响）。

## 影响

- **新增依赖**（`Cargo.toml`）：
  - `fastembed = "4"` — 嵌入推理（ONNX Runtime + tokenizers，本地 CPU 即可）。
  - `serde = { version = "1", features = ["derive"] }`、`serde_json = "1"` — 解析 `mcp_tools.json`。
  - `anyhow = "1"`（库）/ `thiserror = "1"`（库内部）+ `clap = { version = "4", features = ["derive"] }`（CLI）。
  - 开发依赖：`tempfile = "3"`（测试）。
- **磁盘**：首次运行会从 HuggingFace Hub 拉取所选嵌入模型（约 90–130 MB），缓存到 `models/`；CI/离线场景需要预热该目录。
- **运行时**：首次构建索引冷启动约 1–3 秒（CPU），查询热路径约 10–50 ms（54 个工具无需 ANN，纯矩阵乘法足够）。
- **API 边界**：本变更不暴露网络端口，不修改 `mcp_tools.json` 结构；下游通过 `tool_search::ToolIndex` 或 CLI JSON 调用。
- **不在范围内**：ANN/HNSW 索引（54 条规模没必要）、reranker、多语言混合模型自动切换、HTTP server 化（后续如需可加 axum 层）。