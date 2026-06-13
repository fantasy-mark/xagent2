# 動態加載 tool schema：RAG 篩查 top-K 相關工具到 LLM

## Why

當前 `XAgent::llm_stream` 把 `ToolRegistry.schemas()`（**所有** tool schema）打包進 `ChatRequest.tools`，隨每次 LLM 呼叫一起發送。截至目前累計的 MCP 工具數量（54 個，4 個 server：sdt / xsal / insight / cofa），每次 LLM 請求的 `tools` 字段體積已逼近 token 上限，導致三類問題：

1. **延遲**：LLM gateway（ifusion）解析數萬 token 的 tools array 變慢，且 prompt token 用量線性增加 → 等同於每次請求的「冷啟動成本」被強加在所有 turn 上。
2. **選擇準確度**：工具越多 LLM 越容易選錯（distraction）；tool name 描述相近的更會相互干擾（如 sdt 同時有 `generate_bar_chart` / `generate_pie_chart` / `generate_line_chart` 等 18 個變體）。
3. **無關上下文**：簡單寒暄（「你好」「hi」）本不需要任何工具，但當前仍發送全部 schema，無謂消耗 prompt token。

訴求：**用戶提問 → 先以 RAG 篩出 top-K 相關工具 → 注入 LLM → 下一輪才進行 tool 調用**。讓「每次 LLM 呼叫只看見與該用戶問題相關的工具 schema」，避免上下文被無關工具稀釋。

## What Changes

新增一個 **tool 選擇層**，位於 `XAgent.llm_stream` 與 `ToolRegistry.schemas()` 之間：

- 新 trait `ToolSelector`（`crates/core/src/tool_selection.rs`），預設實作 `AllToolsSelector`（**向後相容**：回傳全部 schema）。
- 新實作 `RelevanceToolSelector`：以**輕量 BM25 + tool_name 加權**為每個 tool 計算分數，挑出 top-K（預設 K=10，可由 `[tools.relevance] top_k` 覆寫）。
- `XAgent` 新增 `tool_selector: Arc<dyn ToolSelector>` 字段；`llm_stream` 內改為 `tools: Some(self.tool_selector.select(&self.tools, &query_ctx))`。
- 新增 `ToolIndex`：啟動時從 `ToolRegistry.schemas()` 構建一次（背景 task），每次 `select()` 是 in-memory O(N) 計算（無 IO）。
- **「下一輪才進行 tool 調用」語意**：當 `RelevanceToolSelector` 啟用時，`agent_runner_loop` 在 turn=1 的**第一次** LLM 呼叫時**不**帶 tools，捕獲 LLM 的自然語言回應（或 fallback 用 user_input 作為 query）→ 構造「工具 query context」 → 呼叫 selector → **第二次** LLM 呼叫才帶 top-K tools → 後續流程與既有相同（可能 tool_call → dispatch → next turn）。對**外**契約：turn 編號連續、`AgentEvent::TurnStarted` 仍只 yield 1 次。

新增 `[tools.relevance]` config 段：

```toml
[tools.relevance]
enabled = true          # 關閉 → 全量 tools（既有行為）
top_k = 10              # 注入 LLM 的 schema 上限
min_score = 0.0         # 低於此分的工具不注入（0 = 全保留 top_k）
name_boost = 3.0        # tool_name 命中 token 的權重加成
description_weight = 1.0 # description token 權重
```

預設 `enabled = false`，行為完全不變（既有測試不需修改）。

## 影響範圍

| 模組 | 影響 |
|---|---|
| `crates/core/src/tool.rs` | 無改動（`ToolRegistry` / `ToolSchema` 不變） |
| `crates/core/src/tool_selection.rs` | **新檔**：`ToolSelector` trait + `AllToolsSelector` + `RelevanceToolSelector` + `ToolIndex` |
| `crates/core/src/agent.rs` | 加 `tool_selector` 字段；`llm_stream` 改走 selector |
| `crates/core/src/loop_runner.rs` | turn=1 雙 LLM 呼叫（僅 `relevance` 啟用時） |
| `crates/llm/src/config.rs` | `[tools.relevance]` config 段解析 |
| `bin/xagentd.rs` | 啟動時構造 `RelevanceToolSelector` 並注入 worker pool |
| `crates/obs/src/langfuse.rs` | `BeforeTurn` trace 中帶 `tools.length()` 與 `selected_via` 標籤 |
| `crates/mcp/src/lib.rs` | MCP 工具註冊到 registry 後，呼叫 `selector.on_tool_registered()` 重建索引（背景） |
| `crates/server/src/routes_chat.rs` | 無改動（`/chat` 介面不變） |
| 文檔 | `openspec/specs/{agent-core,tool-selection,llm-client}/spec.md` 三處增量 |

## Non-Goals

- **不做 embedding 模型調用**：避免外部依賴 / 額外成本 / 冷啟動延遲；BM25 對短 query + 短 doc 已足夠。
- **不做語義 cache**：每次 query 重新計算（in-memory O(N)，< 5ms）。
- **不做 query 改寫 / HyDE**：保持簡單。
- **不做 per-tool 預覽執行**：篩查只看 schema，不實際調用工具。
- **不做 cross-server re-ranking**：預設 server 內獨立 score，跨 server 取 top-K 合併；不做 query-aware 加權。
- **不破壞 `LlmClient::chat` 既有用法**：selector 只在 `llm_stream` 路徑生效；非 stream 介面保持原樣。
- **不引入新外部 crate**：BM25 tokenize 自實現（~80 行 Rust），不依賴 `bm25` / `tantivy` 等。

## 風險與緩解

| 風險 | 緩解 |
|---|---|
| 雙 LLM 呼叫引入 1-2s 額外延遲 | relevance 模式 opt-in（預設關閉）；`all_callers_should_opt_in = false` |
| BM25 tokenize 對中文支援差 | 中文以 char-level n-gram fallback；tool description 主要是英文 |
| 簡單寒暄也走兩階段 LLM 呼叫 | 啟用 relevance 後，第一次 LLM 帶 0 tools 仍能正常回應；selector 對短 query 仍能取 top-K（可能都低分 → 走 fallback：注入 1 個輕量 system hint 提示「無相關工具」） |
| selector 與 registry race（rebuild 中讀取） | `ToolIndex` 內部用 `ArcSwap`（或 `RwLock<Vec<...>>`），rebuild 在 background task，讀取路徑不阻塞 |
| 索引重建時 O(N) | 一次性 + in-place swap，不影響 hot path |
| MCP 熱重連（`POST /api/config/reload`）後工具集變化 | reload 後呼叫 `selector.invalidate()` 觸發背景 rebuild；下一次 select 走新索引（可能瞬間讀到舊索引，下一次呼叫即更新，可接受） |