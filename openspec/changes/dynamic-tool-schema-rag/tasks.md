# Tasks

## 1. ToolSelector trait 骨架

- [ ] 1.1 新檔 `crates/core/src/tool_selection.rs`
  - `pub trait ToolSelector: Send + Sync { fn select(&self, &ToolRegistry, &QueryCtx) -> Vec<ToolSchema>; fn kind(&self) -> &'static str; }`
  - `pub struct QueryCtx<'a> { user_input: &'a str; injected_hint: Option<&'a str>; max_k: usize; min_score: f32; }`
  - `pub struct AllToolsSelector;` 實作（直接回 `registry.schemas()`）
- [ ] 1.2 `crates/core/src/lib.rs` 加 `pub mod tool_selection;` 並 re-export
- [ ] 1.3 unit test：`AllToolsSelector` 回傳與 `registry.schemas()` 相同的 vector

## 2. ToolIndex + BM25 tokenize

- [ ] 2.1 `IndexedTool` 結構（name / server_tag / basename / description / tokens / doc_len）
- [ ] 2.2 `tokenize(input: &str) -> Vec<String>` 實作：英文 `[a-z0-9_]+` + 中文 char-level + 雙字 n-gram
- [ ] 2.3 `ToolIndex` 結構：內部 `arc_swap::ArcSwap<Vec<IndexedTool>>`
- [ ] 2.4 `ToolIndex::rebuild(schemas: &[ToolSchema])`：tokenize + 計算 doc_len + BM25 統計（avgdl / df）
- [ ] 2.5 `ToolIndex::snapshot() -> &[IndexedTool]`：arc-swap load
- [ ] 2.6 unit test：固定 corpus（5 個虛擬 tool）tokenize 結果與 fixture 對齊

## 3. RelevanceToolSelector 實作

- [ ] 3.1 `pub struct RelevanceToolSelector { index: Arc<ToolIndex>; config: RelevanceConfig; }`
- [ ] 3.2 `RelevanceConfig { top_k: usize; min_score: f32; name_boost: f32; description_weight: f32; }`
- [ ] 3.3 `RelevanceToolSelector::select`：query tokenize → BM25 計分 → name_boost 加成 → 取 top-K → 過濾 min_score
- [ ] 3.4 Query 太短（< 3 chars 或 0 token）→ fallback 回 `registry.schemas()`（= AllToolsSelector 語意）
- [ ] 3.5 `ToolIndex::invalidate_and_rebuild(registry: &ToolRegistry)`：background tokio task rebuild
- [ ] 3.6 unit test：固定 corpus + query「生成柱狀圖」→ top-1 = 包含 `bar_chart` 的 tool
- [ ] 3.7 unit test：query「hello」（無相關工具）→ fallback 回全量
- [ ] 3.8 unit test：name_boost 生效（query 包含完整 tool basename 時分數高於 description 匹配）

## 4. XAgent 整合

- [ ] 4.1 `XAgent` 加 `pub tool_selector: Arc<dyn ToolSelector>` 字段（預設 `Arc::new(AllToolsSelector)`）
- [ ] 4.2 `XAgent::new(...)` 內初始化 `tool_selector`
- [ ] 4.3 新增 `XAgent::with_tool_selector(selector: Arc<dyn ToolSelector>) -> Self` builder
- [ ] 4.4 `XAgent::llm_stream` 內：構造 `QueryCtx`（user_input 取 history 最後一條 Role::User 的 content；max_k/min_score 從 selector config 讀）→ `let tools = self.tool_selector.select(&self.tools, &query);` → 傳進 `ChatRequest.tools`
- [ ] 4.5 unit test：注入 `RelevanceToolSelector` mock 後，`llm_stream` 呼叫時 `ChatRequest.tools` 是篩後結果而非全量

## 5. loop_runner 整合

- [ ] 5.1 `agent_runner_loop` 內構造 `QueryCtx`（`user_input` 取 `user_input.content`；`injected_hint` 取 `agent.injected_prompt`；max_k/min_score 由 worker 從 config 注入）
- [ ] 5.2 既有測試不變（`AllToolsSelector` 預設下行為完全相同）
- [ ] 5.3 新測試：mock 一個「只回 top-K」的 selector → 驗證 LLM 收到的 `tools` 字段是篩後結果
- [ ] 5.4 新測試：query 為空字串 → 走 selector fallback → LLM 收到全量

## 6. Config 解析

- [ ] 6.1 `crates/llm/src/config.rs` `ToolsConfig` 加 `pub relevance: RelevanceConfig` 字段（`#[serde(default)]`）
- [ ] 6.2 `RelevanceConfig` 加 5 個可選字段（`enabled`, `top_k`, `min_score`, `name_boost`, `description_weight`），全部 `Option<...>`，預設 None
- [ ] 6.3 unit test：`toml::from_str` 解析 `[tools.relevance]` 段成功
- [ ] 6.4 unit test：缺整段 / 缺字段都等同 default（不 panic）

## 7. xagentd 啟動 wiring

- [ ] 7.1 `bin/xagentd.rs` 啟動時讀 `cfg.tools.relevance.enabled`
- [ ] 7.2 啟用 → 構造 `Arc<RelevanceToolSelector>` + 預建空索引
- [ ] 7.3 未啟用 → 構造 `Arc<AllToolsSelector>`（既有行為）
- [ ] 7.4 注入 `XAgent::with_tool_selector(...)`：所有 worker 共享同一個 `Arc`
- [ ] 7.5 MCP tool 註冊 hook（`on_tool_added`）→ 呼叫 `selector.invalidate_and_rebuild(&registry)`
- [ ] 7.6 MCP reload (`POST /api/config/reload`) 後 → 重新呼叫 `invalidate_and_rebuild`

## 8. LangfuseHook trace 觀測

- [ ] 8.1 `LangfuseHook.on_before_turn` 從 `BeforeTurnCtx` 讀不到 selector 信息；改由 `agent.tool_selector.kind()` 在 hook 註冊時 capture 到 `LangfuseHook` 字段（每個 XAgent 一份）
- [ ] 8.2 Langfuse metadata 加：`tools.total` / `tools.selected` / `selector.kind` / `selector.top_k`
- [ ] 8.3 unit test：mock `LangfuseHook` 觀測 metadata 包含上述 4 個字段

## 9. 端到端驗證

- [ ] 9.1 `cargo test --workspace` 全綠（含既有 200+ 測試 + 新增 ~20 個）
- [ ] 9.2 `cargo clippy --workspace -- -D warnings` 全綠
- [ ] 9.3 整合測試：臨時構造 XAgent + `RelevanceToolSelector` + `ScriptedLlm`（捕獲 `ChatRequest.tools`），驗證：
  - 用戶問「查 build config」→ `ChatRequest.tools` 內含 `cofa__get_build_config` / `cofa__get_milestone_configuration` / `xsal__query_similar_fa_cases`，不含 `sdt__generate_echarts`
  - 用戶問「你好」→ `ChatRequest.tools` 回全量（fallback 觸發）
  - `tool_count` ≤ `top_k`
- [ ] 9.4 perf 測試：50 tools × 100 query，`RelevanceToolSelector::select` 平均 < 5ms
- [ ] 9.5 `openspec-cn validate dynamic-tool-schema-rag --strict` 通過

## 10. Archive

- [ ] 10.1 將 `tasks.md` 全部項目勾選為 `[x]`
- [ ] 10.2 `openspec-cn archive dynamic-tool-schema-rag --yes`
- [ ] 10.3 `docs(openspec): archive dynamic-tool-schema-rag` commit

## 關鍵檔案

- `crates/core/src/tool_selection.rs`（**新檔**）
- `crates/core/src/agent.rs`
- `crates/core/src/loop_runner.rs`
- `crates/llm/src/config.rs`
- `crates/obs/src/langfuse.rs`
- `bin/xagentd.rs`
- `openspec/specs/agent-core/spec.md`
- `openspec/specs/tool-selection/spec.md`（**新檔**）
- `openspec/specs/llm-client/spec.md`