## 修改需求
### 需求：XAgent.llm_stream 透過 ToolSelector 注入 tools

`XAgent::llm_stream` **修改**：原本直接 `tools: Some(self.tools_schema())`（全量 schema），**必须**改為透過 `ToolSelector::select(&self.tools, &query)` 動態產生：

```rust

```rust
let query = QueryCtx {
    user_input: history_last_user_content(&messages),
    injected_hint: if !self.injected_prompt.read().is_empty() {
        Some(self.injected_prompt.read().as_str())
    } else { None },
    max_k: self.tool_selector.max_k_hint(),
    min_score: self.tool_selector.min_score_hint(),
};
let tools = self.tool_selector.select(&self.tools, &query);
```

`XAgent` **新增字段** `tool_selector: Arc<dyn ToolSelector>`，預設 `Arc::new(AllToolsSelector)`。

`XAgent::new(...)` **不變**：預設行為（AllToolsSelector）下既有測試不通過任何修改即可通過。

`XAgent::with_tool_selector(selector: Arc<dyn ToolSelector>) -> Self` **新增**：builder-style 替換 selector，與既有 `with_hook_registry` 同形狀。

`ToolSelector` **新增 trait 方法** `max_k_hint() -> usize` 與 `min_score_hint() -> f32`：給 `XAgent` 用於構造 `QueryCtx`。預設實作：

- `AllToolsSelector::max_k_hint()` = `usize::MAX`（不限）
- `AllToolsSelector::min_score_hint()` = `0.0`
- `RelevanceToolSelector::max_k_hint()` = 構造時傳入的 `top_k`
- `RelevanceToolSelector::min_score_hint()` = 構造時傳入的 `min_score`

#### 場景：AllToolsSelector 下 LLM 仍收到全量 schema

- **当** `XAgent` 用預設 `AllToolsSelector`，registry 含 50 個 tool
- **并且** 觸發 `llm_stream(messages)`
- **那么** 傳入 `ChatRequest.tools` 的 vector 長度**必须** 為 50（與既有 `tools_schema()` 完全相同）
- **并且** 既有 200+ 測試不通過任何修改即可通過

#### 場景：RelevanceToolSelector 下 LLM 收到 top-K schema

- **当** `XAgent` 注入 `RelevanceToolSelector { top_k: 10 }`
- **并且** registry 含 50 個 tool，user_input = "查 build config"
- **那么** `ChatRequest.tools` 的 vector 長度**必须** ≤ 10
- **并且** vector 內**必须**包含 `cofa__get_build_config`（score 最高）
- **并且** vector 內**不**應包含 `sdt__generate_echarts`（score 最低）

### 需求：query 取自 history 最後一條 User 訊息

`XAgent::llm_stream` 在構造 `QueryCtx` 時，`user_input` **必须**取自**當次**傳入的 `messages` vector 中最後一條 `Role::User` 訊息的 `content` 字段。

若 messages 中無 `Role::User` 訊息（理論上不會發生，因 `agent_runner_loop` 在調用前必定 push user_input），`user_input` 取空字串 `""`，selector 走 fallback。

#### 場景：history 含多輪時取最後一條 user

- **当** messages = `[system, user("你好"), assistant, tool, user("查 build config")]`
- **那么** `QueryCtx.user_input` **必须** = `"查 build config"`
- **并且** selector 篩查基於「查 build config」而非「你好」

#### 場景：messages 無 user 訊息（fallback）

- **当** messages 不含 `Role::User`（極端測試 case）
- **那么** `QueryCtx.user_input` = `""`，selector 走 fallback
- **并且** `llm_stream` **不** panic

### 需求：LangfuseHook 觀測 selector 資訊

`LangfuseHook.on_before_turn` **必须** 在 Langfuse trace metadata 中附帶：

- `tools.total`: `registry.schemas().len()`
- `tools.selected`: 本輪 selector 篩後的 vector 長度
- `selector.kind`: `"all"` 或 `"relevance"`
- `selector.top_k`: 注入上限

**不**新增 Langfuse event 結構，僅 metadata 欄位。

#### 場景：trace metadata 含 4 個 selector 字段

- **当** LangfuseHook 觸發 `on_before_turn`
- **并且** selector = `RelevanceToolSelector { top_k: 10 }`，corpus = 50 個 tool，user_input = "查 build config"
- **并且** 篩後 vector = 10 個 tool
- **那么** Langfuse trace metadata **必须**含 `tools.total=50`、`tools.selected=10`、`selector.kind="relevance"`、`selector.top_k=10`

#### 場景：AllToolsSelector trace metadata

- **当** selector = `AllToolsSelector`（預設）
- **并且** corpus = 50 個 tool
- **那么** Langfuse trace metadata **必须**含 `tools.total=50`、`tools.selected=50`、`selector.kind="all"`、`selector.top_k=<usize::MAX>`