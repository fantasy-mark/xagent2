# tool-selection Specification

## Purpose
定義 `ToolSelector` trait 與內建實作（`AllToolsSelector` / `RelevanceToolSelector`），用於在 `XAgent` 構造 `ChatRequest.tools` 時依用戶問題動態篩選注入 LLM 的工具 schema。`AllToolsSelector` 為預設（既有行為向後相容），`RelevanceToolSelector` 用輕量 BM25 + tool name 加權做 top-K 篩選。
## 新增需求
### 需求：ToolSelector trait

`crates_core::ToolSelector` **必须** 是 `Send + Sync` trait，定義兩個方法：

```rust
pub trait ToolSelector: Send + Sync {
    fn select(&self, registry: &ToolRegistry, query: &QueryCtx) -> Vec<ToolSchema>;
    fn kind(&self) -> &'static str;  // "all" 或 "relevance"
}
```

`QueryCtx<'a>` **必须** 包含：
- `user_input: &'a str`：當前用戶訊息文字（觸發本輪的查詢）
- `injected_hint: Option<&'a str>`：L1/L4 注入的 hint（**MVP 不消費**，字段保留供未來擴展）
- `max_k: usize`：注入 LLM 的 schema 上限
- `min_score: f32`：低於此分的工具不注入（0.0 = 全保留 top_k）

`XAgent` **必须** 持有 `tool_selector: Arc<dyn ToolSelector>` 字段；`XAgent::new(...)` 預設構造 `Arc::new(AllToolsSelector)`，**不**影響既有行為。

#### 場景：AllToolsSelector 維持既有行為

- **当** `XAgent` 使用預設 selector
- **并且** `ToolRegistry` 含 50 個 tool schema
- **那么** `select()` 回傳**全部** 50 個 schema（與 `registry.schemas()` 完全相同）
- **并且** `kind()` 回 `"all"`

#### 場景：QueryCtx 為空字串時仍正常運作

- **当** `QueryCtx.user_input = ""`
- **那么** 任何 selector 實作**不得** panic；`AllToolsSelector` 回全量；`RelevanceToolSelector` 走「query 太短」fallback 路徑

### 需求：AllToolsSelector

`AllToolsSelector` **必须** 在 `select()` 中直接回傳 `registry.schemas()` 的完整 vector（**不**做排序改動，**不**截斷）。**不**消費 `QueryCtx` 任何字段。

`AllToolsSelector` **必须** 是 zero-sized type（`pub struct AllToolsSelector;`），無字段、無 IO、無狀態。

#### 場景：AllToolsSelector 與 registry.schemas() 等價

- **当** 註冊 3 個 tool 到 registry
- **并且** 呼叫 `AllToolsSelector.select(&registry, &any_query)`
- **那么** 回傳 vector **必须**與 `registry.schemas()` **逐元素相等**（順序、內容、數量）

### 需求：RelevanceToolSelector BM25 篩查

`RelevanceToolSelector` **必须** 用輕量 BM25 (`k1=1.5`, `b=0.75`) 對每個候選 tool 計分，並**按分數降冪**取 top-`max_k` 個。

分數公式：

```
score(D, Q) = Σ_{t ∈ Q} IDF(t) · (tf(t,D) · (k1 + 1)) / (tf(t,D) + k1 · (1 - b + b · |D| / avgdl))
```

其中：

- `tf(t, D) = name_occurrences(t, D) · name_boost + desc_occurrences(t, D) · description_weight`
- `name_boost` 預設 3.0；`description_weight` 預設 1.0
- `|D|` = `name` + `description` token 總數；`avgdl` 為所有 tool 的平均
- `IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)`（N = corpus size, df = doc frequency）

#### 場景：BM25 top-K 篩出最相關工具

- **当** corpus 含 5 個 tool（"generate_bar_chart" / "generate_pie_chart" / "test_item_summary" / "build_config" / "user_list"）
- **并且** query = "幫我生成柱狀圖"
- **那么** `select()` 回傳 **必须**以 `generate_bar_chart` 為 top-1
- **并且** 回傳 vector 長度 ≤ `max_k`

#### 場景：name_boost 優先於 description 匹配

- **当** tool A 的 name 含 token "chart" 但 description 不含；tool B 的 description 含 token "chart" 多次但 name 不含
- **并且** query = "chart"
- **那么** tool A **必须**排在 tool B 之前（因 name_boost ≥ 1）

#### 場景：min_score 過濾掉低分工具

- **当** `min_score = 0.5`
- **并且** 某 tool BM25 分數 = 0.3
- **那么** 該 tool **不**應出現在 select() 回傳 vector 中
- **并且** 若過濾後 vector 為空，select() **必须**回傳 top-1（不論分數），避免 LLM 拿到空 tools 列表

### 需求：Query 太短 fallback

`RelevanceToolSelector` **必须** 在 `QueryCtx.user_input` 經 tokenize 後 token 數 < 3 時，**不**走 BM25 篩查，而是直接回傳 `registry.schemas()`（等同 `AllToolsSelector` 行為）。

#### 場景：「你好」觸發 fallback

- **当** `user_input = "你好"`
- **并且** registry 含 50 個 tool
- **那么** `select()` **必须**回傳全部 50 個 schema（**不**誤篩為 0 個）
- **并且** `kind()` 仍回 `"relevance"`（selector 類型不變，僅觸發 fallback 分支）

#### 場景：英文短 query 同樣 fallback

- **当** `user_input = "hi"`
- **并且** tokenize 後 = `["hi"]`（1 個 token）
- **那么** 走 fallback，回傳全量

### 需求：ToolIndex 背景 rebuild

`ToolIndex` **必须** 內部用 `arc_swap::ArcSwap<Vec<IndexedTool>>` 儲存索引快照，使讀路徑（`select()`）無鎖 atomic。

`ToolIndex::rebuild(schemas: &[ToolSchema])` **必须** 在 caller 提供的 `tokio::task::spawn_blocking` 或獨立 task 內執行（**不**阻塞 hot path），完成後 `arc_swap.store(new_snapshot)` 一次性替換舊 reader 的引用。

讀路徑（`snapshot()`）**必须** 為 `O(1)` atomic load，**不**持任何鎖。

#### 場景：rebuild 中舊 reader 仍可讀舊 snapshot

- **当** reader A 持有 `Arc<Vec<IndexedTool>>` 的舊引用
- **并且** 背景 task 觸發 `rebuild()` 並 store 新 snapshot
- **那么** reader A **继续**用舊 snapshot 計分；**不**會 panic / 阻塞
- **并且** 下一次 reader A 重新 `snapshot()` 時拿到新 snapshot

#### 場景：MCP reload 後索引更新

- **当** `POST /api/config/reload` 觸發 MCP 工具集變化（新增 / 移除 / 改名）
- **并且** 呼叫 `selector.invalidate_and_rebuild(&registry)`
- **那么** 背景 task **必须** 用新的 `registry.schemas()` 重建索引
- **并且** 重建期間 select() 仍可服務（用舊索引）；重建完成後下一次 select() 用新索引

### 需求：Tokenize 規則

`tokenize(input: &str) -> Vec<String>` **必须** 按以下規則切詞：

1. 小寫化（ASCII `A-Z` → `a-z`）
2. 英文：`[a-z0-9_]+` 切詞（保留 `_` 與 `__` 整體作為單一 token）
3. 中文：每個漢字作為 1 個 token + 相鄰雙字 n-gram（如「圖表」 → `["圖", "表", "圖表"]`）
4. 數字：作為獨立 token，與英文 token 同處理

回傳 vector **不**含空字串、**不**含 stopword。

#### 場景：英文 tokenize

- **当** input = "Generate Bar Chart"
- **那么** tokenize 回傳**必须**包含 `["generate", "bar", "chart"]`（順序無要求，但 token 集合一致）

#### 場景：中文 tokenize 含雙字 n-gram

- **当** input = "生成柱狀圖"
- **那么** tokenize 回傳**必须**包含 `["生", "成", "柱", "狀", "圖", "生成", "成柱", "柱狀", "狀圖"]`

#### 場景：tool basename 含底線

- **当** input = "generate_bar_chart"
- **那么** tokenize 回傳 `["generate_bar_chart"]`（單一 token），**不**切成 `["generate", "bar", "chart"]`
- **并且** 配合 `name_boost` 可被精確命中

### 需求：Config 銜接

`RelevanceConfig` **必须** 從 `config.toml` 的 `[tools.relevance]` 段解析，支援字段：

| 字段 | 類型 | 預設 | 說明 |
|---|---|---|---|
| `enabled` | bool | `false` | 是否啟用 `RelevanceToolSelector` |
| `top_k` | usize | `10` | 注入 LLM 的 schema 上限 |
| `min_score` | f32 | `0.0` | 低於此分不注入（0 = 全保留 top_k） |
| `name_boost` | f32 | `3.0` | tool_name 命中 token 的權重加成 |
| `description_weight` | f32 | `1.0` | description token 權重 |

**所有字段 `Option<...>`**，缺字段走預設；缺整段等同 `enabled = false`（既有行為）。

#### 場景：未配置 `[tools.relevance]`

- **当** `config.toml` 完全沒有 `[tools.relevance]` 段
- **那么** `enabled` 為 `false`，xagentd 啟動時構造 `Arc<AllToolsSelector>`
- **并且** 所有既有測試不通過任何修改即可通過

#### 場景：顯式啟用 relevance

- **当** `config.toml` 含：
  ```toml
  [tools.relevance]
  enabled = true
  top_k = 10
  ```
- **那么** xagentd 啟動時構造 `Arc<RelevanceToolSelector>`，預建空索引
- **并且** MCP 工具註冊後背景 rebuild

### 需求：selector 與 MCP 註冊的銜接

`RelevanceToolSelector` **必须** 暴露 `invalidate_and_rebuild(registry: &ToolRegistry)` 方法，觸發**背景** rebuild task。

xagentd **必须** 在 MCP tool 註冊到 `ToolRegistry` 之後（即每個 MCP server `initialize + tools/list` 完成後）呼叫上述方法。

xagentd **必须** 在 `POST /api/config/reload` 成功後再次呼叫上述方法。

#### 場景：MCP 啟動後首次 rebuild

- **当** xagentd 啟動，4 個 MCP server 全部完成 `initialize + tools/list`，共註冊 54 個 tool
- **并且** 4 個 server 都呼叫 `selector.invalidate_and_rebuild(&registry)`
- **那么** 背景 task 重建索引後，下一次 `select()` 拿到 54 個 tool 的完整索引
- **并且** 重建期間若有 select() 請求，**不**會被阻塞（用舊索引或空索引）

#### 場景：MCP reload 後增量更新

- **当** `POST /api/config/reload` 後 MCP 工具從 54 個變 60 個（新增 6 個）
- **并且** 呼叫 `invalidate_and_rebuild`
- **那么** 重建後索引含 60 個 tool；下次 select() 篩查基於新 corpus