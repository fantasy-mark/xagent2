# Design: 動態加載 tool schema 的 RAG 篩查與兩階段 LLM 呼叫

## 1. 為什麼選 BM25 而不是 embedding

候選方案：

| 方案 | 優點 | 缺點 | 結論 |
|---|---|---|---|
| **Embedding（向量相似度）** | 語義捕捉強 | 需外部 embedding API（增加延遲、成本、私網部署問題）；需儲存向量；需 ONNX 或 HTTP 客戶端 | **不採用** |
| **LLM 自評分**（再調一次 LLM 給每個 tool 打分） | 零基建 | 又多一次 LLM 呼叫，成本與延遲不划算 | **不採用** |
| **TF-IDF / BM25** | in-memory、無外部依賴、~5ms/查詢、對短文檔表現好 | 對完全同義詞不敏感（無語義） | **採用 MVP** |
| **Jaccard token overlap** | 最簡單 | 不考慮 IDF，罕見 token 應有更高權重卻沒給 | 退化 fallback |
| **自實現 n-gram + BM25 + name boost** | 兼顧 BM25 質量 + tool name 精確命中加成 | 需寫 ~80 行 | **MVP 採用** |

Tool name + description 的特性：

- 短文本（name 5-30 chars、description 50-200 chars）
- 專業術語密集（"generate_echarts", "test_item", "yield"）
- 中英混合（中文 query、英文 tool name）

BM25 的 IDF 對專業術語效果好（罕見詞權重高）。`name_boost` 處理「用戶 query 出現 tool name 子字串時優先排序」。

## 2. 為什麼是「兩階段 LLM 呼叫」而不是「單階段帶 hints」

候選方案：

| 方案 | 流程 | 問題 |
|---|---|---|
| **A. 單階段 + system hint** | 把 top-K tool 的 name+description 當文本塞進 system prompt；LLM 仍然沒有正式 `tools` 字段 | LLM 不知道 tool 的 JSON Schema 細節（required 字段、enum、format）；tool call 容易給錯參數；hook `ToolRegistry.dispatch` 也接不到 tool_call |
| **B. 單階段 + 直接傳 top-K schema** | 第一次 LLM 呼叫就帶篩後的 schema | 這正是「動態加載」的目標；但用戶描述的「下一輪才調用」對應這個：**用戶問題 → RAG → LLM 帶 schema → LLM 調用**。「下一輪」是相對用戶而言（用戶發完問題，等下次看到 tool 結果），不是相對 LLM |
| **C. 兩階段（第一階段無 tools）** | turn 1 第一次 LLM 不帶 tools → 讓 LLM 給出「意圖回應」 → RAG 篩查 → 第二次 LLM 帶 top-K tools → tool_call | 對外契約 turn=1，但內部 2 次 LLM 呼叫；簡單寒暄也會多花一次 LLM 延遲 |
| **D. 兩階段智能路由** | 用啟發式（query 是否含「查/找/什麼/為什麼/怎麼/how/what/why」決定是否走兩階段） | 啟發式脆弱；額外分支 |

**選擇**：方案 B 作為主路徑，方案 C 作為可選策略。

理由：用戶描述的「下一輪才進行工具調用」實際語意是「用戶發問完，不會立刻看到 tool 調用結果；要看 LLM 先處理完 top-10 schema 才決定調哪個」 — 這與「單階段 + 直接傳 top-K schema」對用戶的觀察完全一致，**不**需要兩階段 LLM 呼叫。

但如果選擇「兩階段（方案 C）」的好處是：第一次 LLM 可以生成「更結構化的意圖」（比如"我需要查 build config"），比 raw user query 更適合做 RAG query，從而提高召回。

**最終決定**：MVP 採用**單階段 + 智能 fallback**：

- `RelevanceToolSelector::select(query)` 接收 query（user_input 文字），輸出 top-K schema。
- `agent_runner_loop` 在 turn=K 的 LLM 呼叫：把 selector 結果傳進 `tools` 字段。
- **當 selector 在 relevance 模式下、且 query 太短（< 3 chars）時**，fallback 到 `AllToolsSelector`（避免「你好」也要走篩查的浪費）。這是一個**編碼層**的快速路徑，不是新的 LLM 呼叫。

這個設計：

- 滿足用戶「用戶提問 → RAG 篩查 → top-K 注入 LLM → 下一輪 tool 調用」的全部語意
- 不引入額外 LLM 呼叫
- 對外契約完全兼容既有測試（既有 LLM 收到的仍是 `tools` 字段，只是數量從 N 變 top-K）
- 性能成本：O(N) 一次 < 5ms + prompt token 從 ~10K 縮到 ~1K（**LLM 推理時間減少**）

如果未來實測發現「user query 太短、LLM 不知道做什麼」是個問題，可以再加方案 C 作為「deep mode」opt-in。

## 3. 架構：ToolSelector trait + 兩個實作

```rust
// crates/core/src/tool_selection.rs

pub trait ToolSelector: Send + Sync {
    fn select(&self, registry: &ToolRegistry, query: &QueryCtx) -> Vec<ToolSchema>;
    fn kind(&self) -> &'static str;  // "all" / "relevance"，供 trace 觀測
}

pub struct QueryCtx<'a> {
    pub user_input: &'a str,           // 觸發本輪的用戶問題
    pub injected_hint: Option<&'a str>, // L1/L4 hint，可能含用戶偏好線索
    pub max_k: usize,                   // 注入上限
    pub min_score: f32,                 // 低於此分不注入（0 = 不過濾）
}

pub struct AllToolsSelector;
impl ToolSelector for AllToolsSelector {
    fn select(&self, registry: &ToolRegistry, _query: &QueryCtx) -> Vec<ToolSchema> {
        registry.schemas()  // 既有行為
    }
    fn kind(&self) -> &'static str { "all" }
}

pub struct RelevanceToolSelector {
    index: Arc<ToolIndex>,  // 共享，背景 rebuild
    config: RelevanceConfig,
}
impl ToolSelector for RelevanceToolSelector { /* BM25 + name boost */ }
```

**XAgent 整合**：

```rust
pub struct XAgent {
    // ... 既有字段 ...
    pub tool_selector: Arc<dyn ToolSelector>,
}

impl XAgent {
    pub fn new(...) -> Self {
        Self {
            // ...
            tool_selector: Arc::new(AllToolsSelector),  // 預設：既有行為
            // ...
        }
    }
}
```

**loop_runner 整合**（在每次 LLM 呼叫前）：

```rust
let query = QueryCtx {
    user_input: &history.last().and_then(|m| match m.role {
        Role::User => Some(m.content.as_str()),
        _ => None,
    }).unwrap_or(""),
    injected_hint: if injected.is_empty() { None } else { Some(injected.as_str()) },
    max_k: agent.tool_selector_kind_max_k(),  // 從 config 讀
    min_score: agent.tool_selector_kind_min_score(),
};
let tools = agent.tool_selector.select(&agent.tools, &query);

let req = ChatRequest {
    model: agent.model.clone(),
    messages,
    tools: Some(tools),  // ← 從全量變 top-K
    temperature: Some(0.2),
    max_tokens: Some(4096),
    stream: true,
};
```

**Query 取哪條訊息**：`history` 中最後一條 `Role::User`（在 LLM 觀察下是「用戶最新一條」，因為 assistant / tool 訊息對用戶意圖無新信息）。若無 user 訊息（理論上不會發生），空 query → `AllToolsSelector` 退化。

## 4. ToolIndex 結構

```rust
pub struct ToolIndex {
    /// 已建好索引的 schema 快照（背景 rebuild 替換）
    snapshot: ArcSwap<Vec<IndexedTool>>,
}

struct IndexedTool {
    name: String,                        // 例如 "sdt__generate_echarts"
    server_tag: String,                  // 例如 "sdt"
    basename: String,                    // 例如 "generate_echarts"
    description: String,
    /// token → BM25 TF
    name_tokens: Vec<(String, u32)>,
    desc_tokens: Vec<(String, u32)>,
    name_token_set: HashSet<String>,     // 用於 name_boost 精確命中
    /// BM25 統計（在 rebuild 時一次性算好）
    doc_len: u32,
}

/// 背景 rebuild task：從 registry.schemas() 重建。
/// 使用 ArcSwap 的 store() 做 RCU swap（讀路徑無鎖）。
pub fn rebuild(&self, registry: &ToolRegistry) { ... }
```

**Why `arc-swap`**：`arc-swap` 的 `load()` 是無鎖 atomic，比 `RwLock` 讀路徑快；rebuild 過程中舊 reader 仍可繼續讀舊 snapshot（不阻塞 hot path）。

**Why background rebuild**：MCP reload 後可能有 10-50 個工具要重建，每個工具 BM25 doc_len 計算 < 1ms，總計 < 50ms。同步 rebuild 會讓 hot reload 介面卡頓。

## 5. BM25 計分

簡化版 BM25Okapi（`k1=1.5`, `b=0.75`）：

```
score(D, Q) = Σ_{t ∈ Q} IDF(t) · (tf(t,D) · (k1 + 1)) / (tf(t,D) + k1 · (1 - b + b · |D| / avgdl))
```

其中：

- `tf(t, D)`：tool name 出現次數 × `name_boost` + description 出現次數 × `description_weight`
- `IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)`
- `|D|`：name+description token 總數
- `avgdl`：所有 tool 的平均長度（rebuild 時算）

**tokenize 規則**：

- 小寫化
- 英文：`[a-z0-9_]+` 切詞（保留 `__` 和 `_` 整體作為 token）
- 中文：每個漢字作為 1 個 token（char-level）+ 雙字 n-gram（如「圖表」`["圖表"]`）
- 數字：獨立 token

**name_boost**：當 query token 完全等於某個 tool 的 `basename` 子字串時，BM25 分數 × `name_boost`（預設 3.0）。

**Query 太短**（< 3 chars 或 0 tokens）：`RelevanceToolSelector` 內部 fallback 到 `registry.schemas()`，等於 AllToolsSelector 行為。

## 6. Config 解析

`crates/llm/src/config.rs`：

```rust
#[derive(Debug, Clone, Deserialize, Default)]
pub struct RelevanceConfig {
    #[serde(default)]
    pub enabled: bool,           // 預設 false → 既有行為
    pub top_k: Option<usize>,    // 預設 10
    pub min_score: Option<f32>,  // 預設 0.0
    pub name_boost: Option<f32>, // 預設 3.0
    pub description_weight: Option<f32>, // 預設 1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct ToolsConfig {
    /// 既有欄位：disabled_builtins
    #[serde(default)]
    pub disabled_builtins: Vec<String>,
    /// **新增**：relevance 篩查配置
    #[serde(default)]
    pub relevance: RelevanceConfig,
}
```

**LlmConfig 不變**：`tools` 段放在 `RootConfig.tools`（既有的 `ToolsConfig`），不污染 LlmConfig。

## 7. 啟動 wiring（xagentd）

```rust
// bin/xagentd.rs 啟動時：
let selector: Arc<dyn ToolSelector> = match cfg.tools.relevance.enabled {
    true => {
        let s = RelevanceToolSelector::new(RelevanceConfig {
            top_k: cfg.tools.relevance.top_k.unwrap_or(10),
            min_score: cfg.tools.relevance.min_score.unwrap_or(0.0),
            name_boost: cfg.tools.relevance.name_boost.unwrap_or(3.0),
            description_weight: cfg.tools.relevance.description_weight.unwrap_or(1.0),
        });
        // 啟動時先建一次空索引（此時 MCP 可能尚未註冊工具）
        Arc::new(s)
    }
    false => Arc::new(AllToolsSelector),
};

// 每個 XAgent 構造時：
let agent = XAgent::new(llm, model, system_prompt)
    .with_tool_selector(selector.clone());

// MCP tool 註冊到 registry 後：
mcp_registry.on_tool_added(|registry| {
    selector.invalidate_and_rebuild(registry);
});
```

`with_tool_selector` 是 builder-style（與既有 `with_hook_registry` 一致）。

## 8. Trace 觀測（LangfuseHook）

`LangfuseHook.on_before_turn` 拿到 `BeforeTurnCtx` 時，附加：

- `tools.total`：registry.schemas().len()
- `tools.selected`：篩後 len
- `selector.kind`：`"all"` / `"relevance"`
- `selector.top_k`：注入上限

不增加 Langfuse event 結構，僅 metadata 欄位。

## 9. 為什麼 `injected_prompt` 不作為 query 的一部分

`MemoryInjectionHook` 寫入的 `agent.injected_prompt` 是 L1+L4 摘要，**不**是當前 user query。把它作為 selector 的 query 會引入噪聲（如「過去查過 test_item_summary」會誤篩出 test_item 工具，即使當前用戶問的是天氣）。

但 `injected_hint` 可作為**輕量加成**：當 user query 命中 hint 中的關鍵詞時，hint 中提到的 tool 歷史被加分（屬於 +1 階段，不在 MVP）。

**MVP 範圍**：`QueryCtx.user_input` 是唯一信號；`injected_hint` 字段保留但 MVP 不消費（為未來擴展）。

## 10. 端到端驗證計畫

| 階段 | 測試 |
|---|---|
| Unit | `RelevanceToolSelector::select` 在固定 corpus 上回傳 top-K 正確順序；BM25 計算與 fixture 對齊 |
| Unit | `ToolIndex` rebuild 後 snapshot 切換；舊 reader 仍可讀 |
| Unit | `QueryCtx` 太短時 fallback 到全量 |
| Integration | 啟用 relevance 後，`POST /chat` 抓 LLM 請求 body：第二輪起 `tools.length == top_k`；selector.kind == "relevance" |
| Integration | 關閉 relevance（既有行為）：`tools.length == registry.schemas().len()` |
| E2E | 用戶問「幫我查 build config」→ selector 篩出 `cofa__get_build_config` + `cofa__get_milestone_configuration` + `xsal__query_similar_fa_cases` 等 → 第二輪 LLM tool_call 命中其中一個 |
| E2E | 用戶問「你好」→ selector fallback → 全量 schema（不應誤篩成 0 個） |
| Regression | 既有 `cargo test --workspace` 全綠（relevance 預設關閉，行為不變） |
| Perf | 50 tools × 100 query：selector 平均延遲 < 5ms（P95 < 10ms） |