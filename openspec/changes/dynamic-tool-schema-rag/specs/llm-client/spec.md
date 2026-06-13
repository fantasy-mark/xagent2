## 修改需求
### 需求：ChatRequest.tools 接受任意數量

`ChatRequest.tools` 原本固定是 `Option<Vec<ToolSchema>>`，**修改**：保留型別不變，但**增加**明確語意 — vector 長度可為 0（全部篩掉）、可為任意正整數（篩後剩餘）。`OpenAiCompatibleClient` **必须**正確處理空 vector：

- `tools = Some(vec![])`：序列化為 `"tools": []`（OpenAI 標準行為；LLM 此輪不會主動調用任何 tool）
- `tools = None`：序列化為「無 tools 字段」

**不**對空 vector 做特殊處理；**不**刪除該字段。

#### 場景：空 tools vector 序列化為空陣列

- **当** `ChatRequest.tools = Some(vec![])`
- **那么** `OpenAiCompatibleClient::build_body` 序列化結果**必须**含 `"tools": []`
- **并且** LLM 此輪**不會**主動發起 tool_call

#### 場景：top-K tools 序列化為含 top-K 元素

- **当** `ChatRequest.tools = Some(vec_of_10_tool_schemas)`
- **那么** 序列化結果 `"tools"` 陣列長度**必须** 為 10
- **并且** 每個元素仍維持 OpenAI `{type:"function", function:{name, description, parameters}}` 形狀

### 需求：ChatRequest 不變更 stream 行為

`ChatRequest.tools` 字段的變化**不**得影響 `stream_chat` / `chat` 既有的 SSE 解析邏輯；既有的 `accumulate_tool_call` / `flush_tool_acc` / `parse_response` **必须**維持對 `tool_calls` 陣列的解析契約。

#### 場景：既有 SSE 解析對新 tools 行為

- **当** LLM 在 top-K tools 場景下回應帶 `tool_calls`
- **并且** tool name 在 top-K vector 內
- **那么** 既有的 `accumulate_tool_call` / `flush_tool_acc` 邏輯**不**需改動
- **并且** 既有的 `parse_response` 對 `tool_calls` 陣列解析**不**需改動