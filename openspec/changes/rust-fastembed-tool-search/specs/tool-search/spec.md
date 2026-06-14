## 新增需求

### 需求:工具索引加载
系统必须能够从 `mcp_tools.json` 加载工具列表，并将每条工具的 `name` + `description`（按 `server::name` 作为稳定键去重）作为待嵌入文本。

#### 场景:成功解析 54 条工具
- **当** 使用仓库根目录的 `mcp_tools.json` 调用 `ToolIndex::load`
- **那么** 索引包含恰好 54 条工具条目，且每条暴露 `server`、`name`、`description` 三个字段

#### 场景:缺少 description 字段
- **当** 工具条目缺失 `description` 或 `description` 为空字符串
- **那么** `ToolIndex::load` 必须返回错误，且该条目不进入索引

#### 场景:文件不存在
- **当** `mcp_tools.json` 路径不存在
- **那么** `ToolIndex::load` 必须返回包含路径信息的 I/O 错误

### 需求:嵌入模型选择
系统必须使用 `fastembed-rs` 的稠密文本嵌入模型，将每条工具描述映射为一个固定维度向量；默认模型必须能够在 CPU 上离线运行，且无需任何远端 API。

#### 场景:首次构建索引
- **当** 首次调用 `ToolIndex::load` 且本地 `models/` 缓存为空
- **那么** 系统必须从嵌入模型来源下载模型权重到 `models/` 后再进行嵌入，禁止静默失败

#### 场景:二次加载命中缓存
- **当** `models/` 已存在目标模型权重
- **那么** 系统必须直接复用本地缓存，不发起任何网络请求

### 需求:top-k 语义检索
系统必须支持给定用户查询字符串，返回与之余弦相似度最高的 top-k 个工具。

#### 场景:返回 top-k 结果
- **当** 用户调用 `ToolIndex::search("query text", 5)`
- **那么** 系统必须按相似度降序返回至多 5 条 `Match { server, name, description, score }`

#### 场景:k 大于工具总数
- **当** 用户请求的 `k` 大于已索引工具总数 N
- **那么** 系统必须返回全部 N 条结果而不是 N+1 条或越界错误

#### 场景:k 等于 0 或为空查询
- **当** `k == 0` 或查询字符串 trim 后为空
- **那么** 系统必须返回空 `Vec`，禁止 panic

#### 场景:分数单调递减
- **当** 任意成功查询返回结果列表
- **那么** 列表中相邻条目的 `score` 必须单调非递增

### 需求:CLI search 子命令
二进制 `tool_search` 必须提供 `search` 子命令，从命令行参数读取 query 和 k，向 stdout 输出 JSON 结果。

#### 场景:基本调用
- **当** 用户执行 `tool_search search --query "show me sales trends" --k 3`
- **那么** stdout 必须输出合法 JSON 数组，长度 ≤ 3，每条元素包含 `server`、`name`、`description`、`score`（f64）字段

#### 场景:未指定 k
- **当** 用户省略 `--k`
- **那么** 系统必须使用默认 `k=5`

#### 场景:JSON 输出可被 jq 解析
- **当** 将 stdout 通过管道传给 `jq '.[0].name'`
- **那么** 命令必须成功退出且输出一个工具名字符串

### 需求:模型与产物可复现
同一份 `mcp_tools.json` 与同一嵌入模型版本必须产生一致的 top-k 排序与分数（浮点机器 epsilon 容差除外）。

#### 场景:同输入同输出
- **当** 在同一台机器上以相同参数两次调用 `ToolIndex::search`
- **那么** 返回结果顺序与分数必须完全一致（位级相等）