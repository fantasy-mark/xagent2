//! 解析 `mcp_tools.json` → `Vec<ToolMeta>`。

use std::path::Path;

use serde::Deserialize;

use crate::error::ToolSearchError;

/// 一条工具的静态元数据（不含嵌入向量）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolMeta {
    pub server: String,
    pub name: String,
    pub description: String,
}

/// `mcp_tools.json` 顶层结构。
#[derive(Debug, Deserialize)]
pub struct ToolsFile {
    #[allow(dead_code)]
    pub generated_at: Option<String>,
    #[allow(dead_code)]
    pub source: Option<String>,
    #[allow(dead_code)]
    pub total_tools: Option<usize>,
    pub servers: Vec<ServerEntry>,
}

#[derive(Debug, Deserialize)]
pub struct ServerEntry {
    pub name: String,
    #[allow(dead_code)]
    pub tool_count: Option<usize>,
    pub tools: Vec<ToolEntry>,
}

#[derive(Debug, Deserialize)]
pub struct ToolEntry {
    pub name: String,
    pub description: String,
}

/// 从磁盘加载并解析工具列表。
///
/// - 任一工具 `description` 为空字符串或被 JSON 反序列化为空时返回 [`ToolSearchError::EmptyDescription`]。
/// - I/O 错误携带路径信息以便调试。
pub fn load_tools<P: AsRef<Path>>(path: P) -> Result<Vec<ToolMeta>, ToolSearchError> {
    let path_ref = path.as_ref();
    let bytes = std::fs::read(path_ref).map_err(|e| ToolSearchError::Io {
        path: path_ref.display().to_string(),
        source: e,
    })?;
    let file: ToolsFile = serde_json::from_slice(&bytes)?;
    let mut out = Vec::with_capacity(file.servers.iter().map(|s| s.tools.len()).sum());
    for server in file.servers {
        for tool in server.tools {
            if tool.description.trim().is_empty() {
                return Err(ToolSearchError::EmptyDescription {
                    server: server.name.clone(),
                    name: tool.name.clone(),
                });
            }
            out.push(ToolMeta {
                server: server.name.clone(),
                name: tool.name,
                description: tool.description,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_minimal_json() {
        let json = r#"{
            "servers": [
                { "name": "s1", "tools": [
                    { "name": "t1", "description": "d1" },
                    { "name": "t2", "description": "d2" }
                ]}
            ]
        }"#;
        let v: ToolsFile = serde_json::from_str(json).unwrap();
        assert_eq!(v.servers.len(), 1);
        assert_eq!(v.servers[0].tools.len(), 2);
    }
}