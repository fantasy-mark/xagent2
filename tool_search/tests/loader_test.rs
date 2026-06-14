//! 解析 `mcp_tools.json` 的集成测试。

use std::io::Write;

use tool_search::loader::load_tools;
use tool_search::ToolSearchError;

fn write_json(content: &str) -> tempfile::NamedTempFile {
    let mut f = tempfile::NamedTempFile::new().unwrap();
    f.write_all(content.as_bytes()).unwrap();
    f.flush().unwrap();
    f
}

#[test]
fn loads_three_tools_from_two_servers() {
    let json = r#"{
        "generated_at": "2026-01-01T00:00:00Z",
        "total_tools": 3,
        "servers": [
            { "name": "sdt", "tool_count": 2, "tools": [
                { "name": "generate_line_chart", "description": "show trend over time" },
                { "name": "generate_pie_chart",  "description": "share of total" }
            ]},
            { "name": "insight", "tool_count": 1, "tools": [
                { "name": "insight_get_test_item_summary", "description": "yield summary" }
            ]}
        ]
    }"#;
    let f = write_json(json);
    let metas = load_tools(f.path()).expect("should load");
    assert_eq!(metas.len(), 3);
    assert_eq!(metas[0].server, "sdt");
    assert_eq!(metas[0].name, "generate_line_chart");
    assert_eq!(metas[2].server, "insight");
    assert!(metas.iter().all(|m| !m.description.is_empty()));
}

#[test]
fn empty_description_returns_error() {
    let json = r#"{
        "servers": [
            { "name": "sdt", "tools": [
                { "name": "broken", "description": "   " }
            ]}
        ]
    }"#;
    let f = write_json(json);
    let err = load_tools(f.path()).unwrap_err();
    match err {
        ToolSearchError::EmptyDescription { server, name } => {
            assert_eq!(server, "sdt");
            assert_eq!(name, "broken");
        }
        other => panic!("expected EmptyDescription, got {other:?}"),
    }
}

#[test]
fn missing_file_returns_io_error() {
    let err = load_tools("this/path/does/not/exist.json").unwrap_err();
    assert!(matches!(err, ToolSearchError::Io { .. }), "got {err:?}");
}

#[test]
fn malformed_json_returns_json_error() {
    let f = write_json("{ not json");
    let err = load_tools(f.path()).unwrap_err();
    assert!(matches!(err, ToolSearchError::Json(_)), "got {err:?}");
}