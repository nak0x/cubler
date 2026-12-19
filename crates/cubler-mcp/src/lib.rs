//! # cubler-mcp
//!
//! A dependency-light [Model Context Protocol](https://modelcontextprotocol.io) server
//! speaking JSON-RPC 2.0 over stdio (one JSON message per line).
//!
//! Every MCP tool maps 1:1 onto a [`cubler_engine::Command`]: the tool name is the
//! command's `cmd` tag and the tool arguments are the command's fields. So adding an
//! engine command and a row in [`tools::TOOLS`] is all it takes to expose it to agents.
//!
//! stdout carries protocol messages only; logs go to stderr.

pub mod tools;

use cubler_engine::scenario::Scenario;
use cubler_engine::{Command, Engine};
use serde_json::{Map, Value, json};

/// MCP protocol revisions this server understands, newest first.
pub const SUPPORTED_PROTOCOL_VERSIONS: &[&str] = &["2025-06-18", "2025-03-26", "2024-11-05"];

const INSTRUCTIONS: &str = "cubler voxel engine. Coordinates are integer voxels, Y up. \
Start with `info`, then `generate` terrain or `fill`/`set_block`, inspect with `region`, \
`raycast` and `get_block`, simulate with `spawn_body` + `step`, and check rendering with \
`render_caps`/`configure_render`/`render_frame`. Use `run_commands` to batch many commands \
in one call.";

#[derive(Debug)]
pub struct McpServer {
    pub engine: Engine,
}

impl McpServer {
    pub fn new(engine: Engine) -> Self {
        Self { engine }
    }

    /// Handles one JSON-RPC message. Returns `None` for notifications.
    pub fn handle(&mut self, msg: &Value) -> Option<Value> {
        let id = msg.get("id").cloned();
        let method = msg
            .get("method")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let params = msg.get("params").cloned().unwrap_or(Value::Null);
        let id = id?; // Notifications (no id) never get a response.
        let result = match method {
            "initialize" => Ok(self.initialize(&params)),
            "ping" => Ok(json!({})),
            "tools/list" => Ok(json!({ "tools": tools::list() })),
            "tools/call" => self.call_tool(&params),
            _ => Err((-32601, format!("method not found: {method}"))),
        };
        Some(match result {
            Ok(result) => json!({ "jsonrpc": "2.0", "id": id, "result": result }),
            Err((code, message)) => {
                json!({ "jsonrpc": "2.0", "id": id, "error": { "code": code, "message": message } })
            }
        })
    }

    fn initialize(&self, params: &Value) -> Value {
        let requested = params
            .get("protocolVersion")
            .and_then(Value::as_str)
            .unwrap_or_default();
        let version = SUPPORTED_PROTOCOL_VERSIONS
            .iter()
            .find(|v| **v == requested)
            .copied()
            .unwrap_or(SUPPORTED_PROTOCOL_VERSIONS[0]);
        json!({
            "protocolVersion": version,
            "capabilities": { "tools": { "listChanged": false } },
            "serverInfo": { "name": "cubler-mcp", "version": env!("CARGO_PKG_VERSION") },
            "instructions": INSTRUCTIONS,
        })
    }

    fn call_tool(&mut self, params: &Value) -> Result<Value, (i64, String)> {
        let name = params
            .get("name")
            .and_then(Value::as_str)
            .ok_or((-32602, "missing tool name".to_string()))?;
        if !tools::TOOLS.iter().any(|t| t.name == name) {
            return Err((-32602, format!("unknown tool: {name}")));
        }
        let args = match params.get("arguments") {
            Some(Value::Object(m)) => m.clone(),
            None | Some(Value::Null) => Map::new(),
            Some(_) => return Err((-32602, "arguments must be an object".to_string())),
        };
        // Tool execution errors are reported in the result (isError) so the agent can
        // read them and self-correct, per the MCP spec.
        Ok(match self.run_tool(name, args) {
            Ok(value) => tool_result(value, false),
            Err(message) => tool_result(json!({ "error": message }), true),
        })
    }

    fn run_tool(&mut self, name: &str, args: Map<String, Value>) -> Result<Value, String> {
        if name == "run_scenario" {
            let scenario: Scenario = serde_json::from_value(Value::Object(args))
                .map_err(|e| format!("invalid scenario: {e}"))?;
            // Scenarios run on a fresh engine so they are reproducible and leave the live one alone.
            let report = cubler_engine::scenario::run(&mut Engine::headless(), &scenario);
            return serde_json::to_value(report).map_err(|e| e.to_string());
        }
        if name == "run_commands" {
            let cmds = args
                .get("commands")
                .and_then(Value::as_array)
                .ok_or("`commands` must be an array of command objects")?;
            let mut results = Vec::with_capacity(cmds.len());
            for (i, c) in cmds.iter().enumerate() {
                match self.run_command(c.clone()) {
                    Ok(v) => results.push(v),
                    Err(e) => {
                        return Err(format!(
                            "command #{i} failed: {e} (earlier commands were applied)"
                        ));
                    }
                }
            }
            return Ok(json!({ "results": results }));
        }
        let mut obj = args;
        obj.insert("cmd".into(), Value::String(name.into()));
        self.run_command(Value::Object(obj))
    }

    fn run_command(&mut self, value: Value) -> Result<Value, String> {
        let cmd: Command =
            serde_json::from_value(value).map_err(|e| format!("invalid arguments: {e}"))?;
        self.engine.execute(cmd).map_err(|e| e.to_string())
    }
}

fn tool_result(mut value: Value, is_error: bool) -> Value {
    // Images (screenshots) go out as MCP image content so the agent can look at them.
    let image = value.as_object_mut().and_then(|o| o.remove("png_base64"));
    if let Some(Value::String(data)) = image {
        let text = serde_json::to_string(&value).unwrap_or_default();
        return json!({
            "content": [
                { "type": "image", "data": data, "mimeType": "image/png" },
                { "type": "text", "text": text },
            ],
            "structuredContent": value,
            "isError": is_error,
        });
    }
    let text = serde_json::to_string(&value).unwrap_or_default();
    // `structuredContent` must be an object; wrap arrays/scalars.
    let structured = if value.is_object() {
        value
    } else {
        json!({ "result": value })
    };
    json!({
        "content": [{ "type": "text", "text": text }],
        "structuredContent": structured,
        "isError": is_error,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn call(s: &mut McpServer, name: &str, args: Value) -> Value {
        let msg = json!({"jsonrpc": "2.0", "id": 1, "method": "tools/call",
                         "params": {"name": name, "arguments": args}});
        s.handle(&msg).unwrap()["result"].clone()
    }

    #[test]
    fn initialize_negotiates_version() {
        let mut s = McpServer::new(Engine::headless());
        let r = s
            .handle(&json!({"jsonrpc":"2.0","id":0,"method":"initialize","params":{"protocolVersion":"2025-03-26"}}))
            .unwrap();
        assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
        assert!(
            s.handle(&json!({"jsonrpc":"2.0","method":"notifications/initialized"}))
                .is_none()
        );
    }

    #[test]
    fn every_tool_has_an_object_schema() {
        for t in tools::list() {
            assert_eq!(t["inputSchema"]["type"], "object", "{}", t["name"]);
        }
    }

    #[test]
    fn set_and_get_block_via_tools() {
        let mut s = McpServer::new(Engine::headless());
        let r = call(
            &mut s,
            "set_block",
            json!({"pos": [1, 2, 3], "block": "sand"}),
        );
        assert_eq!(r["isError"], false);
        let r = call(&mut s, "get_block", json!({"pos": [1, 2, 3]}));
        assert_eq!(r["structuredContent"]["block"], "sand");
    }

    #[test]
    fn bad_arguments_are_tool_errors_not_protocol_errors() {
        let mut s = McpServer::new(Engine::headless());
        let r = call(&mut s, "set_block", json!({"pos": "nope"}));
        assert_eq!(r["isError"], true);
    }

    #[test]
    fn screenshot_returns_image_content() {
        let mut s = McpServer::new(Engine::headless());
        call(&mut s, "generate", json!({"terrain": "flat", "radius": 16}));
        let r = call(&mut s, "screenshot", json!({"width": 32, "height": 16}));
        assert_eq!(r["content"][0]["type"], "image");
        assert_eq!(r["content"][0]["mimeType"], "image/png");
        assert!(r["structuredContent"].get("png_base64").is_none());
    }

    #[test]
    fn batch_runs_in_order() {
        let mut s = McpServer::new(Engine::headless());
        let r = call(
            &mut s,
            "run_commands",
            json!({"commands": [
                {"cmd": "fill", "min": [0,0,0], "max": [1,1,1], "block": "stone"},
                {"cmd": "get_block", "pos": [1,1,1]},
            ]}),
        );
        assert_eq!(r["structuredContent"]["results"][1]["block"], "stone");
    }

    #[test]
    fn every_command_tool_is_executable_with_example_args() {
        // Guards against the tool table and the Command enum drifting apart.
        let mut s = McpServer::new(Engine::headless());
        for t in tools::TOOLS {
            let r = call(&mut s, t.name, (t.example)());
            assert_eq!(r["isError"], false, "tool {} failed: {}", t.name, r);
        }
    }
}
