//! `cubler-mcp`: stdio MCP server for a headless cubler engine.
//!
//! Register it with an agent, e.g. Claude Code (see `.mcp.json` at the repo root):
//! `claude mcp add cubler -- cargo run -q --release -p cubler-mcp`
//!
//! Flags: `--gpu` renders with the wgpu backend (build with `--features gpu` or `rtx`).

use cubler_engine::Engine;
use cubler_mcp::McpServer;
use serde_json::{Value, json};
use std::io::{self, BufRead, Write};

fn main() -> io::Result<()> {
    let engine = if std::env::args().any(|a| a == "--gpu") {
        let config = cubler_engine::EngineConfig {
            render_backend: cubler_engine::render::RenderBackendKind::Gpu,
            ..Default::default()
        };
        match Engine::new(config) {
            Ok(e) => e,
            Err(e) => {
                eprintln!("cubler-mcp: GPU renderer unavailable ({e}); falling back to headless");
                Engine::headless()
            }
        }
    } else {
        Engine::headless()
    };
    let mut server = McpServer::new(engine);
    eprintln!("cubler-mcp {} ready on stdio", env!("CARGO_PKG_VERSION"));
    let stdin = io::stdin();
    let mut stdout = io::stdout().lock();
    for line in stdin.lock().lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let response = match serde_json::from_str::<Value>(&line) {
            Ok(msg) => server.handle(&msg),
            Err(e) => Some(json!({
                "jsonrpc": "2.0", "id": null,
                "error": { "code": -32700, "message": format!("parse error: {e}") },
            })),
        };
        if let Some(resp) = response {
            serde_json::to_writer(&mut stdout, &resp)?;
            stdout.write_all(b"\n")?;
            stdout.flush()?;
        }
    }
    Ok(())
}
