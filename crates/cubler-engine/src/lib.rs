//! # cubler-engine
//!
//! The [`Engine`] owns the voxel [`World`](cubler_voxel::World), a physics backend and a
//! render backend, and advances them on a fixed timestep.
//!
//! Everything an external driver can do is a [`Command`]: a plain serde enum. The MCP
//! server, scripted tests, replays and (later) an in-game console all go through
//! [`Engine::execute`], so there is exactly one API surface to learn and to keep tested.
//!
//! Adding a capability = add a `Command` variant + a match arm in `execute` + (optionally)
//! a tool entry in `cubler-mcp`. See `AGENTS.md` at the repo root.

mod command;
mod engine;
pub mod entities;
pub mod scenario;

pub use command::{Command, ScreenshotRenderer, TerrainKind};
pub use engine::{Engine, EngineConfig};

pub use cubler_physics as physics;
pub use cubler_render as render;
pub use cubler_voxel as voxel;
