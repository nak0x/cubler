# cubler

A Rust voxel game engine built to be easy for coding agents to work with, fast by default,
and ready to grow into NVIDIA RTX ray tracing, DLSS and PhysX.

> Status: scaffold. The voxel core, a built-in physics solver, a headless renderer and the
> MCP server work and are tested. GPU rendering (Vulkan RT), DLSS and PhysX are designed-in
> integration points behind cargo features, not implemented yet. See [docs/ROADMAP.md](docs/ROADMAP.md).

## Quick start

```sh
cargo test --workspace                     # everything, headless, no GPU needed
cargo run --release --example sandbox      # terrain + falling boxes, real-time loop
cargo run --release -p cubler-mcp          # MCP server on stdio
```

## Workspace

```
crates/
  cubler-core     math (glam), Aabb, Transform, FixedTimestep, Error      (leaf)
  cubler-voxel    blocks, 32³ chunks, sparse World, raycast, meshing, terrain
  cubler-physics  PhysicsBackend trait, built-in AABB/voxel solver, [physx]
  cubler-render   RenderBackend trait, Camera, upscaler contract, null renderer, [rtx] [dlss]
  cubler-engine   Engine + the serializable Command API that drives everything
  cubler-mcp      MCP server: one tool per Command, JSON-RPC over stdio
  cubler          facade crate + prelude + examples
```

Dependencies only point downward: `core <- voxel <- physics/render <- engine <- mcp/cubler`.

## Driving the engine from an agent (MCP)

The repo ships a `.mcp.json`, so Claude Code picks up the server automatically when opened
in this folder. For other clients, run `cargo run -q --release -p cubler-mcp` as a stdio server.

Tools: `info`, `list_blocks`, `generate`, `get_block`, `set_block`, `fill`, `region`,
`raycast`, `spawn_body`, `get_body`, `set_velocity`, `apply_impulse`, `list_bodies`,
`remove_body`, `step`, `set_camera`, `render_caps`, `configure_render`, `render_frame`,
and `run_commands` to batch any of them in one call.

## Cargo features

| feature  | crate            | purpose                                        |
|----------|------------------|------------------------------------------------|
| `rtx`    | cubler-render    | Vulkan hardware ray tracing backend            |
| `dlss`   | cubler-render    | DLSS SR / Ray Reconstruction / Frame Gen (Streamline) |
| `physx`  | cubler-physics   | NVIDIA PhysX 5 backend (CPU/GPU)               |

All three are forwarded by `cubler-engine` and `cubler`. Asking for an uncompiled or
unsupported backend returns a clear `BackendUnavailable` error, never a silent fallback.
