# cubler

A Rust voxel game engine built to be easy for coding agents to work with, fast by default,
and ready to grow into NVIDIA RTX ray tracing, DLSS and PhysX.

> Status: playable foundation. Voxel world with streaming and saves, built-in and PhysX
> physics, a wgpu GPU renderer with hardware ray-traced shadows and a temporal upscaler,
> a CPU screenshot renderer, and an MCP server that exposes all of it to coding agents.
> DLSS is wired up to the point where NVIDIA's SDK plugs in. See [docs/ROADMAP.md](docs/ROADMAP.md).

![GPU renderer, hybrid path with ray-traced shadows](docs/img/gpu-hybrid.png)

## Quick start

```sh
cargo test --workspace                                        # headless, no GPU needed
cargo run --release --example sandbox                         # terrain + falling boxes
cargo run --release --example viewer --features window,rtx    # window, RT shadows, live MCP
cargo run --release -p cubler-mcp                             # MCP server on stdio
cargo run --release -p cubler-mcp --features rtx,physx -- --gpu --physx
```

Viewer controls: WASD + Space/Shift to fly, hold right mouse to look, Ctrl for speed,
R toggles ray-traced shadows, U cycles the upscaler, P saves `screenshot.png`.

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

Tools: world (`generate`, `get_block`, `set_block`, `fill`, `region`, `raycast`,
`set_streaming`, `save_world`, `load_world`), physics (`spawn_body`, `get_body`,
`set_velocity`, `apply_impulse`, `list_bodies`, `remove_body`, `step`), entities
(`spawn_entity`, `get_entity`, `update_entity`, `list_entities`, `despawn_entity`),
rendering (`set_camera`, `screenshot`, `render_caps`, `configure_render`, `render_frame`),
testing (`run_scenario`), plus `info`, `list_blocks` and `run_commands` for batching.

`screenshot` returns an image the agent can look at. The viewer example also speaks MCP,
so an agent can build in the world you are watching.

## Cargo features

| feature  | crate            | purpose                                                    |
|----------|------------------|------------------------------------------------------------|
| `gpu`    | cubler-render    | wgpu renderer (Vulkan/DX12/Metal), TAAU upscaler           |
| `rtx`    | cubler-render    | hardware ray queries: BLAS/TLAS, ray-traced shadows        |
| `dlss`   | cubler-render    | DLSS integration point (Streamline SDK not linked yet)     |
| `physx`  | cubler-physics   | NVIDIA PhysX 5.1 (builds the C++ SDK; needs a C++ compiler) |
| `window` | cubler           | the `viewer` example (winit)                               |

All are forwarded by `cubler-engine` and `cubler`. Asking for an uncompiled or
unsupported backend returns a clear `BackendUnavailable` error, never a silent fallback.
