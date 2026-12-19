# Roadmap

## Done

| Item | Where |
|------|-------|
| Greedy meshing (same `ChunkMesh` output, CCW winding, tested against the reference mesher) | `cubler-voxel/src/mesh.rs` |
| Built-in physics: body-vs-body collisions, friction, character step-up | `cubler-physics/src/builtin.rs` |
| ECS entities (hecs) with JSON data, exposed as commands | `cubler-engine/src/entities.rs` |
| Parallel generation and meshing (rayon), chunk streaming, `.cubw` world saves | `cubler-voxel/src/{terrain,stream,persist}.rs` |
| `screenshot` tool (CPU ray caster, or the GPU renderer when active) | `cubler-render/src/software.rs` |
| JSON scenario tests + `run_scenario` tool | `scenarios/`, `cubler-engine/src/scenario.rs` |
| Criterion benchmarks, run and archived in CI | `crates/*/benches/` |
| GPU renderer (wgpu: Vulkan/DX12/Metal), window viewer with live MCP | `cubler-render/src/gpu/`, `crates/cubler/examples/viewer.rs` |
| Hardware ray tracing: BLAS per chunk, TLAS, ray-traced sun shadows (`hybrid` path) | `cubler-render/src/gpu/`, feature `rtx` |
| Temporal upscaler (TAAU) in the slot DLSS will use; jitter, motion vectors, reverse-Z | `cubler-render/src/gpu/shaders/taau.wgsl` |
| NVIDIA PhysX 5.1 backend, voxel chunks as merged static boxes | `cubler-physics/src/physx.rs`, feature `physx` |

Note: the renderer uses wgpu instead of raw `ash`. wgpu exposes ray queries and native
Vulkan handles (`as_hal`), so RT and DLSS still fit, with much less code for agents to keep correct.

## Next

### Rendering
1. **DLSS** (needs the NVIDIA Streamline SDK and an RTX GPU to test). Every input is
   already produced; the steps are in `cubler-render/src/dlss.rs`.
2. **Translucent blocks on the GPU** (water, glass are drawn opaque today; the CPU
   screenshot renderer already blends them): sorted second pass with blending.
3. **Path tracing**: per-instance material lookup in ray queries, one-bounce GI from
   emissive blocks, then a `path_traced` path with NRD or DLSS Ray Reconstruction.
4. **FSR** as an alternative temporal upscaler on non-NVIDIA GPUs (TAAU covers this for now).
5. BLAS compaction/refit, frustum culling, GPU timestamps in `FrameStats`.

### Physics
1. PhysX character controller (`PxController`) so `step_height` works on PhysX.
2. PhysX GPU dynamics (CUDA build of PhysX), body rotation in the engine API.

### Engine / tooling
- Region files (one file per 16³ chunks) for very large worlds, background saving.
- More MCP: entity scripting hooks, `diff_region` to see what changed.
