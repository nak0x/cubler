# Roadmap

The scaffold fixes the seams first, so each item below lands inside one crate without
reshaping the others.

## Rendering (crates/cubler-render)

1. **Window + raster backend.** `winit` window, Vulkan via `ash` (+ `gpu-allocator`).
   Implement `RenderBackend` for a raster path: chunk meshes -> vertex/index buffers,
   reverse-Z depth, G-buffer (albedo, normal, roughness, motion vectors).
2. **Greedy meshing** in `cubler-voxel::mesh` (same `ChunkMesh` output) to cut triangle
   count 5-10x, which also shrinks BLAS memory and build time.
3. **Hardware ray tracing (`rtx`).** One BLAS per chunk mesh (compacted, fast-trace), TLAS
   rebuilt per frame. Start with ray-query shadows/AO in the hybrid path, then a path tracer.
   Emissive blocks become light candidates (RTXDI / ReSTIR). NRD for denoising if not using RR.
4. **DLSS (`dlss`)** through NVIDIA Streamline: Super Resolution first, then Ray Reconstruction
   (replaces the denoiser in the path-traced path), then Frame Generation + Reflex.
   The engine already provides jitter, previous matrices, history reset and split render/output
   resolution (`cubler-render::upscale`, `FrameInputs`).
5. **FSR fallback** on the same upscaler contract for non-NVIDIA GPUs.

## Physics (crates/cubler-physics)

1. Built-in solver: body-vs-body collision (broadphase grid), friction, step-up for characters.
2. **PhysX 5 (`physx`).** Bind via `physx-sys` or bindgen. Per-chunk static triangle-mesh
   colliders updated from `sync_voxels`, only near active bodies. GPU dynamics when CUDA is
   available. Rigid bodies, joints, then particles/fluids for water.

## Engine / tooling

- ECS for gameplay entities (evaluate `hecs` / `bevy_ecs`), exposed via new Commands.
- Chunk streaming + multithreaded generation/meshing (`rayon`), region file persistence.
- MCP: `screenshot` tool (render to PNG, return as image content), `save`/`load` world,
  scripted scenario tests that replay a list of Commands and assert results.
- Benchmarks (`criterion`) for meshing, raycast and physics step, tracked in CI.
