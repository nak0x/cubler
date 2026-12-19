//! Hardware ray tracing (feature `rtx`), implemented inside the [`crate::gpu`] backend.
//!
//! What is in place:
//! - Device creation requests `EXPERIMENTAL_RAY_QUERY` when the adapter supports it
//!   (`VK_KHR_ray_query` + `VK_KHR_acceleration_structure` on Vulkan, DXR 1.1 on DX12).
//!   [`RenderCaps::hardware_ray_tracing`](crate::RenderCaps) reports the result.
//! - Each uploaded chunk mesh gets a BLAS (`PREFER_FAST_TRACE`), built in the next frame's
//!   command buffer; the TLAS holds one identity-transform instance per chunk (meshes are
//!   already in world space) and is rebuilt when chunks change.
//! - Render path `hybrid`: the chunk fragment shader traces a shadow ray toward the sun
//!   with `rayQueryInitialize`/`rayQueryProceed` (see `gpu/shaders/scene.wgsl`, `//RT:`).
//!
//! Next steps:
//! - Ray-traced AO and one-bounce GI from emissive blocks (needs per-instance material
//!   lookup: instance custom index -> chunk, primitive index -> block colour buffer).
//! - `path_traced` path with a denoiser (NRD) or DLSS Ray Reconstruction.
//! - BLAS compaction and refit for small edits; budget builds per frame.

/// Whether ray tracing was compiled in. Runtime support is in `RenderCaps`.
pub const COMPILED: bool = true;
