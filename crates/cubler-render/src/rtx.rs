//! Vulkan hardware ray-tracing backend: integration point.
//!
//! Plan (keep current as work lands):
//! 1. Device: `ash` + `gpu-allocator`. Require `VK_KHR_acceleration_structure`,
//!    `VK_KHR_ray_query` (hybrid) and `VK_KHR_ray_tracing_pipeline` (path tracing),
//!    `VK_KHR_buffer_device_address`. Report them through [`RenderCaps`](crate::RenderCaps).
//! 2. Geometry: `upload_chunk` -> vertex/index buffers -> one BLAS per chunk
//!    (`PREFER_FAST_TRACE`, compacted). Rebuild only dirty chunks; budget N builds per frame.
//! 3. Each frame: rebuild the TLAS from visible chunk instances (cheap, thousands of instances).
//! 4. Materials: block albedo/emission/roughness in a storage buffer indexed by block id;
//!    emissive blocks become light candidates for ReSTIR DI / GI.
//! 5. Output G-buffer the upscaler needs: color, depth (reverse-Z), motion vectors,
//!    plus normals/roughness/albedo for DLSS Ray Reconstruction. See [`crate::dlss`].
//! 6. Optional: NVIDIA RTX Kit pieces (RTXDI, NRD denoisers, RTXGI/SHaRC) slot in here.
//!
//! Until implemented, [`create`] reports unavailable so the engine falls back to `null`.

use crate::RenderBackend;
use cubler_core::{Error, Result};

pub fn create() -> Result<Box<dyn RenderBackend>> {
    Err(Error::BackendUnavailable(
        "Vulkan RT backend is scaffolded but not implemented yet (see cubler-render/src/rtx.rs)"
            .into(),
    ))
}
