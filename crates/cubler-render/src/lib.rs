//! # cubler-render
//!
//! The engine renders only through the [`RenderBackend`] trait. This crate defines that
//! contract and ships a [`null::NullRenderer`] (headless: used by tests, CI and the MCP
//! server) and a CPU [`software`] ray caster (screenshots). GPU backends sit behind cargo
//! features:
//!
//! | feature | module   | what it adds                                                         |
//! |---------|----------|----------------------------------------------------------------------|
//! | `gpu`   | `gpu`    | wgpu renderer (Vulkan/DX12/Metal), window or headless, built-in TAAU  |
//! | `rtx`   | `rtx`    | hardware ray queries: BLAS per chunk, TLAS per frame, RT sun shadows  |
//! | `dlss`  | `dlss`   | DLSS through NVIDIA Streamline (integration point, SDK not linked)    |
//!
//! The contract is shaped so those backends need no engine changes:
//! - Chunk geometry arrives as [`cubler_voxel::ChunkMesh`] via `upload_chunk`, which maps
//!   1:1 onto a BLAS build. Block materials (albedo, emission, roughness) ride along.
//! - Every frame carries the camera, the previous frame's view-projection and a sub-pixel
//!   jitter ([`FrameInputs`]). That is exactly what temporal upscalers need to produce
//!   motion vectors and accumulate detail.
//! - Render resolution and output resolution are distinct ([`upscale::render_resolution`]).

pub mod camera;
#[cfg(feature = "dlss")]
pub mod dlss;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod null;
#[cfg(feature = "rtx")]
pub mod rtx;
pub mod software;
pub mod upscale;

pub use camera::Camera;
pub use upscale::{UpscaleQuality, UpscalerKind};

use cubler_core::{
    Error, Result,
    math::{Mat4, UVec2, Vec2},
};
use cubler_voxel::{ChunkMesh, ChunkPos};
use serde::{Deserialize, Serialize};

/// How a frame is lit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderPath {
    /// Classic rasterization. Works everywhere.
    #[default]
    Raster,
    /// Raster G-buffer + ray-traced shadows/reflections/AO.
    Hybrid,
    /// Full path tracing (pairs with DLSS Ray Reconstruction).
    PathTraced,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct RenderSettings {
    /// Final output (swapchain) resolution.
    pub output_resolution: UVec2,
    pub path: RenderPath,
    pub upscaler: UpscalerKind,
    pub quality: UpscaleQuality,
    pub vsync: bool,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            output_resolution: UVec2::new(1920, 1080),
            path: RenderPath::Raster,
            upscaler: UpscalerKind::None,
            quality: UpscaleQuality::Quality,
            vsync: true,
        }
    }
}

/// What a backend can do on the current machine. Agents query this before choosing settings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderCaps {
    pub backend: String,
    pub adapter: String,
    pub hardware_ray_tracing: bool,
    pub upscalers: Vec<UpscalerKind>,
    pub frame_generation: bool,
    pub ray_reconstruction: bool,
}

/// Per-frame data handed to the backend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameInputs {
    pub frame_index: u64,
    pub camera: Camera,
    /// Unjittered view-projection of the previous frame (for motion vectors / reprojection).
    pub prev_view_proj: Mat4,
    /// Sub-pixel jitter in pixels at render resolution, in `[-0.5, 0.5]`.
    pub jitter: Vec2,
    pub render_resolution: UVec2,
    /// Interpolation factor between the last two simulation ticks.
    pub alpha: f32,
    /// Reset temporal history (camera cut, teleport, settings change).
    pub reset_history: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct FrameStats {
    pub frame_index: u64,
    pub chunks_drawn: u32,
    pub triangles: u64,
    pub render_resolution: UVec2,
    pub output_resolution: UVec2,
    pub gpu_time_ms: f32,
}

pub trait RenderBackend: Send {
    fn caps(&self) -> RenderCaps;
    /// Applies settings. Must fail with a clear error if a feature is unsupported
    /// (e.g. DLSS requested on a non-NVIDIA GPU) rather than silently degrading.
    fn configure(&mut self, settings: RenderSettings) -> Result<()>;
    fn settings(&self) -> RenderSettings;
    /// Creates or replaces the GPU geometry for a chunk. An empty mesh removes it.
    fn upload_chunk(&mut self, pos: ChunkPos, mesh: &ChunkMesh);
    fn remove_chunk(&mut self, pos: ChunkPos);
    fn render(&mut self, frame: &FrameInputs) -> Result<FrameStats>;
    /// Reads back the last rendered frame as sRGB RGBA8, if this backend draws pixels.
    fn read_output(&mut self) -> Option<Result<(UVec2, Vec<u8>)>> {
        None
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RenderBackendKind {
    /// Headless, no GPU. Default for tests, CI and agents.
    #[default]
    Null,
    /// wgpu GPU renderer, offscreen (feature `gpu`; ray tracing with feature `rtx`).
    /// Windowed apps construct `gpu::GpuRenderer` themselves and use `Engine::with_renderer`.
    Gpu,
}

pub fn create_backend(kind: RenderBackendKind) -> Result<Box<dyn RenderBackend>> {
    match kind {
        RenderBackendKind::Null => Ok(Box::new(null::NullRenderer::default())),
        #[cfg(feature = "gpu")]
        RenderBackendKind::Gpu => Ok(Box::new(gpu::GpuRenderer::new_headless(
            RenderSettings::default(),
        )?)),
        #[cfg(not(feature = "gpu"))]
        RenderBackendKind::Gpu => Err(Error::BackendUnavailable(
            "GPU backend not compiled in; rebuild with `--features gpu` (or `rtx`)".into(),
        )),
    }
}

/// Shared validation every backend should run in `configure`.
pub fn validate_settings(settings: &RenderSettings, caps: &RenderCaps) -> Result<()> {
    if settings.output_resolution.min_element() == 0 {
        return Err(Error::InvalidArgument(
            "output resolution must be non-zero".into(),
        ));
    }
    if settings.upscaler != UpscalerKind::None && !caps.upscalers.contains(&settings.upscaler) {
        return Err(Error::BackendUnavailable(format!(
            "upscaler {:?} not supported by backend '{}' (available: {:?})",
            settings.upscaler, caps.backend, caps.upscalers
        )));
    }
    if settings.path != RenderPath::Raster && !caps.hardware_ray_tracing {
        return Err(Error::BackendUnavailable(format!(
            "render path {:?} needs hardware ray tracing, which backend '{}' lacks",
            settings.path, caps.backend
        )));
    }
    Ok(())
}
