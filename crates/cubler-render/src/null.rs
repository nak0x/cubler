use crate::{
    FrameInputs, FrameStats, RenderBackend, RenderCaps, RenderSettings, validate_settings,
};
use cubler_core::Result;
use cubler_voxel::{ChunkMesh, ChunkPos};
use rustc_hash::FxHashMap;

/// Headless backend: keeps per-chunk triangle counts and reports stats, draws nothing.
/// It advertises no RT/upscalers, so code paths that need them fail loudly in tests.
#[derive(Debug, Default)]
pub struct NullRenderer {
    settings: RenderSettings,
    chunks: FxHashMap<ChunkPos, u64>,
}

impl RenderBackend for NullRenderer {
    fn caps(&self) -> RenderCaps {
        RenderCaps {
            backend: "null".into(),
            adapter: "none (headless)".into(),
            hardware_ray_tracing: false,
            upscalers: vec![],
            frame_generation: false,
            ray_reconstruction: false,
        }
    }

    fn configure(&mut self, settings: RenderSettings) -> Result<()> {
        validate_settings(&settings, &self.caps())?;
        self.settings = settings;
        Ok(())
    }

    fn settings(&self) -> RenderSettings {
        self.settings
    }

    fn upload_chunk(&mut self, pos: ChunkPos, mesh: &ChunkMesh) {
        if mesh.is_empty() {
            self.chunks.remove(&pos);
        } else {
            self.chunks.insert(pos, mesh.triangle_count() as u64);
        }
    }

    fn remove_chunk(&mut self, pos: ChunkPos) {
        self.chunks.remove(&pos);
    }

    fn render(&mut self, frame: &FrameInputs) -> Result<FrameStats> {
        Ok(FrameStats {
            frame_index: frame.frame_index,
            chunks_drawn: self.chunks.len() as u32,
            triangles: self.chunks.values().sum(),
            render_resolution: frame.render_resolution,
            output_resolution: self.settings.output_resolution,
            gpu_time_ms: 0.0,
        })
    }
}
