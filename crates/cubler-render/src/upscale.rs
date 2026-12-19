//! Upscaler-agnostic contract. DLSS, FSR and XeSS all consume the same inputs
//! (jittered low-res color, depth, motion vectors, exposure) and differ only in the SDK.

use cubler_core::math::{UVec2, Vec2};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscalerKind {
    #[default]
    None,
    /// Built-in temporal upscaler (GPU backend): jittered low-res frames + motion vectors
    /// accumulated into a full-res history. Works on any GPU.
    Taau,
    /// NVIDIA DLSS (RTX GPUs), via Streamline.
    Dlss,
    /// AMD FidelityFX Super Resolution (any GPU). Useful non-NVIDIA fallback.
    Fsr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UpscaleQuality {
    /// Native resolution, anti-aliasing only (DLAA).
    NativeAa,
    #[default]
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl UpscaleQuality {
    /// Per-axis render scale. These match the published DLSS / FSR 2+ presets.
    pub fn scale(self) -> f32 {
        match self {
            Self::NativeAa => 1.0,
            Self::Quality => 1.0 / 1.5,
            Self::Balanced => 1.0 / 1.7,
            Self::Performance => 0.5,
            Self::UltraPerformance => 1.0 / 3.0,
        }
    }
}

/// Internal render resolution for a given output and preset. No upscaler -> native.
pub fn render_resolution(output: UVec2, upscaler: UpscalerKind, quality: UpscaleQuality) -> UVec2 {
    if upscaler == UpscalerKind::None {
        return output;
    }
    (output.as_vec2() * quality.scale())
        .round()
        .as_uvec2()
        .max(UVec2::ONE)
}

/// Halton(2,3) sub-pixel jitter in `[-0.5, 0.5]` pixels. Sequence length follows the
/// common recommendation of `8 * (output/render)^2` samples so every output pixel gets
/// covered over time.
pub fn jitter(frame_index: u64, render: UVec2, output: UVec2) -> Vec2 {
    let ratio = output.x as f32 / render.x.max(1) as f32;
    let len = ((8.0 * ratio * ratio).ceil() as u64).max(8);
    let i = (frame_index % len) + 1;
    Vec2::new(halton(i, 2) - 0.5, halton(i, 3) - 0.5)
}

fn halton(mut i: u64, base: u64) -> f32 {
    let (mut f, mut r) = (1.0f32, 0.0f32);
    while i > 0 {
        f /= base as f32;
        r += f * (i % base) as f32;
        i /= base;
    }
    r
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn performance_mode_halves_resolution() {
        let r = render_resolution(
            UVec2::new(3840, 2160),
            UpscalerKind::Dlss,
            UpscaleQuality::Performance,
        );
        assert_eq!(r, UVec2::new(1920, 1080));
    }

    #[test]
    fn jitter_stays_in_pixel() {
        for f in 0..64 {
            let j = jitter(f, UVec2::new(1280, 720), UVec2::new(1920, 1080));
            assert!(j.abs().max_element() <= 0.5);
        }
    }
}
