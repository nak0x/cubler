//! NVIDIA DLSS integration point (via the NVIDIA Streamline SDK).
//!
//! Streamline wraps DLSS Super Resolution, DLSS Ray Reconstruction, DLSS Frame Generation
//! and Reflex behind one API, and is the recommended integration path. Plan:
//!
//! 1. Load Streamline (`sl.interposer`) at startup, before creating the Vulkan device;
//!    query feature support per adapter and expose it via [`RenderCaps`](crate::RenderCaps).
//! 2. Per frame, tag resources with `slSetTag`: jittered color (render res), depth,
//!    motion vectors, exposure, output (output res). For Ray Reconstruction also tag
//!    diffuse albedo, specular albedo, normals and roughness.
//! 3. Fill `sl::Constants` from [`FrameInputs`](crate::FrameInputs): jitter, camera
//!    matrices (current and `prev_view_proj`), reverse-Z flag, `reset_history`.
//! 4. Evaluate DLSS between the lighting pass and post-processing/UI.
//!
//! Engine-side requirements already satisfied by this crate's contract:
//! - distinct render / output resolution ([`crate::upscale::render_resolution`]),
//! - Halton jitter ([`crate::upscale::jitter`]) applied via `Camera::jittered_projection`,
//! - previous-frame matrices for motion vectors, history reset flag.

use crate::upscale::UpscalerKind;

/// The upscaler this module provides once implemented.
pub const KIND: UpscalerKind = UpscalerKind::Dlss;
