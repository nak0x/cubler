//! NVIDIA DLSS integration point (via the NVIDIA Streamline SDK).
//!
//! The GPU backend already produces everything DLSS consumes, and runs the built-in TAAU
//! pass in exactly the slot DLSS takes:
//!
//! | DLSS input            | produced by                                                    |
//! |-----------------------|----------------------------------------------------------------|
//! | jittered colour (HDR) | `Targets::color` at render resolution (`upscale::render_resolution`) |
//! | depth (reverse-Z)     | `Targets::depth`                                               |
//! | motion vectors (UV)   | `Targets::motion`, current minus previous, sky included        |
//! | jitter offset         | `FrameInputs::jitter` (Halton 2,3), `Globals.taa.xy`           |
//! | camera matrices       | `FrameInputs` (`prev_view_proj`, unjittered current)           |
//! | reset flag            | `FrameInputs::reset_history` (camera cuts, setting changes)    |
//! | output                | `Targets::history[next]` at output resolution                  |
//!
//! Remaining work, which needs the SDK and an RTX GPU to test:
//! 1. Vendor Streamline (`sl.interposer` + `sl.dlss` DLLs, MIT-licensed headers) and
//!    generate bindings with `bindgen`; load it before creating the Vulkan device.
//! 2. Get the native Vulkan handles from wgpu (`Device::as_hal::<wgpu::hal::api::Vulkan>`,
//!    `Texture::as_hal`) and tag them with `slSetTag` each frame.
//! 3. Fill `sl::Constants` from `FrameInputs`, call `slEvaluateFeature(kFeatureDLSS)` in
//!    place of the TAAU pass. Expose Ray Reconstruction and Frame Generation the same way.
//! 4. Make [`available`] return true when Streamline reports DLSS support for the adapter.

/// NVIDIA's PCI vendor id.
pub const NVIDIA_VENDOR_ID: u32 = 0x10DE;

/// Whether DLSS can run on this adapter. Always false until Streamline is linked (the
/// adapter check alone would advertise a feature this build cannot run).
pub fn available(_adapter_name: &str, vendor: u32) -> bool {
    let _ = vendor == NVIDIA_VENDOR_ID;
    false
}
