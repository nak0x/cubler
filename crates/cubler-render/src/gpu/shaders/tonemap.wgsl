// HDR -> display. Also used as the spatial (bilinear) upscale path when no temporal
// upscaler is active.

@group(1) @binding(0) var src: texture_2d<f32>;
@group(1) @binding(1) var lin: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> FsOut {
    return fullscreen(vi);
}

@fragment
fn fs_main(i: FsOut) -> @location(0) vec4<f32> {
    let c = textureSampleLevel(src, lin, i.uv, 0.0).rgb;
    // Mild filmic shoulder; values <= 1 stay close to linear so colours match the CPU renderer.
    let mapped = c / (1.0 + max(c - vec3<f32>(0.8), vec3<f32>(0.0)));
    return vec4<f32>(mapped, 1.0);   // target is *Srgb: hardware applies the sRGB curve
}
