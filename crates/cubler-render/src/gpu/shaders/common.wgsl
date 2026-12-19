// Shared by every pass. Must match `Globals` in gpu/mod.rs (std140-compatible layout).
struct Globals {
    view_proj: mat4x4<f32>,          // jittered: used for rasterization
    view_proj_unjittered: mat4x4<f32>,
    prev_view_proj: mat4x4<f32>,     // unjittered, previous frame
    inv_view_proj: mat4x4<f32>,      // unjittered inverse
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,              // xyz: towards the sun; w: 1 = ray-traced shadows
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    // x: fog distance, y: render width, z: render height, w: frame index
    params: vec4<f32>,
    // xy: jitter in render pixels, z: history blend (TAAU), w: 1 = reset history
    taa: vec4<f32>,
};

@group(0) @binding(0) var<uniform> g: Globals;

fn sky(dir: vec3<f32>) -> vec3<f32> {
    let t = clamp(dir.y * 0.5 + 0.5, 0.0, 1.0);
    return mix(g.sky_horizon.rgb, g.sky_zenith.rgb, t);
}

// Fullscreen triangle.
struct FsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

fn fullscreen(vi: u32) -> FsOut {
    var o: FsOut;
    let x = f32((vi << 1u) & 2u);
    let y = f32(vi & 2u);
    o.pos = vec4<f32>(x * 2.0 - 1.0, 1.0 - y * 2.0, 0.0, 1.0);
    o.uv = vec2<f32>(x, y);
    return o;
}
