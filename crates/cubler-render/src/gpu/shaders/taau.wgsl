// Built-in temporal upscaler (TAAU): reprojects last frame's output with motion vectors,
// clamps it to the current frame's local colour range, and blends in the new jittered
// sample. Runs at output resolution. DLSS / FSR replace exactly this pass.

@group(1) @binding(0) var color_tex: texture_2d<f32>;    // render res, jittered, HDR
@group(1) @binding(1) var motion_tex: texture_2d<f32>;   // render res, UV motion
@group(1) @binding(2) var history_tex: texture_2d<f32>;  // output res, previous result
@group(1) @binding(3) var lin: sampler;

@vertex
fn vs_main(@builtin(vertex_index) vi: u32) -> FsOut {
    return fullscreen(vi);
}

@fragment
fn fs_main(i: FsOut) -> @location(0) vec4<f32> {
    let render_size = vec2<f32>(g.params.y, g.params.z);
    // Remove this frame's jitter so the sample lines up with the output pixel.
    let uv = i.uv + g.taa.xy / render_size;
    let current = textureSampleLevel(color_tex, lin, uv, 0.0).rgb;

    // Neighbourhood min/max (3x3 at render resolution) for history clamping.
    let texel = vec2<i32>(i.uv * render_size);
    let max_t = vec2<i32>(render_size) - vec2<i32>(1);
    var lo = vec3<f32>(1e9);
    var hi = vec3<f32>(-1e9);
    var mv = vec2<f32>(0.0);
    var best = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let t = clamp(texel + vec2<i32>(x, y), vec2<i32>(0), max_t);
            let c = textureLoad(color_tex, t, 0).rgb;
            lo = min(lo, c);
            hi = max(hi, c);
            // Take the longest motion vector nearby (keeps edges of moving objects clean).
            let m = textureLoad(motion_tex, t, 0).xy;
            let l = dot(m, m);
            if (l > best) { best = l; mv = m; }
        }
    }
    let history_uv = i.uv - mv;
    let valid = all(history_uv >= vec2<f32>(0.0)) && all(history_uv <= vec2<f32>(1.0)) && g.taa.w < 0.5;
    if (!valid) {
        return vec4<f32>(current, 1.0);
    }
    let history = clamp(textureSampleLevel(history_tex, lin, history_uv, 0.0).rgb, lo, hi);
    return vec4<f32>(mix(history, current, g.taa.z), 1.0);
}
