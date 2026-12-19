// Voxel scene + sky. Lines starting with `//RT:` are enabled only in the ray-traced
// variant (hardware ray queries against the chunk TLAS).

//RT:@group(0) @binding(1) var tlas: acceleration_structure;

struct VsIn {
    @location(0) pos: vec3<f32>,
    @location(1) normal: vec4<f32>,
    @location(2) color: vec4<f32>,
    @location(3) emission: f32,
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) color: vec4<f32>,
    @location(3) emission: f32,
    @location(4) curr: vec4<f32>,
    @location(5) prev: vec4<f32>,
};

struct FragOut {
    @location(0) color: vec4<f32>,
    @location(1) motion: vec2<f32>,
};

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

// Motion vector in UV units (current minus previous), what TAAU/DLSS expect.
fn motion(curr: vec4<f32>, prev: vec4<f32>) -> vec2<f32> {
    let c = curr.xy / curr.w;
    let p = prev.xy / prev.w;
    return (c - p) * vec2<f32>(0.5, -0.5);
}

@vertex
fn vs_scene(v: VsIn) -> VsOut {
    var o: VsOut;
    let p = vec4<f32>(v.pos, 1.0);
    o.clip = g.view_proj * p;
    o.world = v.pos;
    o.normal = v.normal.xyz;
    o.color = vec4<f32>(srgb_to_linear(v.color.rgb), v.color.a);
    o.emission = v.emission;
    o.curr = g.view_proj_unjittered * p;
    o.prev = g.prev_view_proj * p;
    return o;
}

fn sun_visibility(world: vec3<f32>, n: vec3<f32>) -> f32 {
    //RT:if (g.sun_dir.w > 0.5) {
    //RT:    var rq: ray_query;
    //RT:    rayQueryInitialize(&rq, tlas, RayDesc(4u, 0xFFu, 0.001, 256.0, world + n * 0.002, g.sun_dir.xyz));
    //RT:    rayQueryProceed(&rq);
    //RT:    if (rayQueryGetCommittedIntersection(&rq).kind != RAY_QUERY_INTERSECTION_NONE) {
    //RT:        return 0.0;
    //RT:    }
    //RT:}
    return 1.0;
}

@fragment
fn fs_scene(i: VsOut) -> FragOut {
    let n = normalize(i.normal);
    let n_dot_l = max(dot(n, g.sun_dir.xyz), 0.0);
    var lit = n_dot_l;
    if (n_dot_l > 0.0) {
        lit = n_dot_l * sun_visibility(i.world, n);
    }
    let ambient = 0.30 + 0.12 * n.y;
    var c = i.color.rgb * (vec3<f32>(lit) * vec3<f32>(1.0, 0.96, 0.88) * 1.1 + sky(n) * ambient);
    c += i.color.rgb * i.emission * 0.25;
    let dist = distance(i.world, g.camera_pos.xyz);
    let fog = clamp(pow(dist / g.params.x, 2.0), 0.0, 1.0);
    let view_dir = normalize(i.world - g.camera_pos.xyz);
    c = mix(c, sky(view_dir), fog);
    var o: FragOut;
    o.color = vec4<f32>(c, i.color.a);
    o.motion = motion(i.curr, i.prev);
    return o;
}

// Sky: fullscreen triangle at the far plane (reverse-Z: depth 0), drawn before geometry.
@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> FsOut {
    return fullscreen(vi);
}

@fragment
fn fs_sky(i: FsOut) -> FragOut {
    let ndc = vec2<f32>(i.uv.x * 2.0 - 1.0, 1.0 - i.uv.y * 2.0);
    let far = g.inv_view_proj * vec4<f32>(ndc, 0.0001, 1.0);
    let dir = normalize(far.xyz / far.w - g.camera_pos.xyz);
    var o: FragOut;
    o.color = vec4<f32>(sky(dir), 1.0);
    // Sky is infinitely far: only camera rotation moves it.
    let prev = g.prev_view_proj * vec4<f32>(dir, 0.0);
    let curr = g.view_proj_unjittered * vec4<f32>(dir, 0.0);
    o.motion = motion(curr, prev);
    return o;
}
