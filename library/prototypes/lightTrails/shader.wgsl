// lightTrails — PROTOTYPE: needs `sample_feedback(uv)`, the layer's own previous
// output (roadmap §5.16), which the engine doesn't have yet, so the app never loads
// this folder. Runs offscreen: `uv run scripts/fx_video.py lightTrails --feedback
// --fps 30 --set dt=0.0333`. `dt` stands in for a per-frame `state.dt` the engine
// would need to add (fades must not depend on frame rate).
//
// Trap the feedback design must settle: the buffer is the layer's whole output, so
// the clip under the trail feeds back too. Only light over ~half the threshold is
// carried on (`plum` gate), or the lit wall itself smears upward with `rise`.
//
// Light over `threshold` is written into a buffer that, every frame, drifts
// (rise + a slow curl), fades to 10 % over `persist` seconds, cools (green and
// blue fade faster than red, so gold → orange → ember red) and breaks up into
// dust (each pixel loses its light on its own random clock, so the tail of a
// trail disintegrates into sparks instead of thinning evenly).

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

fn box_lo() -> vec2<f32> { return min(layer.image_box.xy, layer.image_box.zw); }
fn box_hi() -> vec2<f32> { return max(layer.image_box.xy, layer.image_box.zw); }
fn in_box(uv: vec2<f32>) -> bool { return all(uv >= box_lo()) && all(uv <= box_hi()); }

const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash3(p: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(vec3<i32>(p) + vec3<i32>(65536)))) * 2.3283064e-10;
}

fn vnoise(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(mix(hash3(i).x, hash3(i + vec3<f32>(1.0, 0.0, 0.0)).x, u.x),
                mix(hash3(i + vec3<f32>(0.0, 1.0, 0.0)).x, hash3(i + vec3<f32>(1.0, 1.0, 0.0)).x, u.x), u.y);
    let b = mix(mix(hash3(i + vec3<f32>(0.0, 0.0, 1.0)).x, hash3(i + vec3<f32>(1.0, 0.0, 1.0)).x, u.x),
                mix(hash3(i + vec3<f32>(0.0, 1.0, 1.0)).x, hash3(i + vec3<f32>(1.0, 1.0, 1.0)).x, u.x), u.y);
    return mix(a, b, u.z);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0 || !in_box(uv)) { return vec4<f32>(0.0); }
    let thr = f_param(0u);
    let persist = max(f_param(1u), 0.01);
    let rise = f_param(2u);
    let curl = f_param(3u);
    let cool = clamp(f_param(4u), 0.0, 1.0);
    let dust = clamp(f_param(5u), 0.0, 1.0);
    let base = f_param(6u);
    let gain = f_param(7u);
    let dt = clamp(f_param(8u), 0.001, 0.2);
    let tint = c_param(0u).rgb * c_param(0u).rgb;

    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let t = state.time % 3600.0;
    let c = fx_in(uv);
    let b = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let key = smoothstep(thr, thr + 0.2, b);
    let emit = c.rgb * key * mix(vec3<f32>(1.0), tint / max(max(tint.r, max(tint.g, tint.b)), 1e-3), 0.5);

    // Where this pixel's light was a frame ago: drift up, plus a slow curl
    // (the gradient of a noise field turned 90°, so it swirls without sinking).
    let e = 1.5;
    let q = vec3<f32>(p / 90.0, t * 0.25);
    let nx = vnoise(q + vec3<f32>(e / 90.0, 0.0, 0.0)) - vnoise(q - vec3<f32>(e / 90.0, 0.0, 0.0));
    let ny = vnoise(q + vec3<f32>(0.0, e / 90.0, 0.0)) - vnoise(q - vec3<f32>(0.0, e / 90.0, 0.0));
    let swirl = vec2<f32>(ny, -nx) / max(length(vec2<f32>(nx, ny)), 1e-4);
    let vel = vec2<f32>(0.0, -rise) + swirl * curl;
    let prev = sample_feedback(uv - vel * dt / res).rgb;

    // Fade: red keeps `persist`; green and blue go faster with `cool`.
    let k = log(0.1) * dt / persist;
    let fade = exp(k * vec3<f32>(1.0, 1.0 + 1.5 * cool, 1.0 + 3.0 * cool));
    // The buffer is this layer's whole output, clip included: only light that
    // was over the key carries on, or the lit wall itself would smear upward.
    let plum = sqrt(max(dot(prev, LUMA), 0.0));
    var trail = prev * fade * smoothstep(thr * 0.3, thr * 0.6, plum);
    // Dust: each pixel drops out on its own clock, more as the trail dims.
    let lum = sqrt(max(dot(trail, LUMA), 0.0));
    let h = hash3(vec3<f32>(floor(p), floor(t / dt))).x;
    let drop = dust * 0.35 * (1.0 - smoothstep(0.05, 0.6, lum));
    trail *= select(1.0, 0.25, h < drop);
    trail = max(trail - vec3<f32>(0.0008), vec3<f32>(0.0));

    let lit = max(emit, trail);
    let shown = max(c.rgb * base, lit);
    // The buffer is this output, so it must be what the trail continues from:
    // keep the trail on top of the clip rather than adding it twice.
    return vec4<f32>(shown, clamp(max(shown.r, max(shown.g, shown.b)), 0.0, 1.0)) * (mask * gain);
}
