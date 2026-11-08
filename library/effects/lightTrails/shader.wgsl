// lightTrails — moving light leaves a trail (a memory effect: shader-memory K1).
//
// `update` keeps the trail only: light over `threshold` is written into the layer's
// memory, which every frame drifts (rise + a slow curl), fades over `decay`, cools
// (green and blue fade faster than red, so gold → orange → ember red) and breaks up
// into dust (each pixel loses its light on its own random clock, so the tail
// disintegrates into sparks instead of thinning evenly). `effect` draws the clip ×
// `base` with the trail over it. The clip never enters the memory, so the lit wall
// can't smear with `rise` (the prototype's trap, settled by keeping memory apart).
//
// `decay` (K15): 0 = the trail is gone next frame, 1 = it never fades; retention per
// second = decay⁴ (0.65 ≈ 1.3 s to a tenth), the same mapping in every memory effect.
// Surface (f_param 8–10, the map trio): Mask the picture by the picked map; Flow steers
// the trail along the map's contours (it streams round the wall's shapes and clings to
// its lines instead of rising straight); Decay lets the map set how long the trail lasts
// (lingers on its white, burns out fast on its black). `update_mapped` carries both;
// `update` stays the original line for line, so amount 0 is the same arithmetic.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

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

// `vnoise` at one point from a cell's 8 corner hashes (z = 0 slice in c0, z = 1 in c1,
// each (000, 100, 010, 110)): the same arithmetic as `vnoise`, for a point in that cell.
fn vnoise_in(c0: vec4<f32>, c1: vec4<f32>, p: vec3<f32>) -> f32 {
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = mix(mix(c0.x, c0.y, u.x), mix(c0.z, c0.w, u.x), u.y);
    let b = mix(mix(c1.x, c1.y, u.x), mix(c1.z, c1.w, u.x), u.y);
    return mix(a, b, u.z);
}

// The curl's central differences of `vnoise` round q, `d` apart in x and in y: (nx, ny).
// All four points sit in q's lattice cell unless q is within `d` of a cell wall (about 3 %
// of pixels at d = 1.5 / 90), so they share its 8 corner hashes: 8 pcg3d instead of 32,
// the same values. Near a wall: the four reads as they were.
fn noise_diffs(q: vec3<f32>, d: f32) -> vec2<f32> {
    let px = q + vec3<f32>(d, 0.0, 0.0);
    let mx = q - vec3<f32>(d, 0.0, 0.0);
    let py = q + vec3<f32>(0.0, d, 0.0);
    let my = q - vec3<f32>(0.0, d, 0.0);
    let i = floor(q);
    if (all(floor(px) == i) && all(floor(mx) == i) && all(floor(py) == i) && all(floor(my) == i)) {
        let c0 = vec4<f32>(hash3(i).x, hash3(i + vec3<f32>(1.0, 0.0, 0.0)).x,
                           hash3(i + vec3<f32>(0.0, 1.0, 0.0)).x, hash3(i + vec3<f32>(1.0, 1.0, 0.0)).x);
        let c1 = vec4<f32>(hash3(i + vec3<f32>(0.0, 0.0, 1.0)).x, hash3(i + vec3<f32>(1.0, 0.0, 1.0)).x,
                           hash3(i + vec3<f32>(0.0, 1.0, 1.0)).x, hash3(i + vec3<f32>(1.0, 1.0, 1.0)).x);
        return vec2<f32>(vnoise_in(c0, c1, px) - vnoise_in(c0, c1, mx), vnoise_in(c0, c1, py) - vnoise_in(c0, c1, my));
    }
    return vec2<f32>(vnoise(px) - vnoise(mx), vnoise(py) - vnoise(my));
}

// K15: this frame's share of the memory that survives, from `decay` and `state.dt`.
fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}

// The clip's light over the key, leaning toward the trail colour.
fn emitted(uv: vec2<f32>) -> vec3<f32> {
    let thr = f_param(0u);
    let tint = c_param(0u).rgb * c_param(0u).rgb;
    let c = fx_in(uv);
    let b = sqrt(max(dot(c.rgb, LUMA), 0.0));
    let key = smoothstep(thr, thr + 0.2, b);
    return c.rgb * key * mix(vec3<f32>(1.0), tint / max(max(tint.r, max(tint.g, tint.b)), 1e-3), 0.5);
}

// ── The surface-map trio: f_param 8 map (catalog index), 9 mode, 10 amount ──
const M_MASK: u32 = 0u;
const M_FLOW: u32 = 1u;
const M_DECAY: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(8u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

// The update with the map acting (amount > 0).
fn update_mapped(uv: vec2<f32>) -> vec4<f32> {
    let rise = f_param(2u);
    let curl = f_param(3u);
    let cool = clamp(f_param(4u), 0.0, 1.0);
    let dust = clamp(f_param(5u), 0.0, 1.0);
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let t = state.time % 3600.0;

    // Where this pixel's light was a frame ago: drift up, plus a slow curl (the
    // gradient of a noise field turned 90°, so it swirls without sinking).
    let e = 1.5;
    let q = vec3<f32>(p / 90.0, t * 0.25);
    let nd = noise_diffs(q, e / 90.0);
    let nx = nd.x;
    let ny = nd.y;
    let swirl = vec2<f32>(ny, -nx) / max(length(vec2<f32>(nx, ny)), 1e-4);
    var vel = vec2<f32>(0.0, -rise) + swirl * curl;
    // The map: one read (Decay) or three (Flow's slope).
    let sm_mode = u32(f_param(9u) + 0.5);
    let sm_amt = clamp(f_param(10u), 0.0, 1.0);
    var decay = f_param(1u);
    if (sm_mode == M_FLOW) {
        // Along the contours (the slope turned 90°) plus a third as much up the slope,
        // so the trail streams round the map's shapes and settles on its white. At the
        // speed of rise + curl (at least 40 px/s); flat map: the old drift.
        let sl = sm_slope(uv, 0.012);
        let g = length(sl.xy);
        let n = sl.xy / max(g, 1e-4);
        let along = vec2<f32>(-n.y, n.x) + n * 0.35;
        let speed = max(abs(rise) + abs(curl), 40.0);
        vel = mix(vel, along * speed + swirl * curl * 0.3, sm_amt * smoothstep(0.0, 0.05, g));
    } else if (sm_mode == M_DECAY) {
        let fm = sm_field(uv, 0.003);
        decay = mix(decay, mix(decay * 0.3, 1.0 - (1.0 - decay) * 0.2, fm), sm_amt);
    }
    let prev = sample_feedback(uv - vel * state.dt / res).rgb;

    // Fade: red keeps `decay`; green and blue go faster with `cool`.
    let f = decay_factor(decay);
    var trail = prev * pow(vec3<f32>(f), vec3<f32>(1.0, 1.0 + 1.5 * cool, 1.0 + 3.0 * cool));
    // Dust: each pixel drops out on its own clock (one draw per update), more as the
    // trail dims.
    let lum = sqrt(max(dot(trail, LUMA), 0.0));
    let h = hash3(vec3<f32>(floor(p), f32(feedback_age() % 65536u))).x;
    let drop = dust * 0.35 * (1.0 - smoothstep(0.05, 0.6, lum)) * min(state.dt * 60.0, 1.0);
    trail *= select(1.0, 0.25, h < drop);
    trail = max(trail - vec3<f32>(0.0008), vec3<f32>(0.0));
    return vec4<f32>(max(emitted(uv), trail), 0.0);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    if (f_param(10u) > 0.0) { return update_mapped(uv); }
    let rise = f_param(2u);
    let curl = f_param(3u);
    let cool = clamp(f_param(4u), 0.0, 1.0);
    let dust = clamp(f_param(5u), 0.0, 1.0);
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let p = uv * res;
    let t = state.time % 3600.0;

    // Where this pixel's light was a frame ago: drift up, plus a slow curl (the
    // gradient of a noise field turned 90°, so it swirls without sinking).
    let e = 1.5;
    let q = vec3<f32>(p / 90.0, t * 0.25);
    let nd = noise_diffs(q, e / 90.0);
    let nx = nd.x;
    let ny = nd.y;
    let swirl = vec2<f32>(ny, -nx) / max(length(vec2<f32>(nx, ny)), 1e-4);
    let vel = vec2<f32>(0.0, -rise) + swirl * curl;
    let prev = sample_feedback(uv - vel * state.dt / res).rgb;

    // Fade: red keeps `decay`; green and blue go faster with `cool`.
    let f = decay_factor(f_param(1u));
    var trail = prev * pow(vec3<f32>(f), vec3<f32>(1.0, 1.0 + 1.5 * cool, 1.0 + 3.0 * cool));
    // Dust: each pixel drops out on its own clock (one draw per update), more as the
    // trail dims.
    let lum = sqrt(max(dot(trail, LUMA), 0.0));
    let h = hash3(vec3<f32>(floor(p), f32(feedback_age() % 65536u))).x;
    let drop = dust * 0.35 * (1.0 - smoothstep(0.05, 0.6, lum)) * min(state.dt * 60.0, 1.0);
    trail *= select(1.0, 0.25, h < drop);
    trail = max(trail - vec3<f32>(0.0008), vec3<f32>(0.0));
    return vec4<f32>(max(emitted(uv), trail), 0.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let base = f_param(6u);
    let gain = f_param(7u);
    let c = fx_in(uv);
    var shown = max(c.rgb * base, sample_feedback(uv).rgb);
    if (f_param(10u) > 0.0 && u32(f_param(9u) + 0.5) == M_MASK) {
        shown *= mix(1.0, sm_field(uv, 0.002), clamp(f_param(10u), 0.0, 1.0));
    }
    return vec4<f32>(shown, clamp(max(shown.r, max(shown.g, shown.b)), 0.0, 1.0)) * (mask * gain);
}
