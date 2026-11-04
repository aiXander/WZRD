// noiseResolve — pixels of a clip that change explode into digital static, then lock back
// into the picture channel by channel: still parts stay clean, motion boils.
// Adapted from "Noise Adapt" by VIDVOX (ISF stock shader, ISFVSN 2). Ported and reworked for WZRD.
//
// Memory (one texel per canvas pixel), per channel c:
//   clean: s.c < 2 is the clip value it tracks (every change under `threshold` is followed);
//   noisy: s.c = 2 + r, r the raw static draw (0..1), redrawn `boil` times a second
//   (positive, so the memory gate's means read true; f16 still holds r to 1/512).
//   s.a  = the static's light envelope (Lit: the brightest the clip was there; Edges: the
//          size of the change, fading fast; unused Everywhere).
// A clean channel whose clip value jumps by `threshold` or more turns noisy; a noisy one
// locks back (s = clip) on a lottery each update whose survival per second is decay⁴
// (frame-rate independent, unlike the original's per-frame lottery on the TIME-seeded hash).
// The lottery runs per static block and per channel, so blocks snap back as units and the
// colour comes back one channel at a time. effect() only draws the memory: clean channels
// show the clip × `base`, noisy ones the static × envelope × `noise_gain`, so static never
// lights the clip's black (Lit only), and black stays exactly 0.
// Audio (`react`): a low kick scrambles a ring that leaves the region's centre; highs
// scramble sparse blocks (sparkle). Both then re-resolve by the same lottery.
// Surface (f_param 13–15, the map trio): Mask / Reveal by the map; Warp pushes the clip read
// along the map's slope; Drive lets the map set the threshold (white: touchy, lingers;
// dark: calm, resolves fast).
// `decay` (K15): 0 = static is gone the next frame, 1 = it never resolves.

fn fx_in(uv: vec2<f32>) -> vec4<f32> {
    return sample_image(uv);
}

const NOISY: f32 = 2.0;             // memory values from here up are static
const MIN_THRESH: f32 = 0.011764706;   // 3/255, the original's floor
const W_LIT: u32 = 0u;
const W_EVERYWHERE: u32 = 1u;
const W_EDGES: u32 = 2u;
const C_RGB: u32 = 0u;
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_DRIVE: u32 = 3u;

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn hash3u(cell: vec2<u32>, k: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(cell, k))) * 2.3283064e-10;
}

fn decay_factor(decay: f32) -> f32 {
    let d = clamp(decay, 0.0, 1.0);
    return select(pow(d, 4.0 * state.dt), 0.0, d <= 0.0);
}

fn max3(v: vec3<f32>) -> f32 { return max(v.x, max(v.y, v.z)); }

// The static block a pixel belongs to (canvas-anchored, `block` canvas heights).
fn block_cell(uv: vec2<f32>) -> vec2<u32> {
    let px = max(f_param(3u) * state.resolution.y, 1.0);
    let c = floor(uv * state.resolution.xy / px);
    return vec2<u32>(vec2<i32>(c) + vec2<i32>(65536));
}

// The memory texel under canvas uv (exact: a filtered read would blend the noisy flag).
fn my_texel(uv: vec2<f32>) -> vec2<i32> {
    return vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel()));
}

fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(13u) + 0.5), uv, blur);
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    let res = max(state.resolution.xy, vec2<f32>(1.0));
    let where_mode = u32(f_param(7u) + 0.5);
    let color_mode = u32(f_param(8u) + 0.5);
    let per_channel = f_param(5u) > 0.5;
    let react = clamp(f_param(12u), 0.0, 1.0);
    let sm_mode = u32(f_param(14u) + 0.5);
    let sm_amt = clamp(f_param(15u), 0.0, 1.0);

    var thr = max(f_param(0u), MIN_THRESH);
    var linger = 1.0;
    var src = uv;
    if (sm_amt > 0.0) {
        if (sm_mode == M_DRIVE) {
            let f = sm_field(uv, 0.004);
            thr = mix(thr, mix(0.45, MIN_THRESH, f), sm_amt);
            linger = mix(1.0, mix(2.5, 0.35, f), sm_amt);
        } else if (sm_mode == M_WARP) {
            let e = 0.02;
            let f0 = sm_field(uv, e);
            let fx = sm_field(uv + vec2<f32>(e * res.y / res.x, 0.0), e);
            let fy = sm_field(uv + vec2<f32>(0.0, e), e);
            let lo = min(layer.image_box.xy, layer.image_box.zw);
            let hi = max(layer.image_box.xy, layer.image_box.zw);
            src = clamp(uv - vec2<f32>((fx - f0) * res.y / res.x, fy - f0) * (0.12 * sm_amt), lo, hi);
        }
    }
    let fresh = clamp(fx_in(src).rgb, vec3<f32>(0.0), vec3<f32>(1.99));

    let cell = block_cell(uv);
    let age = feedback_age();
    // The static draw: one per block per `boil` epoch (∫ boil dt, so a ride never jumps).
    let epoch = u32(i_param(2u)) & 0x3fffffffu;
    let draw = hash3u(cell, epoch * 2u + 1u);
    let r = select(vec3<f32>(draw.x), draw, color_mode == C_RGB);

    // Seed: resolve the clip out of noise, or start with it clean.
    if (age == 0u) {
        if (f_param(11u) > 0.5) { return vec4<f32>(fresh, 0.0); }
        let e0 = select(max3(fresh), 1.0, where_mode == W_EVERYWHERE);
        return vec4<f32>(NOISY + r, e0);
    }

    let prev = load_feedback(my_texel(uv));
    let noisy = prev.rgb >= vec3<f32>(NOISY);
    let clean = select(prev.rgb, vec3<f32>(0.0), noisy);

    // Clean channels that jumped by the threshold or more go noisy.
    let diff = abs(fresh - clean);
    var trig: vec3<bool>;
    if (per_channel) {
        trig = (diff >= vec3<f32>(thr)) & !noisy;
    } else {
        let dl = abs(dot(fresh - clean, vec3<f32>(1.0 / 3.0)));
        trig = vec3<bool>(dl >= thr && !any(noisy));
    }

    // Audio: a kick's ring leaves the region's centre and scrambles what it crosses;
    // highs scramble sparse blocks. Per block, per update.
    let lot = hash3u(cell ^ vec2<u32>(0x9e37u, 0x79b9u), age * 2u);
    if (react > 0.0) {
        let aspect = res.x / res.y;
        let bb = region_bbox();
        let reach = length((bb.zw - bb.xy) * vec2<f32>(aspect, 1.0)) * 0.6;
        let rr = length((uv - region_centroid()) * vec2<f32>(aspect, 1.0));
        let front = (rr - state.beat_phase * reach) / max(reach, 0.05);
        let ring = exp(-front * front * 180.0) * clamp(state.onset_low, 0.0, 1.0);
        let hi = clamp(state.audio_high, 0.0, 1.0);
        let p = react * (ring * 0.5 + hi * hi * 0.3 * state.dt);
        if (lot.z < p) { trig = vec3<bool>(true); }
    }

    // The lottery: a noisy channel stays noisy with this update's retention (Drive's
    // `linger` bends it: < 1 lingers, > 1 resolves sooner).
    let keep = pow(max(decay_factor(f_param(1u)), 1e-6), linger) * select(0.0, 1.0, f_param(1u) > 0.0);
    var stay: vec3<bool>;
    if (per_channel) {
        stay = noisy & (lot < vec3<f32>(keep));
    } else {
        stay = noisy & vec3<bool>(lot.x < keep);
    }
    let now_noisy = stay | trig;

    // The static's envelope.
    var env = prev.a;
    if (!any(now_noisy)) {
        env = 0.0;
    } else if (where_mode == W_EVERYWHERE) {
        env = 1.0;
    } else if (where_mode == W_EDGES) {
        let change = max3(select(vec3<f32>(0.0), diff, trig));
        env = max(env * exp(-7.0 * state.dt), min(change * 1.5, 1.0));
        if (any(trig) && !any(diff >= vec3<f32>(thr))) { env = max(env, 0.6 * max3(max(fresh, clean))); }
    } else {
        let bright = select(max3(fresh), max(max3(fresh), max3(clean)), any(trig));
        env = max(env, bright);
    }
    return vec4<f32>(select(fresh, NOISY + r, now_noisy), env);
}

// Identity up to 0.75, then a soft roll toward 1 (the clip stays bit-true, hot static bends).
fn knee(c: vec3<f32>) -> vec3<f32> {
    let over = max(c - vec3<f32>(0.75), vec3<f32>(0.0));
    return min(c, vec3<f32>(0.75)) + 0.25 * (vec3<f32>(1.0) - exp(-over * 4.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let levels = clamp(floor(f_param(4u) + 0.5), 2.0, 255.0);
    let noise_gain = f_param(6u);
    let where_mode = u32(f_param(7u) + 0.5);
    let color_mode = u32(f_param(8u) + 0.5);
    let base = f_param(9u);
    let gain = f_param(10u);
    let sm_mode = u32(f_param(14u) + 0.5);
    let sm_amt = clamp(f_param(15u), 0.0, 1.0);

    let s = load_feedback(my_texel(uv));
    var noisy = s.rgb >= vec3<f32>(NOISY);
    var r = clamp(s.rgb - vec3<f32>(NOISY), vec3<f32>(0.0), vec3<f32>(0.999));
    if (color_mode != C_RGB) {
        // Mono / Tinted static covers the whole pixel until its last channel locks.
        noisy = vec3<bool>(any(noisy));
        r = vec3<f32>(clamp(max3(s.rgb) - NOISY, 0.0, 0.999));
    }
    // The original steps its static to 1/255; `levels` crushes it. Squared: the draw is a
    // display value, this buffer is linear light.
    let q = min(floor(r * levels) / (levels - 1.0), vec3<f32>(1.0));
    let amp = select(min(max(s.a, 0.0) * 1.8, 1.0), 1.0, where_mode == W_EVERYWHERE);
    var hue = vec3<f32>(1.0);
    if (color_mode == 2u) {
        let t = c_param(0u).rgb;
        hue = t * t;
    }
    let stat = q * q * hue * (amp * noise_gain);
    var col = knee(select(max(s.rgb, vec3<f32>(0.0)) * base, stat, noisy));

    var k = mask * gain;
    if (sm_amt > 0.0 && sm_mode <= M_REVEAL) {
        let f = sm_field(uv, 0.004);
        k *= select(smoothstep(sm_amt - 0.1, sm_amt, f), mix(1.0, f, sm_amt), sm_mode == M_MASK);
    }
    col = max(col, vec3<f32>(0.0)) * k;
    return vec4<f32>(col, clamp(max3(col), 0.0, 1.0));
}
