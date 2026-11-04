// phoenixFire — a generator: a wall of living fire that climbs a surface.
// `energy` sets how far along it is (coals, flames, white-hot blaze), `warmth`
// reddens it. Put a `clip.energy` driver on both to tie it to the clip on another
// row, and it smoulders, blazes and dies with that footage.
// Audio: `audio` flares it on the low band.
// `speed` is integrated (descriptor `integrate`): riding it never jumps the flames.
// Surface (f_param 8–10, the map trio): Mask / Reveal light by the picked map; Warp
// bends the flames round the map's shapes; Energy lets the map set how far along the
// fire is, spot by spot: a blaze on its white, embers on its dark (pale stone burns).

const LIN_DEEP   = vec3<f32>(0.040, 0.0015, 0.0003);
const LIN_RED    = vec3<f32>(0.380, 0.0130, 0.0010);
const LIN_ORANGE = vec3<f32>(0.900, 0.1500, 0.0050);
const LIN_GOLD   = vec3<f32>(1.000, 0.4600, 0.0500);
const LIN_CREAM  = vec3<f32>(1.000, 0.8300, 0.5000);

fn h21(p: vec2<f32>) -> f32 {
    var q = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    q += dot(q, q.yzx + 33.33);
    return fract((q.x + q.y) * q.z);
}

fn vn(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(h21(i), h21(i + vec2<f32>(1.0, 0.0)), u.x),
               mix(h21(i + vec2<f32>(0.0, 1.0)), h21(i + vec2<f32>(1.0, 1.0)), u.x), u.y);
}

fn fbm(p0: vec2<f32>) -> f32 {
    var p = p0;
    var a = 0.5;
    var s = 0.0;
    for (var i = 0; i < 4; i++) {
        s += a * vn(p);
        p = vec2<f32>(p.x * 1.7 - p.y * 0.9, p.x * 0.9 + p.y * 1.7) + vec2<f32>(3.1, 1.7);
        a *= 0.5;
    }
    return s / 0.9375;
}

// Sharp creases where a noise field crosses its middle: flame licks, lava veins.
fn ridged(p: vec2<f32>) -> f32 {
    return 1.0 - abs(fbm(p) * 2.0 - 1.0);
}

fn palette(t0: f32) -> vec3<f32> {
    let t = clamp(t0, 0.0, 1.0) * 4.0;
    if (t < 1.0) { return mix(vec3<f32>(0.0), LIN_DEEP, t) + LIN_RED * t * t * 0.5; }
    if (t < 2.0) { return mix(LIN_DEEP + LIN_RED * 0.5, LIN_ORANGE, t - 1.0); }
    if (t < 3.0) { return mix(LIN_ORANGE, LIN_GOLD, t - 2.0); }
    return mix(LIN_GOLD, LIN_CREAM, t - 3.0);
}

fn sparks(p: vec2<f32>, t: f32, cols: f32, rate: f32, seed: f32) -> f32 {
    let q = vec2<f32>(p.x * cols + sin(p.y * 9.0 + seed + t * 0.7) * 0.35, p.y * cols * 0.42 - t * rate);
    let id = floor(q);
    let f = fract(q) - 0.5;
    let r = h21(id + seed);
    if (r > 0.30) { return 0.0; }
    let o = (vec2<f32>(h21(id + seed + 3.1), h21(id + seed + 7.7)) - 0.5) * 0.65;
    let d = length((f - o) * vec2<f32>(1.0, 0.42));
    let twinkle = 0.55 + 0.45 * sin(t * (6.0 + r * 18.0) + r * 40.0);
    return (1.0 - smoothstep(0.0, 0.07, d)) * twinkle;
}

// ── The surface-map trio: f_param 8 map (catalog index), 9 mode, 10 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_ENERGY: u32 = 3u;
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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask < 0.002) { return vec4<f32>(0.0); }
    let gain = f_param(0u);
    let height = f_param(1u);
    let speed = f_param(2u);
    let scale = f_param(3u);
    let energy = f_param(4u);
    let red = f_param(5u);
    let audio = f_param(6u);
    let spark_amt = f_param(7u);
    let sm_mode = u32(f_param(9u) + 0.5);
    let sm_amt = clamp(f_param(10u), 0.0, 1.0);
    // The map: one read (Mask, Reveal, Energy) or three (Warp's slope), none at amount 0.
    var sm_f = 1.0;
    var fuv = uv;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let sl = sm_slope(uv, 0.035);
            fuv -= sl.xy * vec2<f32>(state.resolution.y / max(state.resolution.x, 1.0), 1.0) * (0.08 * sm_amt);
        } else {
            sm_f = sm_field(uv, select(0.004, 0.015, sm_mode == M_ENERGY));
        }
    }

    var e = energy;
    let alive = smoothstep(0.0, 0.03, e);
    e = clamp(e + alive * audio * (0.18 * state.audio_low + 0.30 * state.onset_low), 0.0, 1.15);
    if (sm_amt > 0.0 && sm_mode == M_ENERGY) {
        e = clamp(e * mix(1.0, 0.15 + 1.25 * sm_f, sm_amt), 0.0, 1.15);
    }
    if (e < 0.003) { return vec4<f32>(0.0); }

    let b = region_bbox();
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let span = max(b.w - b.y, 0.001);
    let y = clamp((b.w - fuv.y) / span, 0.0, 1.0);     // 0 base, 1 top
    let x = (fuv.x - b.x) * aspect / span;
    // ∫ speed dt (descriptor `integrate`): riding `speed` never jumps the flames.
    let t = i_param(2u);
    let seed = region_seed() * 37.0;

    // Each column reaches its own height, wandering in time.
    let tongue = fbm(vec2<f32>(x * scale * 0.55 + seed, t * 0.3));
    let rise = smoothstep(0.08, 0.95, e);
    let reach = (0.03 + 1.3 * rise) * (0.45 + 1.1 * tongue) * height;
    let f = (reach - y) / max(reach, 0.04);             // 1 base .. 0 flame tip
    let tip = 1.0 - clamp(f, 0.0, 1.0);

    // Flame licks: warped creases, tall and thin, scrolling upward. The warp
    // grows with height so tongues leave the base straight and curl at the top.
    let p = vec2<f32>(x * scale * 2.4, y * scale * 0.4 - t * 0.85) + seed;
    let w = vec2<f32>(fbm(p * 0.6 + vec2<f32>(0.0, t * 0.25)),
                      fbm(p * 0.6 + vec2<f32>(5.2, 1.3 - t * 0.2))) - 0.5;
    let warp = vec2<f32>(w.x * (1.3 + 1.6 * tip), w.y * (0.7 + 0.5 * tip));
    let r1 = ridged(p + warp);
    let r2 = ridged(p * vec2<f32>(2.3, 1.35) + warp * 1.7 + vec2<f32>(11.0, t * 0.3));
    let k1 = smoothstep(0.87 + 0.08 * tip, 1.0, r1);    // cores thin toward the tip
    let k2 = smoothstep(0.91 + 0.05 * tip, 1.0, r2);
    let halo = smoothstep(0.70, 1.0, r1);
    let lick = k1 * k1 * 0.82 + k2 * k2 * 0.38 + halo * halo * 0.30;

    // Density: near the base most of it burns, near the tip only the creases.
    let d = lick + clamp(f, -0.6, 1.0) * 0.35 - 0.28;
    let temp = smoothstep(0.0, 0.74, d) * (0.40 + 0.66 * e) - red * 0.26;
    let flame = smoothstep(0.0, 0.22, d);
    var rgb = palette(temp) * flame * (0.5 + 0.55 * e);

    // Lava veins: thin wandering fractures in the wall's lower part. They
    // lead when the fire is young and sink under the flames as it grows.
    let ember_h = 0.09 + 0.26 * e;
    let ember_on = (1.0 - smoothstep(ember_h * 0.4, ember_h * 1.3, y + (w.y) * 0.1)) * alive;
    if (ember_on > 0.003) {
        let cp = vec2<f32>(x, y * 1.3) * 7.0 + seed;
        let v = ridged(cp + w * 0.9);
        let v2 = v * v * v * v * v * v * v * v;
        let vein = v2 * v2 * smoothstep(0.32, 0.62, fbm(cp * 0.55 + 9.0));
        let flow = 0.6 + 0.4 * sin(t * 1.9 + fbm(cp * 0.9) * 14.0);
        rgb += palette(0.42 + 0.34 * e - red * 0.12 + vein * 0.2) * vein * flow * ember_on * 1.4;
    }

    // Firelight on the wall: glow up from the base, plus the phoenix's light
    // spilling across from the facade side at the peak.
    let flicker = 0.75 + 0.25 * vn(vec2<f32>(t * 2.3, seed));
    let up = exp(-y * 3.6) * (0.012 + 0.10 * e);
    let side = exp(-(b.z - uv.x) * aspect * 9.0 / span) * smoothstep(0.45, 1.0, e) * 0.09;
    rgb += LIN_ORANGE * (up + side) * flicker * mix(1.0, 0.45, red);

    // Sparks rising, only once the fire has real energy.
    let spark_on = smoothstep(0.22, 0.65, e) * spark_amt * (1.0 - smoothstep(0.55, 1.05, y / max(reach * 1.25, 0.1)));
    if (spark_on > 0.003) {
        let s = sparks(vec2<f32>(x, y), t, 15.0, 1.15, 2.3) + 0.7 * sparks(vec2<f32>(x, y), t, 26.0, 0.8, 9.1);
        rgb += mix(LIN_GOLD, LIN_CREAM, 0.55) * s * spark_on * 1.8;
    }

    var k = mask * gain;
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            k *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            k *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        }
    }
    return vec4<f32>(rgb * k, clamp(max(rgb.r, max(rgb.g, rgb.b)), 0.0, 1.0) * k);
}
