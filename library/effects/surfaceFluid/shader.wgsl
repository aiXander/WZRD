// surfaceFluid — kicks tear the wall's own picture off as smoke. Library generator.
// The wall's own picture stays lit at `background` and swells by `pulse` on each hit
// (`trigger`, no driver needed). The hit stamps that picture (its brightness pattern,
// optionally weighted toward its drawn lines) into a fluid as smoke, then a gust blows
// it off: the smoke covers the wall behind it, turns from white to `glow` as it
// leaves, curls away and fades. The fluid keeps rolling between hits, so the next
// kick's smoke is caught in the eddies the last one left.
//
// Memory (`"memory": {"steps": 2, "scale": 0.5}`): a 2D fluid on a half-resolution
// grid, two steps a frame (half of one full-scale update). Each texel:
//   xy = velocity, canvas heights per second (aspect-corrected, y down),
//   z  = smoke density (the stamped picture, 0..~1.5),
//   w  = heat (1 when stamped, cools faster than the smoke fades; hot rises).
// The smoke is light, not paint: projected white, the real wall colours it wherever
// it drifts, and `compensate` divides by the wall under it so the pattern it carries
// (stone, mortar, window bars) reads as itself on any material.
//
// One step (`update`): semi-Lagrangian back-trace of all four channels (stable at
// any speed), a touch of viscosity, vorticity confinement (Fedkiw: ε (N × ω),
// N = ∇|ω| normalised; restores the curls the grid's numerical diffusion eats,
// `swirl`), then the forces: the gust along `blow`, broken up by curl noise
// (`turbulence`, `eddy_size`; divergence-free), and buoyancy on hot smoke (`rise`).
// Each hit runs a timeline read off the envelope (time since the hit = −0.18·ln(env),
// no state): the wall's picture fades in over `fade_in`, then the gust blows; with
// `sweep` the hit crosses the wall as a front instead of landing everywhere at once.
// There is no pressure solve: no pass for its iterations, and a one-step
// grad-div stand-in went unstable on this grid (2026-11-05).
//
// Rejected first version (2026-11-05): advecting a "where did this pixel come from"
// offset and redrawing the whole photo through it. The fluid had to be damped so
// hard to go dark between kicks that no eddy ever formed, and the moved copy over
// the real wall read as a wobbling double image, not matter torn off.
//
// Surface trio (f_param 29–31): Mask lights the smoke by the map; Drive stamps and
// pushes only where the map is white (only the lines, pale stone or region centres
// tear off), read in `update`.

const TAU: f32 = 6.2831853;
const LUMA = vec3<f32>(0.2126, 0.7152, 0.0722);
const MAX_SPEED: f32 = 3.0;      // canvas heights / s
const ONSET_TAU: f32 = 0.18;     // the engine's onset envelope decay, s
const STEPS: f32 = 2.0;          // = the descriptor's memory.steps

// Dials (f_param index).
const P_FORCE: u32 = 0u;
const P_TRIGGER: u32 = 1u;
const P_GUST: u32 = 2u;
const P_BLOW: u32 = 3u;
const P_ANGLE: u32 = 4u;
const P_CX: u32 = 5u;
const P_CY: u32 = 6u;
const P_SWEEP: u32 = 7u;
const P_FADE: u32 = 8u;
const P_TURB: u32 = 9u;
const P_EDDY: u32 = 10u;
const P_SWIRL: u32 = 11u;
const P_RISE: u32 = 12u;
const P_CALM: u32 = 13u;
const P_TEAR: u32 = 14u;
const P_LINES: u32 = 15u;
const P_DECAY: u32 = 16u;
const P_WISPS: u32 = 17u;
const P_SOFT: u32 = 18u;
const P_BILLOW: u32 = 19u;
const P_GRAIN: u32 = 20u;
const P_SHADING: u32 = 21u;
const P_IDLE: u32 = 22u;
const P_REST: u32 = 23u;           // `background`
const P_PULSE: u32 = 24u;
const P_SMOKE: u32 = 25u;
const P_COMP: u32 = 26u;
const P_HEAT: u32 = 27u;           // `tint`
const P_GAIN: u32 = 28u;
const P_MAP: u32 = 29u;
const P_MAP_MODE: u32 = 30u;
const P_MAP_AMT: u32 = 31u;

// ── helpers ──
// One integer hash per lattice point (a 32-bit mix, half of pcg2d's work): every noise
// call is 4 hashes, and pcg2d in the draw's four noise calls cost ~0.2 ms of full canvas.
fn hash_i(p: vec2<i32>) -> f32 {
    var h = (u32(p.x) * 0x8da6b343u) ^ (u32(p.y) * 0xd8163841u);
    h ^= h >> 16u;
    h *= 0x7feb352du;
    h ^= h >> 15u;
    return f32(h) * 2.3283064e-10;
}

// Value noise with its analytic gradient: (value, d/dx, d/dy).
fn vnoised(p: vec2<f32>) -> vec3<f32> {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    let du = 6.0 * f * (1.0 - f);
    let ii = vec2<i32>(i);
    let a = hash_i(ii); let b = hash_i(ii + vec2<i32>(1, 0));
    let c = hash_i(ii + vec2<i32>(0, 1)); let e = hash_i(ii + vec2<i32>(1, 1));
    let k = a - b - c + e;
    return vec3<f32>(a + (b - a) * u.x + (c - a) * u.y + k * u.x * u.y,
                     du * vec2<f32>(b - a + k * u.y, c - a + k * u.x));
}
// Divergence-free curl noise, two octaves, |v| ~ 1. `t` drifts the octaves against
// each other so the eddies change shape instead of sliding.
fn curl2(p: vec2<f32>, t: f32) -> vec2<f32> {
    let a = vnoised(p + vec2<f32>(0.37 * t, -0.23 * t));
    let q = mat2x2<f32>(0.8, 0.6, -0.6, 0.8) * p * 2.03 + vec2<f32>(-0.31 * t + 5.2, 0.29 * t + 1.3);
    let b = vnoised(q);
    let g = a.yz + b.yz * 2.03 * 0.5;
    return vec2<f32>(g.y, -g.x) * 0.9;
}
fn wrap_t(rate: f32, period: f32) -> f32 { return (state.time * rate) % period; }

fn aspect() -> f32 {
    return state.resolution.x / max(state.resolution.y, 1.0);
}

// ── the trigger ──
// 0 Kick, 1 Snare, 2 Hats (onset envelopes), 3 Bass level (a continuous push),
// 4 Beat, 5 Bar (the clock, shaped like an onset so every mode hits alike), 6 Manual
// (`gust`: ride it or put a driver on it).
fn trigger_env(mode: u32) -> f32 {
    switch (mode) {
        case 0u: { return state.onset_low; }
        case 1u: { return state.onset_mid; }
        case 2u: { return state.onset_high; }
        case 3u: { return state.audio_low * state.audio_low; }
        case 4u: { return exp(-state.beat_phase * 60.0 / max(state.bpm, 1.0) / ONSET_TAU); }
        case 5u: { return exp(-state.bar_phase * 240.0 / max(state.bpm, 1.0) / ONSET_TAU); }
        default: { return clamp(f_param(P_GUST), 0.0, 1.0); }
    }
}

fn wind_dir() -> vec2<f32> {
    let ang = f_param(P_ANGLE) / 360.0 * TAU;
    return vec2<f32>(cos(ang), -sin(ang));
}

// From the blow centre to `uv`, in canvas heights.
fn from_centre(uv: vec2<f32>) -> vec2<f32> {
    let b = layer.layer_box;
    let c = b.xy + vec2<f32>(f_param(P_CX), f_param(P_CY)) * (b.zw - b.xy);
    return (uv - c) * vec2<f32>(aspect(), 1.0);
}

// The gust's direction at `uv` (unit-ish, canvas heights, y down).
fn blow_dir(uv: vec2<f32>, mode: u32) -> vec2<f32> {
    let wind = wind_dir();
    if (mode == 0u) {
        return wind;
    }
    if (mode == 4u) {
        // Along the wall's lines, the way that's closest to `angle`; plain wind where
        // the wall has no clear direction.
        let f = surface_flow(uv, 0.01);
        let along = f.xy * select(-1.0, 1.0, dot(f.xy, wind) >= 0.0);
        return mix(wind, along, clamp(f.z * 1.5, 0.0, 1.0));
    }
    let r = from_centre(uv);
    let out = r / (length(r) + 0.04);
    if (mode == 1u) { return out; }
    if (mode == 2u) { return -out; }
    return vec2<f32>(-out.y, out.x);    // 3: swirl
}

// Where the front is at `uv`: 0 where the gust lands first … 1 where it lands last
// (the windward edge across the box for wind, the centre outward for burst and
// swirl, the rim inward for implode).
fn front_order(uv: vec2<f32>, mode: u32) -> f32 {
    let b = layer.layer_box;
    let asp = vec2<f32>(aspect(), 1.0);
    if (mode == 0u || mode == 4u) {
        let w = wind_dir();
        let d0 = dot(b.xy * asp, w);
        let d1 = dot(vec2<f32>(b.z, b.y) * asp, w);
        let d2 = dot(vec2<f32>(b.x, b.w) * asp, w);
        let d3 = dot(b.zw * asp, w);
        let lo = min(min(d0, d1), min(d2, d3));
        let hi = max(max(d0, d1), max(d2, d3));
        return clamp((dot(uv * asp, w) - lo) / max(hi - lo, 1e-4), 0.0, 1.0);
    }
    let reach = max(length((b.zw - b.xy) * asp), 1e-4);
    let r = clamp(length(from_centre(uv)) / reach, 0.0, 1.0);
    return select(r, 1.0 - r, mode == 2u);
}

// The hit's timeline at `uv`: (stamp, push, pulse). For the hit triggers (Kick … Bar)
// the time since the hit comes from the envelope's own decay (exp(-t/0.18)):
// −0.18·ln(env), no state. The wall's picture is stamped into the smoke over
// `fade_in`, in place, everywhere at once (later across the wall with `sweep`); only
// then does the gust push. Stamping while the gust already pushed smeared the fresh
// picture downwind into a flat white band at the front (2026-11-05). `pulse` is the
// background's swell: up over `fade_in`, then a 0.25 s decay. The level triggers
// (Bass level, Manual) stamp while the push is strong, with no timeline.
fn hit_timeline(uv: vec2<f32>, trig: u32, blow: u32) -> vec3<f32> {
    let raw = trigger_env(trig);
    if (trig == 3u || trig == 6u) {
        return vec3<f32>(smoothstep(0.35, 0.75, raw), raw, raw);
    }
    var since = -ONSET_TAU * log(max(raw, 1e-6));
    let sweep = f_param(P_SWEEP) * 0.35;             // s for the front to cross
    if (sweep > 0.0) {
        since -= front_order(uv, blow) * sweep;
    }
    let fade = max(f_param(P_FADE), 0.001);
    let rise = smoothstep(0.0, fade, since);
    let stamp = rise * (1.0 - smoothstep(fade + 0.03, fade + 0.08, since));
    let after = since - fade;
    let push = select(0.0, exp(-after / ONSET_TAU), after >= 0.0);
    let pulse = rise * exp(-max(after, 0.0) / 0.25);
    return vec3<f32>(stamp, push, pulse);
}

fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(P_MAP) + 0.5), uv, blur);
}

// The wall's static reads, baked once (shader-memory P1, `fn prepare`) so `structure`
// and the compensate divisor are one tap: x = the lit photo's brightness through the
// tear's curve, y = the XDoG line art (−1 without that map), z = coverage, w = the lit
// photo's brightest channel at a 0.004 blur.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let lum = dot(surface_lit(uv, 0.0), LUMA);
    let l = select(-1.0, conditioning_field(MAP_LINEART_XDOG, uv, 0.0), conditioning_bound(MAP_LINEART_XDOG));
    let wall = surface_lit(uv, 0.004);
    return vec4<f32>(smoothstep(0.03, 0.6, lum), l, surface_coverage(uv, 0.0), max(max(wall.r, wall.g), wall.b));
}

// The picture a kick tears off here: the lit photo's brightness (pale stone bright,
// mortar, glass and sky dark), leaning toward the wall's drawn lines with `lines`.
fn structure(uv: vec2<f32>) -> f32 {
    let w = sample_prepared(uv, 0.0);
    var s = w.x;
    let lines = clamp(f_param(P_LINES), 0.0, 1.0);
    if (lines > 0.0 && w.y >= 0.0) {
        s = mix(s, max(w.y, s * 0.25), lines);
    }
    return s * w.z;
}

// Smoke and heat at `p` through a Catmull-Rom bicubic (5 bilinear taps, corners
// skipped). Bilinear back-tracing re-blurs the smoke every step: the torn-off picture
// went to flat fog in ~20 steps and no filament survived. The bicubic keeps it sharp;
// its overshoot is cut at 0.
fn smoke_at(p: vec2<f32>, tx: vec2<f32>) -> vec2<f32> {
    let pos = (p - layer.layer_box.xy) / tx - 0.5;
    let c = floor(pos);
    let f = pos - c;
    let w0 = f * (-0.5 + f * (1.0 - 0.5 * f));
    let w1 = 1.0 + f * f * (-2.5 + 1.5 * f);
    let w2 = f * (0.5 + f * (2.0 - 1.5 * f));
    let w3 = f * f * (-0.5 + 0.5 * f);
    let w12 = w1 + w2;
    let o12 = w2 / w12;
    let base = layer.layer_box.xy;
    let t0 = base + (c - 0.5) * tx;
    let t3 = base + (c + 2.5) * tx;
    let t12 = base + (c + 0.5 + o12) * tx;
    var r = sample_feedback(vec2<f32>(t12.x, t0.y)).zw * (w12.x * w0.y);
    r += sample_feedback(vec2<f32>(t0.x, t12.y)).zw * (w0.x * w12.y);
    r += sample_feedback(t12).zw * (w12.x * w12.y);
    r += sample_feedback(vec2<f32>(t3.x, t12.y)).zw * (w3.x * w12.y);
    r += sample_feedback(vec2<f32>(t12.x, t3.y)).zw * (w12.x * w3.y);
    let wsum = w12.x * w0.y + w0.x * w12.y + w12.x * w12.y + w3.x * w12.y + w12.x * w3.y;
    return max(r / wsum, vec2<f32>(0.0));
}

fn fb(me: vec2<i32>, o: vec2<i32>, last: vec2<i32>) -> vec2<f32> {
    return load_feedback(clamp(me + o, vec2<i32>(0), last)).xy;
}

fn update(uv: vec2<f32>) -> vec4<f32> {
    if (feedback_age() == 0u) {
        return vec4<f32>(0.0);
    }
    let asp = aspect();
    let to_uv = vec2<f32>(1.0 / asp, 1.0);
    let h = state.dt / STEPS;
    let tx = feedback_texel();
    let me = vec2<i32>(floor((uv - layer.layer_box.xy) / tx));
    let last = vec2<i32>(round((layer.layer_box.zw - layer.layer_box.xy) / tx)) - 1;

    // Last step's velocity around this texel (y down: +j is below).
    let c  = fb(me, vec2<i32>(0, 0), last);
    let l  = fb(me, vec2<i32>(-1, 0), last);
    let r  = fb(me, vec2<i32>(1, 0), last);
    let u  = fb(me, vec2<i32>(0, -1), last);
    let d  = fb(me, vec2<i32>(0, 1), last);

    // Advect everything along the velocity.
    let back = uv - c * h * to_uv;
    var v = sample_feedback(back).xy;
    let sh = smoke_at(back, tx);
    var smoke = sh.x;
    var heat = sh.y;

    // A little viscosity keeps the grid smooth.
    v += 0.04 * (l + r + u + d - 4.0 * c);

    // Vorticity confinement. ω in texel differences (velocity units); ε in 1/s.
    let swirl = f_param(P_SWIRL);
    if (swirl > 0.0) {
        let ul = fb(me, vec2<i32>(-1, -1), last);
        let ur = fb(me, vec2<i32>(1, -1), last);
        let dl = fb(me, vec2<i32>(-1, 1), last);
        let dr = fb(me, vec2<i32>(1, 1), last);
        let l2 = fb(me, vec2<i32>(-2, 0), last);
        let r2 = fb(me, vec2<i32>(2, 0), last);
        let u2 = fb(me, vec2<i32>(0, -2), last);
        let d2 = fb(me, vec2<i32>(0, 2), last);
        let w_c = 0.5 * ((r.y - l.y) - (d.x - u.x));
        let w_r = 0.5 * ((r2.y - c.y) - (dr.x - ur.x));
        let w_l = 0.5 * ((c.y - l2.y) - (dl.x - ul.x));
        let w_d = 0.5 * ((dr.y - dl.y) - (d2.x - c.x));
        let w_u = 0.5 * ((ur.y - ul.y) - (c.x - u2.x));
        let gw = vec2<f32>(abs(w_r) - abs(w_l), abs(w_d) - abs(w_u)) * 0.5;
        let nn = gw / (length(gw) + 0.002);
        v += h * swirl * 60.0 * vec2<f32>(nn.y * w_c, -nn.x * w_c);
    }

    let trig = u32(f_param(P_TRIGGER) + 0.5);
    let blow = u32(f_param(P_BLOW) + 0.5);
    let tl = hit_timeline(uv, trig, blow);
    let stamp = tl.x;
    let env = tl.y;
    var drive = 1.0;
    let sm_amt = clamp(f_param(P_MAP_AMT), 0.0, 1.0);
    if (sm_amt > 0.0 && u32(f_param(P_MAP_MODE) + 0.5) == 1u) {
        drive = mix(1.0, 2.0 * smoothstep(0.05, 0.6, sm_field(uv, 0.006)), sm_amt);
    }
    let idle = f_param(P_IDLE);
    var accel = vec2<f32>(0.0);
    if (env > 0.002 || idle > 0.0) {
        // Noise lives in canvas-height space; eddy_size 1 = eddies about a sixth of it.
        let p = (uv - layer.layer_box.xy) * vec2<f32>(asp, 1.0) * (6.0 / max(f_param(P_EDDY), 0.05));
        let curl = curl2(p, wrap_t(0.35, 1000.0));
        let turb = clamp(f_param(P_TURB), 0.0, 1.0);
        let push = blow_dir(uv, blow) * (1.0 - 0.6 * turb) + curl * turb * 1.6;
        accel = push * env * f_param(P_FORCE) * 4.0 * drive + curl * idle * 0.5;
    }
    // Hot smoke rises.
    accel.y -= f_param(P_RISE) * 0.9 * heat;
    v += accel * h;
    v *= exp(-f_param(P_CALM) * h);
    v *= min(1.0, MAX_SPEED / max(length(v), 1e-6));

    // Fade: the library's `decay` (K15): smoke kept per second = decay⁴, so 0 is gone
    // next step and 1 never fades (0.31 ≈ the old `dissolve` 0.55). Heat cools twice as
    // fast, so fresh smoke is hot and the trail behind it cools.
    let decay = clamp(f_param(P_DECAY), 0.0, 1.0);
    let keep = select(pow(decay, 4.0 * h), 0.0, decay <= 0.0);
    smoke *= keep;
    heat *= keep * keep;

    // The tear: the wall's picture here enters the smoke (by max, so it stays
    // bounded). Only for the hit's first moments: stamping for the whole envelope kept
    // re-lighting the wall in place, a flash rather than a tear.
    let tear = f_param(P_TEAR) * stamp * drive;
    if (tear > 0.002) {
        let s = min(tear, 1.5) * structure(uv);
        heat = max(heat, min(stamp, 1.0) * step(0.001, s));
        smoke = max(smoke, s);
    }
    return vec4<f32>(v, clamp(smoke, 0.0, 2.0), clamp(heat, 0.0, 1.0));
}

// Value noise, value only (the draw's detail needs no gradient).
fn vnoise(p: vec2<f32>) -> f32 {
    let fl = floor(p);
    let f = p - fl;
    let i = vec2<i32>(fl);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash_i(i); let b = hash_i(i + vec2<i32>(1, 0));
    let c = hash_i(i + vec2<i32>(0, 1)); let e = hash_i(i + vec2<i32>(1, 1));
    return mix(mix(a, b, u.x), mix(c, e, u.x), u.y);
}

// Billow (x, 26 cycles per canvas height) and grain (y, 190) carried by the flow (the
// flow-map trick): two copies dragged along the local velocity `vel` over a 0.6 s
// cycle, half a cycle apart, crossfaded so neither's reset shows. Detail then rolls
// with the smoke instead of sliding over it. One function for both, four noise
// calls: separate billow (2 octaves) and grain passes pushed the draw past a
// register cliff on the M2 (0.9 → 2.9 ms with soft + billow + grain on together).
fn flow_detail(p: vec2<f32>, vel: vec2<f32>) -> vec2<f32> {
    let period = 0.6;
    let ph0 = fract(state.time / period);
    let ph1 = fract(state.time / period + 0.5);
    let q0 = p - vel * (ph0 * period);
    let q1 = p - vel * (ph1 * period);
    let w = abs(1.0 - 2.0 * ph0);                    // 1 when copy 0 resets → show copy 1
    let b = mix(vnoise(q0 * 26.0), vnoise(q1 * 26.0 + vec2<f32>(13.7, 3.3)), w);
    let g = mix(vnoise(q0 * 190.0 + vec2<f32>(5.1, 0.0)), vnoise(q1 * 190.0 + vec2<f32>(1.7, 9.2)), w);
    // Crossfading two noises flattens their contrast; stretch it back about the mean.
    return clamp((vec2<f32>(b, g) - 0.5) * 1.7 + 0.5, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) {
        return vec4<f32>(0.0);
    }
    let asp = aspect();
    let to_uv = vec2<f32>(1.0 / asp, 1.0);

    let m0 = sample_feedback(uv);
    let rest = clamp(f_param(P_REST), 0.0, 1.0);
    if (m0.z < 0.0005 && rest <= 0.0) {
        return vec4<f32>(0.0);
    }

    // Compensate: divide by the wall under the light, so the carried pattern reads
    // as itself on brick, stone or plaster alike (floored: glass and sky can't be
    // lifted).
    let wb = sample_prepared(uv, 0.0).w;
    let comp = clamp(f_param(P_COMP), 0.0, 1.0);
    let k = 1.0 / mix(1.0, max(wb, 0.12), comp) * f_param(P_GAIN);

    // The background: the wall's own picture held at `background`, swelling by
    // `pulse` on each hit instead of flashing from black. Through the same transfer
    // as the smoke (1 − e^−2.6s, squared), so a fresh stamp sits exactly on it.
    // Level = how bright smoke and wall both are now.
    let swell = 1.0 + f_param(P_PULSE) * hit_timeline(uv, u32(f_param(P_TRIGGER) + 0.5), u32(f_param(P_BLOW) + 0.5)).z;
    var bg = 0.0;
    if (rest > 0.0) {
        let ab = 1.0 - exp(-2.6 * structure(uv));
        bg = rest * swell * ab * ab;
    }
    if (m0.z < 0.0005) {
        return finish(vec3<f32>(bg * k), uv, mask);
    }

    let ph = uv * vec2<f32>(asp, 1.0);              // canvas heights
    let age = 1.0 - m0.w;                            // 0 fresh … 1 cooled

    // Wisps: read the smoke through fine curl noise, more as it cools, so a trail
    // breaks into threads finer than the grid.
    var at = uv;
    let wisps = f_param(P_WISPS);
    if (wisps > 0.0) {
        let t = wrap_t(0.6, 1000.0);
        let g = vnoised(ph * 24.0 + vec2<f32>(0.37 * t, -0.23 * t)).yz;
        at += vec2<f32>(g.y, -g.x) * wisps * (1.0 - 0.7 * m0.w) * 0.011 * to_uv;
    }
    let m = sample_feedback(at);
    let vel = m.xy;
    var smoke = max(m.z, 0.0);

    // Soft: smoke spreads as it ages. Fresh smoke stays crisp (it is still the wall's
    // picture); cooled smoke reads through a 4-tap blur up to ~0.025 canvas heights.
    let soft = f_param(P_SOFT);
    if (soft > 0.0) {
        let r = soft * (0.002 + 0.024 * age) * to_uv;
        let b = sample_feedback(at + vec2<f32>(r.x, r.y * 0.4)).z + sample_feedback(at - vec2<f32>(r.x, r.y * 0.4)).z
              + sample_feedback(at + vec2<f32>(-r.x * 0.4, r.y)).z + sample_feedback(at + vec2<f32>(r.x * 0.4, -r.y)).z;
        smoke = mix(smoke, max(b * 0.25, 0.0), clamp(soft * (0.4 + 0.6 * age), 0.0, 1.0));
    }

    // Billows (soft cloudy lumps, contrast growing as the smoke cools: fresh smoke is
    // still the wall's picture) and grain (fine soft specks, strongest where the smoke
    // is thin, so it breaks into dust instead of a sheet; ~4 px at 768 rows).
    let billow = f_param(P_BILLOW);
    let grain = f_param(P_GRAIN);
    if ((billow > 0.0 || grain > 0.0) && smoke > 0.002) {
        let n = flow_detail(ph, vel);
        smoke *= mix(1.0, 0.25 + 1.5 * n.x * n.x, clamp(billow * (0.35 + 0.65 * age), 0.0, 1.0));
        let specks = smoothstep(0.42, 0.95, n.y);
        let thin = 1.0 - smoothstep(0.1, 0.6, smoke);
        smoke *= mix(1.0, 0.15 + 2.2 * specks, grain * (0.4 + 0.6 * thin));
    }

    // Smoke coverage: light builds up through it like through a real volume
    // (1 − e^−kd), soft at the edges, not through a threshold (that cut torn-paper
    // edges). The floor rises as the smoke cools, so old thin haze is gone before the
    // next hit while fresh smoke keeps its soft edge.
    let floor_d = mix(0.02, 0.12, age);
    let a = 1.0 - exp(-2.6 * max(smoke - floor_d, 0.0));

    // Shading: smoke lies between this spot and a light up and to the left, so thick
    // cores sit in their own shadow and the edges facing the light glow. One tap.
    var shade = 1.0;
    let shading = f_param(P_SHADING);
    if (shading > 0.0) {
        let toward = sample_feedback(at + vec2<f32>(-0.012, -0.018) * to_uv).z;
        shade = mix(1.0, 1.35 * exp(-2.2 * max(toward, 0.0)), shading);
    }

    // Colour: hot smoke white, cooling toward `glow` by `tint` (unnormalised: a pale
    // glow stays pale, as in the look that read best).
    let g = c_param(0u).rgb * c_param(0u).rgb;
    let col = mix(vec3<f32>(1.0), mix(vec3<f32>(1.0), g, clamp(f_param(P_HEAT), 0.0, 1.0)), 1.0 - m.w);

    // Smoke is its own light (`smoke` 1 = as bright as the wall's picture at full) and
    // covers the dim wall behind it (`a`). The hit therefore lifts the stamped wall
    // from `background` to the smoke's level, then blows it off: with the background
    // at ~0.3 that is a ~2.5× swing in light instead of black → full. Two rejected
    // ends (2026-11-05): background 0 strobed (black → full every kick); smoke at the
    // background's own level returned exactly the wall in place, no flash at all, but
    // the smoke read as a flat tinted overlay.
    let smoke_light = col * (f_param(P_SMOKE) * swell * a * a * shade);
    let lit = vec3<f32>(bg * (1.0 - a)) + smoke_light;
    return finish(lit * k, uv, mask);
}

// The map's Mask, then roll off, never clip: hot cores desaturate toward white.
fn finish(c: vec3<f32>, uv: vec2<f32>, mask: f32) -> vec4<f32> {
    var out = max(c, vec3<f32>(0.0));
    let sm_amt = clamp(f_param(P_MAP_AMT), 0.0, 1.0);
    if (sm_amt > 0.0 && u32(f_param(P_MAP_MODE) + 0.5) == 0u) {
        out *= mix(1.0, sm_field(uv, 0.004), sm_amt);
    }
    out = vec3<f32>(1.0) - exp(-out * 1.3);
    let peak = max(max(out.r, out.g), out.b);
    return vec4<f32>(out, peak) * mask;
}
