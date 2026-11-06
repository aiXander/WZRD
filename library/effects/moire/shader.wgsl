// moire — a generator: two fine gratings (lines, rings or spirals), a hair apart in angle,
// spacing or centre, combined in hard 1-bit so their interference blooms into big slow
// shapes that flow while the gratings themselves barely move. Op-art for the wall. On the
// beat grid the second grating snaps to a new angle and phase, so the giant pattern
// reshuffles in one cut; a kick sends a bulge rippling out through the lines.
//
// Dials (f_param): 0 period, 1 thickness, 2 shape, 3 combine, 4 angle, 5 detune,
// 6 spin (∫), 7 drift (∫), 8 warp, 9 snap, 10 rate, 11 kick, 12 colour, 13 frame,
// 14 variant, 15 gain, 16–18 the surface-map trio. Colours: 0 ink, 1 ink2.
//
// Flash safety: snaps are capped at 5 per second on the beat grid (the strobeGate rule);
// the kick is a travelling ring, never a whole-field jolt.

const TAU: f32 = 6.2831853;
const MAX_STEPS_PER_S: f32 = 5.0;

fn pcg3d(v0: vec3<u32>) -> vec3<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    v = v ^ (v >> vec3<u32>(16u));
    v.x += v.y * v.z; v.y += v.z * v.x; v.z += v.x * v.y;
    return v;
}
fn h3(a: u32, b: u32, c: u32) -> vec3<f32> {
    return vec3<f32>(pcg3d(vec3<u32>(a, b, c))) * 2.3283064e-10;
}
fn rot2(q: vec2<f32>, a: f32) -> vec2<f32> {
    let c = cos(a); let s = sin(a);
    return vec2<f32>(q.x * c - q.y * s, q.x * s + q.y * c);
}
// A grating's phase in cycles at pixel offset q (px) from its centre.
fn grating(q: vec2<f32>, kind: u32, period: f32, ang: f32) -> f32 {
    if (kind == 0u) {
        return rot2(q, -ang).x / period;
    } else if (kind == 1u) {
        return length(q) / period;
    }
    // Spiral, 3 arms.
    let r = rot2(q, -ang);
    return length(r) / period + 3.0 * atan2(r.y, r.x) / TAU;
}
// Anti-aliased line: 1 within duty/2 cycles of an integer phase; fw = cycles per pixel.
fn line(phi: f32, duty: f32, fw: f32) -> f32 {
    let d = abs(fract(phi + 0.5) - 0.5);
    return clamp((0.5 * duty - d) / max(fw, 1e-5) + 0.5, 0.0, 1.0);
}

// ── The surface-map trio: f_param 16 map, 17 mode, 18 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(16u) + 0.5), uv, blur);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let period = max(f_param(0u), 2.0);
    let duty = clamp(f_param(1u), 0.02, 0.9);
    let shape = u32(clamp(f_param(2u), 0.0, 3.0) + 0.5);
    let combine = u32(clamp(f_param(3u), 0.0, 3.0) + 0.5);
    let angle = f_param(4u);
    let detune = f_param(5u);
    let warp = clamp(f_param(8u), 0.0, 1.0);
    let snap = clamp(f_param(9u), 0.0, 1.0);
    let kick = max(f_param(11u), 0.0);
    let duo = f_param(12u) > 0.5;
    let canvas_frame = f_param(13u) > 0.5;
    let variant = u32(max(f_param(14u), 0.0) + 0.5);
    let gain = f_param(15u);
    let sm_mode = u32(f_param(17u) + 0.5);
    let sm_amt = clamp(f_param(18u), 0.0, 1.0);

    var centre = region_centroid();
    var bb = region_bbox();
    var salt = u32(region_seed() * 65536.0) * 7u + variant * 7919u + 47u;
    if (canvas_frame) {
        centre = vec2<f32>(0.5);
        bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
        salt = variant * 7919u + 47u;
    }
    let res = state.resolution.xy;
    let p = (uv - centre) * res;                              // px from the centre
    let big = max(0.5 * (bb.w - bb.y) * res.y, 32.0);         // half the box height, px

    // Beat grid (capped): each step snaps grating B's angle and phase.
    let bps = max(state.bpm, 1.0) / 60.0;
    var rate = max(f_param(10u), 0.0625);
    for (var k = 0; k < 6; k++) {
        if (rate * bps > MAX_STEPS_PER_S) { rate *= 0.5; }
    }
    let beat_n = u32(max(floor(state.time * bps * rate), 0.0));
    let sr = h3(beat_n, salt, 3u);
    let snap_ang = (sr.x - 0.5) * snap * 0.5;
    let snap_phi = sr.y * snap;

    let spin = i_param(6u);
    let drift = i_param(7u);
    let ang_a = spin + f32(variant) * 0.37;
    let ang_b = ang_a + angle + snap_ang;
    let ca = big * 0.2 * vec2<f32>(cos(drift * 0.7), sin(drift * 0.9));
    // Rings and spirals interfere through their centres' separation, lines through angle.
    let sep = big * (angle * 1.5 + 0.02) * vec2<f32>(cos(ang_b * 1.3), sin(ang_b * 1.3));
    let cb = ca + select(vec2<f32>(0.0), sep, shape != 0u);
    let kind_a = select(shape, 0u, shape == 3u);
    let kind_b = select(shape, 1u, shape == 3u);
    let period_b = period * (1.0 + detune);

    var pb = p;
    if (warp > 0.0) {
        pb += warp * period * 5.0 * vec2<f32>(sin(p.y / (big * 0.37) + drift), sin(p.x / (big * 0.41) - drift * 1.3));
    }
    if (sm_amt > 0.0 && sm_mode == M_WARP) {
        let e = 0.02;
        let aspect = res.x / max(res.y, 1.0);
        let f0 = sm_field(uv, e);
        let fx = sm_field(uv + vec2<f32>(e / aspect, 0.0), e);
        let fy = sm_field(uv + vec2<f32>(0.0, e), e);
        pb -= vec2<f32>(fx - f0, fy - f0) * (sm_amt * period * 60.0);
    }

    // A kick: a bulge riding outward through grating A on the beat.
    let rn = length(p) / big;
    let front = rn - state.beat_phase * 1.6;
    let bulge = min(state.onset_low * kick, 1.5) * exp(-front * front * 40.0) * 0.5;

    let phi_a = grating(p - ca, kind_a, period, ang_a) + drift * 0.5 + bulge;
    let phi_b = grating(pb - cb, kind_b, period_b, ang_b) + drift * 0.5 + snap_phi;
    let phi_d = phi_a - phi_b;
    let fw_d = fwidth(phi_d);                                 // before any branch
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    let fw_a = 1.0 / period;
    let la = line(phi_a, duty, fw_a);
    let lb = line(phi_b, duty, fw_a / (1.0 + detune));
    var v = 0.0;
    if (combine == 0u) {
        v = la + lb - 2.0 * la * lb;                          // XOR
    } else if (combine == 1u) {
        v = la * lb;                                          // AND: dots where lines cross
    } else if (combine == 2u) {
        // Split: the moiré's own phase decides the hatching, so the big shapes are drawn in
        // grating A inside and in straight lines across it outside.
        let s = smoothstep(0.42, 0.58, 0.5 + 0.5 * cos(TAU * phi_d));
        let cross = line(grating(p - ca, 0u, period, ang_a + 1.5708), duty, fw_a);
        v = mix(cross, la, s);
    } else {
        // Fringes: only the interference contours, as thin lines (constant width in px).
        let d = abs(fract(phi_d + 0.5) - 0.5);
        let wpx = 1.0 + duty * 8.0;
        v = clamp(1.0 - (d / max(fw_d, 1e-5) - 0.5 * wpx), 0.0, 1.0);
    }

    let ink = c_param(0u).rgb * c_param(0u).rgb;
    var colour = ink;
    if (duo) {
        let ink2 = c_param(1u).rgb * c_param(1u).rgb;
        colour = mix(ink, ink2, 0.5 + 0.5 * cos(TAU * phi_d));
    }
    var col = colour * v;
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_field(uv, 0.004), sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_field(uv, 0.004));
        }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
