// auroraPulse — pulsating aurora: soft irregular patches of light that switch on and
// off independently, each on its own uneven clock (fast rise, slower fade), with a
// flutter riding on top while they are lit. Hot ember at a patch's heart, cooling
// through pink and lilac to a deep blue at its edge.
// Dials: 0 size, 1 speed (integrated), 2 patches, 3 flutter, 4 hue, 5 spectrum,
// 6 react, 7 grain, 8 frame, 9 gain, 10-12 the surface-map trio.
#import noise
#import color

fn warp(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 1.3;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 4; i = i + 1) {
        let ph = f * (r * p).y + t + f32(i) * 1.7;
        p += 0.55 * vec2<f32>(r[0][0], r[1][0]) * sin(ph) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.6;
    }
    return p;
}

// One patch's brightness: quasi-periodic, each cycle its own length and on-time.
fn pulse(t: f32, seed: f32) -> f32 {
    let tc = t / (6.0 + 4.0 * fract(seed * 7.13)) + seed;
    let k = floor(tc);
    let f = fract(tc);
    let rnd = hash22(vec2<f32>(k, seed * 97.0));
    let on = 0.25 + 0.45 * rnd.x;               // share of the cycle it is lit
    let x = f / on;
    let rise = smoothstep(0.0, 0.12, x);
    let fall = 1.0 - smoothstep(0.35 + 0.3 * rnd.y, 1.0, x);
    return select(0.0, rise * fall * (0.7 + 0.3 * rnd.y), x < 1.0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let size = f_param(0u);
    let t = i_param(1u);
    let density = f_param(2u);
    let flutter = f_param(3u);
    let hue = f_param(4u);
    let spectrum = f_param(5u);
    let react = f_param(6u);
    let grain = f_param(7u);
    let gain = f_param(9u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = region_bbox();
    if (f_param(8u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); }
    let m = max(0.5 * min((bb.z - bb.x) * aspect, bb.w - bb.y), 1e-3);
    let ctr = 0.5 * (bb.xy + bb.zw);
    var p = (uv - ctr) * vec2<f32>(aspect, 1.0) / (m * size);
    p += vec2<f32>(region_seed() * 13.0, 0.0);
    let q = warp(p * 1.1 + vec2<f32>(0.0, t * 0.04), t * 0.25);

    let low = 1.0 - exp(-2.2 * state.audio_low * react);
    let kick = 1.0 - exp(-2.2 * state.onset_low * react);
    let beat = floor(state.time * state.bpm / 60.0 + 1e-3) % 4096.0;
    let cell = 1.15;                             // patch spacing, in frame half-sides
    let g = q / cell;
    let gi = floor(g);
    var e = 0.0;     // energy
    var hw = 0.0;    // hue weight: where in its patch the light sits
    var hs = 0.0;    // patch hue offset, weighted
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let c = gi + vec2<f32>(f32(i), f32(j));
            let h = hash22(c + vec2<f32>(17.0, 3.0));
            let h2 = hash22(c + vec2<f32>(5.0, 41.0));
            if (h2.x > 0.15 + 0.75 * density) { continue; }
            let ctrc = c + 0.5 + 0.7 * (h - 0.5)
                     + 0.25 * vec2<f32>(sin(t * 0.13 + h.x * 6.3), cos(t * 0.11 + h.y * 6.3));
            let r = (0.5 + 0.32 * h2.y) * (1.0 + 0.12 * low);
            let ang = h.x * 6.2832 + 0.2 * sin(t * 0.05 + h.y * 9.0);
            let dv = g - ctrc;
            let ax = vec2<f32>(cos(ang), sin(ang));
            let st = 1.0 + 0.9 * h2.y;           // stretched along its own axis
            let d = length(vec2<f32>(dot(dv, ax) / st, dot(dv, vec2<f32>(-ax.y, ax.x)) * 1.1)) / r;
            if (d > 1.25) { continue; }
            let shape = 1.0 - smoothstep(0.25, 1.05, d + 0.3 * (vnoise(g * 3.0 + c * 7.0 + vec2<f32>(t * 0.2, 0.0)) - 0.5));
            var a = pulse(t, h.x * 31.0 + h.y * 7.0);
            // A kick switches on a few patches of its own choosing, a new few each beat.
            let pick = hash22(c + vec2<f32>(beat * 0.37, beat * 1.91)).x;
            a = max(a, kick * step(pick, 0.33));
            // The flutter: a ~3 Hz shimmer on top of a lit patch, deeper with the hats.
            let fl = 1.0 - flutter * (0.35 + 0.4 * state.audio_high * react)
                     * (0.5 + 0.5 * sin(6.2832 * 3.1 * state.time + h.y * 40.0));
            let w = shape * a * fl;
            e += w;
            hw += w * d * d;
            hs += w * (h.y - 0.5);
        }
    }
    let ew = max(e, 1e-4);
    let pos = hw / ew;     // 0 heart … 1+ edge
    let off = hs / ew;
    let hh = hue - spectrum * (2.6 * smoothstep(0.05, 0.75, pos) + 0.9 * off) + 0.3 * sin(t * 0.07);
    let ed = min(min(uv.x - bb.x, bb.z - uv.x) * aspect, min(uv.y - bb.y, bb.w - uv.y)) / m;
    let x = 3.0 * e * e / (e + 0.15) * smoothstep(0.0, 0.25, ed);
    var col = glow(hh, x);
    col = film(col, uv, grain * (1.0 + 0.5 * state.audio_high * react));
    col = trio(col, uv, 10u);
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
// Film grain, 24 fps: single pixels plus soft clumps, scaled by the light it sits on
// (black stays exactly 0), strongest in the mid light.
fn film(col: vec3<f32>, uv: vec2<f32>, amt: f32) -> vec3<f32> {
    let fr = floor(state.time * 24.0) % 512.0;
    let px = uv * state.resolution.xy;
    let o = vec2<f32>(fr * 37.0, fr * 91.0);
    let n1 = hash22(floor(px) + o).x;
    let n2 = vnoise(px / 2.3 + o * 1.7);
    let n3 = vnoise(px / 5.5 + o * 0.9 + vec2<f32>(31.0, 7.0));
    let n = (0.38 * n1 + 0.4 * n2 + 0.22 * n3 - 0.5) * 1.6;
    let lum = max(col.r, max(col.g, col.b));
    return col * (1.0 + (0.04 + amt * 1.6 * (1.0 - 0.55 * lum)) * n);
}
// Energy -> light: the hue at full strength, rolling toward (never reaching) white.
fn glow(h: f32, e: f32) -> vec3<f32> {
    let t0 = oklch(0.68, 0.26, h);
    let tint = t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
    return vec3<f32>(1.0) - exp(-(max(tint, vec3<f32>(0.0)) + vec3<f32>(0.012)) * e);
}
fn trio(col: vec3<f32>, uv: vec2<f32>, slot: u32) -> vec3<f32> {
    let amount = f_param(slot + 2u);
    var c = col;
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(slot) + 0.5), uv, 0.004);
        if (u32(f_param(slot + 1u) + 0.5) == 0u) { c *= mix(1.0, fld, amount); }
        else { c *= smoothstep(amount - 0.1, amount, fld); }
    }
    return c;
}
