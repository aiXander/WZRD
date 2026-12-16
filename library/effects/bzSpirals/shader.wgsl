// bzSpirals — the Belousov-Zhabotinsky reaction in light: wide waves wind out of a few
// spiral cores whose tips wander on looping, flower-like paths. Each wave is excitable
// light: a hot ember front, then a long tail cooling through pink and lilac to blue,
// then a dark refractory gap before the next. Where two spirals meet their waves
// annihilate in cusps.
// Dials: 0 wavelength, 1 speed (integrated), 2 cores, 3 meander, 4 hue, 5 spectrum,
// 6 react, 7 grain, 8 frame, 9 gain, 10-12 the surface-map trio.
#import noise
#import color

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let lam = f_param(0u);
    let t = i_param(1u);
    let ncores = clamp(floor(f_param(2u) + 0.5), 1.0, 4.0);
    let meander = f_param(3u);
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
    var p = (uv - ctr) * vec2<f32>(aspect, 1.0) / m;
    // A gentle liquid warp so the arms are not perfect Archimedean curves.
    p += 0.16 * vec2<f32>(vnoise(p * 1.3 + vec2<f32>(t * 0.06, 0.0)) - 0.5, vnoise(p * 1.3 + vec2<f32>(7.0, -t * 0.05)) - 0.5)
       + 0.07 * vec2<f32>(sin(p.y * 2.1 + t * 0.2), sin(p.x * 1.8 - t * 0.17));
    let low = 1.0 - exp(-2.2 * state.audio_low * react);
    let kick = 1.0 - exp(-2.2 * state.onset_low * react);
    let rs = region_seed() * 5.0;
    var best = 1e9; var second = 1e9;
    var phB = 0.0; var phS = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        if (f32(i) >= ncores) { break; }
        let fi = f32(i);
        let h = hash22(vec2<f32>(fi * 7.0 + rs, 11.0));
        let base = (h - 0.5) * vec2<f32>(1.4, 1.0) * select(1.0, 0.0, ncores < 1.5);
        // The tip traces a hypocycloid: two rotation periods and radii.
        let w1 = 0.23 + 0.1 * h.x; let w2 = -0.61 - 0.2 * h.y;
        let tip = base + meander * (0.22 * vec2<f32>(cos(t * w1 + fi), sin(t * w1 + fi))
                                  + 0.09 * vec2<f32>(cos(t * w2), sin(t * w2)));
        let d = p - tip;
        let r = length(d);
        let chir = select(1.0, -1.0, h.x > 0.5);
        let th = atan2(d.y, d.x) / 6.2832 * chir;
        let ph = th + r / lam;
        if (r < best) { second = best; phS = phB; best = r; phB = ph; }
        else if (r < second) { second = r; phS = ph; }
    }
    let k = 2.2 * (1.0 + 0.6 * kick) + 0.5 * low;
    let clock = t * 0.35 + 0.25 * kick;
    // One wave's light against its phase x (0 = the front); the two nearest spirals
    // are blended across the band where their waves meet.
    let xB = fract(phB - clock);
    let xS = fract(phS - clock);
    let wS = select(0.5 * (1.0 - smoothstep(0.0, 0.3, second - best)), 0.0, ncores < 1.5);
    let eB = smoothstep(0.0, 0.06, xB) * exp(-xB * k) * (1.0 - smoothstep(0.55, 0.92, xB));
    let eS = smoothstep(0.0, 0.06, xS) * exp(-xS * k) * (1.0 - smoothstep(0.55, 0.92, xS));
    // Where two waves collide they annihilate: the light is the stronger, not the sum.
    var e = 2.6 * max(eB * (1.0 - wS), eS * wS) / max(1.0 - wS, wS);
    e *= smoothstep(0.0, 0.12, best);             // the core itself is quiet
    let x = select(xB, xS, eS * wS > eB * (1.0 - wS));
    let h = hue - spectrum * 2.6 * smoothstep(0.0, 0.6, x) + 0.3 * sin(t * 0.06);
    let ed = min(min(uv.x - bb.x, bb.z - uv.x) * aspect, min(uv.y - bb.y, bb.w - uv.y)) / m;
    var col = glow(h, e * smoothstep(0.0, 0.2, ed));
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
