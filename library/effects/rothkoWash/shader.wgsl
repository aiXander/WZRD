// rothkoWash — stacked fields of inner light, painted wet into wet: two or three soft
// rectangles of warm light hover in a dim, hot ground; a cool wash has bled into the
// damp edge of each, so a blue haze rims the warm. Edges creep and feather like
// pigment spreading in wet paper; the fields breathe and trade height.
// Dials: 0 fields, 1 speed (integrated), 2 bleed, 3 ground, 4 hue, 5 spectrum,
// 6 react, 7 grain, 8 frame, 9 gain, 10-12 the surface-map trio.
#import noise
#import color

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let nf = clamp(floor(f_param(0u) + 0.5), 1.0, 4.0);
    let t = i_param(1u);
    let bleed = f_param(2u);
    let ground = f_param(3u);
    let hue = f_param(4u);
    let spectrum = f_param(5u);
    let react = f_param(6u);
    let grain = f_param(7u);
    let gain = f_param(9u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = region_bbox();
    if (f_param(8u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); }
    let bs = max(bb.zw - bb.xy, vec2<f32>(1e-3));
    let b = (uv - bb.xy) / bs;                         // 0..1 over the frame
    let sq = vec2<f32>(bs.x * aspect, bs.y) / max(bs.x * aspect, bs.y);   // frame in square units
    let low = 1.0 - exp(-2.2 * state.audio_low * react);
    let kick = 1.0 - exp(-2.2 * state.onset_low * react);
    let rs = region_seed() * 7.0;
    // Wet edges: the distance to a field is pushed by slow, creeping noise.
    let np = b * sq * 3.0;
    let wet = (vnoise(np + vec2<f32>(t * 0.05, -t * 0.04) + rs) - 0.5)
            + 0.5 * (vnoise(np * 2.7 + vec2<f32>(-t * 0.08, t * 0.06) + 9.0) - 0.5);
    // Where the fields split, breathing.
    let mx = 0.13 + 0.03 * sin(t * 0.11 + rs);
    let gap = 0.08;
    var e = 0.0; var halo = 0.0; var hsum = 0.0; var core = 0.0;
    var y0 = 0.1;
    var wsum = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        if (f32(i) >= nf) { break; }
        let fi = f32(i);
        wsum += 1.0 + 0.6 * sin(t * (0.07 + 0.02 * fi) + fi * 2.1 + rs);
    }
    for (var i = 0; i < 4; i = i + 1) {
        if (f32(i) >= nf) { break; }
        let fi = f32(i);
        let hgt = (0.8 - gap * (nf - 1.0)) * (1.0 + 0.6 * sin(t * (0.07 + 0.02 * fi) + fi * 2.1 + rs)) / wsum;
        let y1 = y0 + hgt;
        let c = vec2<f32>(0.5, 0.5 * (y0 + y1));
        let hs = vec2<f32>(0.5 - mx, 0.5 * hgt);
        let q = abs(b - c) - hs;
        let sd = (length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0));   // box units
        let fh = hash22(vec2<f32>(fi, 3.0 + rs)).x;
        let sdw = sd - (0.035 + 0.06 * bleed) * wet - 0.04 * kick * (0.6 + 0.4 * fh);
        let fill = 1.0 - smoothstep(-0.03 - 0.04 * bleed, 0.02 + 0.03 * bleed, sdw);
        let inner = smoothstep(0.0, 0.3, -sdw);                       // light deepens inward
        let hz = exp(-max(sdw, 0.0) / (0.02 + 0.05 * bleed)) * (1.0 - fill) * 0.45 * (0.6 + 0.8 * (vnoise(np * 1.7 + vec2<f32>(t * 0.03, fi * 5.0)) ));
        e += fill * (0.3 + 0.7 * inner * inner);
        core += fill * inner;
        halo += hz;
        hsum += fill * (fh - 0.5) * 2.0;
        y0 = y1 + gap;
    }
    // Distemper: the light inside a field is uneven, broad mottles.
    let mott = 0.65 + 0.7 * vnoise(np * 1.3 + vec2<f32>(t * 0.02, 0.0) + 31.0);
    let warmH = hue + spectrum * 0.6 * hsum + 0.45 * core * core * spectrum + 0.25 * sin(t * 0.05);
    let coolH = hue - 2.4 * spectrum;
    let ew = e * mott * (1.0 + 0.25 * low + 0.15 * kick);
    var col = glow(warmH, 3.0 * ew);
    col += glow(coolH, 0.9 * min(halo, 1.0) * (0.8 + 0.4 * low)) * (1.0 - min(2.0 * e, 1.0));
    // The hot, dark ground the fields hover in.
    col += glow(hue - 0.3, ground * (0.6 + 0.4 * mott)) * (1.0 - min(e + halo, 1.0));
    let ed = min(min(b.x, 1.0 - b.x) * sq.x, min(b.y, 1.0 - b.y) * sq.y);
    col *= smoothstep(0.0, 0.04, ed);
    // Granulation: the grain gathers at the wet edges.
    col = film(col, uv, grain * (0.8 + 0.8 * halo));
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
