// chromaBloom — chromatophores: big round discs of light that bloom open fast and close
// slowly, each on its own clock, like the colour cells of squid skin. The membrane thins
// as a disc stretches, so its iridescent colour steps through Newton's series (purple,
// green...) in register with its size, through the house palette by default; when it
// closes the film is thick and creased and the colour breaks into folds.
// Dials: 0 size, 1 speed (integrated), 2 cells, 3 film, 4 hue, 5 react, 6 grain,
// 7 frame, 8 gain, 9-11 the surface-map trio.
#import noise
#import color

fn bloom(t: f32, seed: f32) -> f32 {
    let tc = t / (3.5 + 3.0 * fract(seed * 5.31)) + seed;
    let f = fract(tc);
    let rnd = hash22(vec2<f32>(floor(tc), seed * 13.0));
    let open = smoothstep(0.0, 0.07, f);                 // fast
    let close = 1.0 - smoothstep(0.18 + 0.15 * rnd.x, 0.75, f);   // slow
    return open * close * (0.55 + 0.45 * rnd.y);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let size = f_param(0u);
    let t = i_param(1u);
    let density = f_param(2u);
    let film_k = f_param(3u);
    let hue = f_param(4u);
    let react = f_param(5u);
    let grain = f_param(6u);
    let gain = f_param(8u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var bb = region_bbox();
    if (f_param(7u) > 0.5) { bb = vec4<f32>(0.0, 0.0, 1.0, 1.0); }
    let m = max(0.5 * min((bb.z - bb.x) * aspect, bb.w - bb.y), 1e-3);
    let ctr = 0.5 * (bb.xy + bb.zw);
    let p = (uv - ctr) * vec2<f32>(aspect, 1.0) / (m * size) + vec2<f32>(region_seed() * 11.0, 0.0);
    let kick = 1.0 - exp(-2.2 * state.onset_low * react);
    let low = 1.0 - exp(-2.2 * state.audio_low * react);
    let beat = floor(state.time * state.bpm / 60.0 + 1e-3) % 4096.0;
    let g = p / 0.62;
    let gi = floor(g);
    var e = 0.0; var hp = 0.0; var top_a = 0.0; var halo = 0.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let c = gi + vec2<f32>(f32(i), f32(j));
            let h = hash22(c + vec2<f32>(3.0, 17.0));
            let h2 = hash22(c + vec2<f32>(29.0, 5.0));
            if (h2.x > 0.25 + 0.75 * density) { continue; }
            let cc = c + 0.5 + 0.6 * (h - 0.5) + 0.12 * vec2<f32>(sin(t * 0.17 + h.x * 9.0), cos(t * 0.13 + h.y * 9.0));
            var a = bloom(t, h.x * 17.0 + h.y * 3.0);
            let pick = hash22(c + vec2<f32>(beat * 0.71, beat * 1.37)).x;
            a = max(a, kick * step(pick, 0.3));
            let R = (0.16 + 0.5 * a) * (0.8 + 0.3 * h2.y) * (1.0 + 0.08 * low);
            let dv = (g - cc) / R;
            let d = length(dv);
            if (d > 1.6) { continue; }
            // Folds: a closed disc is shrink-wrapped, its film creased; open, it is smooth.
            let ang = h.y * 6.2832;
            let fr = vec2<f32>(dot(dv, vec2<f32>(cos(ang), sin(ang))), dot(dv, vec2<f32>(-sin(ang), cos(ang))));
            let fold = sin(fr.x * 3.2 + 1.4 * sin(fr.y * 2.2 + h.x * 20.0) + t * 0.3) * (1.0 - a) * (1.0 - a) * 0.22;
            // The film thins as the disc stretches: its colour climbs with its size,
            // and the rim, pinned, stays thicker than the middle.
            let ph = 0.55 * a + 0.75 * d * d + fold + 0.15 * h.x;
            let body = 1.0 - smoothstep(0.78, 1.0, d);
            let w = body * (0.25 + 0.75 * a) * (0.7 + 0.3 * smoothstep(0.0, 0.7, d));
            // Discs don't mix: the more open one lies on top, with a soft shadow ring.
            let top = select(0.0, 1.0, w * (0.5 + a) > e * (0.5 + top_a));
            e = mix(e * (1.0 - 0.6 * body), w, top);
            hp = mix(hp, ph, top);
            top_a = mix(top_a, a, top);
            halo += exp(-max(d - 1.0, 0.0) * 6.0) * (1.0 - body) * a * 0.25;
        }
    }
    let hh = hue - film_k * 3.4 * hp;
    var col = glow(hh, 2.6 * e) + glow(hue - film_k * 2.0, halo);
    col = film(col, uv, grain);
    col = trio(col, uv, 9u);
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
