// glassLobes — a generator: one soft form of light seen through a sheet of liquid reeded
// glass. The form is two stacked ovals fused into one silhouette (their sizes breathe
// against each other), one over the whole canvas or one per region (`frame`). The glass
// is one sheet over the canvas: a train of travelling ribs, wobbled and crossed by slower
// waves; upright reeds over the top of the form, flat water ripples over its bottom
// (`reed` moves the line between them). What you see is glass, not a blur: each rib is a
// dark transparent lobe with a thin hot rim that splits into a spectrum, one or two
// glints that slide as the rib moves, and a soft bloom outside it; and the lobes only
// show where the refracted silhouette lies behind them, so `bend` takes the form from
// intact to shattered.
// Audio (`kick`): bass deepens the glass; on every beat with bass in it, and on a
// low-band hit, a wide swell leaves the canvas centre and pushes the form outward as it
// passes.
// Dials (float order): 0 lobes, 1 speed (integrated), 2 bend, 3 reed, 4 hue, 5 kick,
// 6 frame, 7 gain, 8-10 the surface-map trio.
const TAU: f32 = 6.2831853;

fn pcg(v0: u32) -> u32 {
    let v = v0 * 747796405u + 2891336453u;
    let w = ((v >> ((v >> 28u) + 4u)) ^ v) * 277803737u;
    return (w >> 22u) ^ w;
}
fn h2(p: vec2<f32>) -> f32 { return f32(pcg(u32(i32(p.x) + 32768) + pcg(u32(i32(p.y) + 32768)))) * 2.3283064e-10; }
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
// A hue at full strength: its brightest channel is 1.
fn tint(h: f32) -> vec3<f32> {
    let t0 = oklch(0.68, 0.25, h);
    return t0 / max(max(t0.r, t0.g), max(t0.b, 1e-3));
}
// Film grain, 2 px, 24 fps, scaled by the light it sits on: black stays exactly 0.
fn film(col: vec3<f32>, uv: vec2<f32>, amt: f32) -> vec3<f32> {
    let fr = floor(state.time * 24.0) % 512.0;
    let n = h2(floor(uv * state.resolution.xy * 0.5) + vec2<f32>(fr * 37.0, fr * 91.0));
    let lum = max(col.r, max(col.g, col.b));
    return col * (1.0 + (0.04 + amt * (1.0 - 0.6 * lum)) * (n - 0.5));
}
// The slope of the glass at p. `n` is the direction across the ribs, `m` along them;
// `melt` is how far the ribs wander and break up (0 = straight reeds).
fn glass(p: vec2<f32>, t: f32, k: f32, n: vec2<f32>, melt: f32) -> vec2<f32> {
    let m = vec2<f32>(-n.y, n.x);
    let a = dot(p, n); let b = dot(p, m);
    let wob = melt * (1.5 * sin(b * 2.1 + t * 0.31 + 1.3 * sin(a * 1.7 - t * 0.19)) + 0.9 * sin(b * 4.3 - t * 0.43 + a * 2.6));
    let ph = TAU * k * a + t * 1.1 + wob;
    let rib = cos(ph) + 0.2 * cos(2.0 * ph + 1.0 + 2.0 * sin(b * 3.0 + t * 0.5));
    let depth = 0.75 + 0.25 * sin(b * 1.4 + a * 0.9 + t * 0.23);
    // Slower waves along the ribs cut them into lobes; a wide swell tilts whole patches.
    let cross = cos(TAU * k * 0.45 * b - t * 0.7 + 1.2 * sin(a * 3.1 + t * 0.27));
    let swell = cos(TAU * k * 0.31 * (a * 0.8 + b * 0.6) + t * 0.37);
    return n * (rib * depth + 0.45 * swell) + m * (melt * 0.55 * cross + 0.3 * swell);
}
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}
// The silhouette at e (frame half-sizes): < 0 inside. Two ovals, one over the other,
// fused; `sway` (-1..1) grows one as it shrinks the other.
fn sil(e: vec2<f32>, sway: f32) -> f32 {
    let rt = 0.5 + 0.1 * sway; let rb = 0.5 - 0.1 * sway;
    let a = (length((e - vec2<f32>(0.0, -0.44)) / vec2<f32>(rt, rt * 0.84)) - 1.0) * rt * 0.84;
    let b = (length((e - vec2<f32>(0.0, 0.42)) / vec2<f32>(rb * 1.5, rb * 0.9)) - 1.0) * rb * 0.9;
    return smin(a, b, 0.2);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let lobes = f_param(0u);
    let bend = f_param(2u);
    let reed = f_param(3u);
    let hue = f_param(4u);
    let kick = f_param(5u);
    let gain = f_param(7u);
    let amount = f_param(10u);
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let t = (i_param(1u) * 1.1) % 4096.0;
    let asp = vec2<f32>(aspect, 1.0);
    let p = (uv - vec2<f32>(0.5)) * asp;

    // The kick: a wide swell leaving the canvas centre on the beat, fading as it widens
    // (and starting from nothing at the centre). It pushes the form outward where it
    // passes. Kept wide and one-signed: a narrow ring that shoved out and back made
    // whole lobes vanish and return, which read as blinking (4 flashes a second).
    let r = length(p);
    let bp = state.beat_phase;
    let front = (r - bp * 1.1) * 4.0;
    let ring = exp(-front * front) * min(r * 4.0, 1.0) * kick
             * (0.11 * state.onset_low + 0.12 * state.audio_low * (1.0 - bp));
    let dir = p / max(r, 1e-3);

    var bb = vec4<f32>(0.0, 0.0, 1.0, 1.0);
    var seed = 0.3;
    if (f_param(6u) > 0.5) { bb = region_bbox(); seed = region_seed(); }
    let c = (0.5 * (bb.xy + bb.zw) - vec2<f32>(0.5)) * asp;
    let hs = max(0.5 * (bb.zw - bb.xy) * asp, vec2<f32>(1e-3));
    let e = (p - c) / hs;
    let sway = sin(t * 0.05 + seed * 6.283);

    // Two glasses in one sheet: upright reeds above the line, flat ripples below it.
    let line = mix(-1.3, 1.3, reed);
    let up = 1.0 - smoothstep(line - 0.2, line + 0.2, e.y);
    let gf = glass(p, t, lobes, vec2<f32>(0.0, 1.0), 1.0);
    let gu = glass(p, t, lobes, vec2<f32>(1.0, 0.0), 0.45);
    let gs = mix(gf, gu, up);
    // The slope in the ribs' own frame: x across them, y along them.
    let sl = mix(vec2<f32>(gf.y, -gf.x), gu, up);
    let wa = 0.5 * sin(t * 0.11);
    let s = (sl.x * cos(wa) + sl.y * sin(wa)) / 1.3;

    let amp = bend * (1.0 + 0.35 * kick * state.audio_low) * 0.25;
    let g = gs * amp + dir * ring;
    let sd1 = sil(e + g, sway);
    let fw = max(fwidth(sd1), 1e-4);
    let fs = max(fwidth(s), 1e-4);
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    // A lobe is the face of a rib turned toward the light: s above c0. Its edge is one
    // pixel crisp; the softness lives in the body's shading and the bloom outside.
    let c0 = 0.12;
    let face = clamp(0.5 + (s - c0) / fs, 0.0, 1.0);
    let sn = clamp((s - c0) / (1.0 - c0), 0.0, 1.0);
    let body = face * (0.02 + 0.22 * sn * sn * sn) + (1.0 - face) * 0.07 * exp(min(s - c0, 0.0) * 6.0);
    // Glints: where the slope points straight at a light. They slide as the rib moves.
    let d1 = sl - vec2<f32>(1.05, 0.25);
    let d2 = sl - vec2<f32>(0.78, -0.5);
    let glint = exp(-dot(d1, d1) * 60.0) + 0.6 * exp(-dot(d2, d2) * 80.0);

    // Five reads, each bent a little more than the last: the silhouette's edge, its limb
    // and the lobes' rims each land in a slightly different place per hue.
    let wl = max(0.028, 1.3 * fs);
    let lw = max(0.012, 1.5 * fw);
    var v = vec3<f32>(0.0);
    var mm = 0.0;
    for (var i = 0; i < 5; i = i + 1) {
        let j = f32(i) - 2.0;
        let sd = sil(e + g * (1.0 + j * 0.07), sway);
        let m = clamp(0.5 - sd / fw, 0.0, 1.0);
        let xl = (sd + 1.3 * lw) / lw;
        let xr = (s - c0 - j * 0.04) / wl;
        v += tint(hue + j * 0.62) * (m * exp(-xr * xr) * 1.1 + exp(-xl * xl) * (0.25 + 0.75 * face) * 0.8);
        mm += m * 0.2;
    }
    // The body: dark, in a hue that drifts across the form, lifted a little inside the
    // silhouette's edge.
    let hb = hue + 0.4 * sin(e.y * 1.7 + e.x * 1.1 + t * 0.05);
    v += (tint(hb) + vec3<f32>(0.012)) * mm * (body + 0.1 * exp(min(sd1, 0.0) * 7.0)) * 1.5;
    // White heat: the rim's core, the limb's core and the glints.
    let xr0 = (s - c0) / (0.5 * wl);
    let xl0 = (sd1 + 1.3 * lw) / (0.5 * lw);
    v += vec3<f32>(mm * (exp(-xr0 * xr0) * 0.9 + glint * 1.5 * face) + exp(-xl0 * xl0) * 0.6 * (0.3 + 0.7 * face));
    var col = vec3<f32>(1.0) - exp(-v * 1.2);
    col = film(col, uv, 0.2);
    if (amount > 0.0) {
        let fld = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.004);
        if (u32(f_param(9u) + 0.5) == 0u) { col *= mix(1.0, fld, amount); }
        else { col *= smoothstep(amount - 0.1, amount, fld); }
    }
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
