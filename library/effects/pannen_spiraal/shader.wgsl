// pannen_spiraal: posts and beams of the bay window as fat twisting poles.
// Floats: 0 width, 1 twist, 2 speed (integrated), 3 stitch, 4 hue, 5 kick, 6 gain, 7-9 trio.
#import color
#import noise
#import maps
// The Pannenhuis room on its 1376x768 canvas.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Where the ceiling meets the curtain, every 86 px.
const CEIL_Y = array<f32, 17>(80.0, 93.0, 107.0, 114.0, 119.0, 124.0, 128.0, 128.0, 126.0, 124.0, 121.0, 114.0, 107.0, 100.0, 90.0, 74.0, 58.0);
fn ceil_y(x: f32) -> f32 {
    let k = clamp(x / 86.0, 0.0, 15.999);
    let i = u32(k);
    return mix(CEIL_Y[i], CEIL_Y[i + 1u], fract(k));
}
fn ribbon(k: f32, hue: f32) -> vec3<f32> {
    let i = k - 5.0 * floor(k / 5.0);
    if (i < 0.5) { return vec3<f32>(1.0, 0.95, 0.86); }
    if (i < 1.5) { return max(oklch(0.62, 0.24, 0.50 + hue), vec3<f32>(0.0)); }
    if (i < 2.5) { return max(oklch(0.84, 0.17, 1.45 + hue), vec3<f32>(0.0)); }
    if (i < 3.5) { return max(oklch(0.68, 0.24, 6.10 + hue), vec3<f32>(0.0)); }
    return max(oklch(0.62, 0.14, 3.35 + hue), vec3<f32>(0.0));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let width = f_param(0u);
    // The posts stand at 138, 506, 868 and 1245; everything else is a beam.
    var c = 138.0; var side = 1.0;
    if (p.x > 322.0) { c = 506.0; side = -1.0; }
    if (p.x > 687.0) { c = 868.0; side = 1.0; }
    if (p.x > 1056.0) { c = 1245.0; side = -1.0; }
    var along = p.y; var across = (p.x - c) / 51.0; var seed = c;
    if (abs(across) > 1.0) {
        along = p.x;
        let y = select(455.0 + 0.045 * abs(p.x - 688.0) * step(300.0, abs(p.x - 688.0)) * 0.4, 742.0, p.y > 600.0);
        across = clamp((p.y - y) / 22.0, -1.0, 1.0);
        side = select(1.0, -1.0, p.x > 688.0);
        seed = y;
    }
    let ang = asin(clamp(across, -0.999, 0.999));             // round the pole
    let push = i_param(2u) * 1.1 + state.onset_low * f_param(5u) * 0.45;
    let v = (along + side * ang * width * f_param(1u) * 1.6) / width - side * push + seed * 0.013;
    let id = floor(v);
    let fr = fract(v);
    let fat = 0.5 + 0.10 * state.audio_low;
    // Two ribbons to a turn: the light one breathes with the bass.
    let second = step(fat, fr);
    let k = id * 2.0 + second;
    let local = select(fr / fat, (fr - fat) / (1.0 - fat), second > 0.5);
    let round_ = pow(cos(ang), 0.7);
    let bulge = pow(sin(clamp(local, 0.0, 1.0) * 3.14159), 0.45);
    // Stitches: little V's marching along the ribbon.
    let sx = ang * 5.0;
    let vv = along / 9.0 + abs(fract(sx) - 0.5) * 1.6;
    let st = 0.5 + 0.5 * sin(vv * TAU);
    let knit = mix(1.0, 0.45 + 0.55 * smoothstep(0.1, 0.7, st) * (0.6 + 0.8 * abs(fract(sx) - 0.5)), f_param(3u));
    var col = ribbon(k + floor(seed * 0.01), f_param(4u)) * round_ * bulge * knit;
    let gloss = pow(max(cos(ang - 0.55), 0.0), 18.0);
    col += vec3<f32>(1.0, 0.95, 0.9) * gloss * 0.22 * (1.0 - f_param(3u)) * bulge;
    col *= 0.9 + 0.5 * state.onset_low * f_param(5u);
    col = max(col, vec3<f32>(0.0)) * f_param(6u);
    col = surface_trio(col, uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
