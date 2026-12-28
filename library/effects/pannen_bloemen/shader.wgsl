// pannen_bloemen: the curtain's own print, sent back to it brighter, flower by flower.
// Floats: 0 speed (integrated), 1 bloom, 2 ground, 3 drift, 4 kick, 5 gain, 6-8 trio.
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
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let t = i_param(0u);
    let c = surface_lit(uv, 0.003);
    let around = surface_lit(uv, 0.045);
    let l = lum(c); let la = max(lum(around), 0.01);
    // Warm against the cloth = a flower; pale against it = a leaf or stem.
    let warm = smoothstep(0.02, 0.16, (c.r - c.b) / max(l + 0.03, 0.03) * 0.25);
    let pale = smoothstep(1.05, 2.0, l / la);
    let lab = to_oklch(max(c, vec3<f32>(0.001)));
    let hue = lab.z + f_param(3u) * sin(t * 0.3 + p.x * 0.004) * 3.0;
    let flower = max(oklch(0.70, 0.26, hue), vec3<f32>(0.0));
    let leaf = max(oklch(0.80, 0.13, hue), vec3<f32>(0.0));
    // Openings wander along the valance; a kick opens them from the middle outward.
    let turn = vnoise(vec2<f32>(p.x * 0.011 - t * 0.35, p.y * 0.016 + t * 0.2));
    let open = smoothstep(0.62 - 0.42 * f_param(1u), 0.85 - 0.25 * f_param(1u), turn);
    let far = abs(p.x - 688.0) / 688.0;
    let wave = exp(-pow((far - (1.0 - state.onset_low) * 1.3) * 5.0, 2.0)) * state.onset_low * f_param(4u);
    let lit = clamp(open + wave * 0.9, 0.0, 1.6);
    // The cloth breathes in long folds, violet to deep blue.
    let fold = 0.5 + 0.5 * sin(p.x * 0.021 + sin(p.y * 0.02 + t * 0.4) * 0.8 - t * 0.9);
    let cloth = max(oklch(0.46, 0.21, 4.75 + 0.55 * sin(t * 0.21 + p.x * 0.003)), vec3<f32>(0.0));
    var col = cloth * pow(fold, 2.0) * f_param(2u) * (0.45 + 0.8 * l / la);
    col += flower * warm * (0.25 + 2.4 * lit);
    col += leaf * pale * (1.0 - warm) * (0.08 + 0.75 * lit);
    col = (1.0 - exp(-max(col, vec3<f32>(0.0)) * 1.4)) * f_param(5u);
    col = surface_trio(col, uv, 6u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
