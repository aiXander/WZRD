// pannen_aura: broad grainy halos out of the three heads, melting into each other.
// Floats: 0 reach, 1 speed (integrated), 2 warp, 3 order, 4 hue, 5 grain, 6 kick, 7 gain, 8-10 trio.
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
const HEAD = array<vec3<f32>, 3>(vec3<f32>(358.0, 355.0, 0.0), vec3<f32>(676.0, 370.0, 1.0), vec3<f32>(1006.0, 330.0, 2.0));
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let t = i_param(1u);
    let warp = f_param(2u);
    let w1 = vec2<f32>(vnoise(p * 0.006 + vec2<f32>(t * 0.15, 0.0)), vnoise(p * 0.006 + vec2<f32>(9.0, -t * 0.13))) - 0.5;
    let q = p + w1 * 240.0 * warp;
    let reach = mix(110.0, 430.0, f_param(0u)) * (0.88 + 0.35 * state.audio_low);
    var keep = 1.0;                       // 1 - field: soft union, so auras merge without burning out
    var ring = 0.0;
    for (var i = 0u; i < 3u; i = i + 1u) {
        let h = HEAD[i];
        let turn = 0.5 + 0.5 * cos(t * 0.7 - h.z * TAU / 3.0);
        let r = length((q - h.xy) * vec2<f32>(1.0, 0.85)) / (reach * mix(1.0, 0.35 + 0.95 * turn, f_param(3u)));
        keep *= 1.0 - exp(-r * r * 1.1) * 0.98;
        let front = (1.0 - state.onset_low) * 1.7;
        ring += exp(-pow((r - front) * 4.0, 2.0)) * state.onset_low;
    }
    let f = 1.0 - keep;                   // 1 at a head .. 0 far away
    // Dark core, then ember, pink, lilac, deep blue rolling outward.
    let roll = f + 0.10 * sin(f * 14.0 - t * 1.6) * (1.0 - f);
    let lit = smoothstep(0.03, 0.55, roll) * (1.0 - 0.55 * smoothstep(0.86, 1.0, roll));
    let k = clamp(1.0 - roll * 1.08, 0.0, 1.0);
    let L = mix(0.80, 0.40, smoothstep(0.0, 0.9, k));
    let C = 0.15 + 0.10 * sin(k * 3.14159);
    var col = max(oklch(L, C, 0.95 - 2.75 * k + f_param(4u)), vec3<f32>(0.0)) * lit * 1.15;
    col += vec3<f32>(1.0, 0.75, 0.6) * ring * f_param(6u) * 0.45;
    let g = blue_noise(p + floor(state.time * 14.0) * vec2<f32>(17.0, 29.0)).x;
    col *= mix(1.0, 0.35 + 1.25 * g, f_param(5u) * 0.8);
    col = (1.0 - exp(-col * 1.3)) * f_param(7u);
    col = surface_trio(max(col, vec3<f32>(0.0)), uv, 8u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
