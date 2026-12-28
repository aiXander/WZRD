// pannen_ramen: the marker lettering on the glass and the lead of the panes, written in light.
// Floats: 0 speed (integrated), 1 write, 2 halo, 3 hue, 4 kick, 5 gain, 6-8 trio.
#import color
#import noise
#import maps
// The Pannenhuis room on its 1376x768 canvas.
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Where the ceiling meets the curtain, every 86 px.
const CEIL_Y = array<f32, 17>(34.0, 46.0, 55.0, 60.0, 65.0, 69.0, 73.0, 73.0, 73.0, 73.0, 73.0, 70.0, 65.0, 60.0, 56.0, 49.0, 37.0);
fn ceil_y(x: f32) -> f32 {
    let k = clamp(x / 86.0, 0.0, 15.999);
    let i = u32(k);
    return mix(CEIL_Y[i], CEIL_Y[i + 1u], fract(k));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let t = i_param(0u);
    let ink = smoothstep(0.02, 0.2, conditioning_field(17u, uv, 0.0));   // lead + lettering
    let soft = conditioning_field(17u, uv, 0.02);
    // The pen: down in lines of 32 px, left to right in each window.
    let lead = step(p.y, 440.0);
    let line_ = floor(p.y / 32.0);
    let pen = (line_ + clamp(select((p.x - 104.0) / 322.0, (p.x - 528.0) / 315.0, p.x > 478.0), 0.0, 0.999)) / 11.0;
    let order = mix(pen, vnoise(p * 0.007) * 0.9, lead);
    let behind = fract(t * 0.16 - order);
    let share = mix(0.12, 1.0, f_param(1u));
    let lit = exp(-behind / share * 2.2);
    let fresh = exp(-behind * 22.0);
    let tone = max(oklch(0.72, 0.22, behind * 5.0 + 0.3 + p.x * 0.0012 + f_param(3u)), vec3<f32>(0.0));
    var col = mix(tone, vec3<f32>(1.0), 0.35 + 0.5 * fresh) * ink * (0.10 + lit + fresh);
    col += tone * soft * lit * f_param(2u) * 1.2;
    col *= 1.0 + state.onset_low * f_param(4u) * (0.3 + fresh);
    col = max(col, vec3<f32>(0.0)) * f_param(5u);
    col = surface_trio(col, uv, 6u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
