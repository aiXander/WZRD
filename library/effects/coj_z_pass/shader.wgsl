#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

const EY = array<vec3<f32>, 5>(vec3<f32>(302.0,282.0,24.0), vec3<f32>(640.0,321.0,22.0), vec3<f32>(718.0,320.0,21.0), vec3<f32>(1021.0,266.0,20.0), vec3<f32>(1074.0,264.0,17.0));
const MO = array<vec4<f32>, 3>(vec4<f32>(298.0,424.0,38.0,13.0), vec4<f32>(698.0,468.0,30.0,10.0), vec4<f32>(1057.0,390.0,38.0,46.0));
fn at(i: f32) -> f32 { let j = i - floor(i / 4.0) * 4.0; return select(1.0, select(0.0, 2.0, j > 1.5), abs(j - 1.0) > 0.5 && abs(j - 3.0) > 0.5); }
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let every = max(f_param(2u), 1.0);
    let b = beats() / every; let i = floor(b);
    var pos = f_param(0u) * 2.0;
    var wide = 1.0;
    if (f_param(1u) > 0.5) {
        pos = mix(at(i), at(i + 1.0), eio((fract(b) - 0.62) / 0.38));
        let r = beats() - floor(beats() / 16.0) * 16.0;
        wide += 3.0 * (eio((r - 14.6) / 0.4) - eio((r - 15.6) / 0.4));
    }
    let c0 = mix(mix(303.0, 678.0, min(pos, 1.0)), 1060.0, max(pos - 1.0, 0.0));
    let x = p.x + f_param(3u) * (p.y - 330.0) * smoothstep(0.0, 0.25, min(abs(fract(pos)), abs(1.0 - fract(pos))));
    let lit = cov(abs(x - c0) - 188.0 * wide);
    var d = 1e5;
    for (var k = 0; k < 5; k++) { d = min(d, length(p - EY[k].xy) - EY[k].z); }
    for (var k = 0; k < 3; k++) { let m = MO[k]; let q = (p - m.xy) / m.zw; let l = length(q); d = min(d, (l - 1.0) * l / max(length(q / m.zw), 1e-4)); }
    let hole = 1.0 - f_param(4u) * cov(d);
    let c = c_param(0u).rgb;
    return done(c * c * lit * hole, uv, mask, f_param(5u), 6u);
}
