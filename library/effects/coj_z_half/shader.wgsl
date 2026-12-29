#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
// slot 0: x = eased place, y = where the kicks have sent it, z = seconds since the last accepted kick, w = last onset
fn tick(i: u32) -> vec4<f32> {
    if (i > 0u) { return vec4<f32>(0.0); }
    if (slots_age() == 0u) { return vec4<f32>(0.0, 0.0, 9.0, 1.0); }
    var s = slot(0u);
    s.z = s.z + state.dt;
    if (state.onset_low > 0.2 && state.onset_low > s.w + 0.05 && s.z >= 0.5) { s.y += 0.25 * f_param(2u); s.z = 0.0; }    // never more than two a second
    s.w = state.onset_low;
    s.x += (s.y - s.x) * (1.0 - exp(-9.0 * state.dt));
    if (s.x > 1024.0) { s.x -= 1024.0; s.y -= 1024.0; }
    return s;
}

const EY = array<vec3<f32>, 5>(vec3<f32>(302.0,282.0,24.0), vec3<f32>(640.0,321.0,22.0), vec3<f32>(718.0,320.0,21.0), vec3<f32>(1022.0,266.0,19.0), vec3<f32>(1074.0,264.0,17.0));
const MO = array<vec4<f32>, 3>(vec4<f32>(297.0,427.0,43.0,25.0), vec4<f32>(697.0,468.0,28.0,16.0), vec4<f32>(1057.0,390.0,39.0,48.0));
const PIV = array<vec2<f32>, 3>(vec2<f32>(301.0,350.0), vec2<f32>(684.0,372.0), vec2<f32>(1062.0,316.0));
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = select(select(2u, 1u, p.x < 925.0), 0u, p.x < 470.0);
    let q = (i_param(1u) - f_param(3u) * f32(h)) * 4.0;
    let own = (floor(q) + eio(fract(q) / 0.55)) * 0.25;          // a quarter turn, then rest
    let t = own + f_param(0u) + slot(0u).x;
    let a = 6.28318 * fract(t) * select(1.0, -1.0, h == 1u);     // the middle head turns the other way
    var lit = cov(dot(p - PIV[h], vec2<f32>(cos(a), sin(a))));
    var d = 1e5;
    for (var k = 0; k < 5; k++) { d = min(d, length(p - EY[k].xy) - EY[k].z); }
    let m = MO[h]; let e = (p - m.xy) / m.zw; let l = length(e); d = min(d, (l - 1.0) * l / max(length(e / m.zw), 1e-4));
    lit = mix(lit, 1.0 - lit, cov(d));
    let c = c_param(0u).rgb;
    return done(c * c * lit, uv, mask, f_param(4u), 5u);
}
