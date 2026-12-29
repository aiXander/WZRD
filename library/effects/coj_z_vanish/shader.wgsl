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
    if (state.onset_low > 0.2 && state.onset_low > s.w + 0.05 && s.z >= 0.5) { s.y += step(0.5, f_param(2u)); s.z = 0.0; }    // never more than two a second
    s.w = state.onset_low;
    s.x += (s.y - s.x) * (1.0 - exp(-9.0 * state.dt));
    if (s.x > 1024.0) { s.x -= 1024.0; s.y -= 1024.0; }
    return s;
}

// features: centre and half size, then angle and corner radius; first mood, second mood
const A0 = array<vec4<f32>, 10>(vec4<f32>(302.0,282.0,24.0,24.0),vec4<f32>(299.0,425.0,31.0,7.0),vec4<f32>(641.0,294.0,25.0,7.0),vec4<f32>(718.0,293.0,24.0,7.0),vec4<f32>(640.0,326.0,20.0,12.0),vec4<f32>(718.0,326.0,20.0,12.0),vec4<f32>(697.0,480.0,25.0,7.0),vec4<f32>(1022.0,266.0,18.0,18.0),vec4<f32>(1074.0,264.0,17.0,17.0),vec4<f32>(1057.0,390.0,38.0,47.0));
const A1 = array<vec4<f32>, 10>(vec4<f32>(301.0,284.0,25.0,7.0),vec4<f32>(299.0,425.0,25.0,20.0),vec4<f32>(640.0,290.0,25.0,7.0),vec4<f32>(718.0,290.0,24.0,7.0),vec4<f32>(640.0,326.0,21.0,21.0),vec4<f32>(718.0,326.0,21.0,21.0),vec4<f32>(696.0,470.0,20.0,18.0),vec4<f32>(1025.0,266.0,15.0,6.0),vec4<f32>(1075.0,265.0,17.0,6.0),vec4<f32>(1058.0,392.0,34.0,7.0));
const B0 = array<vec2<f32>, 10>(vec2<f32>(0.0,24.0),vec2<f32>(0.0,0.0),vec2<f32>(0.41,0.0),vec2<f32>(-0.46,0.0),vec2<f32>(0.0,12.0),vec2<f32>(0.0,12.0),vec2<f32>(0.0,0.0),vec2<f32>(0.0,18.0),vec2<f32>(0.0,17.0),vec2<f32>(0.0,37.0));
const B1 = array<vec2<f32>, 10>(vec2<f32>(0.0,0.0),vec2<f32>(0.0,20.0),vec2<f32>(-0.33,0.0),vec2<f32>(0.35,0.0),vec2<f32>(0.0,21.0),vec2<f32>(0.0,21.0),vec2<f32>(0.0,18.0),vec2<f32>(0.0,0.0),vec2<f32>(0.0,0.0),vec2<f32>(0.0,0.0));
fn colour(k: f32) -> vec3<f32> {
    let a = c_param(0u).rgb; let b = c_param(1u).rgb; let m = c_param(2u).rgb;
    let c = select(mix(m, b, k * 2.0 - 1.0), mix(a, m, k * 2.0), k < 0.5);
    return c * c;
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let ph = i_param(1u) + 0.5 * f_param(0u);
    // rests at both ends and for a breath in the middle, where the face is gone
    let s = -cos(6.28318 * ph);
    let k = 0.5 + 0.5 * sign(s) * smoothstep(0.10, 0.85, abs(s));
    let met = fract(floor(ph * 2.0 + 0.5) * 0.5) * 2.0;           // the expression changes while nobody can see it
    let kicked = 0.5 - 0.5 * cos(3.14159 * slot(0u).x);
    let mood = mix(kicked, 1.0 - kicked, met);
    var d = 1e5;
    for (var i = 0; i < 10; i++) {
        let a = mix(A0[i], A1[i], mood); let b = mix(B0[i], B1[i], mood);
        let v = p - a.xy; let c = cos(b.x); let n = sin(b.x);
        let q = abs(vec2<f32>(c * v.x + n * v.y, c * v.y - n * v.x)) - a.zw + b.y;
        d = min(d, length(max(q, vec2<f32>(0.0))) + min(max(q.x, q.y), 0.0) - b.y);
    }
    return done(mix(colour(k), colour(1.0 - k), cov(d)), uv, mask, f_param(3u), 4u);
}
