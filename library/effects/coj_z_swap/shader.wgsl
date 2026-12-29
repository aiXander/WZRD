#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

const STEPS = array<f32, 8>(0.30, 0.62, 0.45, 1.0, 0.55, 0.75, 0.38, 0.0);
fn near(a: vec3<f32>, b: vec3<f32>) -> f32 { return select(0.0, 1.0, distance(a, b) < 0.16); }
fn stuff(uv: vec2<f32>) -> vec2<f32> {       // heads, wood
    if (!conditioning_bound(MAP_REGIONS_COLOR)) { return vec2<f32>(0.0); }
    var m = vec2<f32>(0.0);
    for (var j = 0; j < 3; j++) { for (var i = 0; i < 3; i++) {
        let c = conditioning(MAP_REGIONS_COLOR, uv + (vec2<f32>(f32(i), f32(j)) - 1.0) * 0.9 / CAN, 0.0).rgb;
        m += vec2<f32>(near(c, vec3<f32>(0.643, 1.0, 0.149)) + near(c, vec3<f32>(0.776, 0.114, 0.694)) + near(c, vec3<f32>(0.149, 1.0, 0.855)), near(c, vec3<f32>(1.0, 0.149, 0.149)));
    } }
    return smoothstep(vec2<f32>(0.1), vec2<f32>(0.6), m / 9.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let b = beats() * 0.5; let i = i32(floor(b)); let j = i - (i / 8) * 8; let k = (j + 1) - ((j + 1) / 8) * 8;
    let own = mix(STEPS[j], STEPS[k], eio(fract(b) / 0.45));
    let y = mix(145.0, 772.0, clamp(mix(f_param(0u), own, f_param(1u)), 0.0, 1.0)) + f_param(2u) * (p.x - 688.0);
    let above = cov(p.y - y);
    let s = stuff(uv);
    let post = step(p.x, 104.0) + step(426.0, p.x) * step(p.x, 528.0) + step(842.0, p.x) * step(p.x, 952.0) + step(1278.0, p.x);
    let a = c_param(0u).rgb; let c = c_param(1u).rgb;
    return done(a * a * s.x * above + c * c * s.y * post * (1.0 - above), uv, mask, f_param(3u), 4u);
}
