#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

const STOPS = array<f32, 7>(0.0, 0.78, -0.55, 0.0, -0.86, 0.42, 0.0);
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let axis = 246.0 + (p.x - 183.0) * 0.0165;                    // the bar hangs a little to the right
    let tube = cov(abs(p.y - axis) - 15.0);
    // six stops; each slide overshoots and settles, and the middle holds longest
    let ph = i_param(2u);
    let k = floor(ph); let f = fract(ph);
    let j = i32(k - floor(k / 6.0) * 6.0);
    let t = clamp(f / 0.75, 0.0, 1.0);
    let e = 1.0 - exp(-5.5 * t) * cos(9.0 * t) * (1.0 - t * t * t);
    let x = 304.0 + 96.0 * clamp(mix(STOPS[j], STOPS[j + 1], e) * f_param(1u) + f_param(0u), -1.0, 1.0);
    let bh = f_param(3u);
    let q = vec2<f32>(max(abs(p.x - x) - bh, 0.0), p.y - axis);
    let hole = 1.0 - cov(length(q) - 9.5);
    let marks = 1.0 - cov(abs(abs(p.x - 304.0) - 44.0) - 3.5);
    let c = c_param(0u).rgb;
    return done(c * c * tube * hole * marks, uv, mask, f_param(4u), 5u);
}
