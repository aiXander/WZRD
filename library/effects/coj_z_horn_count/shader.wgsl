#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    // along each horn from its root; k leans the cut like the tape does
    let a = p - vec2<f32>(626.0, 246.0);
    let b = p - vec2<f32>(722.0, 250.0);
    let tl = dot(a, vec2<f32>(-0.768, -0.640)) - 0.20 * dot(a, vec2<f32>(0.640, -0.768));
    let tr = dot(b, vec2<f32>(0.909, -0.417)) - 0.19 * dot(b, vec2<f32>(0.417, 0.909));
    var i = -1.0; var n = 6.0;
    if (p.x < 632.0 && tl > -1.0) {
        i = 0.0 + step(27.8, tl) + step(56.0, tl) + step(77.0, tl) + step(105.6, tl) + step(132.0, tl);
    } else if (p.x > 706.0 && tr > 0.0 && p.y < 277.0) {
        n = 4.0; i = 0.0 + step(35.5, tr) + step(68.7, tr) + step(102.0, tr);
    }
    if (i < 0.0) { return vec4<f32>(0.0); }
    let q = beats() - floor(beats() / 8.0) * 8.0;
    var count = min(floor(q) + 1.0, 6.0) / 6.0;                                   // one ring a beat
    if (q >= 6.0 && q < 7.0) { count = select(0.0, 1.0, fract(q * 2.0) < 0.5); }   // full: two flashes
    if (q >= 7.0) { count = 1.0 - eio((q - 7.0) / 0.7); }                        // and it falls back
    let level = max(f_param(0u), count * step(0.5, f_param(1u)));
    let on = step((i + 0.5) / n, level + 0.001);
    let c = select(c_param(0u).rgb, c_param(1u).rgb, (i + 1.0) / n > 1.001 - f_param(2u) * 0.999 && f_param(2u) > 0.0);
    return done(c * c * on, uv, mask, f_param(3u), 4u);
}
