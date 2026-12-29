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
    let i = select(select(select(3.0, 2.0, p.x < 1115.0), 1.0, p.x < 686.0), 0.0, p.x < 265.0);
    let x0 = select(select(select(1279.0, 843.0, i < 2.5), 427.0, i < 1.5), 0.0, i < 0.5);
    let x1 = select(select(select(1376.0, 951.0, i < 2.5), 527.0, i < 1.5), 103.0, i < 0.5);
    let b = beats() - 1.0 * i; let q = b - floor(b / 8.0) * 8.0;
    var k = 0.0;
    if (q < 4.0) { k = 0.5 - 0.5 * cos(3.14159 * q / 4.0); } else if (q < 5.0) { k = 1.0; } else { let s = q - 5.0; k = max(1.0 - s / 0.14, 0.10 * max(0.0, sin(s * 9.0)) * exp(-s * 5.0)) * step(0.0, 1.0); }
    let op = max(f_param(0u), k * step(0.5, f_param(1u)));
    let w = mix(f_param(2u), x1 - x0, clamp(op, 0.0, 1.0));
    let side = select(-1.0, 1.0, i > 1.5);                          // hinged away from the middle of the room
    let mid = (x0 + x1) * 0.5;
    let c0 = mid + f_param(3u) * side * ((x1 - x0) - w) * 0.5;
    let lit = cov(abs(p.x - c0) - w * 0.5) * step(p.x, x1 + 2.0) * step(x0 - 2.0, p.x);
    let c = c_param(0u).rgb;
    return done(c * c * lit, uv, mask, f_param(4u), 5u);
}
