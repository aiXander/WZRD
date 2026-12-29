#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

fn ringat(p: vec2<f32>, h: f32, r: f32) -> f32 {
    if (r <= 0.0 || r >= 1.0) { return 0.0; }
    let o = select(select(vec2<f32>(1058.0, 390.0), vec2<f32>(697.0, 468.0), h < 1.5), vec2<f32>(298.0, 424.0), h < 0.5);
    let R = r * 1250.0; let w = f_param(3u) * (1.0 - 0.55 * r) * smoothstep(0.0, 0.02, r) ;
    return cov(abs(length(p - o) - R) - w * 0.5);
}
fn tint(h: f32) -> vec3<f32> { let c = c_param(0u).rgb; let k = select(select(c, c_param(2u).rgb, h < 1.5), c_param(1u).rgb, h < 0.5); let m = mix(c, k, f_param(4u)); return m * m; }
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let hand = f_param(2u);
    var col = tint(hand) * ringat(p, hand, f_param(0u));
    if (f_param(1u) > 0.5) {
        let b = beats() / 4.0; let i = floor(b); let h = i - floor(i / 3.0) * 3.0;
        let f = fract(b) * 1.15; let r = f * f * 0.45 + f * 0.55;     // leaves slowly, gathers speed
        col = max(col, tint(h) * ringat(p, h, r));
    }
    return done(col, uv, mask, f_param(5u), 6u);
}
