#import maps

const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
fn cov(d: f32) -> f32 { return clamp(0.5 - d, 0.0, 1.0); }      // d in canvas px
fn beats() -> f32 { return fract(state.time * state.bpm / 60.0 / 192.0) * 192.0; }
fn eio(x: f32) -> f32 { let t = clamp(x, 0.0, 1.0); return select(1.0 - pow(2.0 - 2.0 * t, 3.0) * 0.5, 4.0 * t * t * t, t < 0.5); }
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: f32, slot0: u32) -> vec4<f32> {
    let c = max(surface_trio(col * gain, uv, slot0) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}

const MP = array<vec2<f32>, 15>(vec2<f32>(1018.0,356.0),vec2<f32>(1030.0,345.0),vec2<f32>(1043.0,340.0),vec2<f32>(1065.0,343.0),vec2<f32>(1080.0,355.0),vec2<f32>(1092.0,376.0),vec2<f32>(1098.0,393.0),vec2<f32>(1091.0,425.0),vec2<f32>(1082.0,434.0),vec2<f32>(1060.0,440.0),vec2<f32>(1035.0,434.0),vec2<f32>(1018.0,422.0),vec2<f32>(1019.0,405.0),vec2<f32>(1026.0,388.0),vec2<f32>(1016.0,372.0));
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    var p = uv * CAN;
    let o = vec2<f32>(1058.0, 392.0);
    let open = max(f_param(3u), 0.02);
    p.y = o.y + (p.y - o.y) / open;
    let v = p - o;
    // r = 1 on the mouth's edge, 0 in the throat
    var r = 0.0;
    var a = MP[14] - o;
    for (var i = 0; i < 15; i++) {
        let b = MP[i] - o; let e = b - a; let n = vec2<f32>(e.y, -e.x);
        let ca = a.x * v.y - a.y * v.x; let cb = v.x * b.y - v.y * b.x;
        if (ca >= 0.0 && cb >= 0.0) { r = max(r, dot(v, n) / dot(a, n)); }
        a = b;
    }
    let px = 1.0 / max(length(v) / max(r, 0.02), 8.0);            // one pixel in r
    let edge = clamp((1.0 - r) / px + 0.5, 0.0, 1.0);
    let ph = -log(max(r, 0.03)) * f_param(1u) - i_param(0u);      // log: every ring is the same shape, smaller
    let f = fract(ph); let w = f_param(2u); let aa = px / max(r, 0.03) * f_param(1u);
    let ink = clamp(min(f, w - f) / aa + 0.5, 0.0, 1.0) + clamp((f - 1.0) / aa + 0.5, 0.0, 1.0);
    let id = floor(ph + 0.02) - floor(floor(ph + 0.02) / 3.0) * 3.0;
    let c = select(c_param(0u).rgb, c_param(1u).rgb, id < 0.5);
    return done(c * c * ink * edge * smoothstep(0.05, 0.09, r), uv, mask, f_param(4u), 5u);
}
