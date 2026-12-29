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
    if (state.onset_low > 0.2 && state.onset_low > s.w + 0.05 && s.z >= 0.5) { s.y += 0.5 * f_param(2u); s.z = 0.0; }    // never more than two a second
    s.w = state.onset_low;
    s.x += (s.y - s.x) * (1.0 - exp(-9.0 * state.dt));
    if (s.x > 1024.0) { s.x -= 1024.0; s.y -= 1024.0; }
    return s;
}
const PT = array<vec2<f32>, 38>(vec2<f32>(278.0,283.0),vec2<f32>(283.0,268.0),vec2<f32>(300.0,260.0),vec2<f32>(320.0,264.0),vec2<f32>(327.0,278.0),vec2<f32>(323.0,296.0),vec2<f32>(305.0,305.0),vec2<f32>(285.0,298.0),vec2<f32>(664.0,300.0),vec2<f32>(678.0,300.0),vec2<f32>(690.0,360.0),vec2<f32>(698.0,402.0),vec2<f32>(724.0,408.0),vec2<f32>(727.0,418.0),vec2<f32>(718.0,427.0),vec2<f32>(697.0,432.0),vec2<f32>(682.0,444.0),vec2<f32>(665.0,433.0),vec2<f32>(638.0,430.0),vec2<f32>(640.0,420.0),vec2<f32>(650.0,404.0),vec2<f32>(662.0,390.0),vec2<f32>(666.0,350.0),vec2<f32>(1018.0,356.0),vec2<f32>(1030.0,345.0),vec2<f32>(1043.0,340.0),vec2<f32>(1065.0,343.0),vec2<f32>(1080.0,355.0),vec2<f32>(1092.0,376.0),vec2<f32>(1098.0,393.0),vec2<f32>(1091.0,425.0),vec2<f32>(1082.0,434.0),vec2<f32>(1060.0,440.0),vec2<f32>(1035.0,434.0),vec2<f32>(1018.0,422.0),vec2<f32>(1019.0,405.0),vec2<f32>(1026.0,388.0),vec2<f32>(1016.0,372.0));

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN;
    let h = select(select(2, 1, p.x < 925.0), 0, p.x < 470.0);
    let i0 = select(select(23, 8, h == 1), 0, h == 0);
    let i1 = select(select(38, 23, h == 1), 8, h == 0);
    // signed distance to this head's own source
    var d2 = 1e9; var inside = 1.0; var a = PT[i1 - 1];
    for (var i = i0; i < i1; i++) {
        let b = PT[i]; let e = a - b; let w = p - b;
        let r = w - e * clamp(dot(w, e) / dot(e, e), 0.0, 1.0);
        d2 = min(d2, dot(r, r));
        let c0 = p.y >= b.y; let c1 = p.y < a.y; let c2 = e.x * w.y > e.y * w.x;
        if ((c0 && c1 && c2) || (!c0 && !c1 && !c2)) { inside = -inside; }
        a = b;
    }
    let d = sqrt(d2) * inside;
    let W = f_param(3u); let th = f_param(4u);
    let f = fract(max(d, 0.0) / W - i_param(1u) - f_param(0u) - slot(0u).x);
    let ink = clamp(min(f, th - f) * W + 0.5, 0.0, 1.0) + clamp((f - 1.0) * W + 0.5, 0.0, 1.0);
    let cb = c_param(0u).rgb; let cs = c_param(1u).rgb;
    return done(mix(cb * cb * ink, cs * cs, cov(d)), uv, mask, f_param(5u), 6u);
}
