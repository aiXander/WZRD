fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let scale = f_param(0u);
    let wob = f_param(2u);
    let p0 = aspect_uv(uv) * scale;
    let w = vec2<f32>(vnoise(p0 * 1.3 + vec2<f32>(3.1, 0.0)), vnoise(p0 * 1.3 + vec2<f32>(0.0, 7.7))) - vec2<f32>(0.5);
    let x = p0 + w * wob;
    let fw = fwidth(x.x);
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let pulses = f_param(3u);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let t = i_param(1u) % 628.318;
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);

    let n = floor(x); let f = x - n;
    var m = vec2<f32>(0.0); var f1 = 8.0; var mc = vec2<f32>(0.0);
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let o = 0.5 + 0.35 * sin(t * 0.3 + 6.28318 * hash22(n + g));
        let rr = g + o - f;
        let d = dot(rr, rr);
        if (d < f1) { f1 = d; m = rr; mc = n + g; }
    } }
    var edge = 8.0;
    for (var j = -1; j <= 1; j = j + 1) { for (var i = -1; i <= 1; i = i + 1) {
        let g = vec2<f32>(f32(i), f32(j));
        let o = 0.5 + 0.35 * sin(t * 0.3 + 6.28318 * hash22(n + g));
        let rr = g + o - f;
        if (dot(m - rr, m - rr) > 1e-5) { edge = min(edge, dot(0.5 * (m + rr), normalize(rr - m))); }
    } }
    let line = 1.0 - smoothstep(0.0, 1.0, edge / max(fw * 1.5, 1e-4));
    let glow = max(exp(-edge * 18.0) - 0.1, 0.0) * 0.4;
    // pulses travel out from each cell's node along its roots
    let dn = sqrt(f1);
    let hc = hash22(mc + vec2<f32>(11.0, 3.0));
    let pulse = pow(0.5 + 0.5 * sin(dn * 9.0 - t * (2.0 + 2.0 * hc.x) * pulses + hc.y * 6.28), 8.0);
    let node = 1.0 - smoothstep(fw * 2.0, fw * 4.0, dn);
    // glitch: whole cells flip pink and jump brightness on the beat
    let hg = hash22(mc + vec2<f32>(step_i, 41.0));
    let flip = step(hg.x, glitch * (0.12 + 0.4 * kick));

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let rootc = mix(green, pink, flip);
    var col = rootc * (line * (0.35 + 1.6 * pulse) + glow * (0.5 + pulse))
            + pink * node * (1.5 + kick)
            + pink * flip * line * 0.8;

    let amount = f_param(10u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.004);
        let mode = u32(f_param(9u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(soft_clip(col), mask) * gain;
}