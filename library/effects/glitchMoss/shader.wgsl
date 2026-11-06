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
fn glitch_uv(uv: vec2<f32>, amt: f32, step_i: f32, kick: f32) -> vec3<f32> {
    var o = uv;
    var hit = 0.0;
    let row = floor(uv.y * 30.0);
    let h = hash22(vec2<f32>(row, step_i));
    if (h.x < amt * (0.18 + 0.5 * kick)) {
        o.x = o.x + (h.y - 0.5) * 0.12 * amt;
        hit = 1.0;
    }
    let bc = floor(uv * vec2<f32>(11.0, 7.0));
    let hb = hash22(bc + vec2<f32>(step_i * 3.0 + 11.0, step_i));
    if (hb.x < amt * 0.1 * (0.5 + kick)) {
        let jump = hash22(bc + vec2<f32>(5.0, step_i + 7.0)) - vec2<f32>(0.5);
        o = o + jump * vec2<f32>(0.15, 0.1) * amt;
        hit = 1.0;
    }
    return vec3<f32>(o, hit);
}
fn wall_lines(uv: vec2<f32>) -> f32 {
    return max(conditioning(MAP_EDGES_CANNY, uv, 0.0).r, conditioning(MAP_LINEART_XDOG, uv, 0.0).r);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let glitch = clamp(f_param(0u), 0.0, 1.0);
    let rate = max(f_param(1u), 0.0);
    let split = f_param(2u);
    let reach = max(f_param(3u), 0.002);
    let rings = f_param(4u);
    let trace = f_param(6u);
    let kick = f_param(7u) * state.onset_low;
    let gain = f_param(8u);
    let ph = i_param(5u) % 64.0;
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);
    let a = state.resolution.x / max(state.resolution.y, 1.0);

    let g = glitch_uv(uv, glitch, step_i, kick);
    let off = vec2<f32>(split * (1.0 + 3.0 * kick), 0.0);
    let eA = wall_lines(g.xy + off);
    let eB = wall_lines(g.xy - off);
    let eg = mix(eA, eB, g.z);
    let ep = mix(eB, eA, g.z);

    // data packets crawling along the lines
    let pk = fract(dot(uv * vec2<f32>(a, 1.0), vec2<f32>(9.0, 23.0)) - ph * 0.7);
    let packets = smoothstep(0.82, 0.97, pk);

    // moss: rings marching out from the wall's lines, broken into pixel cells
    let halo = clamp(conditioning(MAP_EDGES_CANNY, g.xy, reach).r * 5.0, 0.0, 1.0);
    let d = 1.0 - halo;
    let f = fract(d * rings - ph * 0.5);
    let ring = smoothstep(0.78, 0.9, f) * (1.0 - smoothstep(0.92, 1.0, f));
    let gate = smoothstep(0.04, 0.25, halo);
    let cells = vec2<f32>(a * 120.0, 120.0);
    let c = floor(uv * cells);
    let n = vnoise(c * 0.21 + vec2<f32>(ph * 0.8, 0.0));
    let pix = step(0.42, n) * (0.6 + 0.4 * hash22(c).x);
    let moss = ring * gate * pix;

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    var col = green * eg * trace * (0.35 + 1.4 * packets)
            + pink * ep * trace * 0.35
            + pink * moss * 1.3
            + green * moss * halo * 0.4;

    let amount = f_param(11u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        let mode = u32(f_param(10u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(soft_clip(col), mask) * gain;
}