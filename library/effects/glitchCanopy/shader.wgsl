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
fn turbulence(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 2.0;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 6; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.7 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.4;
    }
    return p;
}
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn dither_c(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}
fn region_uv(uv: vec2<f32>) -> vec2<f32> {
    let b = region_bbox();
    return (uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4));
}

// Row tears + displaced macroblocks, re-chopped every step. z = 1 inside a torn piece.
fn glitch_uv(uv: vec2<f32>, amt: f32, step_i: f32, kick: f32) -> vec3<f32> {
    var o = uv;
    var hit = 0.0;
    let row = floor(uv.y * 30.0);
    let h = hash22(vec2<f32>(row, step_i));
    if (h.x < amt * (0.18 + 0.5 * kick)) {
        o.x = o.x + (h.y - 0.5) * 0.2 * amt;
        hit = 1.0;
    }
    let bc = floor(uv * vec2<f32>(11.0, 7.0));
    let hb = hash22(bc + vec2<f32>(step_i * 3.0 + 11.0, step_i));
    if (hb.x < amt * 0.12 * (0.5 + kick)) {
        let jump = hash22(bc + vec2<f32>(5.0, step_i + 7.0)) - vec2<f32>(0.5);
        o = o + jump * vec2<f32>(0.22, 0.14) * amt;
        hit = 1.0;
    }
    return vec3<f32>(o, hit);
}

// Trunks (one sine of the warp) plus finer twigs (a second, faster sine of the same warp).
fn vine_field(q: vec2<f32>, ph: f32, density: f32) -> f32 {
    let w = turbulence(q * vec2<f32>(1.0, 0.35), ph);
    let v = 0.5 + 0.5 * sin(w.x * density + 0.6 * sin(w.y * 2.0));
    let trunk = pow(1.0 - abs(2.0 * v - 1.0), 26.0);
    let b = 0.5 + 0.5 * sin(w.x * density * 2.3 + w.y * 4.0);
    let twig = pow(1.0 - abs(2.0 * b - 1.0), 40.0);
    return trunk + 0.45 * twig;
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let scale = f_param(0u);
    let density = f_param(1u);
    let glitch = clamp(f_param(3u), 0.0, 1.0);
    let rate = max(f_param(4u), 0.0);
    let split = f_param(5u);
    let canopy = clamp(f_param(6u), 0.0, 1.0);
    let kick = f_param(7u) * state.onset_low;
    let gain = f_param(8u);
    let seed = region_seed();
    let ph = (i_param(2u) % 628.318) + seed * 6.283;
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0) + floor(seed * 97.0);

    let g = glitch_uv(uv, glitch, step_i, kick);
    var guv = g.xy;
    let a = state.resolution.x / max(state.resolution.y, 1.0);
    if (g.z > 0.5) {
        let cells = vec2<f32>(a * 70.0, 70.0);
        guv = (floor(guv * cells) + vec2<f32>(0.5)) / cells;
    }
    let ruv = region_uv(uv);
    let top = 1.0 - smoothstep(0.1, 0.75, ruv.y);
    let off = vec2<f32>(split * (1.0 + 3.0 * kick), 0.0);
    let qg = aspect_uv(guv + off) * scale + vec2<f32>(seed * 13.0, 0.0);
    let qp = aspect_uv(guv - off) * scale + vec2<f32>(seed * 13.0, 0.0);
    let v1 = vine_field(qg, ph, density);
    let v2 = vine_field(qp, ph, density);
    let vA = mix(v1, v2, g.z);
    let vB = mix(v2, v1, g.z);

    // blossom: pixel cells pop on and off where a slow blob field drifts through the canopy
    let bl = vnoise(qp * vec2<f32>(2.2, 1.6) + vec2<f32>(0.0, ph * 0.25));
    let blossom = smoothstep(0.55, 0.9, bl) * top * canopy;
    let cell = floor(uv * vec2<f32>(a * 110.0, 110.0));
    let hc = hash22(cell);
    let sparkle = step(hc.x, blossom * 0.55) * (0.55 + 0.45 * sin(state.time * 2.5 + hc.y * 6.283));

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let trunk = mix(1.0, 0.5, top * canopy);
    var col = green * vA * 2.0 * trunk
            + pink * vB * (0.2 + 1.3 * top * canopy) * 1.4
            + pink * sparkle * 1.4;
    col *= 0.82 + 0.18 * sin(uv.y * state.resolution.y * 2.0);

    let amount = f_param(11u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        let mode = u32(f_param(10u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(dither_c(soft_clip(col), uv), mask) * gain;
}