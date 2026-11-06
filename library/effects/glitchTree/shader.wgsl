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
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
fn rot(a: f32) -> mat2x2<f32> { let c = cos(a); let s = sin(a); return mat2x2<f32>(c, -s, s, c); }
fn seg(p: vec2<f32>, h: f32) -> f32 { return length(p - vec2<f32>(0.0, clamp(p.y, 0.0, h))); }
fn glitch_uv(uv: vec2<f32>, amt: f32, step_i: f32, kick: f32) -> vec3<f32> {
    var o = uv;
    var hit = 0.0;
    let row = floor(uv.y * 30.0);
    let h = hash22(vec2<f32>(row, step_i));
    if (h.x < amt * (0.18 + 0.5 * kick)) {
        o.x = o.x + (h.y - 0.5) * 0.12 * amt;
        hit = 1.0;
    }
    return vec3<f32>(o, hit);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let depth = clamp(f_param(1u), 3.0, 10.0);
    let spread = f_param(2u);
    let sway = f_param(3u);
    let count = max(floor(f_param(4u)), 1.0);
    let glitch = clamp(f_param(5u), 0.0, 1.0);
    let rate = max(f_param(6u), 0.0);
    let kick = f_param(7u) * state.onset_low;
    let gain = f_param(8u);
    let seed = region_seed();
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);
    let a = state.resolution.x / max(state.resolution.y, 1.0);

    let g3 = glitch_uv(uv, glitch, step_i, kick);
    var guv = g3.xy;
    if (g3.z > 0.5) {
        let cells = vec2<f32>(a * 80.0, 80.0);
        guv = (floor(guv * cells) + vec2<f32>(0.5)) / cells;
    }
    let b = region_bbox();
    let bs = max(b.zw - b.xy, vec2<f32>(1e-4));
    var ruv = (guv - b.xy) / bs;
    let tx = ruv.x * count;
    let ti = floor(tx);
    let tseed = fract(seed * 7.13 + ti * 0.618);
    let r = bs.x * state.resolution.x / max(bs.y * state.resolution.y * count, 1.0);
    var p = vec2<f32>((fract(tx) - 0.5) * r, 1.0 - ruv.y);
    let cyc = fract(i_param(0u) + tseed);
    let grow = smoothstep(0.0, 0.55, cyc) * (depth + 1.0);
    let dissolve = smoothstep(0.82, 1.0, cyc);
    p.x = p.x + 0.025 * sin(p.y * 9.0 + state.time * 0.7 + tseed * 6.0);

    let L = 0.28;
    let wt = state.time * 0.8;
    var q = p;
    var s = 1.0;
    var d = seg(q, L * clamp(grow, 0.0, 1.0));
    var lvl = 0.0;
    let n = i32(depth);
    for (var i = 1; i <= 10; i = i + 1) {
        let fi = f32(i);
        if (i > n || fi > grow) { break; }
        q.y = q.y - L;
        q.x = abs(q.x);
        let h = hash22(vec2<f32>(fi, floor(tseed * 1000.0)));
        let ang = spread * (0.8 + 0.4 * h.x) + sway * 0.15 * sin(wt + fi * 1.3 + h.y * 6.0);
        q = rot(-ang) * q;
        q = q / 0.74;
        s = s * 0.74;
        let part = clamp(grow - fi, 0.0, 1.0);
        let di = seg(q, L * part) * s;
        if (di < d) { d = di; lvl = fi; }
    }

    let px = 1.0 / max(bs.y * state.resolution.y, 1.0);
    let k = lvl / depth;
    let thick = px * mix(3.5, 0.9, k);
    let line = 1.0 - smoothstep(thick, thick + px * 1.5, d);
    let glow = max(exp(-d / (px * 7.0)) - 0.08, 0.0) * 0.35;

    let cell = floor(uv * vec2<f32>(a * 140.0, 140.0));
    let hc = hash22(cell + vec2<f32>(floor(tseed * 97.0), 3.0));
    let near = 1.0 - smoothstep(px * 4.0, px * 18.0, d);
    let blossom = step(depth - 1.5, lvl) * near * step(hc.x, 0.4);
    let keep = step(dissolve, hc.y);

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let c = mix(green, pink, smoothstep(0.45, 0.9, k));
    let off = select(0.0, 1.0, g3.z > 0.5);
    var col = mix(c, pink, off * 0.6) * (line * 1.8 + glow) + pink * blossom * 1.5;
    col = col * keep * (1.0 + kick * 0.6);

    let amount = f_param(11u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        let mode = u32(f_param(10u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(soft_clip(col), mask) * gain;
}