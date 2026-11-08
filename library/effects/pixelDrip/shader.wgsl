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
// The wall's lines (Canny edges and XDoG line art, each at a 0.002 blur) are static, so
// they are baked once (shader-memory P1, `fn prepare`) and each drip sample is one
// bilinear read of the bake instead of two 4-tap blurred map reads. Blurred first and
// maxed after the read, as before.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    return vec4<f32>(conditioning(MAP_EDGES_CANNY, uv, 0.002).r, conditioning(MAP_LINEART_XDOG, uv, 0.002).r, 0.0, 0.0);
}
fn wall_lines(uv: vec2<f32>) -> f32 {
    let l = sample_prepared(uv, 0.0);
    return max(l.x * 2.0, l.y);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let len = f_param(0u);
    let colw = max(f_param(2u), 1.0);
    let thr = f_param(3u);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);

    let column = floor(uv.x * state.resolution.x / colw);
    let hc = hash22(vec2<f32>(column, 5.0));
    let xq = (column + 0.5) * colw / state.resolution.x;
    let ph = i_param(1u) * (0.5 + hc.x) + hc.y * 6.283;
    var drip = len * (0.25 + 0.9 * hc.x) * (0.55 + 0.45 * sin(ph));
    // on the beat a few columns slip: their drip jumps long
    let hg = hash22(vec2<f32>(column, step_i + 9.0));
    let slip = step(hg.x, glitch * (0.1 + 0.4 * kick));
    drip = drip * (1.0 + slip * 2.5);
    let flow = fract(i_param(1u) * (0.8 + hc.y));

    var sum = 0.0;
    var headv = 0.0;
    for (var k = 0; k < 6; k = k + 1) {
        let fk = (f32(k) + flow) / 6.0;
        let v = wall_lines(vec2<f32>(xq, uv.y - fk * drip));
        let w = 1.0 - fk;
        sum = max(sum, smoothstep(thr, thr + 0.2, v) * w * w);
        if (k == 0) { headv = smoothstep(thr, thr + 0.2, v); }
    }

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let base = select(green, pink, hc.y > 0.55);
    let tone = mix(base, pink, slip);
    var col = tone * sum * 1.6 + mix(tone, vec3<f32>(1.0), 0.4) * headv * (0.6 + kick);
    let amount = f_param(10u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.004);
        let mode = u32(f_param(9u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(soft_clip(col), mask) * gain;
}