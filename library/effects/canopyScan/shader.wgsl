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
fn vnoise1(x: f32, s: f32) -> f32 {
    let i = floor(x); let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(hash22(vec2<f32>(i, s)).x, hash22(vec2<f32>(i + 1.0, s)).x, u);
}
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
// Height of one pine treeline at x: rolling hills plus triangular pine teeth of random height.
fn treeline(x: f32, base: f32, amp: f32, teeth: f32, s: f32) -> f32 {
    let tx = x * teeth;
    let tooth = floor(tx);
    let th = hash22(vec2<f32>(tooth, s)).x;
    let tri = 1.0 - 2.0 * abs(fract(tx) - 0.5);
    return base + amp * (0.6 * vnoise1(x * 1.7, s + 5.0) + tri * (0.35 + 0.65 * th));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let height = f_param(1u);
    let sun = f_param(2u);
    let fill = f_param(3u);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);
    let scroll = i_param(0u) % 4096.0;

    var guv = uv;
    let row = floor(uv.y * 36.0);
    let hr = hash22(vec2<f32>(row, step_i));
    let torn = step(hr.x, glitch * (0.15 + 0.5 * kick));
    guv.x = guv.x + torn * (hr.y - 0.5) * 0.1;

    let b = region_bbox();
    let bs = max(b.zw - b.xy, vec2<f32>(1e-4));
    let ruv = (guv - b.xy) / bs;
    let r = bs.x * state.resolution.x / max(bs.y * state.resolution.y, 1.0);
    let x = ruv.x * r;
    let y = 1.0 - ruv.y;
    let px = 1.0 / max(bs.y * state.resolution.y, 1.0);
    let seed = floor(region_seed() * 100.0);

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let scan = step(0.5, fract(uv.y * state.resolution.y / 3.0));

    var col = vec3<f32>(0.0);
    var covered = false;
    for (var k = 0; k < 3; k = k + 1) {
        let fk = f32(k);
        let base = (0.1 + 0.16 * fk) * height;
        let amp = (0.2 - 0.06 * fk) * height;
        let teeth = 5.0 + 7.0 * fk;
        let sp = 0.06 / (1.0 + 2.0 * fk);
        let h = treeline(x + scroll * sp, base, amp, teeth, seed + fk * 17.0);
        let tint = mix(green, pink, fk * 0.5);
        if (!covered) {
            let rim = 1.0 - smoothstep(px * 1.0, px * 3.0, abs(y - h));
            if (y < h) {
                covered = true;
                col = tint * (rim * 1.8 + scan * fill * (0.4 + 0.6 * smoothstep(h - 0.15, h, y)));
            } else {
                col = col + tint * rim * 1.8;
            }
        }
    }
    if (!covered) {
        let c = vec2<f32>(0.5 * r, 0.55);
        let dsun = length(vec2<f32>(x, y) - c);
        let r0 = 0.2;
        let slit = step(mix(0.65, 0.05, clamp((c.y + r0 - y) / (2.0 * r0), 0.0, 1.0)), fract(y * 16.0 - scroll * 0.05));
        let disc = (1.0 - smoothstep(r0 - px * 2.0, r0, dsun)) * slit;
        let halo = max(exp(-(dsun - r0) * 18.0) - 0.15, 0.0) * step(r0, dsun) * 0.25;
        col = col + pink * sun * (disc * (0.8 + 0.6 * smoothstep(c.y - r0, c.y + r0, y)) + halo) * (1.0 + kick * 0.5);
    }
    col = mix(col, col.gbr, torn * 0.7);

    let amount = f_param(10u);
    if (amount > 0.0) {
        let field = conditioning_field(u32(f_param(8u) + 0.5), uv, 0.004);
        let mode = u32(f_param(9u) + 0.5);
        if (mode == 0u) { col *= mix(1.0, field, amount); }
        else { col *= smoothstep(amount - 0.1, amount, field); }
    }
    return out(soft_clip(col), mask) * gain;
}