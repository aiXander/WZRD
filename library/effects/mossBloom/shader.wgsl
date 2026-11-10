const BAYER = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let field = u32(f_param(1u) + 0.5);
    let pix = max(f_param(2u), 1.0);
    let density = f_param(3u);
    let fw = max(f_param(4u), 0.005);
    let glitch = clamp(f_param(5u), 0.0, 1.0);
    let rate = max(f_param(6u), 0.0);
    let kick = f_param(7u) * state.onset_low;
    let gain = f_param(8u);
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0);

    // torn rows slide sideways
    var guv = uv;
    let row = floor(uv.y * 32.0);
    let hr = hash22(vec2<f32>(row, step_i));
    let torn = step(hr.x, glitch * (0.15 + 0.5 * kick));
    guv.x = guv.x + torn * (hr.y - 0.5) * 0.08;

    let cellc = floor(guv * state.resolution.xy / pix);
    let cuv = (cellc + vec2<f32>(0.5)) * pix / state.resolution.xy;
    let rr = conditioning_field(field, cuv, 0.0);
    var t = 2.0;
    if (rr >= 0.5 / 255.0) { t = (1.0 - rr) * 255.0 / 254.0; }

    let cyc = fract(i_param(0u));
    let grown = smoothstep(0.0, 0.6, cyc) * 1.02;
    let cleared = smoothstep(0.72, 1.0, cyc) * 1.02;
    let lit = step(t, grown) * step(cleared, t);
    let front = exp(-abs(grown - t) / fw) * step(t, grown + fw) * (1.0 - step(0.999, grown));
    let back = exp(-abs(t - cleared) / fw) * step(cleared, t) * step(0.001, cleared) * step(t, 1.0);

    let drift = vec2<f32>(state.time * 0.15, 0.0);
    let n = 0.7 * vnoise(cellc * 0.11 + drift) + 0.3 * vnoise(cellc * 0.37 - drift);
    let bi = (u32(cellc.x) % 4u) + 4u * (u32(cellc.y) % 4u);
    let thr = (BAYER[bi] + 0.5) / 16.0;
    let bit = step(thr, n * density * 1.7);
    let age = clamp((grown - t) * 3.0, 0.0, 1.0);

    let green = c_param(0u).rgb * c_param(0u).rgb;
    let pink = c_param(1u).rgb * c_param(1u).rgb;
    let moss = mix(green, pink, torn);
    var col = moss * bit * lit * mix(1.3, 0.7, age)
            + pink * (front + back) * (0.35 + 0.9 * bit) * (1.6 + kick);

    let amount = f_param(11u);
    if (amount > 0.0) {
        let m = conditioning_field(u32(f_param(9u) + 0.5), uv, 0.004);
        if (u32(f_param(10u) + 0.5) == 0u) { col *= mix(1.0, m, amount); }
        else { col *= smoothstep(amount - 0.1, amount, m); }
    }
    return out(soft_clip(col), mask) * gain;
}