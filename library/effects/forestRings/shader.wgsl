#import hash
#import light
#import maps
#import noise
#import space
#import time

fn dither_c(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
// Row tears + jumped macroblocks, re-chopped every step. z = 1 inside a torn piece.
fn glitch_uv(uv: vec2<f32>, amt: f32, step_i: f32, kick: f32) -> vec3<f32> {
    var o = uv;
    var hit = 0.0;
    let row = floor(uv.y * 34.0);
    let h = hash22(vec2<f32>(row, step_i));
    if (h.x < amt * (0.07 + 0.22 * kick)) {
        o.x = o.x + (h.y - 0.5) * 0.18 * amt;
        hit = 1.0;
    }
    let bc = floor(uv * vec2<f32>(12.0, 8.0));
    let hb = hash22(bc + vec2<f32>(step_i * 3.0 + 11.0, step_i));
    if (hb.x < amt * 0.05 * (0.5 + kick)) {
        let jump = hash22(bc + vec2<f32>(5.0, step_i + 7.0)) - vec2<f32>(0.5);
        o = o + jump * vec2<f32>(0.2, 0.12) * amt;
        hit = 1.0;
    }
    return vec3<f32>(o, hit);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let count = f_param(0u);
    let wobble = f_param(2u);
    let heart = clamp(f_param(3u), 0.0, 1.0);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let seed = region_seed();
    let drift = i_param(1u) % 4096.0;
    let step_i = beat_step(rate, seed);

    // rows tear sideways; a torn row also slips its rings by a few years
    let g3 = glitch_uv(uv, glitch, step_i, kick);
    let torn = g3.z > 0.5;
    let inset = region_inset(g3.xy);                   // 0 at the region's edge -> 1 deepest
    let p = aspect_uv(g3.xy);
    let wob = (vnoise(p * 6.0 + seed * 9.0) - 0.5) * 0.07 + (vnoise(p * 21.0 + 3.7) - 0.5) * 0.014;
    var coord = (inset + wob * wobble) * count - drift;
    let slip = (hash22(vec2<f32>(floor(uv.y * 34.0), step_i + 51.0)).x - 0.5) * 6.0;
    coord += select(0.0, slip, torn);
    let fw = max(fwidth(coord), 1e-4);                 // before the early-out
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    let fr = fract(coord);
    let d = 0.5 - abs(fr - 0.5);
    let line = 1.0 - smoothstep(0.0, 1.0, d / (fw * 1.4));
    let late = max(exp(-(1.0 - fr) * 7.0) - 0.05, 0.0) * 0.12;   // latewood: a soft band behind each ring
    let k = floor(coord);
    let hk = hash22(vec2<f32>(k, floor(seed * 311.0) + 7.0));
    let pinkRing = step(1.0 - heart * 0.45, hk.x);
    let thin = 0.55 + 0.45 * hk.y;

    // once a bar a growth front runs from the heart to the bark
    let fph = fract(state.bar_phase - (1.0 - inset) * 0.85);
    let front = exp(-fph * 5.0);
    // a kick ring rides the same path, quicker
    let kring = exp(-abs((1.0 - inset) - state.beat_phase) * 18.0) * kick;

    let body = (line * thin + late) * (0.07 + 1.1 * front);
    let iG = body * (1.0 - pinkRing);
    let iP = body * pinkRing * 1.2 + line * kring * 1.4;
    var cg = c_param(0u).rgb * c_param(0u).rgb;
    var cp = c_param(1u).rgb * c_param(1u).rgb;
    if (torn) { let t = cg; cg = cp; cp = t; }
    var col = cg * iG * 1.7 + cp * iP * 1.5;
    if (torn) { col *= 0.7 + 0.3 * sin(uv.y * state.resolution.y * 3.14159); }

    col = surface_trio(col, uv, 8u);
    return out(dither_c(soft_clip(col), uv), mask) * gain;
}
