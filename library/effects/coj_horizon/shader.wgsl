// coj_horizon: Horizon: one taut white line crosses the whole room and slowly sinks and rises; it drapes over nose and brow, and every eye and mouth it touches wakes, watches it go, and falls asleep again.
// Floats: 0 speed, 1 lift, 2 linger, 3 width, 4 kick, 5 gain, 6 map, 7 map_mode, 8 map_amount. Colours: 0 line, 1 eyes, 2 mouths.
#import maps
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
// Head a pixel is on: 0 one eye + crossbar, 1 bull, 2 long ears.
fn head_of(x: f32) -> u32 { return select(select(2u, 1u, x < 924.0), 0u, x < 470.0); }
// Eye i of a head: centre, radius (0 = none). Pixels of the 1376x768 canvas.
fn eye_of(h: u32, i: u32) -> vec3<f32> {
    if (h == 0u) { return select(vec3<f32>(0.0), vec3<f32>(300.0, 281.0, 23.0), i == 0u); }
    if (h == 1u) { return select(vec3<f32>(716.0, 319.0, 19.0), vec3<f32>(637.0, 319.0, 19.0), i == 0u); }
    return select(vec3<f32>(1073.0, 263.0, 16.0), vec3<f32>(1024.0, 266.0, 15.0), i == 0u);
}
// Mouth: centre, half width, half height.
fn mouth_of(h: u32) -> vec4<f32> {
    if (h == 0u) { return vec4<f32>(296.0, 424.0, 40.0, 18.0); }
    if (h == 1u) { return vec4<f32>(697.0, 468.0, 27.0, 14.0); }
    return vec4<f32>(1057.0, 390.0, 35.0, 46.0);
}
// Slot 63 follows the kick (at most about 170 a minute): (seconds since the last one, count, last onset, 0).
fn kick_step() -> vec4<f32> {
    let s = slot(63u);
    if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 1.0, 0.0); }
    let hit = state.onset_low > 0.2 && state.onset_low > s.z + 0.05 && s.x > 0.34;
    return vec4<f32>(select(s.x + state.dt, 0.0, hit), s.y + select(0.0, 1.0, hit), state.onset_low, 0.0);
}

// One taut line across the whole room. Slot 0: (height px, direction). 1-8: how awake each eye / mouth is. 63: the kick.
fn feature(i: u32) -> vec4<f32> {
    if (i < 5u) {
        let e = eye_of(select(select(2u, 1u, i < 3u), 0u, i == 0u), select(select(i - 3u, i - 1u, i < 3u), 0u, i == 0u));
        return vec4<f32>(e.xy, e.z, e.z);
    }
    return mouth_of(i - 5u);
}
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 0u) {
        let u = 0.5 - 0.5 * cos(i_param(0u) * TAU);              // down and up, resting at both ends
        return vec4<f32>(mix(150.0, 512.0, u), 0.0, 0.0, 0.0);
    }
    if (i > 8u) { return vec4<f32>(0.0); }
    let f = feature(i - 1u);
    let s = slot(i);
    let touched = abs(slot(0u).x - f.y) < f.w + 4.0;
    let k = slot(63u);
    var a = s.x * exp(-state.dt / max(f_param(2u), 0.05));
    if (touched) { a = min(max(s.x, 0.02) + state.dt * 7.0, 1.0); }
    if (k.x < 0.001 && k.y > 0.0) { a = max(a, 0.24 * f_param(4u)); }        // a kick only makes sleepers peek
    return vec4<f32>(a, 0.0, 0.0, 0.0);
}
// The form the line drapes over: 0 off the heads, one smooth hill per head with brow, nose and lip on it.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CANVAS;
    let h = head_of(p.x);
    var z = 0.0;
    if (h == 0u) { z = 0.55 * exp(-pow((p.x - 299.0) / 46.0, 4.0)) + 0.9 * exp(-pow((p.x - 298.0) / 15.0, 2.0)) * smoothstep(300.0, 375.0, p.y) * (1.0 - smoothstep(388.0, 412.0, p.y)); }
    if (h == 1u) { z = 0.55 * exp(-pow((p.x - 684.0) / 58.0, 4.0)) + 1.0 * exp(-pow((p.x - 681.0) / 19.0, 2.0)) * smoothstep(320.0, 410.0, p.y) * (1.0 - smoothstep(425.0, 450.0, p.y)); }
    if (h == 2u) { z = 0.55 * exp(-pow((p.x - 1057.0) / 44.0, 4.0)) + 0.6 * exp(-pow((p.x - 1056.0) / 14.0, 2.0)) * smoothstep(275.0, 305.0, p.y) * (1.0 - smoothstep(315.0, 335.0, p.y)); }
    let out_y = smoothstep(160.0, 235.0, p.y) * (1.0 - smoothstep(450.0, 505.0, p.y));
    for (var i = 0u; i < 5u; i++) {
        let f = feature(i);
        let d = length(p - f.xy) / f.z;
        z = max(z, 0.55 + 0.55 * sqrt(max(1.0 - d * d * 0.7, 0.0))) * step(d, 1.19) + z * step(1.19, d);
    }
    return vec4<f32>(z * out_y, 0.0, 0.0, 1.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let k = slot(63u);
    let y0 = slot(0u).x;
    var col = vec3<f32>(0.0);
    let ink = c_param(0u).rgb * c_param(0u).rgb;
    if (abs(p.y - y0) < 110.0) {
        let a = sample_prepared(vec2<f32>(p.x, y0) / CANVAS, 0.004).r;
        let b = sample_prepared(vec2<f32>(p.x + 2.0, y0) / CANVAS, 0.004).r;
        let L = f_param(1u) * 34.0;
        // A kick plucks the line: a standing wave that dies out.
        let amp = 15.0 * f_param(4u) * exp(-k.x * 5.0) * (1.0 - exp(-k.x * 60.0));
        let w = TAU * 3.5 / CANVAS.x;
        let y = y0 - a * L + amp * sin(p.x * w) * sin(k.x * 44.0);
        let slope = -(b - a) * L * 0.5 + amp * w * cos(p.x * w) * sin(k.x * 44.0);
        let d = abs(p.y - y) / sqrt(1.0 + slope * slope);
        col = ink * (1.0 - smoothstep(f_param(3u) - 0.7, f_param(3u) + 0.7, d)) * 1.3;
    }
    // What the line touched stays awake a while: a white eye looking at the line, a mouth as one clean shape.
    let h = head_of(p.x);
    let eye_c = c_param(1u).rgb * c_param(1u).rgb;
    let mouth_c = c_param(2u).rgb * c_param(2u).rgb;
    for (var i = 0u; i < 8u; i++) {
        let f = feature(i);
        if (abs(p.x - f.x) > f.z + 3.0 || abs(p.y - f.y) > f.w + 3.0) { continue; }
        let open = smoothstep(0.0, 0.55, slot(i + 1u).x);
        if (open < 0.03) { continue; }
        let r = vec2<f32>(f.z, max(f.w * open, 1.0));
        let q = (p - f.xy) / r;
        let l = length(q);
        let d = l * (l - 1.0) / max(length(q / r), 1e-4);
        var on = 1.0 - smoothstep(-0.7, 0.7, d);
        if (i < 5u) {
            let look = clamp((y0 - f.y) / 90.0, -1.0, 1.0) * f.w * 0.46;
            on *= smoothstep(f.z * 0.40 - 0.7, f.z * 0.40 + 0.7, length(p - f.xy - vec2<f32>(0.0, look)));
            col = mix(col, eye_c * 1.2, on);
            if (d < 0.0) { col = eye_c * 1.2 * on; }
        } else { col = mix(col, mouth_c * 1.2, on); }
    }
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(5u), uv, 6u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
