// coj_sixdots: Dots: everything black except one flat dot on each eye and each mouth; they shrink to pinpoints, hop to another head, land like jelly, and the brain keeps seeing faces.
// Floats: 0 speed, 1 size, 2 bounce, 3 kick, 4 gain, 5 map, 6 map_mode, 7 map_amount. Colours: 0 eyes_a, 1 eyes_b, 2 mouths.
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

// Eight flat dots on the real eyes and mouths. Slots 0-7: x, y, half width, half height. 8-15: squash speed.
const DOTS: u32 = 8u;
fn home(i: u32) -> vec4<f32> {
    if (i < 5u) {
        let e = eye_of(select(select(2u, 1u, i < 3u), 0u, i == 0u), select(select(i - 3u, i - 1u, i < 3u), 0u, i == 0u));
        return vec4<f32>(e.xy, e.z, e.z);
    }
    let m = mouth_of(i - 5u);
    return vec4<f32>(m.xy, m.z * 0.92, m.w * 0.95);
}
// Which place dot i takes in round n: heads trade eyes, then mouths, then everything comes home.
fn place(i: u32, n: f32) -> u32 {
    let r = u32(n) % 6u;
    if (r == 0u || r == 3u) { return i; }
    if (i >= 5u) { return select(i, 5u + (i - 5u + r) % 3u, r > 3u); }
    return select((i + r) % 5u, i, r > 3u);
}
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i >= DOTS) { return vec4<f32>(0.0); }
    let ph = i_param(0u);
    let n = floor(ph);
    let x = clamp((fract(ph) - 0.10 - f32(i) * 0.035) / 0.34, 0.0, 1.0);
    let e = x * x * (3.0 - 2.0 * x);
    let a = home(place(i, n));
    let b = home(place(i, n + 1.0));
    let moved = place(i, n) != place(i, n + 1.0);
    var q = mix(a, b, e);
    // A hop: shrink to a pinpoint in the air, land and wobble like jelly.
    let hop = select(0.0, sin(x * 3.14159), moved);
    let after = max(fract(ph) - 0.44 - f32(i) * 0.035, 0.0);
    let jelly = select(0.0, exp(-after * 16.0) * cos(after * 70.0), moved && x >= 1.0) * 0.28 * f_param(2u);
    let k = slot(63u);
    let pop = (k.x / 0.06) * exp(1.0 - k.x / 0.06) * f_param(3u) * 0.35;
    // Now and then a slow blink; eyes only.
    let blink = select(1.0, 0.08, i < 5u && fract(state.time * 0.13 + floor(f32(place(i, n + 1.0) + 1u) * 0.5) * 0.31) < 0.035);
    let s = f_param(1u) * (1.0 - 0.72 * hop) * (1.0 + pop);
    return vec4<f32>(q.x, q.y - hop * 46.0 * f_param(2u), q.z * s * (1.0 + jelly), q.w * s * (1.0 - jelly) * blink);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    var col = vec3<f32>(0.0);
    for (var i = 0u; i < DOTS; i++) {
        let s = slot(i);
        let r = max(s.zw, vec2<f32>(1.2));
        let q = (p - s.xy) / r;
        let l = length(q);
        // distance to the ellipse, in pixels
        let d = l * (l - 1.0) / max(length(q / r), 1e-4);
        let on = 1.0 - smoothstep(-0.7, 0.7, d);
        let c = select(select(c_param(1u).rgb, c_param(0u).rgb, i % 2u == 0u), c_param(2u).rgb, i >= 5u);
        col = mix(col, c * c * 1.2, on);
    }
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(4u), uv, 5u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
