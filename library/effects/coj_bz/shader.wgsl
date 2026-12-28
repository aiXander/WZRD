// coj_bz: The red-blue reaction: heads full of rust-red liquid in which electric-blue rings are born at the eyes and mouths, spread, collide and wipe each other out (a live Barkley excitable medium).
// Floats: 0 speed, 1 chaos, 2 kick, 3 gain, 4 map, 5 map_mode, 6 map_amount. Colours: 0 liquid, 1 rings.
#import maps
#import hash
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

fn tick(i: u32) -> vec4<f32> { if (i == 63u) { return kick_step(); } return vec4<f32>(0.0); }
// Barkley's excitable medium. Memory: x = excited (blue), y = tired (dark rust), z = on a head.
fn update(uv: vec2<f32>) -> vec4<f32> {
    let me = vec2<i32>(floor((uv - layer.layer_box.xy) / feedback_texel()));
    let on = step(0.0, region_sdf(uv));
    if (feedback_age() == 0u || on < 0.5) { return vec4<f32>(0.0, 0.0, on, 0.0); }
    let c = load_feedback(me).xyz;
    var lap = 0.0;                                    // sealed edges: a neighbour off the head counts as me
    let e = load_feedback(me + vec2<i32>(1, 0)).xyz;
    let w = load_feedback(me - vec2<i32>(1, 0)).xyz;
    let s = load_feedback(me + vec2<i32>(0, 1)).xyz;
    let n = load_feedback(me - vec2<i32>(0, 1)).xyz;
    lap += (e.x - c.x) * e.z + (w.x - c.x) * w.z + (s.x - c.x) * s.z + (n.x - c.x) * n.z;
    let dt = 0.055 * min(f_param(0u), 2.0) * min(state.dt * 60.0, 1.0);
    let chaos = f_param(1u);
    let th = (c.y + mix(0.045, 0.012, chaos)) / 0.75;
    let g = dt / mix(0.028, 0.018, chaos);
    var u = 0.0;
    if (c.x < th) { u = c.x / (1.0 - g * (1.0 - c.x) * (c.x - th)); }
    else { let q = g * c.x * (c.x - th); u = (q + c.x) / (1.0 + q); }
    u += dt * 2.1 * lap;
    var v = c.y + dt * (c.x - c.y);

    // Eyes and mouths are the hearts: each beats at its own pace.
    let p = uv * CANVAS;
    let h = head_of(p.x);
    let t = i_param(0u);
    for (var i = 0u; i < 3u; i++) {
        var q = eye_of(h, i % 2u);
        if (i == 2u) { let m = mouth_of(h); q = vec3<f32>(m.xy, 10.0); }
        if (q.z <= 0.0) { continue; }
        let period = 0.62 + 0.23 * f32(i) + 0.13 * f32(h);
        if (fract(t / period + f32(h) * 0.3) < 0.05 && length(p - q.xy) < 7.0) { u = 1.0; }
    }
    // A kick drops one new ring on every head.
    let k = slot(63u);
    if (k.x < 0.06 && f_param(2u) > 0.0) {
        let o = hash22(vec2<f32>(k.y, f32(h) + 3.0));
        let at = select(select(vec2<f32>(1040.0 + o.x * 40.0, 290.0 + o.y * 130.0), vec2<f32>(655.0 + o.x * 70.0, 260.0 + o.y * 210.0), h == 1u), vec2<f32>(275.0 + o.x * 50.0, 310.0 + o.y * 130.0), h == 0u);
        if (length(p - at) < 5.0 + 9.0 * f_param(2u)) { u = 1.0; v = 0.0; }
    }
    // Chaos: now and then half of a patch is wiped, and the torn fronts curl into spirals.
    let epoch = floor(t * (0.6 + chaos * 2.0));
    if (chaos > 0.02 && fract(t * (0.6 + chaos * 2.0)) < 0.04) {
        let o = hash22(vec2<f32>(epoch % 977.0, f32(h) + 11.0));
        let at = select(select(vec2<f32>(1056.0, 300.0), vec2<f32>(684.0, 350.0), h == 1u), vec2<f32>(300.0, 350.0), h == 0u) + (o - 0.5) * vec2<f32>(70.0, 200.0);
        if (length(p - at) < 14.0 + 34.0 * chaos) { u = 0.0; v = max(v, 0.25); }
    }
    return vec4<f32>(clamp(u, 0.0, 1.0), clamp(v, 0.0, 1.0), on, 0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let m = sample_feedback(uv);
    let p = uv * CANVAS;
    let h = head_of(p.x);
    let liquid = c_param(0u).rgb * c_param(0u).rgb;
    let ring = c_param(1u).rgb * c_param(1u).rgb;
    let front = smoothstep(0.35, 0.65, m.x);
    let rim = front * (1.0 - smoothstep(0.02, 0.22, m.y));            // the young edge is the hottest
    let wake = smoothstep(0.02, 0.35, m.y);
    var col = liquid * (0.34 - 0.31 * wake) * (1.0 - front) + ring * front * (1.0 - 0.75 * smoothstep(0.1, 0.5, m.y)) * 1.1 + vec3<f32>(0.75, 0.95, 1.0) * rim * 0.9;
    // Glass eyes on top: white, a black pupil that widens as a wave leaves it.
    for (var i = 0u; i < 2u; i++) {
        let e = eye_of(h, i);
        if (e.z <= 0.0) { continue; }
        let r = length(p - e.xy) / e.z;
        let aa = 1.3 / e.z;
        let beat = sample_feedback(e.xy / CANVAS).y;
        let pr = 0.30 + 0.35 * beat;
        let eye = vec3<f32>(1.15, 1.1, 1.0) * smoothstep(pr - aa, pr + aa, r);
        col = mix(col, eye, 1.0 - smoothstep(0.92 - aa, 0.92 + aa, r));
        col *= 1.0 - smoothstep(0.92, 1.0, r) * (1.0 - smoothstep(1.08, 1.16, r));
    }
    let mo = mouth_of(h);
    let rm = length((p - mo.xy) / mo.zw);
    let am = 1.5 / min(mo.z, mo.w);
    let hole = 1.0 - smoothstep(0.80 - am, 0.80 + am, rm);
    col = mix(col, ring * front * 1.2 + vec3<f32>(0.75, 0.95, 1.0) * rim, hole);
    let lip = smoothstep(0.80 - am, 0.80 + am, rm) * (1.0 - smoothstep(0.98 - am, 0.98 + am, rm));
    col = mix(col, vec3<f32>(1.15, 1.1, 1.0), lip);
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(3u), uv, 4u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
