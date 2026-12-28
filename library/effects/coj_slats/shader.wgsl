// coj_slats: Slat dance (after Schlemmer): twelve thin white rods lie on posts, beam, crossbar, horns and ears, swing off into fans, stars, a blind and a hoop, and click back into the architecture, leaving chronophotograph echoes.
// Floats: 0 speed, 1 figure, 2 swing, 3 width, 4 decay, 5 kick, 6 gain, 7 map, 8 map_mode, 9 map_amount. Colours: 0 rods, 1 echoes.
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

const PI: f32 = 3.14159265;
// Rod i in figure n: centre.xy (px), angle, half length.
fn figure(n: u32, i: u32) -> vec4<f32> {
    let f = f32(i);
    if (n == 0u) {                                   // home: each rod lies on the room
        if (i < 4u) { return vec4<f32>(select(select(select(1326.0, 900.0, i == 2u), 478.0, i == 1u), 52.0, i == 0u), 500.0, PI * 0.5, 262.0); }
        if (i < 7u) { return vec4<f32>(select(select(1117.0, 688.0, i == 5u), 265.0, i == 4u), 454.0, 0.0, 156.0); }
        if (i == 7u) { return vec4<f32>(305.0, 247.0, 0.016, 122.0); }
        if (i == 8u) { return vec4<f32>(569.0, 206.0, 0.76, 74.0); }
        if (i == 9u) { return vec4<f32>(776.0, 228.0, -0.46, 76.0); }
        if (i == 10u) { return vec4<f32>(1027.0, 270.0, PI * 0.5, 104.0); }
        return vec4<f32>(1095.0, 270.0, PI * 0.5, 106.0);
    }
    if (n == 1u) { return vec4<f32>(684.0, 335.0, f * PI / 12.0, 330.0); }              // one star on the bull
    if (n == 2u) {                                   // a fan standing on every chin
        let c = select(select(vec2<f32>(1060.0, 450.0), vec2<f32>(706.0, 498.0), i < 8u), vec2<f32>(296.0, 460.0), i < 4u);
        let a = -PI * 0.5 + (f32(i % 4u) - 1.5) * 0.42;
        return vec4<f32>(c + vec2<f32>(cos(a), sin(a)) * 150.0, a, 150.0);
    }
    if (n == 3u) { return vec4<f32>(55.0 + f * 115.0, 370.0, 1.05, 330.0); }            // rain, all leaning
    if (n == 4u) { return vec4<f32>(55.0 + f * 115.0, 330.0, select(1.18, PI - 1.18, i % 2u == 1u), 150.0); }   // a zigzag
    if (n == 5u) {                                   // a star in every face
        let c = select(select(vec2<f32>(1056.0, 300.0), vec2<f32>(684.0, 345.0), i < 8u), vec2<f32>(300.0, 330.0), i < 4u);
        return vec4<f32>(c, f32(i % 4u) * PI * 0.25 + 0.39, 165.0);
    }
    if (n == 6u) { return vec4<f32>(688.0, 170.0 + f * 29.0, 0.0, 680.0 - f * 18.0); }  // a blind across all three
    let c = 684.0 + 1.0;                             // a hoop round the bull
    let a = f * PI / 6.0;
    return vec4<f32>(c + cos(a) * 250.0, 345.0 + sin(a) * 210.0, atan2(cos(a) * 210.0, -sin(a) * 250.0), 78.0);
}
fn step_figure(n: f32) -> u32 {
    let pick = u32(f_param(1u) + 0.5);
    let m = u32(n) % 28u;
    if (m % 4u == 0u) { return 0u; }                 // home every fourth time
    if (pick > 0u) { return pick; }
    return 1u + (m - 1u - m / 4u) * 3u % 7u;
}
// Slots 0-11: rod ends. 62: the echo clock. 63: the kick.
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    let phase = i_param(0u);
    if (i == 62u) {
        let c = floor(state.time * 9.0) % 4096.0;
        return vec4<f32>(c, select(0.0, 1.0, abs(c - slot(62u).x) > 0.5), 0.0, 0.0);
    }
    if (i > 11u) { return vec4<f32>(0.0); }
    let n = floor(phase);
    let f = f32(i);
    let a = figure(step_figure(n), i);
    let b = figure(step_figure(n + 1.0), i);
    // Each rod leaves a moment after the one before, swings through and clicks into place.
    var x = clamp((fract(phase) - 0.04 - f * 0.018) / 0.50, 0.0, 1.0);
    let e = x * x * x * (x * (x * 6.0 - 15.0) + 10.0);
    let click = sin(x * PI) * step(0.86, x) * 0.10;
    let turns = f_param(2u) * select(1.0, -1.0, (i + u32(n)) % 2u == 0u) * PI;
    let k = slot(63u);
    let rattle = exp(-k.x * 7.0) * f_param(5u) * sin(k.x * 48.0 + f * 2.1);
    // The shortest way round, plus the half turns of the swing (a rod looks the same after half a turn).
    var da = b.z - a.z;
    da -= PI * round(da / PI);
    let ang = a.z + (da + round(turns / PI) * PI) * (e + click * 0.3) + rattle * 0.10;
    let len = mix(a.w, b.w, e) * (1.0 + 0.10 * exp(-k.x * 9.0) * f_param(5u)) ;
    let c = mix(a.xy, b.xy, e) - vec2<f32>(0.0, sin(e * PI) * 30.0);
    let d = vec2<f32>(cos(ang), sin(ang)) * len;
    return vec4<f32>(c - d, c + d);
}
// Memory: r = the echoes (Marey's chronophotograph), g = the rods now.
fn update(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CANVAS;
    let kept = sample_feedback(uv).r * select(pow(clamp(f_param(4u), 0.0, 1.0), 4.0 * state.dt), 0.0, f_param(4u) <= 0.0);
    var d = 1e4;
    for (var i = 0u; i < 12u; i++) {
        let s = slot(i);
        let ab = s.zw - s.xy;
        d = min(d, length(p - s.xy - ab * clamp(dot(p - s.xy, ab) / max(dot(ab, ab), 1.0), 0.0, 1.0)));
    }
    let w = f_param(3u);
    let rod = 1.0 - smoothstep(w - 0.6, w + 0.6, d);
    let echo = (1.0 - smoothstep(0.6, 1.7, d)) * slot(62u).y;
    return vec4<f32>(max(kept, echo), rod + 0.12 * exp(-max(d - w, 0.0) * 0.25), 0.0, 0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let m = sample_feedback(uv);
    let a = c_param(0u).rgb * c_param(0u).rgb;
    let b = c_param(1u).rgb * c_param(1u).rgb;
    var col = a * m.g * 1.3 + b * m.r * 0.6 * (1.0 - min(m.g, 1.0));
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(6u), uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
