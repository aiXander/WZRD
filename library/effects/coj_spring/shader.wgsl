// coj_spring: Spring reverb: one long coiled spring drawn in light along the ceiling crescent; a tap sends a compression wave down it that bounces between the ends and dies out.
// Floats: 0 coils, 1 wire, 2 size, 3 tension, 4 damp, 5 kick, 6 gain, 7 map, 8 map_mode, 9 map_amount. Colours: 0 wire, 1 pulse.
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

// Slots 0-7: pulses on the spring (place 0..1 folded, direction + mirrored travel, strength, tension side).
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i > 7u) { return vec4<f32>(0.0); }
    var s = slot(i);
    let k = slot(63u);
    // A kick taps one end, turn and turn about; in silence somebody taps it every few seconds.
    let n = u32(k.y);
    let c = slot(7u);
    if (i == 7u) {                                   // the lazy hand: (clock, count)
        let due = c.x > 3.2;
        return vec4<f32>(select(c.x + state.dt, 0.0, due), c.y + select(0.0, 1.0, due), 0.0, 0.0);
    }
    let tapped = k.x < 0.001 && k.y > 0.0 && f_param(5u) > 0.0 && n % 5u == i;
    let lazy = i == 5u + u32(c.y) % 2u && c.x < 0.001;
    if (tapped || lazy || (slots_age() == 0u && i == 5u)) {
        let side = select(n % 2u == 1u, u32(c.y) % 2u == 1u, i >= 5u);
        return vec4<f32>(select(0.0, 1.0, side), select(1.0, -1.0, side), select(0.55 + 0.6 * f_param(5u), 0.8, i >= 5u), 0.0);
    }
    var x = s.x + s.y * f_param(3u) * 0.55 * state.dt;
    var d = s.y;
    var a = s.z * exp(-state.dt * f_param(4u));
    if (x > 1.0) { x = 2.0 - x; d = -1.0; a *= 0.82; }
    if (x < 0.0) { x = -x; d = 1.0; a *= 0.82; }
    return vec4<f32>(x, d, a, 0.0);
}
// The coil's angle (turns) at x px: tight where a pulse sits.
fn wind(x: f32) -> vec2<f32> {
    let u = x / 1376.0;
    var push = 0.0;
    var press = 0.0;
    for (var i = 0u; i < 7u; i++) {
        let s = slot(i);
        if (s.z < 0.02) { continue; }
        let z = (u - s.x) / 0.045;
        push += s.z * tanh(z) ;
        press += s.z / (cosh(clamp(z, -8.0, 8.0)) * cosh(clamp(z, -8.0, 8.0)));
    }
    return vec2<f32>(u * f_param(0u) + push * f_param(0u) * 0.045 * 1.7, press);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    // The ceiling is a shallow crescent: the spring hangs along its middle and fills it.
    let c = (p.x - 690.0) / 690.0;
    let low = 72.0 - 36.0 * c * c;
    let mid = low * 0.5 + 1.0;
    let w0 = wind(p.x);
    let press = w0.y;
    let R = (low * 0.5 - 6.0) * f_param(2u) * (1.0 + 0.10 * min(press, 1.5));
    let y = clamp((p.y - mid) / R, -1.0, 1.0);
    let lean = 13.0 * f_param(2u);                          // the coil seen a little from the side
    var front = 0.0;
    var back = 0.0;
    let edge = max(abs(p.y - mid) - R, 0.0);
    for (var j = 0u; j < 2u; j++) {
        let sgn = select(1.0, -1.0, j == 1u);
        let sn = sgn * sqrt(max(1.0 - y * y, 0.0));
        let x = p.x - lean * sn;
        let turns = wind(x).x;
        let rate = max((wind(x + 1.5).x - turns) / 1.5, 1e-4);        // turns per px
        let th = atan2(sn, y) / TAU;
        let m = fract(turns - th + 0.5) - 0.5;
        // distance across the wire, from the gradient of the phase
        let dy = (1.0 / (TAU * R * max(abs(sn), 0.10)) + rate * lean * abs(y) / (R * max(abs(sn), 0.10)) * sign(sgn)) ;
        let d = length(vec2<f32>(abs(m) / length(vec2<f32>(rate, dy)), edge));
        let w = f_param(1u) * (1.0 + 0.35 * min(press, 1.5));
        let l = 1.0 - smoothstep(w - 0.7, w + 0.7, d);
        if (j == 0u) { front = l; } else { back = l; }
    }
    let steel = c_param(0u).rgb * c_param(0u).rgb;
    let hot = c_param(1u).rgb * c_param(1u).rgb;
    let heat = clamp(press * 1.5, 0.0, 1.0);
    var col = mix(steel, hot, heat) * (front * (0.75 + 0.35 * heat) + back * (1.0 - front) * (0.16 + 0.25 * heat));
    col += vec3<f32>(1.0) * front * max(heat - 0.8, 0.0) * 0.6;
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(6u), uv, 7u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
