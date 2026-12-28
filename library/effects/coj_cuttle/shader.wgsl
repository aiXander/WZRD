// coj_cuttle: Cuttlefish mood: skin of elastic pigment dots, ochre, rust and brown over pearly turquoise; dark passing clouds roll from chin to horn tip.
// Floats: 0 speed, 1 dots, 2 band, 3 pearl, 4 kick, 5 gain, 6 map, 7 map_mode, 8 map_amount.
#import maps
#import noise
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
// How far the muscles round a dot at q pull it open, 0..1. One dark cloud at a time per head,
// from the chin to the horn tips; then a pause, then from somewhere else.
fn open_at(q: vec2<f32>, h: u32, t: f32) -> vec2<f32> {
    let fh = f32(h);
    let c = select(select(vec2<f32>(1057.0, 310.0), vec2<f32>(684.0, 335.0), h == 1u), vec2<f32>(300.0, 340.0), h == 0u);
    let d = (q - c) / vec2<f32>(190.0, 170.0);
    var cloud = 0.0;
    for (var i = 0u; i < 2u; i++) {
        let tt = t * 0.32 + fh * 0.37 + f32(i) * 0.5;
        let n = floor(tt);
        let turn = select(sin(n * 2.7 + fh) * 0.9, 0.0, u32(n) % 2u == 0u);          // mostly upward
        let dir = vec2<f32>(sin(turn), -cos(turn));
        let along = dot(d, dir) + 0.16 * sin(d.x * 5.0 + n) + 0.09 * sin(q.x * 0.06 + q.y * 0.045 + n * 2.0);
        let front = fract(tt) * 3.4 - 1.5;
        cloud = max(cloud, smoothstep(f_param(2u), f_param(2u) * 0.35, abs(along - front)));
    }
    // Nested sines instead of noise: this runs for 27 dots a pixel.
    let mottle = 0.5 + 0.25 * sin(q.x * 0.071 + 1.7 * sin(q.y * 0.043 + t * 0.21 + fh)) + 0.25 * sin(q.y * 0.083 - t * 0.17 + 1.9 * sin(q.x * 0.052 + fh * 2.0));
    return vec2<f32>(cloud, 0.17 + 0.36 * smoothstep(0.35, 0.8, mottle));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CANVAS;
    let h = head_of(p.x);
    let fh = f32(h);
    let t = i_param(0u);
    let k = slot(63u);
    // A hit: every muscle lets go at once, the skin goes pale, and the dots creep open again.
    let snap = exp(-k.x * 4.5) * f_param(4u);
    let size = f_param(1u);

    // The pearl underneath: turquoise, with a slow pink breath.
    let sheen = vnoise(p * 0.02 + vec2<f32>(t * 0.1, 0.0));
    var col = mix(vec3<f32>(0.01, 0.30, 0.30), vec3<f32>(0.16, 0.22, 0.34), smoothstep(0.55, 0.9, sheen)) * f_param(3u);
    col = mix(col, vec3<f32>(0.62, 1.05, 0.98), snap * 0.85);
    // Three depths of pigment: ochre under, rust, then near-black brown that only opens in a cloud.
    for (var l = 0u; l < 3u; l++) {
        let s = size * select(select(0.8, 1.05, l == 1u), 1.45, l == 0u);
        let g = (p + vec2<f32>(f32(l) * 37.0, f32(l) * 71.0)) / vec2<f32>(s, s * 0.866);
        var best = 9.0;
        for (var j = -1; j <= 1; j++) {
            let row = floor(g.y) + f32(j);
            let sh = 0.5 * (row - 2.0 * floor(row * 0.5));
            for (var i = -1; i <= 1; i++) {
                let cell = vec2<f32>(floor(g.x - sh) + f32(i), row);
                let r = hash22(cell + vec2<f32>(500.0 * f32(l), 0.0));
                let at = vec2<f32>(cell.x + sh + 0.5 + (r.x - 0.5) * 0.45, row + 0.5 + (r.y - 0.5) * 0.45);
                let q = at * vec2<f32>(s, s * 0.866) - vec2<f32>(f32(l) * 37.0, f32(l) * 71.0);
                let o = open_at(q, h, t);
                var rad = mix(o.y * (0.75 + 0.5 * r.x), 0.70, o.x);
                if (l == 1u) { rad = mix(0.10 + 0.30 * o.y * r.y, 0.60, o.x); }
                if (l == 2u) { rad = mix(0.07, 0.34, o.x * step(0.35, r.x)); }
                rad = mix(rad, 0.07, snap);
                best = min(best, length(p - q) - rad * s);
            }
        }
        let ink = select(select(vec3<f32>(0.10, 0.012, 0.02), vec3<f32>(0.95, 0.13, 0.015), l == 1u), vec3<f32>(1.0, 0.56, 0.05), l == 0u);
        col = mix(col, ink, 1.0 - smoothstep(-0.6, 0.6, best));
    }
    // Eyes: pale gold, with the cuttlefish's W.
    for (var i = 0u; i < 2u; i++) {
        let e = eye_of(h, i);
        if (e.z <= 0.0) { continue; }
        let q = (p - e.xy) / e.z;
        let r = length(q);
        let aa = 1.3 / e.z;
        let w = -0.02 - 0.20 * cos(q.x * 9.5) * (1.0 - 0.5 * q.x * q.x);        // two dips, one peak
        let thick = mix(0.15, 0.34, max(snap, 0.35 + 0.35 * sin(t * 0.5 + fh))) * smoothstep(0.80, 0.55, abs(q.x));
        let pupil = 1.0 - smoothstep(thick - aa, thick + aa, abs(q.y - w));
        let eye = mix(vec3<f32>(1.2, 1.02, 0.55), vec3<f32>(1.2, 1.2, 1.1), smoothstep(0.9, 0.5, r)) * (1.0 - pupil * step(abs(q.x), 0.80));
        col = mix(col, vec3<f32>(0.0), 1.0 - smoothstep(1.12, 1.16, r));
        col = mix(col, eye, 1.0 - smoothstep(0.98 - aa, 0.98 + aa, r));
    }
    let m = mouth_of(h);
    let rm = length((p - m.xy) / m.zw);
    let am = 1.4 / min(m.z, m.w);
    col = mix(col, vec3<f32>(0.0), 1.0 - smoothstep(1.10 - am, 1.10 + am, rm));
    let ripple = 0.80 + 0.09 * cos(atan2(p.y - m.y, p.x - m.x) * 14.0 + t * 1.5);     // a frilled lip
    col = mix(col, vec3<f32>(1.15, 0.95, 0.70), (1.0 - smoothstep(0.98 - am, 0.98 + am, rm)) * smoothstep(ripple - 0.12 - am, ripple - 0.12 + am, rm));
    col = surface_trio(max(col, vec3<f32>(0.0)) * f_param(5u), uv, 6u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
