// coj_x_steps: Sixteen pads on the posts write down the rhythm; heads hit on kick and snare.
#import maps
const CAN: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
fn sq(i: u32) -> vec3<f32> { let c = c_param(i).rgb; return c * c; }
fn on_lo() -> f32 { return state.onset_low; }
fn on_mi() -> f32 { return state.onset_mid; }
fn on_hi() -> f32 { return state.onset_high; }
fn loud() -> f32 { return max(max(max(state.audio_low, state.audio_mid), max(state.audio_high, state.onset_low)), max(state.onset_mid, state.onset_high)); }
fn low() -> f32 { return state.audio_low; }
// The bar a hit has to clear; the sensitivity dial (0) lowers it.
fn bar_level() -> f32 { return mix(0.7, 0.06, f_param(0u)); }
const LIMIT: f32 = 0.36;                                           // no hit counts sooner after the last: under 3 a second, whatever plays
fn idle_gap() -> f32 { return 120.0 / max(state.bpm, 40.0); }      // without sound: a hit every two beats of the show's tempo
// Slot 62.x: seconds without any sound. After four of them the piece plays on its own clock.
fn hush() -> vec4<f32> {
    if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 0.0, 0.0); }
    return vec4<f32>(select(slot(62u).x + state.dt, 0.0, loud() > 0.03), 0.0, 0.0, 0.0);
}
fn alone() -> bool { return slot(62u).x > 4.0; }
// Slot 63, the kick: seconds since the last, how many, the last level, the gap before it.
fn kick_step() -> vec4<f32> {
    let s = slot(63u);
    if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 1.0, 0.0); }
    let real = on_lo() > bar_level() && on_lo() > s.z + 0.05 && s.x > LIMIT;
    let own = alone() && s.x > idle_gap();
    if (real || own) { return vec4<f32>(0.0, s.y + 1.0, on_lo(), select(s.x, 0.0, own)); }
    return vec4<f32>(s.x + state.dt, s.y, on_lo(), s.w);
}
fn hit_now() -> bool { let k = kick_step(); return k.x == 0.0 && k.y > 0.0; }      // in tick: this frame's kick, so every slot turns on the same frame
fn near(a: vec3<f32>, b: vec3<f32>) -> f32 { return select(0.0, 1.0, distance(a, b) < 0.16); }
// Wood, curtain, heads: 0..1 with a soft edge. Glass and lead stay black.
fn stuff(uv: vec2<f32>) -> vec3<f32> {
    if (!conditioning_bound(MAP_REGIONS_COLOR)) { return vec3<f32>(1.0, 0.0, 0.0); }
    var m = vec3<f32>(0.0);
    for (var j = 0; j < 4; j++) { for (var i = 0; i < 4; i++) {
        let c = conditioning(MAP_REGIONS_COLOR, uv + (vec2<f32>(f32(i), f32(j)) - 1.5) * 0.8 / CAN, 0.0).rgb;
        m += vec3<f32>(near(c, vec3<f32>(1.0, 0.149, 0.149)), near(c, vec3<f32>(0.114, 0.31, 0.776)),
                       near(c, vec3<f32>(0.643, 1.0, 0.149)) + near(c, vec3<f32>(0.776, 0.114, 0.694)) + near(c, vec3<f32>(0.149, 1.0, 0.855)));
    } }
    return smoothstep(vec3<f32>(0.05), vec3<f32>(0.6), m / 16.0);
}
fn is_bull(x: f32) -> bool { return x > 440.0 && x < 870.0; }
fn disc(p: vec2<f32>, c: vec2<f32>, r: vec2<f32>) -> f32 { let q = (p - c) / r; let l = length(q); return clamp((1.0 - l) * min(r.x, r.y) + 0.5, 0.0, 1.0); }
// Sockets and mouths, as one flat mask.
fn holes(p: vec2<f32>) -> f32 {
    var m = max(disc(p, vec2<f32>(302.0, 282.0), vec2<f32>(25.0, 25.0)), disc(p, vec2<f32>(296.0, 423.0), vec2<f32>(40.0, 18.0)));
    m = max(m, max(disc(p, vec2<f32>(636.0, 319.0), vec2<f32>(21.0, 21.0)), disc(p, vec2<f32>(716.0, 319.0), vec2<f32>(21.0, 21.0))));
    m = max(m, max(disc(p, vec2<f32>(696.0, 468.0), vec2<f32>(27.0, 16.0)), disc(p, vec2<f32>(1025.0, 265.0), vec2<f32>(15.0, 15.0))));
    return max(m, max(disc(p, vec2<f32>(1074.0, 264.0), vec2<f32>(18.0, 18.0)), disc(p, vec2<f32>(1059.0, 389.0), vec2<f32>(35.0, 47.0))));
}
// A hard light from above on the heads' real relief; neck and open mouth stay dark.
fn lit(uv: vec2<f32>) -> f32 {
    let p = uv * CAN;
    let e = 2.0 / CAN; let q = 0.007;                               // slope of the plaster, px up per px along
    let g = 150.0 / 4.0 * vec2<f32>(surface_depth(uv + vec2<f32>(e.x, 0.0), q) - surface_depth(uv - vec2<f32>(e.x, 0.0), q), surface_depth(uv + vec2<f32>(0.0, e.y), q) - surface_depth(uv - vec2<f32>(0.0, e.y), q));
    let l = dot(vec3<f32>(-g, 1.0) / sqrt(dot(g, g) + 1.0), normalize(vec3<f32>(-0.3, -0.75, 0.6)));
    return smoothstep(0.60, 0.66, l) * (1.0 - smoothstep(440.0, 470.0, p.y)) * (1.0 - disc(p, vec2<f32>(1059.0, 391.0), vec2<f32>(36.0, 50.0)));
}
fn done(col: vec3<f32>, uv: vec2<f32>, mask: f32, gain: u32) -> vec4<f32> {
    let c = max(surface_trio(max(col, vec3<f32>(0.0)) * f_param(gain), uv, gain + 1u) * mask, vec3<f32>(0.0));
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
// coj_x_steps: floats 0 sensitivity, 1 release, 2 snap, 3 outline, 4 gain, 5-7 map trio. Colours 0 pads, 1 bull, 2 the other two.
// Slots 0-15: a pad (light, written, 0, 0). 59: how full the grid is. 60: the beat's length. 61: the snare. 62 hush, 63 kick.
fn step_now(k: vec4<f32>) -> u32 {                                             // the playhead runs on the measured time between kicks, four steps a beat
    let q = floor(k.x / max(slot(60u).x, 0.2) * 4.0 + 0.4);
    return u32((k.y * 4.0 + min(q, select(3.0, 400.0, k.x > 1.5 * slot(60u).x))) % 16.0);
}
fn idle_pat(i: u32, turn: f32) -> f32 {                            // on its own clock the pattern fills up turn by turn
    let t = u32(turn % 5.0); let j = i % 4u;
    if (t == 0u) { return select(0.0, 1.0, j == 0u); }
    if (t == 1u) { return select(0.0, 1.0, j == 0u || j == 2u); }
    if (t == 2u) { return select(0.0, 1.0, j != 1u || i == 5u); }
    return 1.0;
}
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 62u) { return hush(); }
    let k = kick_step(); let s = slot(i);
    if (slots_age() == 0u) { return select(vec4<f32>(select(0.0, 99.0, i == 61u || i == 58u), 0.0, 0.0, 0.0), vec4<f32>(0.47, 0.0, 0.0, 0.0), i == 60u); }
    if (i == 61u) {
        let v = max(on_mi(), select(0.0, on_hi(), slot(58u).x > 2.0));      // the snare; hats only when no snare plays
        let real = v > bar_level() && v > s.z + 0.05 && s.x > LIMIT;
        let own = alone() && hit_now() && u32(k.y) % 2u == 0u;
        return vec4<f32>(select(s.x + state.dt, 0.0, real || own), 0.0, v, 0.0);
    }
    if (i == 60u) {
        if (alone()) { return vec4<f32>(idle_gap(), 0.0, 0.0, 0.0); }
        if (hit_now()) {
            let g = select(k.w, k.w * 0.5, k.w > 0.95);            // every other kick missing: half the gap
            if (g > 0.34 && g < 0.95) { return vec4<f32>(mix(s.x, g, select(0.35, 1.0, s.x > 0.95)), 0.0, 0.0, 0.0); }
        }
        return s;
    }
    if (i == 58u) { return vec4<f32>(select(s.x + state.dt, 0.0, on_mi() > bar_level()), 0.0, 0.0, 0.0); }
    if (i == 57u) { return vec4<f32>(on_lo(), on_mi(), on_hi(), 0.0); }
    if (i == 59u) { var n = 0.0; for (var j = 0u; j < 16u; j++) { n += select(0.0, 1.0, slot(j).y > 0.02); } return vec4<f32>(n, 0.0, 0.0, 0.0); }
    if (i > 15u) { return vec4<f32>(0.0); }
    var hit = 0.0;
    if (step_now(k) == i) {
        let t = bar_level();
        let v = vec3<f32>(on_lo(), on_mi(), on_hi()); let up = step(slot(57u).xyz + vec3<f32>(0.05), v) * v;      // only the start of a hit writes
        hit = smoothstep(t * 0.8, t + 0.10, max(up.x, max(up.y, up.z)));
        if (alone()) { hit = idle_pat(i, floor((k.y - 1.0) / 4.0)); }
    }
    return vec4<f32>(max(s.x * exp(-state.dt / max(f_param(2u), 0.02)), hit), max(s.y - state.dt / max(f_param(1u), 0.2), select(0.0, 1.0, hit > 0.3)), 0.0, 0.0);
}
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CAN; let m = stuff(uv); let band = select(0.0, 1.0, p.y > 402.0 && p.y < 505.0);
    return vec4<f32>(m.x, m.z * (1.0 - holes(p)), m.x * band, 1.0);
}
const PC = array<f32, 4>(53.0, 477.5, 899.5, 1326.5);
const PW = array<f32, 4>(46.0, 46.5, 50.5, 42.5);
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN; let b = sample_prepared(uv, 0.0); let k = slot(63u);
    var col = vec3<f32>(0.0);
    for (var j = 0u; j < 4u; j++) {
        if (abs(p.x - PC[j]) > PW[j] + 1.0 || p.y < 236.0) { continue; }
        let row = u32(clamp((762.0 - p.y) / 133.0, 0.0, 3.0)); let i = j * 4u + row; let s = slot(i);
        let d = min(PW[j] - abs(p.x - PC[j]), 60.5 - abs(p.y - (762.0 - f32(row) * 133.0 - 60.5)));
        let body = clamp(d + 0.5, 0.0, 1.0); let rim = body * clamp(5.5 - d, 0.0, 1.0);
        let head = select(0.0, 0.10, step_now(k) == i);            // the playhead itself, faintly
        col = sq(0u) * b.r * max(body * max(s.x, head), rim * f_param(3u) * smoothstep(0.0, 0.25, s.y));
    }
    let on_post = abs(p.x - 53.0) < 58.0 || abs(p.x - 477.5) < 60.0 || abs(p.x - 899.5) < 62.0 || abs(p.x - 1326.5) < 56.0;
    if (!on_post) {
        col += sq(0u) * b.b * smoothstep(13.0, 16.0, slot(59u).x) * exp(-k.x * 6.0);      // grid full: the beam joins the kick
    }
    if (k.y == 0.0) { return done(col, uv, mask, 4u); }
    if (is_bull(p.x)) { col = mix(col, sq(1u) * exp(-k.x * 3.4), b.g); } else { col = mix(col, sq(2u) * exp(-slot(61u).x * 4.0), b.g); }
    return done(col, uv, mask, 4u);
}
