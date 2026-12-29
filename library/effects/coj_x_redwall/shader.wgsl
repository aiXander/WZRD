// coj_x_redwall: Every kick slams two red walls one step in, until only the bull is left.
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
// coj_x_redwall: floats 0 sensitivity, 1 release, 2 steps, 3 edge, 4 gain, 5-7 map trio. Colours 0 wall, 1 edge, 2 bull.
// Slot 0: (steps taken, where the walls stand 0..1, speed, kicks the bull has stood alone).
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 62u) { return hush(); }
    if (i != 0u || slots_age() == 0u) { return vec4<f32>(0.0); }
    var s = slot(0u);
    let n = max(floor(f_param(2u) + 0.5), 1.0);
    if (hit_now()) {
        if (s.w > 0.5) { s.w += 1.0; if (s.w > 4.5) { s = vec4<f32>(1.0, 0.0, 0.0, 0.0); } }
        else if (s.x > n - 0.5) { s = vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        else { s.x = min(floor(s.y * n + 0.3), n - 1.0) + 1.0; }
    }
    let let_go = !alone() && kick_step().x > f_param(1u);
    if (let_go) {                                                  // no kick for a while: the walls glide back out
        return vec4<f32>(0.0, s.y * exp(-state.dt * 2.4 / max(f_param(1u), 0.3)), 0.0, 0.0);
    }
    let goal = s.x / n;
    let h = min(state.dt, 0.05) / 4.0;
    for (var k = 0; k < 4; k++) { s.z += (900.0 * (goal - s.y) - 36.0 * s.z) * h; s.y += s.z * h; }
    return s;
}
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CAN; let m = stuff(uv); let bull = is_bull(p.x);
    return vec4<f32>(m.x + m.y + select(m.z * (1.0 - holes(p)), 0.0, bull), select(0.0, m.z * lit(uv), bull), 0.0, 1.0);
}
// Where the walls stop: post by post, head by head.
const L = array<f32, 9>(0.0, 54.0, 106.0, 262.0, 345.0, 424.0, 478.0, 531.0, 600.0);
const R = array<f32, 9>(1376.0, 1327.0, 1277.0, 1112.0, 1010.0, 957.0, 900.0, 842.0, 760.0);
fn stand(q: f32) -> vec2<f32> {
    let x = clamp(q, 0.0, 1.0) * 8.0; var i = u32(min(floor(x), 7.0)); let f = x - f32(i) + max(q - 1.0, 0.0) * 8.0;
    return vec2<f32>(mix(L[i], L[i + 1u], f), mix(R[i], R[i + 1u], f));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let p = uv * CAN; let b = sample_prepared(uv, 0.0); let s = slot(0u); let k = slot(63u);
    let e = stand(s.y); let d = max(e.x - p.x, p.x - e.y);
    let on = clamp(d + 0.5, 0.0, 1.0) * select(0.0, 1.0, s.y > 0.004);
    let rim = on * clamp(f_param(3u) * (0.35 + 0.65 * exp(-k.x * 6.0)) - d, 0.0, 1.0);
    var col = mix(sq(0u) * (0.78 + 0.22 * exp(-k.x * 6.0)), sq(1u), rim) * on * b.r;
    let alone_now = select(0.0, 1.0, s.w > 0.5);
    col += sq(2u) * b.g * alone_now * (0.12 + 0.88 * exp(-k.x * 2.2));
    return done(col, uv, mask, 4u);
}
