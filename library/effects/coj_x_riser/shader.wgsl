// coj_x_riser: Every hit shoots a line up until the bay is full; the drop clears it.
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
// coj_x_riser: floats 0 sensitivity, 1 release, 2 length, 3 thick, 4 gain, 5-7 map trio. Colours 0 lines, 1 wood after the drop, 2 shadow side of the heads.
// Slots 1-24: seconds since a line was launched (-1: not there). 0: (lines, leak, seconds since the drop, kicks since the drop). 61: any hit.
const MOST: f32 = 24.0;
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 62u) { return hush(); }
    let s = slot(i); let a = slot(0u); let k = kick_step();
    if (slots_age() == 0u) { return select(vec4<f32>(-1.0, 0.0, 0.0, 0.0), vec4<f32>(0.0, 0.0, 99.0, 99.0), i == 0u); }
    if (i == 61u) {                                                // rolls count too: every hit in any band, at most eight a second
        let v = max(on_lo(), max(on_mi(), on_hi()));
        let real = v > bar_level() && v > s.z + 0.05 && s.x > 0.12;
        let own = alone() && s.x > idle_gap() * mix(0.5, 0.125, a.x / MOST);
        return vec4<f32>(select(s.x + state.dt, 0.0, real || own), 0.0, v, 0.0);
    }
    let cap = max(floor(f_param(2u) + 0.5), 4.0);
    let after = a.w < 8.5;                                         // eight kicks of drop before a new climb
    let drop = !after && a.z > 2.0 && ((hit_now() && (a.x >= cap - 0.5 || (a.x > cap * 0.3 && k.w > 1.2 && k.w < 90.0))));
    let add = slot(61u).x == 0.0 && !after && !drop && a.x < cap - 0.5;
    if (i == 0u) {
        if (drop) { return vec4<f32>(0.0, 0.0, 0.0, 1.0); }
        var o = vec4<f32>(a.x, a.y, min(a.z + state.dt, 99.0), a.w + select(0.0, 1.0, hit_now()));
        if (add) { o.x += 1.0; o.y = 0.0; }
        else if (!alone() && slot(61u).x > 0.8) { o.y += state.dt * MOST / max(f_param(1u), 0.3); if (o.y > 1.0) { o.y = 0.0; o.x = max(o.x - 1.0, 0.0); } }
        if (after && k.x > 2.0) { o.w = 99.0; }
        return o;
    }
    if (i > 24u) { return vec4<f32>(0.0); }
    if (drop || f32(i) > a.x + select(0.5, 1.5, add)) { return vec4<f32>(-1.0, 0.0, 0.0, 0.0); }
    if (s.x < 0.0) { return vec4<f32>(0.0); }
    return vec4<f32>(min(s.x + state.dt, 99.0), 0.0, 0.0, 0.0);
}
// r = px a level bends up over the relief / 64 (+0.5), g = wood, b = curtain, a = heads (light side + 1).
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CAN; let m = stuff(uv);
    let z = clamp((surface_depth(uv, 0.016) - 0.52) / 0.3, 0.0, 1.2) * 0.6 + clamp(surface_relief(uv, 0.012), 0.0, 1.0) * 0.4;
    return vec4<f32>(z * step(0.02, m.z), m.x, m.y, m.z * (1.0 + lit(uv)));
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let b = sample_prepared(uv, 0.0); let head = min(b.a, 1.0); let all = min(b.g + b.b + head, 1.0);
    if (all <= 0.003) { return vec4<f32>(0.0); }
    let s = slot(0u); let k = slot(63u); let cap = max(floor(f_param(2u) + 0.5), 4.0);
    let step_y = 672.0 / cap; let y = uv.y * CAN.y - 26.0 * b.r * head;
    var col = vec3<f32>(0.0); var on = 0.0;
    // Lines at rest fill the bay from the top down and swell as the climb gets full.
    let full = s.x / cap; let th = mix(f_param(3u), step_y * 0.5 + 1.0, smoothstep(0.80, 1.0, full) * 0.72);
    let j = floor((y - 96.0) / step_y + 0.5);
    for (var o = -1; o <= 1; o++) {
        let n = j + f32(o); if (n < 0.0 || n > MOST - 1.0) { continue; }
        let age = slot(u32(n) + 1u).x;
        if (age >= 0.30) { on = max(on, clamp(th + 3.0 * exp(-(age - 0.3) * 12.0) - abs(y - 96.0 - n * step_y) + 0.5, 0.0, 1.0)); }
    }
    for (var o = 0; o < 4; o++) {                                  // the ones still on their way up from the floor
        let n = s.x - 1.0 - f32(o); if (n < 0.0) { break; }
        let age = slot(u32(n) + 1u).x; if (age < 0.0 || age >= 0.30) { continue; }
        let f = 1.0 - pow(1.0 - age / 0.30, 2.2);
        on = max(on, clamp(th + 1.5 - abs(y - mix(800.0, 96.0 + n * step_y, f)) + 0.5, 0.0, 1.0));
    }
    col = sq(0u) * on * all;
    if (s.w > 0.5 && s.w < 8.5) {                                               // the drop: wood and heads take turns on the kicks
        let turn = u32(s.w + 0.5) % 2u; let e = exp(-max(k.x - 0.05, 0.0) * 3.2); let front = 60.0 + 760.0 * clamp(k.x / 0.10, 0.0, 1.0);
        if (turn == 1u) {
            let y0 = uv.y * CAN.y; col += sq(1u) * b.g * (1.0 - head) * clamp(front - y0, 0.0, 1.0) * e;
            if (s.w < 1.5) { col += sq(0u) * b.b * clamp(150.0 - abs(y0 - front), 0.0, 1.0) * e; }
        } else { col += mix(sq(2u), sq(0u), max(b.a - 1.0, 0.0)) * head * e; }
    }
    return done(col, uv, mask, 4u);
}
