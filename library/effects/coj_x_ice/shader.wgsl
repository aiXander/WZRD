// coj_x_ice: The bay is a sheet of ice: bass cracks it, quiet heals it.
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
// coj_x_ice: floats 0 sensitivity, 1 heal, 2 force, 3 gap, 4 gain, 5-7 map trio. Colours 0 ice, 1 light on the heads, 2 fresh cracks and falling shards.
// Slot 0: (damage 0..1, seconds since it all came down, damage at that moment, 0). 1, 2: what the last two kicks broke off (from, to, age).
const BREAK: f32 = 1.7;                                            // seconds without a kick that make the next one the big hit
fn fresh(s: vec4<f32>) -> f32 { return clamp((s.y - 1.1) / 2.6, 0.0, 1.0); }      // the sheet freezes over again
fn tick(i: u32) -> vec4<f32> {
    if (i == 63u) { return kick_step(); }
    if (i == 62u) { return hush(); }
    let s = slot(i); let a = slot(0u); let k = kick_step();
    if (slots_age() == 0u) { return select(vec4<f32>(0.0, 0.0, 99.0, 0.0), vec4<f32>(0.0, 99.0, 0.0, 0.0), i == 0u); }
    let add = 0.042 * f_param(2u) * select(0.6 + 0.6 * clamp(k.z, 0.0, 1.0), 1.0, alone());
    let next = min(a.x + add * smoothstep(0.6, 1.0, fresh(a)), 1.0);
    let down = a.y > 3.6 && (a.x >= 0.995 || (k.w > BREAK && k.w < 90.0));
    if (i == 0u) {
        var d = a.x; var age = min(a.y + state.dt, 99.0); var was = a.z;
        if (hit_now()) { if (down) { was = d; d = 0.0; age = 0.0; } else { d = next; } }
        else if (k.x > 0.9 && !alone()) { d = max(d - state.dt / max(f_param(1u), 0.3), 0.0); }
        return vec4<f32>(d, age, was, 0.0);
    }
    if (i == 1u) { if (hit_now() && !down) { return vec4<f32>(a.x, next, 0.0, 0.0); } return vec4<f32>(s.xy, s.z + state.dt, 0.0); }
    if (i == 2u) { if (hit_now()) { let o = slot(1u); return vec4<f32>(o.xy, o.z + state.dt, 0.0); } return vec4<f32>(s.xy, s.z + state.dt, 0.0); }
    return vec4<f32>(0.0);
}
fn rnd(q: vec2<f32>) -> vec2<f32> {
    var v = vec2<u32>(u32(q.x + 64.0), u32(q.y + 64.0)) * vec2<u32>(1664525u, 22695477u) + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u; v = v ^ (v >> vec2<u32>(16u)); v.x += v.y * 1664525u; v.y += v.x * 1664525u; v = v ^ (v >> vec2<u32>(16u));
    return vec2<f32>(v & vec2<u32>(65535u)) / 65535.0;
}
// The bake: r = the order a shard cracks in, g = px to its edge / 64, b = wood, curtain and heads, a = light on the relief.
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CAN; let c = p / 92.0; let i0 = floor(c);
    var f1 = 9.0; var f2 = 9.0; var a = vec2<f32>(0.0); var b = vec2<f32>(0.0);
    for (var y = -2; y <= 2; y++) { for (var x = -2; x <= 2; x++) {
        let q = i0 + vec2<f32>(f32(x), f32(y)); let o = q + 0.5 + (rnd(q) - 0.5) * 0.86; let d = distance(o, c);
        if (d < f1) { f2 = f1; b = a; f1 = d; a = o; } else if (d < f2) { f2 = d; b = o; }
    } }
    let gap = (f2 * f2 - f1 * f1) / (2.0 * max(distance(a, b), 0.01)) * 92.0;
    let m = a * 92.0;                                              // cracks start at the bull's forehead, then the other two
    let near_hit = min(distance(m, vec2<f32>(678.0, 240.0)), min(distance(m, vec2<f32>(300.0, 300.0)) + 260.0, distance(m, vec2<f32>(1060.0, 380.0)) + 380.0));
    let order = clamp(near_hit / 900.0 * 0.75 + rnd(floor(a * 7.0)).x * 0.25, 0.004, 0.996);
    let s = stuff(uv);
    return vec4<f32>(floor(order * 250.0) / 256.0 + 0.002, clamp(gap / 64.0, 0.0, 1.0), s.x + s.y + s.z, s.z * lit(uv));
}
fn other(h: f32) -> f32 { return fract(floor(h * 256.0) * 0.61803399 * 7.0 + 0.13); }      // a second random number for the same shard
fn falls_at(h: f32) -> f32 { return 0.34 + other(h) * 1.15; }
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let b = sample_prepared(uv, 0.0); if (b.b <= 0.003) { return vec4<f32>(0.0); }
    let k = slot(63u); var s = slot(0u); if (k.y == 0.0) { s = vec4<f32>(0.0, 99.0, 0.0, 0.0); }
    let px = 1.0 / CAN.y;
    let gap = b.g * 64.0; let fr = fresh(s);
    // The sheet as it hangs.
    let there = select(0.0, 1.0, falls_at(b.r) > s.x) * select(0.0, smoothstep(0.0, 0.10, fr * 1.1 - other(b.r + 0.5)), s.y > 1.1);
    let crack = b.r * 0.62; let since = s.x - crack;
    let w = f_param(3u) * (0.45 + 0.55 * s.x) * smoothstep(0.0, 0.02, since);
    let keep = clamp(gap - w + 0.5, 0.0, 1.0);
    var col = mix(sq(0u), sq(1u), b.a) * (0.86 + 0.14 * exp(-k.x * 5.0)) * there * keep;
    var r1 = slot(1u); var r2 = slot(2u); if (k.y == 0.0) { r1.z = 99.0; r2.z = 99.0; }
    if (crack > r1.x && crack <= r1.y) { col = mix(col, sq(2u) * there * keep, exp(-r1.z * 6.0) * (1.0 - smoothstep(11.0, 16.0, gap))); }
    // Shards on their way down: look up to where this spot's light hung.
    var fall = 0.0;
    if (r1.z < 1.3) { let q = sample_prepared(uv - vec2<f32>(0.0, (30.0 * r1.z + 760.0 * r1.z * r1.z) * px), 0.0); let t = falls_at(q.r); fall = max(fall, select(0.0, 1.0, t > r1.x && t <= r1.y && q.a >= 0.0) * smoothstep(0.03, 0.06, q.g)); }
    if (r2.z < 1.3) { let q = sample_prepared(uv - vec2<f32>(0.0, (30.0 * r2.z + 760.0 * r2.z * r2.z) * px), 0.0); let t = falls_at(q.r); fall = max(fall, select(0.0, 1.0, t > r2.x && t <= r2.y) * smoothstep(0.03, 0.06, q.g)); }
    col = mix(col, sq(2u), fall);
    if (s.y < 1.3) {                                               // everything lets go, in two waves: one white, one ice
        for (var j = 0; j < 2; j++) {
            let t = max(s.y - f32(j) * 0.03, 0.0);
            let q = sample_prepared(uv - vec2<f32>(0.0, (40.0 * t + 1050.0 * t * t) * px), 0.0);
            if (select(1, 0, other(q.r + 0.25) < 0.12) == j && falls_at(q.r) > s.z && q.g > 0.012) { col = max(col, select(sq(0u), sq(2u), j == 0)); }
        }
    }
    return done(col * b.b, uv, mask, 4u);
}
