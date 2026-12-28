// pannen_mouths: the three Pannenhuis mask heads say "IT IS WHAT IT IS", one word per mouth,
// in hand-brushed white letters drawn here as strokes (no font, no clip).
// Floats: 0 order, 1 follow, 2 every, 3 size, 4 bounce, 5 brush, 6 boil, 7 lift, 8 ink_glow,
// 9 gain, 10-12 map trio.
#import maps
#import noise

// Canvas pixels of the 1376x768 show (marked on surface_lit).
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
// Mouth: centre.xy, widest a word may be, tallest a letter may be.
const MOUTH = array<vec4<f32>, 3>(
    vec4<f32>(296.0, 429.0, 80.0, 52.0),     // one-eyed head with the crossbar
    vec4<f32>(699.0, 463.0, 62.0, 47.0),     // striped-horn bull: on the chin
    vec4<f32>(1062.0, 390.0, 84.0, 68.0));   // long ears, open muzzle
// Per mouth: tilt (radians), how much the baseline curves (+ = smile).
const POSE = array<vec2<f32>, 3>(vec2<f32>(-0.05, 0.10), vec2<f32>(0.09, -0.07), vec2<f32>(0.07, 0.13));

// Brush strokes a -> b in a letter box, x 0..1, y 0 top .. 1 foot.
const SEG = array<vec4<f32>, 25>(
    // I
    vec4<f32>(0.50, 0.02, 0.52, 0.98), vec4<f32>(0.02, 0.04, 0.98, 0.00), vec4<f32>(0.00, 1.00, 1.00, 0.96),
    // T
    vec4<f32>(0.00, 0.07, 1.00, 0.00), vec4<f32>(0.53, 0.04, 0.47, 1.00),
    // S
    vec4<f32>(0.95, 0.16, 0.68, 0.01), vec4<f32>(0.68, 0.01, 0.28, 0.03), vec4<f32>(0.28, 0.03, 0.06, 0.19),
    vec4<f32>(0.06, 0.19, 0.15, 0.39), vec4<f32>(0.15, 0.39, 0.50, 0.50), vec4<f32>(0.50, 0.50, 0.84, 0.60),
    vec4<f32>(0.84, 0.60, 0.98, 0.79), vec4<f32>(0.98, 0.79, 0.76, 0.97), vec4<f32>(0.76, 0.97, 0.35, 1.00),
    vec4<f32>(0.35, 1.00, 0.02, 0.85),
    // W
    vec4<f32>(0.00, 0.00, 0.23, 1.00), vec4<f32>(0.23, 1.00, 0.50, 0.28),
    vec4<f32>(0.50, 0.28, 0.76, 1.00), vec4<f32>(0.76, 1.00, 1.00, 0.00),
    // H
    vec4<f32>(0.06, 0.00, 0.09, 1.00), vec4<f32>(0.95, 0.03, 0.91, 1.00), vec4<f32>(0.08, 0.54, 0.93, 0.46),
    // A
    vec4<f32>(0.00, 1.00, 0.50, 0.00), vec4<f32>(0.50, 0.00, 1.00, 1.00), vec4<f32>(0.21, 0.69, 0.81, 0.63));
// Letters I T S W H A: first stroke, stroke count, and advance width in cap heights.
const FIRST = array<u32, 6>(0u, 3u, 5u, 15u, 19u, 22u);
const COUNT = array<u32, 6>(3u, 2u, 10u, 4u, 3u, 3u);
const WIDE = array<f32, 6>(0.34, 0.64, 0.60, 0.94, 0.62, 0.70);
const GAP: f32 = 0.30;
// Words IT, IS, WHAT: letters (4 slots each) and length. The line: IT IS WHAT IT IS.
const LETTERS = array<u32, 12>(0u, 1u, 0u, 0u,  0u, 2u, 0u, 0u,  3u, 4u, 5u, 1u);
const LEN = array<u32, 3>(2u, 2u, 4u);
const LINE = array<u32, 5>(0u, 1u, 2u, 0u, 1u);

// slot 0: (step, seconds since it, last onset_low, last beat_phase)
// slot 1: (spring, spring speed, hits counted toward the next step, _)
fn tick(i: u32) -> vec4<f32> {
    let s = slot(i);
    let a = slot(0u);
    let every = max(f_param(2u), 1.0);
    let kick = state.onset_low > 0.45 && a.z <= 0.45;
    let beat = state.beat_phase < a.w - 0.5;
    let byKick = f_param(1u) < 0.5;
    let hit = select(beat, kick && a.y > 0.22, byKick);
    let b = slot(1u);
    // In silence the line keeps talking at a calm pace.
    let idle = byKick && a.y > 1.1 * every;
    let advance = idle || (hit && b.z + 1.0 >= every);
    if (i == 0u) {
        if (slots_age() == 0u) { return vec4<f32>(0.0, 0.0, state.onset_low, state.beat_phase); }
        var step = s.x;
        var since = s.y + state.dt;
        if (advance) { step = step + 1.0; since = 0.0; }
        if (step >= 1200.0) { step = step - 1200.0; }   // 1200 divides every cycle (8, 15, 5)
        return vec4<f32>(step, since, state.onset_low, state.beat_phase);
    }
    if (i == 1u) {
        var x = s.x;
        var v = s.y;
        if (kick || beat) { v = v + select(3.0, 7.0, kick); }
        let h = min(state.dt, 0.033) * 0.5;
        for (var k = 0; k < 2; k = k + 1) {
            v = v + (-420.0 * x - 13.0 * v) * h;
            x = x + v * h;
        }
        var n = s.z;
        if (hit) { n = n + 1.0; }
        if (advance) { n = 0.0; }
        return vec4<f32>(clamp(x, -0.6, 0.6), v, n, 0.0);
    }
    return vec4<f32>(0.0);
}

// What mouth h shows: (word, steps since it arrived), word < 0 = nothing.
fn said(h: u32, step: u32) -> vec2<i32> {
    let order = u32(f_param(0u) + 0.5);
    if (order == 2u) { return vec2<i32>(i32(LINE[step % 5u]), 0); }        // Chorus
    if (order == 1u) {                                                      // Relay
        let age = (step % 3u + 3u - h) % 3u;
        if (age > step) { return vec2<i32>(-1, 0); }
        return vec2<i32>(i32(LINE[(step + 15u - age) % 5u]), i32(age));
    }
    // Phrase, 8 steps: IT / IS / WHAT / hold / IT / IS / hold / hold
    let c = step % 8u;
    if (c < 4u) {
        if (c < h) { return vec2<i32>(-1, 0); }
        return vec2<i32>(i32(LINE[h]), i32(c - h));
    }
    let k = c - 4u;
    if (h > 1u || k < h) { return vec2<i32>(-1, 0); }
    return vec2<i32>(i32(LINE[3u + h]), i32(k - h));
}

// Signed distance (canvas px, < 0 inside the paint) to the word, q = px from the mouth centre.
fn word_sd(q: vec2<f32>, word: u32, h: u32, sc: vec2<f32>, hop: f32, seed: f32) -> vec2<f32> {
    let n = LEN[word];
    var units = -GAP;
    for (var i = 0u; i < n; i = i + 1u) { units += WIDE[LETTERS[word * 4u + i]] + GAP; }
    let m = MOUTH[h];
    let size = f_param(3u);
    let cap = m.w * size;
    let wide = min(cap * 0.82, m.z * size / units);      // condensed, so long words stay tall
    let brush = f_param(5u);
    let boil = f_param(6u);
    let frame = floor((state.time % 600.0) * 9.0);       // stop-motion wobble, 9 per second
    let base = max(min(wide * 0.09, cap * 0.07), 1.3) * brush;
    var x = -units * wide * 0.5 * sc.x;
    var best = 1e4;
    var run = 0.0;
    for (var i = 0u; i < n; i = i + 1u) {
        let l = LETTERS[word * 4u + i];
        let lw = WIDE[l] * wide * sc.x;
        let j = vnoise(vec2<f32>(f32(i) * 3.7 + seed, seed * 1.9));
        let k = vnoise(vec2<f32>(seed * 2.3, f32(i) * 5.1 + seed));
        let lh = cap * sc.y * (0.90 + 0.20 * j);
        let lift = hop * cap * (0.6 + 0.8 * k) * select(1.0, -0.45, (i & 1u) == 1u);
        let org = vec2<f32>(x, -lh * 0.5 - lift + (k - 0.5) * cap * 0.10);
        x += lw + GAP * wide * sc.x;
        // skip letters this pixel is nowhere near
        if (q.x < org.x - 16.0 || q.x > org.x + lw + 16.0) { continue; }
        let slant = (j - 0.5) * 0.22;
        for (var s = 0u; s < COUNT[l]; s = s + 1u) {
            let g = SEG[FIRST[l] + s];
            let id = f32(FIRST[l] + s) + f32(i) * 31.0;
            let w0 = vec2<f32>(vnoise(vec2<f32>(g.x * 7.0 + id * 0.0 + f32(i) * 9.0, g.y * 7.0 + frame * 1.7)),
                               vnoise(vec2<f32>(g.y * 7.0 + f32(i) * 4.0, g.x * 7.0 - frame * 2.3))) - 0.5;
            let w1 = vec2<f32>(vnoise(vec2<f32>(g.z * 7.0 + f32(i) * 9.0, g.w * 7.0 + frame * 1.7)),
                               vnoise(vec2<f32>(g.w * 7.0 + f32(i) * 4.0, g.z * 7.0 - frame * 2.3))) - 0.5;
            let a = org + vec2<f32>(g.x * lw + (0.5 - g.y) * slant * lh, g.y * lh) + w0 * boil * 4.0;
            let b = org + vec2<f32>(g.z * lw + (0.5 - g.w) * slant * lh, g.w * lh) + w1 * boil * 4.0;
            let pa = q - a;
            let ba = b - a;
            let t = clamp(dot(pa, ba) / max(dot(ba, ba), 1e-4), 0.0, 1.0);
            // a loaded brush: fat where it lands, thinner as it leaves
            let load = 1.28 - 0.55 * t + 0.25 * vnoise(vec2<f32>(id + seed, t * 3.0));
            let d = length(pa - ba * t) - base * load;
            if (d < best) { best = d; run = t * length(ba) + id * 13.0; }
        }
    }
    return vec2<f32>(best, run);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    var p = uv * CANVAS;
    var h = 0u;
    if (p.x >= 470.0) { h = 1u; }
    if (p.x >= 924.0) { h = 2u; }
    let m = MOUTH[h];
    var q = p - m.xy + vec2<f32>(0.0, f_param(7u));
    if (abs(q.x) > 117.0 || abs(q.y) > 105.0) { return vec4<f32>(0.0); }

    let step = u32(slot(0u).x);
    let w = said(h, step);
    if (w.x < 0) { return vec4<f32>(0.0); }
    let age = select(10.0, slot(0u).y, w.y == 0);
    let bounce = f_param(4u);
    let spring = slot(1u).x * bounce;

    // Follow the sculpt: the letters give a little where the papier-mache turns away.
    let n = surface_normal(uv, 0.008);
    q += vec2<f32>(n.x, -n.y) * 3.0;
    let pose = POSE[h];
    let c = cos(pose.x);
    let s = sin(pose.x);
    q = vec2<f32>(c * q.x + s * q.y, -s * q.x + c * q.y);
    q.y += pose.y * q.x * q.x / (m.z * 0.5);

    // A new word opens like a mouth: a flat slit that springs up past its size.
    let open = 1.0 - exp(-age * 17.0) * cos(age * 23.0) * 0.96;
    let sy = max(open * (1.0 + spring * 0.75), 0.08);
    let sx = clamp(1.0 - spring * 0.18 + 0.18 * exp(-age * 9.0), 0.8, 1.2);
    let hop = (spring * 0.48 + state.onset_mid * bounce * 0.05) * select(0.45, 1.0, w.y == 0);
    let seed = f32(u32(step - min(step, u32(w.y))) % 97u) + f32(h) * 11.0;
    let sd = word_sd(q, u32(w.x), h, vec2<f32>(sx, sy), hop, seed);

    let px = CANVAS.x / max(state.resolution.x, 1.0);
    // Ragged bristle edge tied to the wall, so it reads as paint on the mask.
    let rag = (vnoise(p * 0.55) - 0.5) * 1.1 + (vnoise(p * 0.17 + seed) - 0.5) * 0.9;
    let d = sd.x + rag;
    let ink = 1.0 - smoothstep(-px * 0.8, px * 0.8, d);
    let grain = 0.80 + 0.20 * smoothstep(0.25, 0.7, vnoise(vec2<f32>(sd.y * 0.09, sd.x * 1.1 + seed)));
    // Wet ink soaking into the paper around each stroke, breathing with the bass.
    let glow = f_param(8u) * exp(-max(d, 0.0) / (2.0 + 3.0 * state.audio_low))
             * (0.55 + 0.9 * vnoise(p * 0.13 + vec2<f32>(seed, state.time % 600.0 * 0.6)));
    let tone = select(0.62 - 0.14 * f32(w.y - 1), 1.0, w.y == 0);
    let shade = 0.86 + 0.14 * clamp(dot(n, vec3<f32>(-0.4, 0.55, 0.73)) + 0.25, 0.0, 1.0);
    var light = (ink * grain + (1.0 - ink) * max(glow - 0.03, 0.0) * 0.26) * tone * shade;
    light *= 1.0 + 0.25 * exp(-age * 8.0);
    var col = vec3<f32>(max(light, 0.0) * f_param(9u));
    col = surface_trio(col, uv, 10u);
    return vec4<f32>(col, max(col.r, max(col.g, col.b))) * mask;
}
