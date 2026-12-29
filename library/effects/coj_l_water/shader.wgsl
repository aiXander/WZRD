// coj_l_water: The bay under water: a net of light bends over every face
// Floats: 0 speed, 1 size, 2 soft, 3 shadow, 4 relief, 5 bend, 6 kick, 7 gain, 8 map, 9 map_mode, 10 map_amount. Colours: 0 deep, 1 light.
// The first part (bake, lamps, cast shadows, lids, kick) is the same text in every coj_l_ shader.
#import hash
#import maps
#import light
const CANVAS: vec2<f32> = vec2<f32>(1376.0, 768.0);
const TAU: f32 = 6.2831853;
const WHITE: vec3<f32> = vec3<f32>(1.0);

// ---- the wall, baked once: rg = surface normal (y down), b = height of a head in px (+1) or -1 wood, -2 curtain, -3 ceiling, 0 nothing; a = head coverage
fn head_of(x: f32) -> u32 { return select(select(2u, 1u, x < 924.0), 0u, x < 470.0); }
fn kind_at(p: vec2<f32>) -> i32 {      // 0 nothing or glass, 1 head, 2 wood, 3 curtain, 4 ceiling
    let c = conditioning(MAP_REGIONS_COLOR, (floor(p) + 0.5) / CANVAS, 0.0).rgb;
    if (c.r + c.g + c.b < 0.3) { return 0; }
    if (length(c - vec3<f32>(0.643, 1.0, 0.149)) < 0.12 || length(c - vec3<f32>(0.776, 0.114, 0.694)) < 0.12 || length(c - vec3<f32>(0.149, 1.0, 0.855)) < 0.12) { return 1; }
    if (length(c - vec3<f32>(1.0, 0.149, 0.149)) < 0.12) { return 2; }
    if (length(c - vec3<f32>(0.114, 0.310, 0.776)) < 0.12) { return 3; }
    if (length(c - vec3<f32>(0.776, 0.475, 0.114)) < 0.12) { return 4; }
    return 0;
}
fn eye_n(j: u32) -> vec3<f32> {        // the five eyes: centre, radius
    if (j == 0u) { return vec3<f32>(302.0, 283.0, 25.0); }
    if (j == 1u) { return vec3<f32>(636.0, 320.0, 22.0); }
    if (j == 2u) { return vec3<f32>(716.0, 320.0, 22.0); }
    if (j == 3u) { return vec3<f32>(1025.0, 265.0, 16.0); }
    return vec3<f32>(1074.0, 265.0, 19.0);
}
fn mouth_n(h: u32) -> vec4<f32> {      // centre, half width, half height
    if (h == 0u) { return vec4<f32>(296.0, 424.0, 40.0, 17.0); }
    if (h == 1u) { return vec4<f32>(690.0, 468.0, 29.0, 14.0); }
    return vec4<f32>(1060.0, 392.0, 34.0, 45.0);
}
fn features_z(p: vec2<f32>) -> f32 {   // eyeballs and lips stand proud
    var z = 0.0;
    for (var j = 0u; j < 5u; j++) {
        let e = eye_n(j);
        let q = length(p - e.xy) / e.z;
        z += 13.0 * sqrt(max(1.0 - q * q, 0.0)) * e.z / 22.0;
    }
    for (var h = 0u; h < 2u; h++) {
        let m = mouth_n(h);
        let q = length((p - m.xy) / (m.zw * vec2<f32>(1.12, 1.35)));
        z += 6.0 * exp(-pow((q - 1.0) / 0.3, 2.0));
    }
    return z;
}
fn post_n(p: vec2<f32>) -> vec3<f32> { // round posts and beam: normal.xy, 1 when on one
    let lo = p.y >= 455.0;
    var e = vec2<f32>(0.0, select(110.6 - 0.012 * p.y, 109.4 - 0.0126 * p.y, lo));
    if (p.x > 300.0) { e = select(vec2<f32>(430.9 - 0.0246 * p.y, 533.0 - 0.0097 * p.y), vec2<f32>(433.3 - 0.0103 * p.y, 529.3 - 0.004 * p.y), lo); }
    if (p.x > 690.0) { e = select(vec2<f32>(844.0 - 0.0081 * p.y, 956.0), vec2<f32>(837.8 + 0.01 * p.y, 945.0 + 0.0082 * p.y), lo); }
    if (p.x > 1120.0) { e = select(vec2<f32>(1277.0, 1376.0), vec2<f32>(1271.6 + 0.0122 * p.y, 1376.0), lo); }
    if (p.x >= e.x - 1.0 && p.x <= e.y + 1.0) { return vec3<f32>(clamp((p.x - e.x) / (e.y - e.x) * 2.0 - 1.0, -1.0, 1.0) * 0.94, 0.0, 1.0); }
    let x = (p.x - 688.0) / 688.0;
    let mid = 450.0 + 1.4 * x + 11.5 * x * x + 7.9 * x * x * x * x;
    return vec3<f32>(0.0, clamp((p.y - mid) / 26.0, -1.0, 1.0) * 0.9, step(abs(p.y - mid), 60.0));
}
fn prepare(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CANVAS;
    var cov = 0.0;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
        cov += select(0.0, 1.0, kind_at(p + vec2<f32>(f32(i), f32(j))) == 1) * (2.0 - abs(f32(i))) * (2.0 - abs(f32(j))) / 16.0;
    } }
    let kind = kind_at(p);
    if (kind != 1) {
        if (kind == 2) {
            let w = post_n(p);
            return vec4<f32>(w.xy, -w.z, cov);
        }
        return vec4<f32>(0.0, 0.0, select(select(0.0, -3.0, kind == 4), -2.0, kind == 3), cov);
    }
    // Height and slope of the plaster: the show's depth map, fitted over the head's own pixels only, so its outline keeps no false step.
    let h = head_of(p.x);
    let lim = select(select(vec2<f32>(0.589, 0.812), vec2<f32>(0.491, 0.798), h == 1u), vec2<f32>(0.557, 0.846), h == 0u);
    var sw = 0.0; var sz = 0.0; var sx = vec2<f32>(0.0); var sxz = vec2<f32>(0.0); var sxx = vec2<f32>(0.0);
    var sg = 0.0; var sxg = vec2<f32>(0.0);
    for (var j = -5; j <= 5; j++) { for (var i = -5; i <= 5; i++) {
        let o = vec2<f32>(f32(i), f32(j)) * 1.5;
        if (kind_at(p + o) != 1) { continue; }
        let q = (p + o) / CANVAS;
        let d = surface_depth(q, 0.0);
        let w = exp(-dot(o, o) / 18.0) * smoothstep(lim.x - 0.09, lim.x - 0.03, d);
        let z = clamp((d - lim.x) / (lim.y - lim.x), -0.2, 1.15) * 62.0;
        let lit = surface_lit(q, 0.0);
        let g = sqrt(max(max(lit.r, max(lit.g, lit.b)), 0.0));
        sw += w; sz += w * z; sx += w * o; sxz += w * o * z; sxx += w * o * o; sg += w * g; sxg += w * o * g;
    } }
    sw = max(sw, 1e-3);
    let mx = sx / sw;
    let vx = max(sxx / sw - mx * mx, vec2<f32>(1.0));
    var g = (sxz / sw - mx * sz / sw) / vx;
    let photo = (sxg / sw - mx * sg / sw) / vx * 255.0 * 0.05;
    // The head curves away toward its outline.
    var b = 0.0; var bg = vec2<f32>(0.0); var bw = 0.0;
    for (var j = -8; j <= 8; j++) { for (var i = -8; i <= 8; i++) {
        let o = vec2<f32>(f32(i), f32(j)) * 2.6;
        let w = exp(-dot(o, o) / 162.0);
        let m = select(0.0, 1.0, kind_at(p + o) == 1);
        bw += w; b += w * m; bg += w * m * o / 81.0;
    } }
    b /= bw; bg /= bw;
    let rise = clamp(b * 2.0 - 0.96, 0.03, 1.0);
    g += bg * 16.0 / sqrt(rise);
    let f0 = features_z(p);
    g += vec2<f32>(features_z(p + vec2<f32>(1.0, 0.0)) - features_z(p - vec2<f32>(1.0, 0.0)), features_z(p + vec2<f32>(0.0, 1.0)) - features_z(p - vec2<f32>(0.0, 1.0))) * 0.5;
    g = clamp(g, vec2<f32>(-2.5), vec2<f32>(2.5)) - clamp(photo, vec2<f32>(-0.5), vec2<f32>(0.5));
    let l = sqrt(dot(g, g) + 1.0);
    return vec4<f32>(-g / l, 1.0 + max(sz / sw + 16.0 * sqrt(rise) + f0, 0.0), cov);
}

// ---- light
struct Pt { p: vec2<f32>, z: f32, n: vec3<f32>, head: f32, bay: f32, bay_n: vec3<f32>, kind: f32 }
fn point(uv: vec2<f32>, relief: f32) -> Pt {
    let s = sample_prepared(uv, 0.0);
    var o: Pt;
    o.p = uv * CANVAS;
    o.z = max(s.b - 1.0, 0.0);
    let nz = sqrt(max(1.0 - dot(s.rg, s.rg), 0.02));
    o.n = normalize(vec3<f32>(s.rg * relief, nz));
    o.head = s.a * step(0.5, s.b);
    o.bay = clamp(-s.b, 0.0, 1.0);
    o.bay_n = vec3<f32>(s.rg, nz);
    o.kind = -s.b;      // 1 wood, 2 curtain, 3 ceiling
    return o;
}
// A lamp at l (canvas px, z in front of the wall) on a head: soft body plus a plaster shine.
fn on_head(a: Pt, l: vec3<f32>, wrap: f32, shine: f32) -> f32 {
    let d = normalize(l - vec3<f32>(a.p, a.z));
    let h = normalize(d + vec3<f32>(0.0, 0.0, 1.0));
    return clamp((dot(a.n, d) + wrap) / (1.0 + wrap), 0.0, 1.0) + shine * pow(clamp(dot(a.n, h), 0.0, 1.0), 20.0) * smoothstep(-0.1, 0.2, dot(a.n, d));
}
fn on_bay(a: Pt, l: vec3<f32>) -> f32 {
    return clamp(dot(a.bay_n, normalize(l - vec3<f32>(a.p, 0.0))) + 0.05, 0.0, 1.0);
}
// The shadow a head throws on the bay behind it: its real outline, blown up from the lamp. soft in px.
fn thrown(p: vec2<f32>, l: vec3<f32>, soft: f32) -> f32 {
    let k = (l.z - 105.0) / l.z;
    return outline_at(l.xy + (p - l.xy) * k, soft);
}
fn outline_at(q: vec2<f32>, soft: f32) -> f32 {
    let o = log2(max(soft, 1.0));
    let f = floor(o);
    let u = q / CANVAS;
    return clamp(mix(sample_prepared(u, exp2(f) / CANVAS.y).a, sample_prepared(u, exp2(f + 1.0) / CANVAS.y).a, o - f), 0.0, 1.0);
}
// A nose, brow or lip in the way of the lamp: a short march over the head's own height.
fn own_shadow(a: Pt, l: vec3<f32>, soft: f32) -> f32 {
    let to = l - vec3<f32>(a.p, a.z);
    let far = clamp((98.0 - a.z) / max(to.z, 30.0), 0.0, 1.0);
    let far2 = min(far, 95.0 / max(length(to.xy), 1.0));
    let jit = blue_noise(a.p).x;
    var s = 1.0;
    for (var i = 0; i < 8; i++) {
        let t = far2 * (f32(i) + 0.4 + 0.6 * jit) / 8.0;
        let q = sample_prepared((a.p + to.xy * t) / CANVAS, 0.0);
        let over = (q.b - 1.0) * step(0.6, q.a) - (a.z + to.z * t);
        s = min(s, 1.0 - smoothstep(1.5, 5.0 + soft, over));
    }
    return s;
}
// Brightness 0..1.4 along one colour: dark tint, the colour, toward white. Display space.
fn ramp(v: f32, c: vec3<f32>) -> vec3<f32> {
    let x = clamp(v / 0.55, 0.0, 1.0);
    return mix(c * x * (0.55 + 0.45 * x), WHITE, 0.85 * smoothstep(0.6, 1.45, v));
}

// ---- eyelids and mouths
fn lids(x: f32, op: f32) -> vec3<f32> {        // upper edge, lower edge, crease
    let b = max(1.0 - x * x, 0.0);
    let k = pow(b, 0.75) * op;
    return vec3<f32>(0.42 * b - 1.05 * k, 0.42 * b + 0.12 * k, 0.42 * b);
}
// Closed lids are a dark crease; opened by op, a slit of light whose core looks along gaze (-1..1).
fn eye(col: vec3<f32>, p: vec2<f32>, j: u32, op: f32, gaze: vec2<f32>, hot: vec3<f32>, light: f32) -> vec3<f32> {
    let e = eye_n(j);
    let q = (p - e.xy) / e.z;
    if (abs(q.x) > 1.6 || abs(q.y) > 1.6) { return col; }
    let l = lids(q.x, op);
    let wide = 1.0 - smoothstep(0.95, 1.05, abs(q.x));
    let seen = min(op * 5.0, 1.0);
    let crease = exp(-pow((q.y - l.z) / 0.085, 2.0)) * (1.0 - seen) + max(exp(-pow((q.y - l.x + 0.07) / 0.09, 2.0)), exp(-pow((q.y - l.y - 0.06) / 0.07, 2.0)) * 0.7) * seen;
    var c = col * (1.0 - 0.93 * crease * wide);
    if (op < 0.01) { return c; }
    let px = 1.2 / e.z;
    let a = clamp((q.y - l.x) / px + 0.5, 0.0, 1.0) * clamp((l.y - q.y) / px + 0.5, 0.0, 1.0) * wide;
    let r = length(q - vec2<f32>(0.5 * gaze.x, 0.42 - 0.46 * op + 0.25 * gaze.y));
    let core = 1.0 - smoothstep(0.34, 0.42, r);
    let f = mix(hot * vec3<f32>(0.62, 0.45, 0.4), mix(hot, WHITE, 0.75 * exp(-pow(r / 0.27, 4.0))), core);
    c = mix(c, f * light, a);
    return c + hot * 0.4 * light * op * exp(-(q.x * q.x + q.y * q.y * 1.4) / 0.8) * (1.0 - a);
}
fn shut_mouth(col: vec3<f32>, p: vec2<f32>, h: u32, dark: f32) -> vec3<f32> {
    let m = mouth_n(h);
    let q = (p - m.xy) / m.zw;
    if (h == 2u) { return col * (1.0 - dark * (1.0 - smoothstep(0.95, 1.03, length(q)))); }
    let y = 0.15 * max(1.0 - q.x * q.x, 0.0);
    return col * (1.0 - 0.85 * exp(-pow((q.y - y) / 0.11, 2.0)) * (1.0 - smoothstep(0.95, 1.05, abs(q.x))));
}

// ---- the music. Slot 63: (seconds since the last kick, count, last onset, 0), at most about 170 a minute.
// Slot 62: a swell that follows it, up in 50 ms, gone in half a second, never a jump.
// Slot 61: the step: (seconds since, count, 1 = a kick made it, seconds without kicks). Kicks lead; without them, or with kick at 0, its own clock.
fn clock_slots(i: u32) -> vec4<f32> {
    let k = slot(63u);
    if (i == 63u) {
        if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 1.0, 0.0); }
        let hit = state.onset_low > 0.2 && state.onset_low > k.z + 0.05 && k.x > 0.34;
        return vec4<f32>(select(k.x + state.dt, 0.0, hit), k.y + select(0.0, 1.0, hit), state.onset_low, 0.0);
    }
    if (i == 62u) {
        let up = k.x < 0.07;
        return vec4<f32>(mix(slot(62u).x, select(0.0, 1.0, up), 1.0 - exp(-state.dt * select(6.5, 38.0, up))), 0.0, 0.0, 0.0);
    }
    if (i == 61u) {
        let s = slot(61u);
        let rate = max(f_param(0u), 0.0);
        let kicked = k.x == 0.0 && f_param(6u) > 0.0;
        let quiet = select(s.w + state.dt, 0.0, kicked);
        let by_kick = kicked && s.x * rate > 0.33;
        let by_clock = (quiet > 1.6 || f_param(6u) <= 0.0) && s.x * rate > 2.6;
        if (by_kick || by_clock) { return vec4<f32>(0.0, (s.y + 1.0) % 840.0, select(0.0, 1.0, by_kick), quiet); }
        return vec4<f32>(s.x + state.dt, s.y, s.z, quiet);
    }
    return vec4<f32>(0.0);
}
fn swell() -> f32 { return slot(62u).x * f_param(6u); }
// Display-space colour to the projector, with the map trio and the gain.
fn send(col: vec3<f32>, uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let c = pow(clamp(col, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
    return out(max(dither(surface_trio(c, uv, 8u), uv) * f_param(7u), vec3<f32>(0.0)), mask);
}

// ---- this piece
// Slots 50-52: the last three drops: (seconds since, x, y).
fn tick(i: u32) -> vec4<f32> {
    if (i >= 61u) { return clock_slots(i); }
    if (i < 50u || i > 52u) { return vec4<f32>(0.0); }
    let s = slot(i);
    if (slots_age() == 0u) { return vec4<f32>(99.0, 0.0, 0.0, 0.0); }
    let k = slot(61u);
    let n = u32(k.y);
    if (k.x == 0.0 && n % 3u == i - 50u) {
        let m = mouth_n((n * 2u) % 3u);
        return vec4<f32>(0.0, m.x, m.y - 90.0, k.z);
    }
    return vec4<f32>(s.x + state.dt, s.y, s.z, s.w);
}
// Light through moving water: the bright seams between slowly circling cells.
fn net(q: vec2<f32>, t: f32, salt: vec2<f32>, w: f32) -> f32 {
    let g = floor(q);
    var f1 = 9.0; var f2 = 9.0;
    for (var j = -1; j <= 1; j++) { for (var i = -1; i <= 1; i++) {
        let c = g + vec2<f32>(f32(i), f32(j));
        let r = hash22(c + salt);
        let ph = TAU * r.x + t * (0.5 + 0.9 * r.y) * select(-1.0, 1.0, r.y > 0.5);
        let d = c + 0.5 + 0.36 * vec2<f32>(cos(ph), sin(ph)) - q;
        let l = dot(d, d);
        if (l < f1) { f2 = f1; f1 = l; } else { f2 = min(f2, l); }
    } }
    let e = sqrt(f2) - sqrt(f1);
    return 0.16 + exp(-e / w) + 0.35 * exp(-e / (w * 3.0));
}
// The net is drawn once at half size and read where each surface bends it: a quarter of the cost.
fn update(uv: vec2<f32>) -> vec4<f32> {
    let p = uv * CANVAS;
    let t = i_param(0u);
    let an = t * 0.39;
    let z = 1.0 / f_param(1u);
    let w = 0.06 + 0.17 * f_param(2u);
    let n = net(vec2<f32>(p.x / 58.0 + 0.35 * sin(p.y / 60.0 + an), p.y / 58.0 + 0.3 * sin(p.x / 75.0 - an)) * z, t, vec2<f32>(7.0, 3.0), w)
        * net(vec2<f32>(p.x / 84.0 + 0.3 * sin(p.y / 80.0 - an), p.y / 84.0 + 0.3 * sin(p.x / 95.0 + an)) * z, t * 0.8, vec2<f32>(91.0, 40.0), w * 1.2);
    return vec4<f32>(clamp(n * 1.15, 0.0, 1.35), 0.0, 0.0, 0.0);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let a = point(uv, f_param(4u));
    if (a.head + a.bay < 0.01) { return vec4<f32>(0.0); }
    let t = i_param(0u);
    let an = t * 0.39;
    var p = a.p + vec2<f32>(0.9, -0.7) * a.z * f_param(5u) * step(0.5, a.head);
    // Every drop sends one ring through the net.
    var crest = 0.0;
    for (var i = 50u; i < 53u; i++) {
        let s = slot(i);
        if (s.x > 2.2) { continue; }
        let v = p - s.yz;
        let d = length(v);
        let x = (d - 40.0 - 520.0 * s.x) / 34.0;
        let amp = exp(-x * x) * exp(-s.x * 1.5) * f_param(6u) * smoothstep(0.0, 0.08, s.x);
        crest += amp;
        p -= v / max(d, 1.0) * x * amp * 30.0;
    }
    let n = sample_feedback(clamp(p / CANVAS, vec2<f32>(0.002), vec2<f32>(0.998))).r;
    // The pool's lamp lies on the bottom: it lights the chins and throws the heads upward.
    let l = vec3<f32>(688.0 + 330.0 * sin(an * 0.61), 860.0, 640.0);
    let sw = 0.55 + 0.45 * sin(a.p.x / 260.0 - 2.0 * an * 0.5);
    let deep = c_param(0u).rgb;
    let bright = c_param(1u).rgb;
    var col = vec3<f32>(0.0);
    if (a.bay > 0.0) {
        let sh = thrown(a.p, l, 3.0 + 12.0 * f_param(2u)) * f_param(3u);
        let v = on_bay(a, l);
        let k = (n * (0.5 + 0.7 * v) * (0.65 + 0.45 * sw) + 0.7 * crest) * (1.0 - 0.94 * sh);
        col = (ramp(0.13 - 0.05 * sh, deep) + ramp(k * 0.74, mix(deep, bright, clamp(k * 1.3, 0.0, 1.0)))) * a.bay * select(0.85, 1.0, a.kind < 1.5);
    }
    if (a.head > 0.0) {
        let own = mix(1.0, own_shadow(a, l, 10.0), 0.6 * f_param(3u));
        let v = (0.65 * on_head(a, l, 0.15, 0.35) + 0.35 * on_head(a, vec3<f32>(688.0, -200.0, 420.0), 0.1, 0.3)) * own;
        let k = n * (0.62 + 0.95 * v) * (0.75 + 0.35 * sw) + 0.6 * crest * (0.4 + v);
        var h = ramp(0.42 * v + 0.04, deep) + ramp(k, mix(deep, bright, clamp(k * 1.3, 0.0, 1.0)));
        let hd = head_of(a.p.x);
        let first = select(select(3u, 1u, hd == 1u), 0u, hd == 0u);
        for (var j = first; j < first + select(2u, 1u, hd == 0u); j++) { h = eye(h, a.p, j, 0.0, vec2<f32>(0.0), deep, 0.0); }
        col += shut_mouth(h, a.p, hd, 0.7) * a.head;
    }
    return send(col, uv, mask);
}
