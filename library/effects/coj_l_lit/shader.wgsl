// coj_l_lit: Live light on any picture: heads take turns, a lamp, or only eyes
// Floats: 0 speed, 1 mode, 2 dim, 3 model, 4 size, 5 soft, 6 kick, 7 gain, 8 map, 9 map_mode, 10 map_amount. Colours: .
// The first part (bake, lamps, cast shadows, lids, kick) is the same text in every coj_l_ shader.
#import clip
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
    if (kind != 1 && cov < 0.01) {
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
    o.head = step(0.5, s.b);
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
// The three take turns; slots 56-58 are their lamps, up at once, down a little slower. Slot 60: how far the kicks pushed the moving lamp.
fn turn_of(k: u32) -> u32 {            // 0 2 1 0 1 2
    let i = k % 6u;
    if (i == 0u || i == 3u) { return 0u; }
    if (i == 1u || i == 5u) { return 2u; }
    return 1u;
}
fn tick(i: u32) -> vec4<f32> {
    if (i >= 61u) { return clock_slots(i); }
    let s = slot(61u);
    if (i == 60u) { return vec4<f32>((slot(60u).x + swell() * state.dt * 1.6) % 6283.1853, 0.0, 0.0, 0.0); }
    if (i < 56u || i > 58u) { return vec4<f32>(0.0); }
    let to = select(0.0, 1.0, turn_of(u32(s.y)) == i - 56u);
    let v = slot(i).x;
    if (slots_age() == 0u) { return vec4<f32>(to, 0.0, 0.0, 0.0); }
    let up = select(3.2, 30.0, s.z > 0.5);
    return vec4<f32>(v + (to - v) * (1.0 - exp(-state.dt * select(up * 0.4, up, to > v))), 0.0, 0.0, 0.0);
}
fn middle(h: u32) -> vec2<f32> { return select(select(vec2<f32>(1060.0, 310.0), vec2<f32>(680.0, 330.0), h == 1u), vec2<f32>(300.0, 335.0), h == 0u); }
// Light on the plaster from l, 0..1, mixed with flat light by model.
fn modelled(a: Pt, l: vec3<f32>, model: f32, soft: f32) -> f32 {
    if (model <= 0.0) { return 1.0; }
    let v = smoothstep(0.12, 0.88, on_head(a, l, 0.0, 0.1)) * mix(1.0, own_shadow(a, l, 3.0 + 14.0 * soft), 0.9);
    return mix(1.0, v, model);
}
fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let base = fx_in(uv);
    if (max(base.r, max(base.g, base.b)) < 0.0004) { return vec4<f32>(0.0, 0.0, 0.0, base.a) * mask; }
    let mode = u32(f_param(1u) + 0.5);
    let model = f_param(3u);
    let size = f_param(4u);
    let soft = f_param(5u);
    let kick = swell();
    var a = point(uv, 1.0 + 0.9 * model);
    let on = a.head > 0.0;
    let h = head_of(a.p.x);
    var lit = 0.0;                     // 0 = the dark level, 1 = the picture as it is
    if (mode == 0u) {
        // Turns: one lamp per head, close and from the side it is seen coming from.
        for (var j = 0u; j < 3u; j++) {
            if (on && j != h) { continue; }
            let e = slot(56u + j).x;
            if (e < 0.003) { continue; }
            let c = middle(j);
            let r = 235.0 * size;
            let pool = 1.0 - smoothstep(r * (1.0 - 0.75 * soft), r * (1.0 + 0.5 * soft) + 2.0, length((a.p - c) * vec2<f32>(0.9, 1.0)));
            if (on) {
                let sway = sin(i_param(0u) * 0.8 + f32(j) * 2.0);
                let side = select(1.0, -1.0, j == 2u);
                lit = e * pool * modelled(a, vec3<f32>(c + vec2<f32>(side * (210.0 + 60.0 * sway), -190.0), 230.0), model, soft);
            } else { lit = max(lit, e * pool); }
        }
        lit *= 0.9 + 0.1 * kick;
    } else if (mode == 1u) {
        // Lamp: it goes round the three heads; below, beside, above.
        let w = i_param(0u) * TAU / 18.0 + slot(60u).x;
        let l = vec3<f32>(688.0 - 600.0 * cos(w), 350.0 + 360.0 * sin(w), 245.0);
        let d = length(a.p - l.xy) / (680.0 * size);
        let pool = exp(-0.8 * d * d);
        if (on) { lit = pool * modelled(a, l, model, soft); }
        else { lit = pool * (1.0 - thrown(a.p, l, 1.0 + 14.0 * soft) * model); }
        lit = min(lit * (1.12 + 0.35 * kick), 1.0);
    } else {
        // Eyes and mouths: small lights on the features only; each kick the next head opens wide.
        if (on) {
            let mine = slot(56u + h).x;
            let breath = 0.5 + 0.5 * sin(i_param(0u) * 0.9 + f32(h) * 2.1);
            let open = size * (1.0 + 0.07 * breath + 0.42 * kick * mine);
            let q = 0.05 + 0.55 * soft;
            var near = 9.0;
            let first = select(select(3u, 1u, h == 1u), 0u, h == 0u);
            for (var j = first; j < first + select(2u, 1u, h == 0u); j++) {
                let e = eye_n(j);
                near = min(near, length(a.p - e.xy) / (e.z * 1.18 * (1.0 + (open - 1.0) * 0.6)));
            }
            let m = mouth_n(h);
            let mz = select(m.zw * vec2<f32>(1.05, 1.45), m.zw * 1.06, h == 2u);
            near = min(near, length((a.p - m.xy) / (mz * open)));
            let glow = 1.0 - smoothstep(1.0 - q * 0.5, 1.0 + q, near);
            let v = modelled(a, vec3<f32>(middle(h) + vec2<f32>(120.0, 260.0), 260.0), model * 0.5, soft);
            lit = glow * v * mix(0.46 + 0.12 * breath, 1.0, mine);
        }
    }
    // The dark is a fraction of the picture's own light, so its colours stay its own; nothing is lit beyond the picture.
    let dark = pow(f_param(2u) * select(1.0, 0.6, mode == 2u), 2.2);
    let level = mix(dark, 1.0, pow(clamp(lit, 0.0, 1.0), select(1.7, 1.35, mode == 1u)));
    let col = surface_trio(base.rgb * level, uv, 8u) * f_param(7u);
    return vec4<f32>(max(col, vec3<f32>(0.0)), base.a) * mask;
}
