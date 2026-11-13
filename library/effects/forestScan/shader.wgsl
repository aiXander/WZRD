fn pcg2d(v0: vec2<u32>) -> vec2<u32> {
    var v = v0 * 1664525u + 1013904223u;
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    v = v ^ (v >> vec2<u32>(16u));
    v.x += v.y * 1664525u; v.y += v.x * 1664525u;
    return v ^ (v >> vec2<u32>(16u));
}
fn hash22(cell: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(pcg2d(vec2<u32>(vec2<i32>(cell)))) * 2.3283064e-10;
}
fn vnoise(p: vec2<f32>) -> f32 {
    let i = floor(p); let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(hash22(i).x, hash22(i + vec2<f32>(1.0, 0.0)).x, u.x),
               mix(hash22(i + vec2<f32>(0.0, 1.0)).x, hash22(i + vec2<f32>(1.0, 1.0)).x, u.x), u.y);
}
fn soft_clip(c: vec3<f32>) -> vec3<f32> { return vec3<f32>(1.0) - exp(-c); }
fn dither_c(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
}
fn out(col: vec3<f32>, mask: f32) -> vec4<f32> {
    let c = col * mask;
    return vec4<f32>(c, max(c.r, max(c.g, c.b)));
}
fn aspect_uv(uv: vec2<f32>) -> vec2<f32> {
    return vec2<f32>(uv.x * state.resolution.x / max(state.resolution.y, 1.0), uv.y);
}
fn region_uv(uv: vec2<f32>) -> vec2<f32> {
    let b = region_bbox();
    return (uv - b.xy) / max(b.zw - b.xy, vec2<f32>(1e-4));
}
// Row tears + jumped macroblocks, re-chopped every step. z = 1 inside a torn piece.
fn glitch_uv(uv: vec2<f32>, amt: f32, step_i: f32, kick: f32) -> vec3<f32> {
    var o = uv;
    var hit = 0.0;
    let row = floor(uv.y * 34.0);
    let h = hash22(vec2<f32>(row, step_i));
    if (h.x < amt * (0.07 + 0.22 * kick)) {
        o.x = o.x + (h.y - 0.5) * 0.18 * amt;
        hit = 1.0;
    }
    let bc = floor(uv * vec2<f32>(12.0, 8.0));
    let hb = hash22(bc + vec2<f32>(step_i * 3.0 + 11.0, step_i));
    if (hb.x < amt * 0.05 * (0.5 + kick)) {
        let jump = hash22(bc + vec2<f32>(5.0, step_i + 7.0)) - vec2<f32>(0.5);
        o = o + jump * vec2<f32>(0.2, 0.12) * amt;
        hit = 1.0;
    }
    return vec3<f32>(o, hit);
}
// The surface-map trio: map, map_mode (Mask / Reveal), map_amount at slots mi, mi+1, mi+2.
fn surface_trio(col: vec3<f32>, uv: vec2<f32>, mi: u32) -> vec3<f32> {
    let amount = f_param(mi + 2u);
    if (amount <= 0.0) { return col; }
    let field = conditioning_field(u32(f_param(mi) + 0.5), uv, 0.004);
    if (u32(f_param(mi + 1u) + 0.5) == 0u) { return col * mix(1.0, field, amount); }
    return col * smoothstep(amount - 0.1, amount, field);
}
fn beat_step(rate: f32, seed: f32) -> f32 {
    return floor((state.time * state.bpm / 60.0 * rate) % 4096.0) + floor(seed * 97.0);
}

// A procedural forest in the region's own 0..1 frame: trunks, a canopy at the top, ferns at the foot.
fn forest(r: vec2<f32>, trees: f32, salt: f32) -> f32 {
    let x = r.x * trees + 0.18 * sin(r.y * 3.0 + salt);
    let tid = floor(x);
    let ht = hash22(vec2<f32>(tid, salt));
    let fx = fract(x) - 0.5 - (ht.x - 0.5) * 0.5;
    let tw = (0.08 + 0.1 * ht.y) * (0.75 + 0.5 * r.y);
    let top = 0.18 + 0.25 * ht.x;
    let trunk = step(abs(fx), tw) * step(top, r.y) * step(ht.y, 0.85);
    let n = 0.6 * vnoise(r * vec2<f32>(trees * 1.3, 7.0) + salt) + 0.4 * vnoise(r * vec2<f32>(trees * 3.1, 17.0) + salt + 5.0);
    let canopyW = 1.0 - smoothstep(0.12, 0.5, r.y);
    let canopy = step(1.0 - 0.5 * canopyW, n + 0.02) * step(0.02, canopyW);
    let ferns = step(0.62, vnoise(r * vec2<f32>(trees * 5.0, 26.0) + salt + 9.0)) * smoothstep(0.82, 0.95, r.y);
    return max(trunk, max(canopy, ferns));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let dots = f_param(0u);
    let trees = f_param(1u);
    let persist = max(f_param(3u), 0.02);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let seed = region_seed();
    let salt = floor(seed * 211.0);
    let step_i = beat_step(rate, seed);
    let a = state.resolution.x / max(state.resolution.y, 1.0);

    // the sweep: left to right across each region, regions cascade in order
    let n = max(f32(region_count()), 1.0);
    var s = fract(i_param(2u) + f32(region_index()) / n * 0.5);
    // glitch: the scanner stutters back a little on some beats
    let hs = hash22(vec2<f32>(step_i, 91.0 + salt));
    if (hs.x < glitch * 0.4) { s = fract(s - hs.y * 0.15 * glitch); }

    let g3 = glitch_uv(uv, glitch, step_i, kick);
    let torn = g3.z > 0.5;
    // a jittered dot grid; every dot reads the forest at its own centre, so it lights whole
    let gp = aspect_uv(g3.xy) * dots;
    let gc = floor(gp);
    let jit = hash22(gc + vec2<f32>(salt, 3.0));
    let ctr = gc + vec2<f32>(0.3) + jit * 0.4;
    let dd = length(gp - ctr);
    let dotm = 1.0 - smoothstep(0.14, 0.3, dd);
    let cuv = vec2<f32>(ctr.x / (dots * a), ctr.y / dots);
    let rc = region_uv(cuv);
    let f = forest(rc, trees, salt);
    let age = fract(s - rc.x);                         // 0 = the scanner just passed
    let vis = exp(-age / persist);
    let hit = exp(-age * 45.0);
    let ru = region_uv(uv);
    let head = exp(-abs(ru.x - s) * (150.0 - 60.0 * kick)) * 0.12;   // the scan line itself, faint

    let ground = dotm * vis * 0.03 * (1.0 - f);        // empty air: the faintest return
    let iG = dotm * f * vis * (0.85 + 0.15 * jit.y);
    let iP = dotm * f * hit * 2.5 + head + dotm * hit * 0.3;
    var cg = c_param(0u).rgb * c_param(0u).rgb;
    var cp = c_param(1u).rgb * c_param(1u).rgb;
    if (torn) { let t = cg; cg = cp; cp = t; }
    var col = cg * (iG + ground) * 1.5 + cp * iP;
    col = surface_trio(col, uv, 8u);
    return out(dither_c(soft_clip(col), uv), mask) * gain;
}

