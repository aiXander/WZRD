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

// One spore's light at the pixel for one ghost time tk: cell c, its hashes h / h2, glitched
// or not, at size sz.
fn spore_light(base: vec2<f32>, tk: f32, c: vec2<f32>, h: vec2<f32>, h2: vec2<f32>, gl: bool, sz: f32) -> f32 {
    let q = base + vec2<f32>(0.0, tk);
    let pos = c + vec2<f32>(0.5) + 0.32 * vec2<f32>(sin(tk * (0.9 + h2.x) + h.y * 6.283),
                                                 cos(tk * (0.7 + h2.y) + h.x * 6.283));
    var d = q - pos;
    if (gl) { d.x += (h2.y - 0.5) * 0.9; }
    let dist = select(length(d), max(abs(d.x), abs(d.y)) * 1.25, gl);
    let r = 0.05 * sz * (0.55 + 0.9 * h2.x);
    let core = 1.0 - smoothstep(r * 0.35, r, dist);
    let glow = max(exp(-dist / (r * 1.6)) - 0.08, 0.0) * 0.45;
    return core + glow;
}

// The spore field at t and, with `trail`, its two ghosts (t − 0.07 at 0.8× size, t − 0.14
// at 0.6×) in one pass over the cells: the hashes and the twinkle depend only on the cell,
// so each is computed once; only the positions use the ghost's own t. A spore sits within
// 0.5 ± 0.32 of its cell and lights nothing past 4.05 r (glow's −0.08 clamp; core ends at
// r ≤ 0.0725 size), so only cell rows within that reach of q.y can light the pixel: two
// rows at any dial (size ≤ 2) instead of each ghost's own three. x keeps three columns (a
// glitched spore jumps sideways up to 0.45). Cells out of reach add exact zeros, so the sums
// are the old three 3×3 sums. xy = the field, zw = ghost 1, and ghost 2 in `ghost2`;
// each green part, pink part (colours applied by the caller).
struct Spores { field: vec4<f32>, ghost2: vec2<f32> }
fn spore_fields(base: vec2<f32>, t: f32, fill: f32, size: f32, glitch: f32, step_i: f32, salt: f32,
                trail: bool) -> Spores {
    let q0y = base.y + t;
    let cx = floor(base.x);
    let reach = 0.3 * size;
    // rows whose spores (y in [j + 0.18, j + 0.82]) come within reach of q.y in
    // [q0.y − 0.14, q0.y] (just q0.y without the trail)
    let lo_y = select(q0y, q0y - 0.14, trail);
    let j0 = i32(floor(lo_y - 0.82 - reach)) + 1;
    let j1 = i32(ceil(q0y + reach - 0.18)) - 1;
    var a0 = vec2<f32>(0.0);
    var a1 = vec2<f32>(0.0);
    var a2 = vec2<f32>(0.0);
    for (var j = j0; j <= j1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let c = vec2<f32>(cx + f32(i), f32(j));
            let h = hash22(c + vec2<f32>(salt, salt * 0.37));
            if (h.x > fill) { continue; }
            let h2 = hash22(c + vec2<f32>(17.0 + salt, 3.0));
            // glitched spores turn into square pixels that jump sideways
            let gl = hash22(c + vec2<f32>(step_i * 1.7, 29.0)).x < glitch * 0.35;
            let tw = 0.45 + 0.55 * (0.5 + 0.5 * sin(state.time * (1.5 + 3.0 * h2.y) + h.y * 40.0));
            let pink = (h2.y > 0.6) != gl;
            let e0 = spore_light(base, t, c, h, h2, gl, size) * tw;
            a0 += select(vec2<f32>(e0, 0.0), vec2<f32>(0.0, e0), pink);
            if (trail) {
                let e1 = spore_light(base, t - 0.07, c, h, h2, gl, size * 0.8) * tw;
                let e2 = spore_light(base, t - 0.14, c, h, h2, gl, size * 0.6) * tw;
                a1 += select(vec2<f32>(e1, 0.0), vec2<f32>(0.0, e1), pink);
                a2 += select(vec2<f32>(e2, 0.0), vec2<f32>(0.0, e2), pink);
            }
        }
    }
    return Spores(vec4<f32>(a0, a1), a2);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let density = f_param(0u);
    let fill = clamp(f_param(2u), 0.0, 1.0);
    let trail = clamp(f_param(3u), 0.0, 1.0);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let seed = region_seed();
    let t = (i_param(1u) % 2048.0) + seed * 37.0;
    let step_i = beat_step(rate, seed);
    let size = 1.0 + 0.5 * kick;

    let base = aspect_uv(uv) * density;
    let salt = floor(seed * 523.0);
    // two faint ghosts behind each spore: a short trail as they rise
    let sp = spore_fields(base, t, fill, size, glitch, step_i, salt, trail > 0.0);
    var acc = sp.field.xy;
    if (trail > 0.0) {
        acc += sp.field.zw * 0.4 * trail;
        acc += sp.ghost2 * 0.18 * trail;
    }
    let cg = c_param(0u).rgb * c_param(0u).rgb;
    let cp = c_param(1u).rgb * c_param(1u).rgb;
    var col = (cg * acc.x + cp * acc.y) * (1.4 + 0.8 * kick);
    col = surface_trio(col, uv, 8u);
    return out(dither_c(soft_clip(col), uv), mask) * gain;
}
