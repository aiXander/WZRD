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
fn turbulence(p0: vec2<f32>, t: f32) -> vec2<f32> {
    var p = p0; var f = 2.0;
    var r = mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
    for (var i = 0; i < 5; i = i + 1) {
        let phase = f * (r * p).y + t + f32(i);
        p += 0.7 * vec2<f32>(r[0][0], r[1][0]) * sin(phase) / f;
        r = r * mat2x2<f32>(0.6, -0.8, 0.8, 0.6);
        f *= 1.4;
    }
    return p;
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

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    let scale = f_param(0u);
    let thick = f_param(2u);
    let spores = f_param(3u);
    let glitch = clamp(f_param(4u), 0.0, 1.0);
    let rate = max(f_param(5u), 0.0);
    let kick = f_param(6u) * state.onset_low;
    let gain = f_param(7u);
    let seed = region_seed();
    let ph = (i_param(1u) % 628.318) + seed * 6.283;
    let step_i = floor((state.time * state.bpm / 60.0 * rate) % 4096.0) + floor(seed * 97.0);
    let a = state.resolution.x / max(state.resolution.y, 1.0);

    let g3 = glitch_uv(uv, glitch, step_i, kick);
    let torn = g3.z > 0.5;
    var guv = g3.xy;
    if (torn) {
        let cells = vec2<f32>(a * 80.0, 80.0);
        guv = (floor(guv * cells) + vec2<f32>(0.5)) / cells;
    }

    // two gyroid networks sliced through a slow turbulence: thick hyphae and fine threads
    let p = aspect_uv(guv) * scale + vec2<f32>(seed * 11.0, seed * 5.0);
    let w = turbulence(p, ph * 0.6);
    let q = vec3<f32>(w * 6.5, ph * 0.35);
    let g = dot(sin(q), cos(q.yzx));
    let q2 = vec3<f32>(w.yx * 11.0 + vec2<f32>(3.1, 1.3), ph * 0.27 + 1.7);
    let g2 = dot(sin(q2), cos(q2.yzx));
    let fw = max(fwidth(g), 1e-4);
    let fw2 = max(fwidth(g2), 1e-4);
    if (mask <= 0.0) { return vec4<f32>(0.0); }

    let wa = select(fw * thick, 0.07, torn);
    let wb = select(fw2 * thick * 0.7, 0.05, torn);
    let lineA = 1.0 - smoothstep(0.0, 1.0, abs(g) / wa);
    let lineB = 1.0 - smoothstep(0.0, 1.0, abs(g2) / wb);
    let halo = max(exp(-abs(g) / (wa * 5.0)) - 0.15, 0.0);
    // spore nodes where the two networks cross
    let node = exp(-(g * g) / (wa * wa * 5.0) - (g2 * g2) / (wb * wb * 5.0));
    // nutrient pulses running along the hyphae
    let flow = 0.5 + 0.5 * sin(w.x * 2.7 + w.y * 1.9 - ph * 5.0);
    let pulse = flow * flow * flow * flow;
    // the network breathes: patches of the wall come and go
    let patchy = smoothstep(0.3, 0.75, vnoise(p * 0.35 + vec2<f32>(ph * 0.08, -ph * 0.05)));
    // a kick travels out from the region's centre and lights the hyphae pink
    let r = length((uv - region_centroid()) * vec2<f32>(a, 1.0));
    let ring = exp(-abs(r - state.beat_phase * 0.9) * 12.0) * kick;

    let iG = (lineA + 0.3 * halo) * (0.3 + 1.2 * pulse) * (0.2 + 0.8 * patchy);
    let iP = lineB * 0.8 * patchy * patchy + node * spores * 2.4 * (0.35 + 0.65 * patchy) + lineA * ring * 1.6;
    var cg = c_param(0u).rgb * c_param(0u).rgb;
    var cp = c_param(1u).rgb * c_param(1u).rgb;
    if (torn) { let t = cg; cg = cp; cp = t; }
    var col = cg * iG * 1.6 + cp * iP * 1.4;
    if (torn) { col *= 0.75 + 0.25 * sin(uv.y * state.resolution.y * 3.14159); }

    col = surface_trio(col, uv, 8u);
    return out(dither_c(soft_clip(col), uv), mask) * gain;
}