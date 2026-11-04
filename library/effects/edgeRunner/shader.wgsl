// edgeRunner — a generator: light that traces each region's outline. A thin line sits
// just inside the region's edge with a soft glow falling inward, and comets of light run
// round it, their tails cooling behind them. `cascade` hands the comets from region to
// region in order (window to window along a facade), and a kick sends a pulse both ways
// round every outline from its foot. The classic projection-mapping outline, read from
// the region's own mask, so it fits any shape the pack has.
// Audio: `kick` (the pulse on the low-band onset; 0 = none).
//
// The edge is found by sampling the mask on rings of 8 taps: the share of a ring that
// falls outside gives the distance to a straight edge, d = r·cos(π·share). A small ring
// draws the crisp line; the glow averages three rings (1, 0.7, 0.42 × glow) turned 15°
// apart (smooth, no grain), skipped when a 4-tap probe finds the pixel deep inside. `"bounds": "region"`
// keeps the pass in the region's box.

const TAU: f32 = 6.2831853;
const PI: f32 = 3.14159265;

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
fn oklch(l: f32, c: f32, h: f32) -> vec3<f32> {
    let a = c * cos(h); let b = c * sin(h);
    let x = l + 0.3963377774 * a + 0.2158037573 * b;
    let y = l - 0.1055613458 * a - 0.0638541728 * b;
    let z = l - 0.0894841775 * a - 1.2914855480 * b;
    let m = vec3<f32>(x * x * x, y * y * y, z * z * z);
    return max(vec3<f32>(
         4.0767416621 * m.x - 3.3077115913 * m.y + 0.2309699292 * m.z,
        -1.2684380046 * m.x + 2.6097574011 * m.y - 0.3413193965 * m.z,
        -0.0041960863 * m.x - 0.7034186147 * m.y + 1.7076147010 * m.z), vec3<f32>(0.0));
}
// Share of a ring of 8 taps (radius in pixels, rotated by `rot`) that lies outside the mask.
fn outside(uv: vec2<f32>, radius: f32, rot: f32) -> f32 {
    let px = vec2<f32>(1.0 / max(state.resolution.x, 1.0), 1.0 / max(state.resolution.y, 1.0)) * radius;
    var inside = 0.0;
    for (var k = 0; k < 8; k = k + 1) {
        let a = rot + f32(k) * (TAU / 8.0);
        inside += sample_mask(uv + vec2<f32>(cos(a), sin(a)) * px);
    }
    return 1.0 - inside / 8.0;
}

// Distance to the edge in units of the ring's radius: 0 on it, 1 at or past the ring.
fn edge_dist(share: f32) -> f32 {
    return cos(PI * clamp(share, 0.0, 0.5));
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let width = f_param(0u);
    let glow = f_param(1u);
    let count = round(f_param(2u));
    let speed = f_param(3u);
    let tail = f_param(4u);
    let base = f_param(5u);
    let cascade = f_param(6u);
    let hue = f_param(7u);
    let spectrum = f_param(8u);
    let kick = f_param(9u);
    let gain = f_param(10u);

    // The line and its glow.
    let dc = edge_dist(outside(uv, width, 0.39));
    let core = (1.0 - dc) * (1.0 - dc);
    if (core <= 0.0 && glow < 1.0) { return vec4<f32>(0.0); }
    var halo = 0.0;
    if (glow >= 1.0) {
        let g = vec2<f32>(1.0 / max(state.resolution.x, 1.0), 1.0 / max(state.resolution.y, 1.0)) * glow * 0.7071;
        let probe = sample_mask(uv + g) + sample_mask(uv - g)
                  + sample_mask(uv + vec2<f32>(g.x, -g.y)) + sample_mask(uv + vec2<f32>(-g.x, g.y));
        if (probe < 3.99 || core > 0.0) {
            let d1 = 1.0 - edge_dist(outside(uv, glow, 0.0));
            let d2 = 1.0 - edge_dist(outside(uv, glow * 0.7, 0.2618));
            let d3 = 1.0 - edge_dist(outside(uv, glow * 0.42, 0.5236));
            let dh = (d1 + d2 * d2 + d3 * d3 * d3) / 3.0;
            halo = dh * dh;
        }
    }
    if (core + halo <= 0.0) { return vec4<f32>(0.0); }

    // Where along the outline: the angle round the region's centroid, 0..1.
    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    let rel = (uv - region_centroid()) * vec2<f32>(aspect, 1.0);
    let s = atan2(rel.y, rel.x) / TAU + 0.5;
    let n = max(f32(region_count()), 1.0);
    let order = f32(region_index()) / n;
    let t = (state.time * speed * 0.25) % 4096.0;

    // Comets: `count` heads per outline, tails cooling behind them.
    let q = fract(s * count - t + region_seed() * (1.0 - cascade) - order * cascade);
    let trail = smoothstep(1.0 - tail, 1.0, q);
    let comet = pow(trail, 1.5) * (1.0 - smoothstep(0.985, 1.0, q));
    let hot = smoothstep(0.9, 0.985, q) * (1.0 - smoothstep(0.985, 1.0, q));

    // A kick: a pulse leaves the outline's foot and runs up both sides.
    let ds = abs(fract(s - 0.75 + 0.5) - 0.5);
    let pf = (ds - state.beat_phase * 0.5) * 12.0;
    let pulse = exp(-pf * pf) * state.onset_low * kick;

    let breathe = 0.75 + 0.25 * sin(state.time * 0.7 + region_seed() * TAU);
    let energy = base * breathe + comet * 3.5 + pulse * 1.5;
    let h = hue + spectrum * s * TAU + 0.6 * (1.0 - trail);
    let c_line = oklch(0.78 + 0.18 * hot, 0.15 * (1.0 - 0.8 * hot), h);
    var col = c_line * core * (energy + hot * 1.5) + oklch(0.62, 0.15, h + 0.3) * halo * (base * 0.35 + comet * 0.9 + pulse * 0.6);
    col = vec3<f32>(1.0) - exp(-col * 1.3);
    col = max(col, vec3<f32>(0.0)) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
