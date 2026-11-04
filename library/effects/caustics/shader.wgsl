// caustics — a generator: sunlight refracted through moving water and thrown onto
// the wall as a living net of thin bright lines over black. Two nets at different
// depths drift through each other, slanted light shafts decide where the net burns
// brightest, and a kick sends a ripple out from the region's centre that bends the
// net as it passes. One continuous body of water across every region (canvas space).
// Audio: `ripple` (rings on the low-band onset; 0 = none).
// Surface (f_param 7–9, the map trio): Mask / Reveal light by the picked map; Warp
// refracts the water round the map's shapes (the net bends along its slope, as light
// through a lens of the wall's relief); Focus sharpens the net to thin cores on the
// map's white and blurs it to a soft glow on its dark (depth of field on a depth map).

const TAU: f32 = 6.2831853;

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
fn dither(col: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let frame = floor(state.time * 60.0) % 1024.0;
    let px = floor(uv * state.resolution.xy) + 5.588238 * frame;
    let n = 2.0 * fract(52.9829189 * fract(dot(px, vec2<f32>(0.06711056, 0.00583715)))) - 1.0;
    let tri = sign(n) * (1.0 - sqrt(1.0 - abs(n)));
    return max(col + tri * 2.2 * sqrt(col) / 255.0, vec3<f32>(0.0));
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

// The caustic net: Voronoi F2 - F1 of points orbiting inside their cells, 0 on an
// edge. The caller bends the domain with turbulence first, so the edges ripple the way
// light through a moving surface does. Every orbit runs at rate 1: periodic in 2π.
fn net(p: vec2<f32>, t: f32) -> f32 {
    let n = floor(p); let f = p - n;
    var d1 = 8.0; var d2 = 8.0;
    for (var j = -1; j <= 1; j = j + 1) {
        for (var i = -1; i <= 1; i = i + 1) {
            let g = vec2<f32>(f32(i), f32(j));
            let h = hash22(n + g);
            let o = vec2<f32>(0.5) + 0.36 * vec2<f32>(sin(t + TAU * h.x), cos(t + TAU * h.y));
            let r = g + o - f;
            let d = dot(r, r);
            if (d < d1) { d2 = d1; d1 = d; } else if (d < d2) { d2 = d; }
        }
    }
    return sqrt(d2) - sqrt(d1);
}

// Light on an edge: a thin core of `w` cells plus a short floored glow; brighter where
// the cell is small (light converges), with a slow shimmer travelling along the lines.
fn lines(e: f32, w: f32) -> f32 {
    let core = exp(-(e * e) / (w * w));
    let glow = max(exp(-e * 9.0) - 0.3, 0.0) * 0.5;
    return core + glow;
}

// ── The surface-map trio: f_param 7 map (catalog index), 8 mode, 9 amount ──
const M_MASK: u32 = 0u;
const M_REVEAL: u32 = 1u;
const M_WARP: u32 = 2u;
const M_FOCUS: u32 = 3u;
fn sm_field(uv: vec2<f32>, blur: f32) -> f32 {
    return conditioning_field(u32(f_param(7u) + 0.5), uv, blur);
}
// The field's rise over `e` canvas heights rightward and downward (one-sided, three
// reads at blur `e`), and the field itself in z.
fn sm_slope(uv: vec2<f32>, e: f32) -> vec3<f32> {
    let f0 = sm_field(uv, e);
    let fx = sm_field(uv + vec2<f32>(e * state.resolution.y / max(state.resolution.x, 1.0), 0.0), e);
    let fy = sm_field(uv + vec2<f32>(0.0, e), e);
    return vec3<f32>(fx - f0, fy - f0, f0);
}

fn effect(uv: vec2<f32>, mask: f32) -> vec4<f32> {
    if (mask <= 0.0) { return vec4<f32>(0.0); }
    let scale = f_param(0u);
    let depth = f_param(2u);
    let shafts = f_param(3u);
    let hue = f_param(4u);
    let ripple = f_param(5u);
    let gain = f_param(6u);
    let sm_mode = u32(f_param(8u) + 0.5);
    let sm_amt = clamp(f_param(9u), 0.0, 1.0);

    let aspect = state.resolution.x / max(state.resolution.y, 1.0);
    var a = vec2<f32>(uv.x * aspect, uv.y);
    // The map: one read (Mask, Reveal, Focus) or three (Warp's slope), none at amount 0.
    var sm_f = 1.0;
    if (sm_amt > 0.0) {
        if (sm_mode == M_WARP) {
            let sl = sm_slope(uv, 0.03);
            a -= sl.xy * (0.16 * sm_amt);
        } else {
            sm_f = sm_field(uv, select(0.006, 0.015, sm_mode == M_FOCUS));
        }
    }
    // Orbits and turbulence phases all run at whole multiples of t: a 2π·64 wrap never jumps.
    // ∫ speed dt (descriptor `integrate`): riding `speed` bends the water, never jumps it.
    let phase = i_param(1u);
    let t = (phase * 0.6) % (TAU * 64.0);
    let t_shaft = (phase * 0.042) % 4096.0;

    // A kick: a ring leaves the region's centre and refracts the water as it passes.
    let rel = (uv - region_centroid()) * vec2<f32>(aspect, 1.0);
    let r = length(rel);
    let front = r - state.beat_phase * 0.9;
    let ring = exp(-front * front * 90.0) * state.onset_low * ripple;
    let dir = rel / max(r, 1e-4);
    let bend = dir * sin(front * 60.0) * ring * 0.04;

    let cells = scale * 4.5;                       // cells across the canvas height
    let px = cells / max(state.resolution.y, 1.0); // one projector pixel, in cells
    var w = 1.4 * px + 0.025;
    var focus_k = 1.0;
    if (sm_amt > 0.0 && sm_mode == M_FOCUS) {
        // White: a thin core; dark: a wide glow (dimmed after the tone map below).
        focus_k = mix(1.0, 0.5 + 2.5 * (1.0 - sm_f), sm_amt);
        w *= focus_k;
    }
    // A gentle, broad warp: the surface swells; it doesn't crumple the net.
    let base = (a + bend) * 1.8;
    let p = (a + bend) * cells + (turbulence(base, t) - base) * 1.3;
    let near = lines(net(p, t), w);
    let shimmer = 0.6 + 0.4 * sin(dot(p, vec2<f32>(1.7, 2.3)) - t * 2.0);
    var far = 0.0;
    if (depth > 0.01) {
        let q = vec2<f32>(p.x * 0.55 - p.y * 0.31, p.x * 0.31 + p.y * 0.55) + vec2<f32>(31.0, 17.0);
        far = lines(net(q, -t), w * 1.6) * depth;
    }

    // Light shafts slanting down from above: they light the net, and barely glow themselves.
    let s = a.x + a.y * 0.35;
    let shaft = vnoise(vec2<f32>(s * 5.0, t_shaft)) * 0.65 + vnoise(vec2<f32>(s * 11.3 + 7.0, 4096.0 - t_shaft * 1.4)) * 0.35;
    let lightness = mix(1.0, 0.35 + smoothstep(0.3, 0.8, shaft) * 1.2, shafts) * (1.0 - 0.35 * a.y * shafts);
    let haze = max(shaft - 0.62, 0.0) * shafts * (1.0 - a.y) * 0.3;

    // Cores go white, their skirts carry the hue; the deep net is cooler and dimmer.
    let e_near = near * shimmer * lightness * (1.0 + ring * 2.0);
    let e_far = far * lightness * 0.22;
    let hot = min(e_near, 1.0);
    var col = oklch(0.70 + 0.25 * hot, 0.14 * (1.0 - 0.7 * hot), hue) * e_near * 1.4
            + oklch(0.60, 0.13, hue + 0.45) * e_far
            + oklch(0.55, 0.10, hue + 0.2) * haze;
    col = vec3<f32>(1.0) - exp(-col);
    if (sm_amt > 0.0) {
        if (sm_mode == M_MASK) {
            col *= mix(1.0, sm_f, sm_amt);
        } else if (sm_mode == M_REVEAL) {
            col *= smoothstep(sm_amt - 0.1, sm_amt, sm_f);
        } else if (sm_mode == M_FOCUS) {
            // About the same light: the wide glow dimmer, the thin core hotter.
            col *= min(inverseSqrt(focus_k), 1.25);
        }
    }
    col = dither(max(col, vec3<f32>(0.0)), uv) * mask * gain;
    return vec4<f32>(col, clamp(max(col.r, max(col.g, col.b)), 0.0, 1.0));
}
